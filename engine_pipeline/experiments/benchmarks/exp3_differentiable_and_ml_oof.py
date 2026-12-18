"""
Experimento 3 — Motor Diferenciável PyTorch vs. Determinístico vs. Baselines ML Tabulares
(Nested 5-Fold Group OOF), Transferência Cross-Dataset Pareada sem Vazamento e Estudo de Ablação.

Protocolo rigoroso (consolidado pós-auditoria [E1]–[E5]):
  - Validação Cruzada 5-Fold Aninhada (3 folds Treino / 1 fold Dev Interno p/ Early Stopping /
    1 fold Teste Trancado) estritamente agrupada por `case_id` (APCDATA) ou `image_id` (CRIC_pred/CRIC_GT).
  - [E1] Transferência `CRIC GT -> CRIC Pred A2` executada em 5-Fold OOF pareado por `image_id`
         (zero sobreposição de imagens entre treino/dev e teste).
  - [E2] Avaliação de lâmina contra AMBOS os alvos: `y_slide_tensor_max` (coorte com núcleo) e
         `y_slide_meta` (`gt_6c` completo, diretamente comparável ao Experimento 1).
  - [E3] Média ± DP entre os 5 folds, Intervalos de Confiança 95% via Cluster Bootstrap (B=2.000)
         e testes pareados exatos de McNemar + Bootstrap Delta pareado.
  - [E4] Suporte por classe explícito, `macro_f1_without_cec` (5 classes) e métricas 3G clínicas.
  - [E5] Ablação interna controlada nos 3 datasets (`CRIC GT`, `APCDATA A2`, `CRIC Pred A2`)
         cobrindo `train_rule_weights`, `diagonal_head_only`, `ordinal_loss_weight`,
         `slide_loss_weight` e `use_obscuration_cec`.
"""

from __future__ import annotations

import copy
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ENGINE_DIR = Path(__file__).resolve().parents[2]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.differentiable_rules_engine import (  # noqa: E402
    BethesdaDifferentiableRuleEngine,
    NUM_CELL_FEATURES,
    slide_to_cell_tensor,
)
from engine.differentiable_trainer import (  # noqa: E402
    DifferentiableTrainingConfig,
    evaluate_slides_and_cells,
    load_cric_json_raw_dataset,
    prepare_leak_free_cric_fold_tensors,
    train_joint_slide_and_cell,
)
from engine.rules_engine import BethesdaDeterministicRuleEngine  # noqa: E402
from experiments.benchmarks.common import (  # noqa: E402
    ARMS_MAP,
    CANONICAL_6C,
    CLASS_6C_TO_3G,
    MACRO_3G,
    ORDINAL_3G,
    ORDINAL_6C,
    cluster_bootstrap_ci,
    compute_multiclass_metrics,
    extract_stage2_and_stage3_cell_preds,
    load_benchmark_metadata,
    load_slide_payload,
    max_bethesda_category,
    mcnemar_exact_test,
    paired_cluster_bootstrap_delta,
    stratified_group_kfold,
)


class TabularLinearBaseline(nn.Module):
    """Regressão Logística Multiclasse (Softmax Linear) sobre as 19 features morfométricas."""

    def __init__(self, in_dim: int = NUM_CELL_FEATURES, num_classes: int = 6) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TabularMLPBaseline(nn.Module):
    """Classificador Tabular Caixa-Preta Não-Linear (MLP 2 camadas) sobre as 19 features."""

    def __init__(self, in_dim: int = NUM_CELL_FEATURES, num_classes: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _to_3g_idx(indices_6c: Sequence[int]) -> List[int]:
    return [ORDINAL_3G[CLASS_6C_TO_3G[CANONICAL_6C[i]]] for i in indices_6c]


def _default_diff_config(seed: int = 42, **overrides: Any) -> DifferentiableTrainingConfig:
    params: Dict[str, Any] = {
        "epochs": 75,
        "lr": 0.03,
        "min_lr_ratio": 0.10,
        "use_cosine_lr": True,
        "optimizer_name": "adam",
        "batch_size": 32,
        "use_class_weights": True,
        "class_weight_power": 0.25,
        "ordinal_loss_weight": 0.35,
        "slide_loss_weight": 0.35,
        "anchor_l2_reg": 0.0,
        "off_diag_head_l2_reg": 0.005,
        "early_stopping_metric": "composite",
        "early_stopping_warmup": 3,
        "seed": seed,
    }
    params.update(overrides)
    return DifferentiableTrainingConfig(**params)


def load_benchmark_tensors_for_arm(
    benchmark_dir: Path,
    arm_short: str = "A2",
    level: str = "by_image",
) -> List[Dict[str, Any]]:
    """
    Carrega todas as lâminas avaliáveis de um braço/nível como tensores `(N_tp_cells, 19)`
    preservando o vínculo exato com `case_id`, rótulos celulares, ambos os alvos de lâmina
    (`y_slide_tensor_max` e `y_slide_meta`) e as predições do motor determinístico (`upstream_calibrated`).
    """
    meta = load_benchmark_metadata(benchmark_dir)
    arm_full = ARMS_MAP[arm_short]
    slide_dir = benchmark_dir / "slide_inputs" / arm_full / level
    slide_meta = meta["image_meta"] if level == "by_image" else meta["case_meta"]
    cell_gt_index = meta["cell_gt_index"]
    calibrator = BethesdaDeterministicRuleEngine()

    items: List[Dict[str, Any]] = []
    for json_path in sorted(slide_dir.glob("*.json")):
        key = json_path.stem
        smeta = slide_meta.get(key)
        if smeta is None or smeta.get("gt_6c") is None:
            continue

        gt_cells = cell_gt_index.get((arm_full, level, key), {})
        if not gt_cells:
            continue

        payload = load_slide_payload(json_path)
        full_tensor, cell_ids = slide_to_cell_tensor(payload, deterministic_calibrator=calibrator)
        if full_tensor.shape[0] == 0:
            continue

        keep_idx = [i for i, cid in enumerate(cell_ids) if cid in gt_cells]
        if not keep_idx:
            continue

        # Predição determinística pareada nas mesmas lâminas/células (`upstream_calibrated`)
        det_payload = dict(payload)
        det_payload["rule_profile"] = "upstream_calibrated"
        det_report = calibrator.evaluate_slide(det_payload)
        _, s3_map = extract_stage2_and_stage3_cell_preds(det_report)
        det_slide_lbl, _ = max_bethesda_category(det_report.interpretation.bethesda_categories)
        det_cell_preds = [ORDINAL_6C[s3_map.get(cell_ids[i], "NILM")] for i in keep_idx]
        det_slide_pred = ORDINAL_6C[det_slide_lbl]

        x_tp = full_tensor[keep_idx]
        y_cells = torch.tensor([ORDINAL_6C[gt_cells[cell_ids[i]]] for i in keep_idx], dtype=torch.long)
        slide_gt_idx = int(y_cells.max().item())
        slide_gt_full = ORDINAL_6C[smeta["gt_6c"]]
        group_id = smeta["case_id"] if level == "by_image" else key

        items.append({
            "slide_id": key,
            "group_id": group_id,
            "group_gt_label": smeta.get("gt_case_6c") or smeta["gt_6c"],
            "x": x_tp,
            "y_cells": y_cells,
            "y_slide_tensor_max": slide_gt_idx,
            "y_slide_meta": slide_gt_full,
            "det_cell_preds": det_cell_preds,
            "det_slide_pred": det_slide_pred,
        })

    return items


def _fit_tabular_baseline(
    model_cls: type,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    dev_x: torch.Tensor,
    dev_y: torch.Tensor,
    seed: int = 42,
    epochs: int = 120,
    lr: float = 0.015,
    weight_decay: float = 1e-3,
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """Treina baseline tabular com normalização Z-score ajustada APENAS no treino e Early Stopping no dev."""
    torch.manual_seed(seed)
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp(min=1e-5)
    tr_xn = (train_x - mean) / std
    dv_xn = (dev_x - mean) / std

    counts = torch.bincount(train_y, minlength=6).float().clamp(min=1.0)
    n_tot = float(train_y.numel())
    cw = (n_tot / (6.0 * counts)) ** 0.25
    cw = cw / cw.mean()

    model = model_cls(NUM_CELL_FEATURES, 6)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=cw)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(tr_xn)
        loss = criterion(logits, train_y)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            dv_preds = torch.argmax(model(dv_xn), dim=-1).cpu().tolist()
        dv_m = compute_multiclass_metrics(
            [CANONICAL_6C[i] for i in dev_y.cpu().tolist()],
            [CANONICAL_6C[i] for i in dv_preds],
            CANONICAL_6C,
        )
        score = 0.5 * dv_m["macro_f1"] + 0.5 * dv_m["qwk"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std


def _eval_tabular_on_items(
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    items: Sequence[Dict[str, Any]],
) -> Tuple[List[int], List[int]]:
    """Retorna predições celulares e agregação por lâmina (Regra R1: gravidade máxima)."""
    model.eval()
    cell_preds: List[int] = []
    slide_preds: List[int] = []
    with torch.no_grad():
        for it in items:
            xn = (it["x"] - mean) / std
            preds = torch.argmax(model(xn), dim=-1).cpu().tolist()
            cell_preds.extend(preds)
            slide_preds.append(max(preds) if preds else 0)
    return cell_preds, slide_preds


def _summarize_preds(
    y_cell_true: Sequence[int],
    y_cell_pred: Sequence[int],
    y_slide_true: Sequence[int],
    y_slide_pred: Sequence[int],
    y_slide_meta_true: Optional[Sequence[int]] = None,
    cell_cluster_ids: Optional[Sequence[str]] = None,
    slide_cluster_ids: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    ct = [CANONICAL_6C[i] for i in y_cell_true]
    cp = [CANONICAL_6C[i] for i in y_cell_pred]
    st = [CANONICAL_6C[i] for i in y_slide_true]
    sp = [CANONICAL_6C[i] for i in y_slide_pred]
    out: Dict[str, Any] = {
        "cell_6c": compute_multiclass_metrics(ct, cp, CANONICAL_6C),
        "cell_3g": compute_multiclass_metrics([CLASS_6C_TO_3G[c] for c in ct], [CLASS_6C_TO_3G[c] for c in cp], MACRO_3G),
        "slide_6c": compute_multiclass_metrics(st, sp, CANONICAL_6C),
        "slide_3g": compute_multiclass_metrics([CLASS_6C_TO_3G[c] for c in st], [CLASS_6C_TO_3G[c] for c in sp], MACRO_3G),
    }
    if y_slide_meta_true is not None:
        smt = [CANONICAL_6C[i] for i in y_slide_meta_true]
        out["slide_meta_6c"] = compute_multiclass_metrics(smt, sp, CANONICAL_6C)
        out["slide_meta_3g"] = compute_multiclass_metrics(
            [CLASS_6C_TO_3G[c] for c in smt],
            [CLASS_6C_TO_3G[c] for c in sp],
            MACRO_3G,
        )

    if cell_cluster_ids is not None and slide_cluster_ids is not None and n_boot > 0:
        ci_block: Dict[str, Any] = {
            "cell_6c": cluster_bootstrap_ci(y_cell_true, y_cell_pred, cell_cluster_ids, 6, n_boot=n_boot, seed=42),
            "cell_3g": cluster_bootstrap_ci(_to_3g_idx(y_cell_true), _to_3g_idx(y_cell_pred), cell_cluster_ids, 3, n_boot=n_boot, seed=43),
            "slide_6c": cluster_bootstrap_ci(y_slide_true, y_slide_pred, slide_cluster_ids, 6, n_boot=n_boot, seed=44),
            "slide_3g": cluster_bootstrap_ci(_to_3g_idx(y_slide_true), _to_3g_idx(y_slide_pred), slide_cluster_ids, 3, n_boot=n_boot, seed=45),
        }
        if y_slide_meta_true is not None:
            ci_block["slide_meta_6c"] = cluster_bootstrap_ci(y_slide_meta_true, y_slide_pred, slide_cluster_ids, 6, n_boot=n_boot, seed=46)
            ci_block["slide_meta_3g"] = cluster_bootstrap_ci(_to_3g_idx(y_slide_meta_true), _to_3g_idx(y_slide_pred), slide_cluster_ids, 3, n_boot=n_boot, seed=47)
        out["ci95_cluster_bootstrap"] = ci_block
    return out


def _aggregate_fold_mean_std(fold_summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Calcula média ± desvio-padrão entre os K folds OOF."""
    specs = [
        ("cell_6c", ("accuracy", "macro_f1", "macro_f1_without_cec", "qwk")),
        ("cell_3g", ("accuracy", "macro_f1", "qwk")),
        ("slide_3g", ("accuracy", "macro_f1", "qwk")),
        ("slide_meta_3g", ("accuracy", "macro_f1", "qwk")),
    ]
    out: Dict[str, Any] = {}
    for block, keys in specs:
        if not fold_summaries or block not in fold_summaries[0]:
            continue
        out[block] = {}
        for k in keys:
            vals = [float(f[block][k]) for f in fold_summaries if k in f[block]]
            if vals:
                out[block][k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 4),
                }
    return out


def run_nested_oof_for_dataset(
    dataset_name: str,
    benchmark_dir: Path,
    arm_short: str = "A2",
    level: str = "by_image",
    n_folds: int = 5,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    t0 = time.time()
    items = load_benchmark_tensors_for_arm(benchmark_dir, arm_short=arm_short, level=level)
    fold_map = stratified_group_kfold(
        [it["group_id"] for it in items],
        [it["group_gt_label"] for it in items],
        n_folds=n_folds,
        seed=42,
    )

    oof_cell_true: List[int] = []
    oof_slide_true: List[int] = []
    oof_slide_meta_true: List[int] = []
    oof_cell_clusters: List[str] = []
    oof_slide_clusters: List[str] = []

    model_keys = (
        "det_upstream_calibrated",
        "diff_epoch0_standard",
        "diff_trained_nested_oof",
        "ml_linear_softmax_oof",
        "ml_tabular_mlp_oof",
    )
    preds_by_model: Dict[str, Dict[str, List[int]]] = {
        k: {"cell": [], "slide": []} for k in model_keys
    }
    fold_metrics_by_model: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_keys}
    learned_params_folds: List[Dict[str, Any]] = []
    best_epochs: List[int] = []

    for test_fold in range(n_folds):
        dev_fold = (test_fold + 1) % n_folds
        tr_items = [it for it in items if fold_map[it["group_id"]] not in (test_fold, dev_fold)]
        dv_items = [it for it in items if fold_map[it["group_id"]] == dev_fold]
        te_items = [it for it in items if fold_map[it["group_id"]] == test_fold]

        tr_g = {it["group_id"] for it in tr_items}
        dv_g = {it["group_id"] for it in dv_items}
        te_g = {it["group_id"] for it in te_items}
        assert tr_g.isdisjoint(dv_g) and tr_g.isdisjoint(te_g) and dv_g.isdisjoint(te_g)

        fold_ct: List[int] = []
        fold_st: List[int] = []
        fold_smt: List[int] = []
        fold_det_c: List[int] = []
        fold_det_s: List[int] = []

        for it in te_items:
            cy = it["y_cells"].tolist()
            oof_cell_true.extend(cy)
            oof_slide_true.append(it["y_slide_tensor_max"])
            oof_slide_meta_true.append(it["y_slide_meta"])
            oof_cell_clusters.extend([it["group_id"]] * len(cy))
            oof_slide_clusters.append(it["group_id"])

            fold_ct.extend(cy)
            fold_st.append(it["y_slide_tensor_max"])
            fold_smt.append(it["y_slide_meta"])
            fold_det_c.extend(it["det_cell_preds"])
            fold_det_s.append(it["det_slide_pred"])

        preds_by_model["det_upstream_calibrated"]["cell"].extend(fold_det_c)
        preds_by_model["det_upstream_calibrated"]["slide"].extend(fold_det_s)
        fold_metrics_by_model["det_upstream_calibrated"].append(
            _summarize_preds(fold_ct, fold_det_c, fold_st, fold_det_s, y_slide_meta_true=fold_smt, n_boot=0)
        )

        # 1 & 2. Motor Diferenciável PyTorch (Época 0 e Treinado Nested OOF)
        model_diff = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        ev0 = evaluate_slides_and_cells(
            model_diff,
            [it["x"] for it in te_items],
            [it["y_cells"] for it in te_items],
            torch.tensor([it["y_slide_tensor_max"] for it in te_items], dtype=torch.long),
        )
        preds_by_model["diff_epoch0_standard"]["cell"].extend(ev0["cell_preds_s3"])
        preds_by_model["diff_epoch0_standard"]["slide"].extend(ev0["slide_preds"])
        fold_metrics_by_model["diff_epoch0_standard"].append(
            _summarize_preds(fold_ct, ev0["cell_preds_s3"], fold_st, ev0["slide_preds"], y_slide_meta_true=fold_smt, n_boot=0)
        )

        cfg = _default_diff_config(seed=42 + test_fold)
        hist = train_joint_slide_and_cell(
            model=model_diff,
            train_slides=[it["x"] for it in tr_items],
            train_cell_targets=[it["y_cells"] for it in tr_items],
            train_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in tr_items], dtype=torch.long),
            dev_slides=[it["x"] for it in dv_items],
            dev_cell_targets=[it["y_cells"] for it in dv_items],
            dev_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in dv_items], dtype=torch.long),
            config=cfg,
        )
        best_epochs.append(hist.best_epoch or cfg.epochs)
        learned_params_folds.append(model_diff.export_learned_parameters())

        ev_tr = evaluate_slides_and_cells(
            model_diff,
            [it["x"] for it in te_items],
            [it["y_cells"] for it in te_items],
            torch.tensor([it["y_slide_tensor_max"] for it in te_items], dtype=torch.long),
        )
        preds_by_model["diff_trained_nested_oof"]["cell"].extend(ev_tr["cell_preds_s3"])
        preds_by_model["diff_trained_nested_oof"]["slide"].extend(ev_tr["slide_preds"])
        fold_metrics_by_model["diff_trained_nested_oof"].append(
            _summarize_preds(fold_ct, ev_tr["cell_preds_s3"], fold_st, ev_tr["slide_preds"], y_slide_meta_true=fold_smt, n_boot=0)
        )

        # 3 & 4. Baselines ML Tabulares nos mesmos 3 treino / 1 dev / 1 teste
        tr_x = torch.cat([it["x"] for it in tr_items], dim=0)
        tr_y = torch.cat([it["y_cells"] for it in tr_items], dim=0)
        dv_x = torch.cat([it["x"] for it in dv_items], dim=0)
        dv_y = torch.cat([it["y_cells"] for it in dv_items], dim=0)

        lin_m, lin_mu, lin_sd = _fit_tabular_baseline(
            TabularLinearBaseline, tr_x, tr_y, dv_x, dv_y, seed=42 + test_fold, epochs=120, lr=0.02
        )
        lc, ls = _eval_tabular_on_items(lin_m, lin_mu, lin_sd, te_items)
        preds_by_model["ml_linear_softmax_oof"]["cell"].extend(lc)
        preds_by_model["ml_linear_softmax_oof"]["slide"].extend(ls)
        fold_metrics_by_model["ml_linear_softmax_oof"].append(
            _summarize_preds(fold_ct, lc, fold_st, ls, y_slide_meta_true=fold_smt, n_boot=0)
        )

        mlp_m, mlp_mu, mlp_sd = _fit_tabular_baseline(
            TabularMLPBaseline, tr_x, tr_y, dv_x, dv_y, seed=42 + test_fold, epochs=140, lr=0.01
        )
        mc, ms = _eval_tabular_on_items(mlp_m, mlp_mu, mlp_sd, te_items)
        preds_by_model["ml_tabular_mlp_oof"]["cell"].extend(mc)
        preds_by_model["ml_tabular_mlp_oof"]["slide"].extend(ms)
        fold_metrics_by_model["ml_tabular_mlp_oof"].append(
            _summarize_preds(fold_ct, mc, fold_st, ms, y_slide_meta_true=fold_smt, n_boot=0)
        )

    # Consolida média dos parâmetros XAI aprendidos nos 5 folds
    xai_summary: Dict[str, Dict[str, float]] = {}
    for pname in ("area_ascus", "area_lsil", "nc_high", "nc_hsil_primary", "hyper_hsil_primary", "irreg_hsil"):
        t_init = learned_params_folds[0]["predicates"][pname]["initial_threshold_t"]
        t_vals = [f["predicates"][pname]["learned_threshold_t"] for f in learned_params_folds]
        w_vals = [f["predicates"][pname]["attribute_weight_w"] for f in learned_params_folds]
        xai_summary[pname] = {
            "t_init": round(float(t_init), 4),
            "t_learned_mean": round(float(np.mean(t_vals)), 4),
            "t_learned_std": round(float(np.std(t_vals)), 4),
            "w_mean": round(float(np.mean(w_vals)), 4),
            "w_std": round(float(np.std(w_vals)), 4),
        }

    models_metrics: Dict[str, Any] = {}
    for mname, mpreds in preds_by_model.items():
        summary = _summarize_preds(
            oof_cell_true,
            mpreds["cell"],
            oof_slide_true,
            mpreds["slide"],
            y_slide_meta_true=oof_slide_meta_true,
            cell_cluster_ids=oof_cell_clusters,
            slide_cluster_ids=oof_slide_clusters,
            n_boot=n_boot,
        )
        summary["per_fold_mean_std"] = _aggregate_fold_mean_std(fold_metrics_by_model[mname])
        models_metrics[mname] = summary

    # Testes pareados (E3): Motor Diferenciável Treinado vs. Baselines & Determinístico
    ref_c = preds_by_model["diff_trained_nested_oof"]["cell"]
    ref_s = preds_by_model["diff_trained_nested_oof"]["slide"]
    paired_comparisons: Dict[str, Any] = {}
    for comp_name in (
        "det_upstream_calibrated",
        "diff_epoch0_standard",
        "ml_linear_softmax_oof",
        "ml_tabular_mlp_oof",
    ):
        comp_c = preds_by_model[comp_name]["cell"]
        comp_s = preds_by_model[comp_name]["slide"]
        paired_comparisons[f"diff_trained_vs_{comp_name}"] = {
            "cell_6c": {
                "mcnemar": mcnemar_exact_test(oof_cell_true, ref_c, comp_c),
                "bootstrap_delta": paired_cluster_bootstrap_delta(
                    oof_cell_true, ref_c, comp_c, oof_cell_clusters, 6, n_boot=n_boot, seed=101
                ),
            },
            "cell_3g": {
                "mcnemar": mcnemar_exact_test(_to_3g_idx(oof_cell_true), _to_3g_idx(ref_c), _to_3g_idx(comp_c)),
                "bootstrap_delta": paired_cluster_bootstrap_delta(
                    _to_3g_idx(oof_cell_true), _to_3g_idx(ref_c), _to_3g_idx(comp_c), oof_cell_clusters, 3, n_boot=n_boot, seed=102
                ),
            },
            "slide_tensor_3g": {
                "mcnemar": mcnemar_exact_test(_to_3g_idx(oof_slide_true), _to_3g_idx(ref_s), _to_3g_idx(comp_s)),
                "bootstrap_delta": paired_cluster_bootstrap_delta(
                    _to_3g_idx(oof_slide_true), _to_3g_idx(ref_s), _to_3g_idx(comp_s), oof_slide_clusters, 3, n_boot=n_boot, seed=103
                ),
            },
            "slide_meta_3g": {
                "mcnemar": mcnemar_exact_test(_to_3g_idx(oof_slide_meta_true), _to_3g_idx(ref_s), _to_3g_idx(comp_s)),
                "bootstrap_delta": paired_cluster_bootstrap_delta(
                    _to_3g_idx(oof_slide_meta_true), _to_3g_idx(ref_s), _to_3g_idx(comp_s), oof_slide_clusters, 3, n_boot=n_boot, seed=104
                ),
            },
        }

    for mname, mm in models_metrics.items():
        c6 = mm["cell_6c"]
        c3 = mm["cell_3g"]
        s3 = mm["slide_3g"]
        sm3 = mm["slide_meta_3g"]
        print(
            f"  [Exp3 {dataset_name} {arm_short}/{level} | {mname:<25s}] "
            f"Cell6c Acc={c6['accuracy']*100:5.2f}% MF1={c6['macro_f1']*100:5.2f}% (noCEC={c6['macro_f1_without_cec']*100:5.2f}%) QWK={c6['qwk']:.4f} | "
            f"Cell3g Acc={c3['accuracy']*100:5.2f}% QWK={c3['qwk']:.4f} | "
            f"Slide3g(tensor)={s3['accuracy']*100:5.2f}% QWK={s3['qwk']:.4f} | "
            f"Slide3g(meta)={sm3['accuracy']*100:5.2f}% QWK={sm3['qwk']:.4f}"
        )

    return {
        "dataset": dataset_name,
        "arm": arm_short,
        "level": level,
        "n_slides": len(items),
        "n_groups": len({it["group_id"] for it in items}),
        "n_cells": len(oof_cell_true),
        "n_folds": n_folds,
        "best_epochs_per_fold": best_epochs,
        "elapsed_seconds": round(time.time() - t0, 2),
        "models": models_metrics,
        "paired_comparisons": paired_comparisons,
        "xai_learned_parameters_mean": xai_summary,
    }


def run_cross_dataset_transfer(
    apcdata_dir: Path,
    cric_pred_dir: Path,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """
    Experimento de Transferência Cross-Dataset (Zero-Shot Cross-Domain):
      1. [E1] CRIC GT -> CRIC_pred A2 em protocolo **5-Fold OOF pareado por `image_id`**
              (cada fold k treina no CRIC GT apenas fora do fold k e testa exclusivamente nas
              imagens de CRIC_pred pertencentes ao fold k -> zero sobreposição de imagens!).
      2. CRIC GT -> APCDATA A2 (bases distintas, com e sem `obscuration_cec`).
      3. APCDATA A2 -> CRIC_pred A2 (bases distintas).
    """
    results: Dict[str, Any] = {}
    apc_items = load_benchmark_tensors_for_arm(apcdata_dir, arm_short="A2", level="by_image")
    cric_pred_items = load_benchmark_tensors_for_arm(cric_pred_dir, arm_short="A2", level="by_image")
    cric_pred_by_id = {it["slide_id"]: it for it in cric_pred_items}

    morf_dir = ENGINE_DIR / "data" / "cric_morfometry"
    cric_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"

    if morf_dir.exists() and cric_csv.exists():
        raw_cric = load_cric_json_raw_dataset(ENGINE_DIR)

        # 1. [E1] CRIC GT -> CRIC_pred A2 em 5-Fold OOF pareado por image_id (zero overlap)
        oof_ct: List[int] = []
        oof_cp: List[int] = []
        oof_st: List[int] = []
        oof_smt: List[int] = []
        oof_sp: List[int] = []
        oof_c_clusters: List[str] = []
        oof_s_clusters: List[str] = []

        for test_fold in range(5):
            dev_fold = (test_fold + 1) % 5
            pack = prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=test_fold, dev_fold=dev_fold)
            tr_dev_ids = set(pack["train"]["slide_ids"]) | set(pack["dev"]["slide_ids"])
            te_ids = list(pack["test"]["slide_ids"])
            assert tr_dev_ids.isdisjoint(set(te_ids)), "Vazamento detectado entre CRIC GT treino/dev e teste!"

            model_fold = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
            train_joint_slide_and_cell(
                model=model_fold,
                train_slides=pack["train"]["slides"],
                train_cell_targets=pack["train"]["cell_targets_by_slide"],
                train_slide_targets=pack["train"]["slide_targets"],
                dev_slides=pack["dev"]["slides"],
                dev_cell_targets=pack["dev"]["cell_targets_by_slide"],
                dev_slide_targets=pack["dev"]["slide_targets"],
                config=_default_diff_config(seed=42 + test_fold),
            )

            tgt_fold_items = [cric_pred_by_id[sid] for sid in te_ids if sid in cric_pred_by_id]
            if not tgt_fold_items:
                continue
            ev = evaluate_slides_and_cells(
                model_fold,
                [it["x"] for it in tgt_fold_items],
                [it["y_cells"] for it in tgt_fold_items],
                torch.tensor([it["y_slide_tensor_max"] for it in tgt_fold_items], dtype=torch.long),
            )
            oof_cp.extend(ev["cell_preds_s3"])
            oof_sp.extend(ev["slide_preds"])
            for it in tgt_fold_items:
                cy = it["y_cells"].tolist()
                oof_ct.extend(cy)
                oof_st.append(it["y_slide_tensor_max"])
                oof_smt.append(it["y_slide_meta"])
                oof_c_clusters.extend([it["group_id"]] * len(cy))
                oof_s_clusters.append(it["group_id"])

        res_gt2pred = _summarize_preds(
            oof_ct,
            oof_cp,
            oof_st,
            oof_sp,
            y_slide_meta_true=oof_smt,
            cell_cluster_ids=oof_c_clusters,
            slide_cluster_ids=oof_s_clusters,
            n_boot=n_boot,
        )
        res_gt2pred["protocol"] = "paired_5fold_oof_by_image_id_zero_overlap"
        results["cric_gt_to_cric_pred_A2"] = res_gt2pred
        print(
            f"  [Transfer cric_gt_to_cric_pred_A2 (5-Fold Zero-Overlap)] "
            f"Cell6c Acc={res_gt2pred['cell_6c']['accuracy']*100:5.2f}% MF1={res_gt2pred['cell_6c']['macro_f1']*100:5.2f}% QWK={res_gt2pred['cell_6c']['qwk']:.4f} | "
            f"Slide3g(tensor)={res_gt2pred['slide_3g']['accuracy']*100:5.2f}% | Slide3g(meta)={res_gt2pred['slide_meta_3g']['accuracy']*100:5.2f}%"
        )

        # 2. CRIC GT -> APCDATA A2 (bases distintas; com e sem obscuration_cec)
        pack_full = prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=0, dev_fold=1)
        for key_name, use_obsc in [
            ("cric_gt_to_apcdata_A2", True),
            ("cric_gt_to_apcdata_A2_no_obscuration", False),
        ]:
            model_cric = BethesdaDifferentiableRuleEngine(
                profile="standard_bethesda",
                use_obscuration_cec=use_obsc,
            )
            train_joint_slide_and_cell(
                model=model_cric,
                train_slides=pack_full["train"]["slides"] + pack_full["test"]["slides"],
                train_cell_targets=pack_full["train"]["cell_targets_by_slide"] + pack_full["test"]["cell_targets_by_slide"],
                train_slide_targets=torch.cat([pack_full["train"]["slide_targets"], pack_full["test"]["slide_targets"]], dim=0),
                dev_slides=pack_full["dev"]["slides"],
                dev_cell_targets=pack_full["dev"]["cell_targets_by_slide"],
                dev_slide_targets=pack_full["dev"]["slide_targets"],
                config=_default_diff_config(seed=42),
            )
            ev = evaluate_slides_and_cells(
                model_cric,
                [it["x"] for it in apc_items],
                [it["y_cells"] for it in apc_items],
                torch.tensor([it["y_slide_tensor_max"] for it in apc_items], dtype=torch.long),
            )
            y_ct = [v for it in apc_items for v in it["y_cells"].tolist()]
            y_st = [it["y_slide_tensor_max"] for it in apc_items]
            y_smt = [it["y_slide_meta"] for it in apc_items]
            c_cls = [it["group_id"] for it in apc_items for _ in range(len(it["y_cells"]))]
            s_cls = [it["group_id"] for it in apc_items]
            res = _summarize_preds(
                y_ct, ev["cell_preds_s3"], y_st, ev["slide_preds"],
                y_slide_meta_true=y_smt, cell_cluster_ids=c_cls, slide_cluster_ids=s_cls, n_boot=n_boot,
            )
            res["protocol"] = "cross_dataset_zero_overlap"
            res["use_obscuration_cec"] = use_obsc
            results[key_name] = res
            print(
                f"  [Transfer {key_name:<34s}] "
                f"Cell6c Acc={res['cell_6c']['accuracy']*100:5.2f}% MF1={res['cell_6c']['macro_f1']*100:5.2f}% QWK={res['cell_6c']['qwk']:.4f} | "
                f"Slide3g(tensor)={res['slide_3g']['accuracy']*100:5.2f}% | Slide3g(meta)={res['slide_meta_3g']['accuracy']*100:5.2f}%"
            )

    # 3. APCDATA A2 -> CRIC_pred A2
    apc_fmap = stratified_group_kfold(
        [it["group_id"] for it in apc_items],
        [it["group_gt_label"] for it in apc_items],
        n_folds=5,
        seed=42,
    )
    tr_apc = [it for it in apc_items if apc_fmap[it["group_id"]] != 0]
    dv_apc = [it for it in apc_items if apc_fmap[it["group_id"]] == 0]
    model_apc = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
    train_joint_slide_and_cell(
        model=model_apc,
        train_slides=[it["x"] for it in tr_apc],
        train_cell_targets=[it["y_cells"] for it in tr_apc],
        train_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in tr_apc], dtype=torch.long),
        dev_slides=[it["x"] for it in dv_apc],
        dev_cell_targets=[it["y_cells"] for it in dv_apc],
        dev_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in dv_apc], dtype=torch.long),
        config=_default_diff_config(seed=42),
    )
    ev_a2c = evaluate_slides_and_cells(
        model_apc,
        [it["x"] for it in cric_pred_items],
        [it["y_cells"] for it in cric_pred_items],
        torch.tensor([it["y_slide_tensor_max"] for it in cric_pred_items], dtype=torch.long),
    )
    y_ct = [v for it in cric_pred_items for v in it["y_cells"].tolist()]
    y_st = [it["y_slide_tensor_max"] for it in cric_pred_items]
    y_smt = [it["y_slide_meta"] for it in cric_pred_items]
    c_cls = [it["group_id"] for it in cric_pred_items for _ in range(len(it["y_cells"]))]
    s_cls = [it["group_id"] for it in cric_pred_items]
    res_a2c = _summarize_preds(
        y_ct, ev_a2c["cell_preds_s3"], y_st, ev_a2c["slide_preds"],
        y_slide_meta_true=y_smt, cell_cluster_ids=c_cls, slide_cluster_ids=s_cls, n_boot=n_boot,
    )
    res_a2c["protocol"] = "cross_dataset_zero_overlap"
    results["apcdata_A2_to_cric_pred_A2"] = res_a2c
    print(
        f"  [Transfer {'apcdata_A2_to_cric_pred_A2':<34s}] "
        f"Cell6c Acc={res_a2c['cell_6c']['accuracy']*100:5.2f}% MF1={res_a2c['cell_6c']['macro_f1']*100:5.2f}% QWK={res_a2c['cell_6c']['qwk']:.4f} | "
        f"Slide3g(tensor)={res_a2c['slide_3g']['accuracy']*100:5.2f}% | Slide3g(meta)={res_a2c['slide_meta_3g']['accuracy']*100:5.2f}%"
    )

    return results


def run_ablation_study_oof(
    apcdata_dir: Path,
    cric_pred_dir: Path,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """
    [E5] Estudo de Ablação Controlado nos 3 datasets (`cric_gt`, `apcdata_benchmark`, `cric_pred_benchmark`)
    usando exatamente os mesmos 5 folds OOF e variando apenas as flags nativas de
    `BethesdaDifferentiableRuleEngine` e `DifferentiableTrainingConfig`:
      1. full_default         (referência completa)
      2. fixed_symbolic_head  (train_rule_weights=False)
      3. diagonal_head_only   (train_rule_weights=True, diagonal_head_only=True — [P4])
      4. no_ordinal_loss      (ordinal_loss_weight=0.0)
      5. cell_only_training   (slide_loss_weight=0.0)
      6. no_obscuration_cec   (use_obscuration_cec=False — [P6])
    """
    t0 = time.time()
    variants: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = [
        ("full_default", {}, {}),
        ("fixed_symbolic_head", {"train_rule_weights": False}, {"off_diag_head_l2_reg": 0.0}),
        ("diagonal_head_only", {"diagonal_head_only": True}, {"off_diag_head_l2_reg": 0.0}),
        ("no_ordinal_loss", {}, {"ordinal_loss_weight": 0.0}),
        ("cell_only_training", {}, {"slide_loss_weight": 0.0}),
        ("no_obscuration_cec", {"use_obscuration_cec": False}, {}),
    ]

    datasets_out: Dict[str, Any] = {}

    # 1. CRIC GT (400 imagens / 3.224 células)
    morf_dir = ENGINE_DIR / "data" / "cric_morfometry"
    cric_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
    if morf_dir.exists() and cric_csv.exists():
        raw_cric = load_cric_json_raw_dataset(ENGINE_DIR)
        cric_packs = [
            prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=k, dev_fold=(k + 1) % 5)
            for k in range(5)
        ]
        ds_res: Dict[str, Any] = {}
        for vname, m_kw, cfg_kw in variants:
            oof_ct, oof_cp, oof_st, oof_sp = [], [], [], []
            oof_cc, oof_sc = [], []
            fold_summaries = []
            for k, pack in enumerate(cric_packs):
                model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda", **m_kw)
                train_joint_slide_and_cell(
                    model=model,
                    train_slides=pack["train"]["slides"],
                    train_cell_targets=pack["train"]["cell_targets_by_slide"],
                    train_slide_targets=pack["train"]["slide_targets"],
                    dev_slides=pack["dev"]["slides"],
                    dev_cell_targets=pack["dev"]["cell_targets_by_slide"],
                    dev_slide_targets=pack["dev"]["slide_targets"],
                    config=_default_diff_config(seed=42 + k, **cfg_kw),
                )
                ev = evaluate_slides_and_cells(
                    model,
                    pack["test"]["slides"],
                    pack["test"]["cell_targets_by_slide"],
                    pack["test"]["slide_targets"],
                )
                fct = [v for t in pack["test"]["cell_targets_by_slide"] for v in t.tolist()]
                fst = pack["test"]["slide_targets"].tolist()
                oof_ct.extend(fct)
                oof_cp.extend(ev["cell_preds_s3"])
                oof_st.extend(fst)
                oof_sp.extend(ev["slide_preds"])
                for sid, ct_t in zip(pack["test"]["slide_ids"], pack["test"]["cell_targets_by_slide"]):
                    oof_cc.extend([sid] * int(ct_t.numel()))
                    oof_sc.append(sid)
                fold_summaries.append(_summarize_preds(fct, ev["cell_preds_s3"], fst, ev["slide_preds"], n_boot=0))

            summ = _summarize_preds(
                oof_ct, oof_cp, oof_st, oof_sp,
                cell_cluster_ids=oof_cc, slide_cluster_ids=oof_sc, n_boot=n_boot,
            )
            summ["per_fold_mean_std"] = _aggregate_fold_mean_std(fold_summaries)
            ds_res[vname] = summ
            print(
                f"  [Ablation cric_gt | {vname:<20s}] "
                f"Cell6c Acc={summ['cell_6c']['accuracy']*100:5.2f}% MF1={summ['cell_6c']['macro_f1']*100:5.2f}% QWK={summ['cell_6c']['qwk']:.4f} | "
                f"Slide6c Acc={summ['slide_6c']['accuracy']*100:5.2f}% QWK={summ['slide_6c']['qwk']:.4f}"
            )
        datasets_out["cric_gt"] = ds_res

    # 2 & 3. APCDATA A2 e CRIC Pred A2
    for ds_name, bdir in [("apcdata_benchmark", apcdata_dir), ("cric_pred_benchmark", cric_pred_dir)]:
        items = load_benchmark_tensors_for_arm(bdir, arm_short="A2", level="by_image")
        fmap = stratified_group_kfold(
            [it["group_id"] for it in items],
            [it["group_gt_label"] for it in items],
            n_folds=5,
            seed=42,
        )
        ds_res = {}
        for vname, m_kw, cfg_kw in variants:
            oof_ct, oof_cp, oof_st, oof_smt, oof_sp = [], [], [], [], []
            oof_cc, oof_sc = [], []
            fold_summaries = []
            for k in range(5):
                dv_k = (k + 1) % 5
                tr_it = [it for it in items if fmap[it["group_id"]] not in (k, dv_k)]
                dv_it = [it for it in items if fmap[it["group_id"]] == dv_k]
                te_it = [it for it in items if fmap[it["group_id"]] == k]

                model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda", **m_kw)
                train_joint_slide_and_cell(
                    model=model,
                    train_slides=[it["x"] for it in tr_it],
                    train_cell_targets=[it["y_cells"] for it in tr_it],
                    train_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in tr_it], dtype=torch.long),
                    dev_slides=[it["x"] for it in dv_it],
                    dev_cell_targets=[it["y_cells"] for it in dv_it],
                    dev_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in dv_it], dtype=torch.long),
                    config=_default_diff_config(seed=42 + k, **cfg_kw),
                )
                ev = evaluate_slides_and_cells(
                    model,
                    [it["x"] for it in te_it],
                    [it["y_cells"] for it in te_it],
                    torch.tensor([it["y_slide_tensor_max"] for it in te_it], dtype=torch.long),
                )
                fct = [v for it in te_it for v in it["y_cells"].tolist()]
                fst = [it["y_slide_tensor_max"] for it in te_it]
                fsmt = [it["y_slide_meta"] for it in te_it]
                oof_ct.extend(fct)
                oof_cp.extend(ev["cell_preds_s3"])
                oof_st.extend(fst)
                oof_smt.extend(fsmt)
                oof_sp.extend(ev["slide_preds"])
                for it in te_it:
                    oof_cc.extend([it["group_id"]] * int(it["y_cells"].numel()))
                    oof_sc.append(it["group_id"])
                fold_summaries.append(
                    _summarize_preds(fct, ev["cell_preds_s3"], fst, ev["slide_preds"], y_slide_meta_true=fsmt, n_boot=0)
                )

            summ = _summarize_preds(
                oof_ct, oof_cp, oof_st, oof_sp,
                y_slide_meta_true=oof_smt, cell_cluster_ids=oof_cc, slide_cluster_ids=oof_sc, n_boot=n_boot,
            )
            summ["per_fold_mean_std"] = _aggregate_fold_mean_std(fold_summaries)
            ds_res[vname] = summ
            print(
                f"  [Ablation {ds_name:<18s} | {vname:<20s}] "
                f"Cell6c Acc={summ['cell_6c']['accuracy']*100:5.2f}% MF1={summ['cell_6c']['macro_f1']*100:5.2f}% QWK={summ['cell_6c']['qwk']:.4f} | "
                f"Slide3g(meta)={summ['slide_meta_3g']['accuracy']*100:5.2f}% QWK={summ['slide_meta_3g']['qwk']:.4f}"
            )
        datasets_out[ds_name] = ds_res

    return {
        "elapsed_seconds": round(time.time() - t0, 2),
        "variants": [v[0] for v in variants],
        "datasets": datasets_out,
    }
