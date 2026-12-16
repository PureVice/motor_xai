"""
Experimento 3 — Motor Diferenciável PyTorch vs. Baselines ML Tabulares (Nested 5-Fold Group OOF)
e Transferência Cross-Dataset (CRIC GT -> CRIC Pred Cx22 e CRIC GT <-> APCDATA LBC).

Análogo a `train_differentiable_rules_demo.py` + `eval_tabular_vs_rules_engine.py`:
  - Validação Cruzada 5-Fold Aninhada (3 folds Treino / 1 fold Dev Interno p/ Early Stopping /
    1 fold Teste Trancado) estritamente agrupada por `case_id` (APCDATA) ou `image_id` (CRIC_pred).
  - Compara nos MESMOS folds e nas MESMAS 19 features morfométricas (`CELL_FEATURE_NAMES`):
      1. Motor Diferenciável PyTorch — Época 0 (`standard_bethesda`, sem treino no domínio alvo)
      2. Motor Diferenciável PyTorch — Treinado Nested 5-Fold OOF (`train_joint_slide_and_cell`)
      3. Baseline Linear Tabular (`LinearSoftmax` L2 em PyTorch)
      4. Baseline Caixa-Preta Não-Linear (`TabularMLP` 64->32 + Dropout em PyTorch)
  - Executa Transferência Cross-Dataset (Zero-Shot Cross-Domain):
      - Treinado no CRIC GT -> avaliado diretamente em CRIC_pred (A2) e APCDATA (A2)
      - Treinado em APCDATA (A2) -> avaliado diretamente em CRIC_pred (A2)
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
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parents[2]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.differentiable_rules_engine import (  # noqa: E402
    BethesdaDifferentiableRuleEngine,
    CANONICAL_BETHESDA_CLASSES,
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
    ORDINAL_6C,
    compute_multiclass_metrics,
    load_benchmark_metadata,
    load_slide_payload,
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


def load_benchmark_tensors_for_arm(
    benchmark_dir: Path,
    arm_short: str = "A2",
    level: str = "by_image",
) -> List[Dict[str, Any]]:
    """
    Carrega todas as lâminas avaliáveis de um braço/nível como tensores `(N_tp_cells, 19)`
    preservando o vínculo exato com `case_id`, rótulos celulares e rótulo da lâmina.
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

        # Seleciona somente células TP com rótulo conhecido (para treino/avaliação celular honesta)
        keep_idx = [i for i, cid in enumerate(cell_ids) if cid in gt_cells]
        if not keep_idx:
            continue

        x_tp = full_tensor[keep_idx]
        y_cells = torch.tensor([ORDINAL_6C[gt_cells[cell_ids[i]]] for i in keep_idx], dtype=torch.long)
        # GT da lâmina restrito às células com núcleo presentes no tensor (coerente com R1 máximo)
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

    # Ponderação suavizada por classe no treino (igual ao motor diferenciável: power=0.25)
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
) -> Dict[str, Any]:
    ct = [CANONICAL_6C[i] for i in y_cell_true]
    cp = [CANONICAL_6C[i] for i in y_cell_pred]
    st = [CANONICAL_6C[i] for i in y_slide_true]
    sp = [CANONICAL_6C[i] for i in y_slide_pred]
    return {
        "cell_6c": compute_multiclass_metrics(ct, cp, CANONICAL_6C),
        "cell_3g": compute_multiclass_metrics([CLASS_6C_TO_3G[c] for c in ct], [CLASS_6C_TO_3G[c] for c in cp], MACRO_3G),
        "slide_6c": compute_multiclass_metrics(st, sp, CANONICAL_6C),
        "slide_3g": compute_multiclass_metrics([CLASS_6C_TO_3G[c] for c in st], [CLASS_6C_TO_3G[c] for c in sp], MACRO_3G),
    }


def run_nested_oof_for_dataset(
    dataset_name: str,
    benchmark_dir: Path,
    arm_short: str = "A2",
    level: str = "by_image",
    n_folds: int = 5,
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

    preds_by_model: Dict[str, Dict[str, List[int]]] = {
        "diff_epoch0_standard": {"cell": [], "slide": []},
        "diff_trained_nested_oof": {"cell": [], "slide": []},
        "ml_linear_softmax_oof": {"cell": [], "slide": []},
        "ml_tabular_mlp_oof": {"cell": [], "slide": []},
    }
    learned_params_folds: List[Dict[str, Any]] = []
    best_epochs: List[int] = []

    for test_fold in range(n_folds):
        dev_fold = (test_fold + 1) % n_folds
        tr_items = [it for it in items if fold_map[it["group_id"]] not in (test_fold, dev_fold)]
        dv_items = [it for it in items if fold_map[it["group_id"]] == dev_fold]
        te_items = [it for it in items if fold_map[it["group_id"]] == test_fold]

        # Verificação assertiva de zero leakage por grupo
        tr_g = {it["group_id"] for it in tr_items}
        dv_g = {it["group_id"] for it in dv_items}
        te_g = {it["group_id"] for it in te_items}
        assert tr_g.isdisjoint(dv_g) and tr_g.isdisjoint(te_g) and dv_g.isdisjoint(te_g)

        for it in te_items:
            oof_cell_true.extend(it["y_cells"].tolist())
            oof_slide_true.append(it["y_slide_tensor_max"])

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

        cfg = DifferentiableTrainingConfig(
            epochs=75,
            lr=0.03,
            min_lr_ratio=0.10,
            use_cosine_lr=True,
            optimizer_name="adam",
            batch_size=32,
            use_class_weights=True,
            class_weight_power=0.25,
            ordinal_loss_weight=0.35,
            slide_loss_weight=0.35,
            anchor_l2_reg=0.0,
            off_diag_head_l2_reg=0.005,
            early_stopping_metric="composite",
            seed=42 + test_fold,
        )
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

        mlp_m, mlp_mu, mlp_sd = _fit_tabular_baseline(
            TabularMLPBaseline, tr_x, tr_y, dv_x, dv_y, seed=42 + test_fold, epochs=140, lr=0.01
        )
        mc, ms = _eval_tabular_on_items(mlp_m, mlp_mu, mlp_sd, te_items)
        preds_by_model["ml_tabular_mlp_oof"]["cell"].extend(mc)
        preds_by_model["ml_tabular_mlp_oof"]["slide"].extend(ms)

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

    models_metrics = {
        mname: _summarize_preds(oof_cell_true, mpreds["cell"], oof_slide_true, mpreds["slide"])
        for mname, mpreds in preds_by_model.items()
    }

    for mname, mm in models_metrics.items():
        c6 = mm["cell_6c"]
        c3 = mm["cell_3g"]
        s6 = mm["slide_6c"]
        s3 = mm["slide_3g"]
        print(
            f"  [Exp3 {dataset_name} {arm_short}/{level} | {mname:<25s}] "
            f"Cell6c Acc={c6['accuracy']*100:5.2f}% MF1={c6['macro_f1']*100:5.2f}% QWK={c6['qwk']:.4f} | "
            f"Cell3g Acc={c3['accuracy']*100:5.2f}% QWK={c3['qwk']:.4f} | "
            f"Slide6c Acc={s6['accuracy']*100:5.2f}% QWK={s6['qwk']:.4f} | "
            f"Slide3g Acc={s3['accuracy']*100:5.2f}% QWK={s3['qwk']:.4f}"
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
        "xai_learned_parameters_mean": xai_summary,
    }


def run_cross_dataset_transfer(
    apcdata_dir: Path,
    cric_pred_dir: Path,
) -> Dict[str, Any]:
    """
    Experimento de Transferência Cross-Dataset (Zero-Shot Cross-Domain):
      1. Motor Diferenciável treinado no CRIC GT (320 treino / 80 dev) -> avaliado diretamente em
         CRIC_pred A2 (shift de segmentação) e APCDATA A2 (shift completo de domínio/preparo).
      2. Motor Diferenciável treinado em APCDATA A2 (4 folds treino / 1 fold dev) -> avaliado
         diretamente em CRIC_pred A2.
    """
    results: Dict[str, Any] = {}
    apc_items = load_benchmark_tensors_for_arm(apcdata_dir, arm_short="A2", level="by_image")
    cric_pred_items = load_benchmark_tensors_for_arm(cric_pred_dir, arm_short="A2", level="by_image")

    cfg_transfer = DifferentiableTrainingConfig(
        epochs=75,
        lr=0.03,
        min_lr_ratio=0.10,
        use_cosine_lr=True,
        optimizer_name="adam",
        batch_size=32,
        use_class_weights=True,
        class_weight_power=0.25,
        ordinal_loss_weight=0.35,
        slide_loss_weight=0.35,
        anchor_l2_reg=0.0,
        off_diag_head_l2_reg=0.005,
        early_stopping_metric="composite",
        seed=42,
    )

    # 1. CRIC GT -> CRIC_pred A2 e APCDATA A2
    morf_dir = ENGINE_DIR / "data" / "cric_morfometry"
    cric_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
    if morf_dir.exists() and cric_csv.exists():
        raw_cric = load_cric_json_raw_dataset(ENGINE_DIR)
        pack = prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=0, dev_fold=1)
        model_cric_gt = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        train_joint_slide_and_cell(
            model=model_cric_gt,
            train_slides=pack["train"]["slides"] + pack["test"]["slides"],
            train_cell_targets=pack["train"]["cell_targets_by_slide"] + pack["test"]["cell_targets_by_slide"],
            train_slide_targets=torch.cat([pack["train"]["slide_targets"], pack["test"]["slide_targets"]], dim=0),
            dev_slides=pack["dev"]["slides"],
            dev_cell_targets=pack["dev"]["cell_targets_by_slide"],
            dev_slide_targets=pack["dev"]["slide_targets"],
            config=cfg_transfer,
        )

        for tgt_name, tgt_items in [
            ("cric_gt_to_cric_pred_A2", cric_pred_items),
            ("cric_gt_to_apcdata_A2", apc_items),
        ]:
            ev = evaluate_slides_and_cells(
                model_cric_gt,
                [it["x"] for it in tgt_items],
                [it["y_cells"] for it in tgt_items],
                torch.tensor([it["y_slide_tensor_max"] for it in tgt_items], dtype=torch.long),
            )
            y_ct = [v for it in tgt_items for v in it["y_cells"].tolist()]
            y_st = [it["y_slide_tensor_max"] for it in tgt_items]
            res = _summarize_preds(y_ct, ev["cell_preds_s3"], y_st, ev["slide_preds"])
            results[tgt_name] = res
            print(
                f"  [Transfer {tgt_name:<26s}] "
                f"Cell6c Acc={res['cell_6c']['accuracy']*100:5.2f}% MF1={res['cell_6c']['macro_f1']*100:5.2f}% QWK={res['cell_6c']['qwk']:.4f} | "
                f"Cell3g Acc={res['cell_3g']['accuracy']*100:5.2f}% QWK={res['cell_3g']['qwk']:.4f} | "
                f"Slide3g Acc={res['slide_3g']['accuracy']*100:5.2f}% QWK={res['slide_3g']['qwk']:.4f}"
            )

    # 2. APCDATA A2 -> CRIC_pred A2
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
        config=cfg_transfer,
    )
    ev_a2c = evaluate_slides_and_cells(
        model_apc,
        [it["x"] for it in cric_pred_items],
        [it["y_cells"] for it in cric_pred_items],
        torch.tensor([it["y_slide_tensor_max"] for it in cric_pred_items], dtype=torch.long),
    )
    y_ct = [v for it in cric_pred_items for v in it["y_cells"].tolist()]
    y_st = [it["y_slide_tensor_max"] for it in cric_pred_items]
    res_a2c = _summarize_preds(y_ct, ev_a2c["cell_preds_s3"], y_st, ev_a2c["slide_preds"])
    results["apcdata_A2_to_cric_pred_A2"] = res_a2c
    print(
        f"  [Transfer {'apcdata_A2_to_cric_pred_A2':<26s}] "
        f"Cell6c Acc={res_a2c['cell_6c']['accuracy']*100:5.2f}% MF1={res_a2c['cell_6c']['macro_f1']*100:5.2f}% QWK={res_a2c['cell_6c']['qwk']:.4f} | "
        f"Cell3g Acc={res_a2c['cell_3g']['accuracy']*100:5.2f}% QWK={res_a2c['cell_3g']['qwk']:.4f} | "
        f"Slide3g Acc={res_a2c['slide_3g']['accuracy']*100:5.2f}% QWK={res_a2c['slide_3g']['qwk']:.4f}"
    )

    return results
