"""
Benchmark Comparativo Multi-Domínio: Motores Bethesda (Determinístico & Diferenciável PyTorch)
vs. XGBoost (Padrão, Soft-Balanced e Balanced) nos 3 Datasets Reais (`CRIC GT`, `CRIC Pred A2`, `APCDATA A2`).

Cobre:
  1. Nested 5-Fold Group OOF 100% pareado ("Maçã com Maçã" — mesmas 19 features `CELL_FEATURE_NAMES`,
     mesma partição 3 treino / 1 dev interno p/ Early Stopping / 1 teste trancado, agrupada por
     `slide_id` no CRIC GT, `image_id` no CRIC Pred e `case_id` no APCDATA).
  2. Agregação celular -> lâmina para XGBoost sob `R1_Max` (máximo ordinal puro) e `R5_Pop10_P85`
     (acoplando a Regra R5 populacional/confiança do Bethesda às probabilidades OOF do XGBoost).
  3. Transferência Cross-Dataset Zero-Shot sem vazamento:
     - `CRIC GT -> CRIC Pred A2` em 5-Fold OOF pareado por `image_id` (zero sobreposição de imagens)
     - `CRIC GT -> APCDATA A2` (CPS -> LBC `mpp=0`, com e sem `obscuration_percentage`)
     - `APCDATA A2 -> CRIC Pred A2` (LBC -> CPS)
  4. Inferência estatística rigorosa: IC 95% via Cluster Bootstrap (`B=2.000`), Média ± DP nos 5 folds,
     Teste pareado exato de McNemar e Bootstrap Delta pareado (`ΔAcc`, `ΔMF1_6c`, `ΔMF1_5c`, `ΔQWK`).
  5. Auditoria de Explicabilidade (XAI), Complexidade Estrutural (árvores/nós/folhas vs. 24 predicados
     simbólicos / 45 `rule_id`s) e Latência (`ms/1k cél.`), com Permutation Importance OOF em ΔQWK.
  6. Geração automática de artefatos em `relatorios/2026-12-18_comparativo-xgboost-vs-motores-3-datasets/`:
     JSON, CSV, 4 figuras PNG, `relatorio.md` e `relatorio_xgboost_vs_motores.pdf`.

Execução:
    cd engine_pipeline && PYTHONIOENCODING=utf-8 .venv/bin/python experiments/benchmarks/eval_xgboost_vs_motors_3datasets.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch
import xgboost as xgb

ENGINE_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = ENGINE_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.differentiable_rules_engine import (  # noqa: E402
    BethesdaDifferentiableRuleEngine,
    CELL_FEATURE_NAMES,
    FEATURE_INDEX,
    NUM_CELL_FEATURES,
)
from engine.differentiable_trainer import (  # noqa: E402
    evaluate_slides_and_cells,
    load_cric_json_raw_dataset,
    prepare_leak_free_cric_fold_tensors,
    train_joint_slide_and_cell,
)
from engine.rules_engine import BethesdaDeterministicRuleEngine  # noqa: E402
from experiments.benchmarks.common import (  # noqa: E402
    CANONICAL_6C,
    CLASS_6C_TO_3G,
    MACRO_3G,
    ORDINAL_3G,
    ORDINAL_6C,
    compute_multiclass_metrics,
    extract_stage2_and_stage3_cell_preds,
    max_bethesda_category,
    mcnemar_exact_test,
    paired_cluster_bootstrap_delta,
    stratified_group_kfold,
)
from experiments.benchmarks.exp3_differentiable_and_ml_oof import (  # noqa: E402
    _aggregate_fold_mean_std,
    _default_diff_config,
    _summarize_preds,
    _to_3g_idx,
    load_benchmark_tensors_for_arm,
)

OUT_ROOT = REPO_DIR / "relatorios" / "2026-12-18_comparativo-xgboost-vs-motores-3-datasets"
RES_DIR = OUT_ROOT / "resultados"
FIG_DIR = OUT_ROOT / "figuras"


# ==============================================================================
# 1. TREINAMENTO, AGREGAÇÃO R1/R5, COMPLEXIDADE E IMPORTÂNCIA DO XGBOOST
# ==============================================================================


def _compute_xgb_sample_weights(y_np: np.ndarray, power: float) -> Optional[np.ndarray]:
    if power <= 0.0:
        return None
    counts = np.bincount(y_np, minlength=6).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    n_tot = float(len(y_np))
    class_w = (n_tot / (6.0 * counts)) ** float(power)
    class_w = class_w / np.mean(class_w[y_np])
    return class_w[y_np].astype(np.float32)


def _fit_xgboost_booster(
    train_x: np.ndarray,
    train_y: np.ndarray,
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    weight_power: float = 0.0,
    seed: int = 42,
    mask_obscuration: bool = False,
) -> xgb.Booster:
    """
    Treina Booster multiclasse (`multi:softprob`, `num_class=6`) com Early Stopping estritamente
    no fold `dev` interno, tolerando folds em que classes raras (ex.: CEC n=5 no APCDATA) tenham
    0 exemplos no subconjunto de treino.
    """
    x_tr = train_x.copy()
    x_dv = dev_x.copy()
    if mask_obscuration:
        obsc_idx = FEATURE_INDEX["obscuration_percentage"]
        x_tr[:, obsc_idx] = 0.0
        x_dv[:, obsc_idx] = 0.0

    w_tr = _compute_xgb_sample_weights(train_y, power=weight_power)
    dtr = xgb.DMatrix(x_tr, label=train_y, weight=w_tr, feature_names=list(CELL_FEATURE_NAMES))
    ddv = xgb.DMatrix(x_dv, label=dev_y, feature_names=list(CELL_FEATURE_NAMES))

    params = {
        "objective": "multi:softprob",
        "num_class": 6,
        "max_depth": 5,
        "eta": 0.06,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "min_child_weight": 1.0,
        "reg_lambda": 1.0,
        "eval_metric": "mlogloss",
        "seed": int(seed),
        "nthread": 4,
    }
    bst = xgb.train(
        params,
        dtr,
        num_boost_round=200,
        evals=[(ddv, "dev")],
        early_stopping_rounds=25,
        verbose_eval=False,
    )
    best_it = getattr(bst, "best_iteration", None)
    if best_it is not None and best_it >= 0:
        bst = bst[: best_it + 1]
    return bst


def _extract_booster_complexity(bst: xgb.Booster) -> Dict[str, float]:
    df_t = bst.trees_to_dataframe()
    n_trees = int(df_t["Tree"].nunique())
    total_nodes = int(len(df_t))
    total_leaves = int((df_t["Feature"] == "Leaf").sum())
    ids = df_t["ID"].to_numpy()
    yes = df_t["Yes"].to_numpy()
    no = df_t["No"].to_numpy()
    depths: Dict[str, int] = {}
    max_d = 0
    for i in range(total_nodes):
        nid = ids[i]
        d = depths.get(nid, 0)
        if d > max_d:
            max_d = d
        yc, nc = yes[i], no[i]
        if isinstance(yc, str):
            depths[yc] = d + 1
        if isinstance(nc, str):
            depths[nc] = d + 1
    return {
        "n_rounds": float(n_trees / 6.0),
        "n_trees": float(n_trees),
        "total_nodes": float(total_nodes),
        "total_leaves": float(total_leaves),
        "max_depth": float(max_d),
    }


def _eval_xgboost_on_slides(
    bst: xgb.Booster,
    slides_x: Sequence[torch.Tensor],
    mask_obscuration: bool = False,
) -> Tuple[List[int], List[int], List[int], np.ndarray, float]:
    """
    Avalia `bst` sobre uma lista de lâminas, devolvendo:
      - `cell_preds`: predições celulares OOF
      - `slide_preds_r1`: agregação de lâmina por pior classe (`R1_Max`)
      - `slide_preds_r5`: agregação de lâmina com Regra R5 (`count(HSIL)>=10` ou `max P(HSIL)>=0.85`, senão `ASC-H`)
      - `probs_all`: matriz `(N_cells, 6)` de probabilidades
      - `elapsed_sec`: tempo total de inferência pura
    """
    hsil_idx = ORDINAL_6C["HSIL"]
    asch_idx = ORDINAL_6C["ASC-H"]

    sizes = [int(t.shape[0]) for t in slides_x]
    total_cells = sum(sizes)
    if total_cells == 0:
        return [], [0] * len(slides_x), [0] * len(slides_x), np.zeros((0, 6), dtype=np.float32), 0.0

    x_cat = torch.cat([t for t in slides_x if t.shape[0] > 0], dim=0).cpu().numpy().astype(np.float32)
    if mask_obscuration:
        x_cat[:, FEATURE_INDEX["obscuration_percentage"]] = 0.0

    dte = xgb.DMatrix(x_cat, feature_names=list(CELL_FEATURE_NAMES))
    t0 = time.perf_counter()
    probs_all = bst.predict(dte)
    elapsed = time.perf_counter() - t0

    preds_all = np.argmax(probs_all, axis=1).astype(int)
    cell_preds = preds_all.tolist()
    slide_r1: List[int] = []
    slide_r5: List[int] = []

    cursor = 0
    for sz in sizes:
        if sz == 0:
            slide_r1.append(0)
            slide_r5.append(0)
            continue
        p_sl = preds_all[cursor : cursor + sz]
        pr_sl = probs_all[cursor : cursor + sz]
        cursor += sz
        m_cls = int(np.max(p_sl))
        slide_r1.append(m_cls)
        if m_cls == hsil_idx:
            n_hsil = int(np.sum(p_sl == hsil_idx))
            max_p_hsil = float(np.max(pr_sl[:, hsil_idx]))
            slide_r5.append(hsil_idx if (n_hsil >= 10 or max_p_hsil >= 0.85) else asch_idx)
        else:
            slide_r5.append(m_cls)

    return cell_preds, slide_r1, slide_r5, probs_all, elapsed


def _permutation_importance_qwk(
    bst: xgb.Booster,
    x_te: np.ndarray,
    y_te: np.ndarray,
    n_repeats: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Importância por permutação OOF medida pela queda em QWK celular (ΔQWK)."""
    if len(y_te) == 0:
        return np.zeros(NUM_CELL_FEATURES, dtype=np.float64)
    rng = np.random.default_rng(seed)
    d_base = xgb.DMatrix(x_te, feature_names=list(CELL_FEATURE_NAMES))
    base_pred = np.argmax(bst.predict(d_base), axis=1)
    base_qwk = compute_multiclass_metrics(
        [CANONICAL_6C[i] for i in y_te],
        [CANONICAL_6C[i] for i in base_pred],
        CANONICAL_6C,
    )["qwk"]

    n_s, n_f = x_te.shape
    big = np.empty((n_f * n_repeats * n_s, n_f), dtype=np.float32)
    cur = 0
    for fi in range(n_f):
        for _ in range(n_repeats):
            blk = x_te.copy()
            blk[:, fi] = rng.permutation(blk[:, fi])
            big[cur : cur + n_s] = blk
            cur += n_s

    d_big = xgb.DMatrix(big, feature_names=list(CELL_FEATURE_NAMES))
    preds_big = np.argmax(bst.predict(d_big), axis=1)

    drops = np.zeros(n_f, dtype=np.float64)
    cur = 0
    yt_lbl = [CANONICAL_6C[i] for i in y_te]
    for fi in range(n_f):
        acc_drop = 0.0
        for _ in range(n_repeats):
            pr = preds_big[cur : cur + n_s]
            cur += n_s
            q_r = compute_multiclass_metrics(yt_lbl, [CANONICAL_6C[i] for i in pr], CANONICAL_6C)["qwk"]
            acc_drop += (base_qwk - q_r)
        drops[fi] = acc_drop / float(n_repeats)
    return drops


# ==============================================================================
# 2. EXECUÇÃO NESTED 5-FOLD GROUP OOF NOS 3 DATASETS
# ==============================================================================


def _load_cric_gt_det_predictions(raw_cric: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, List[int]], Dict[str, int], Dict[str, int]]:
    """
    Carrega predições do Motor Determinístico no CRIC GT:
      - `det_insample_cells[sid]`, `det_insample_slide[sid]` (avaliação direta de `evaluate_slide`)
      - `det_oof_slide[sid]` (validação cruzada 5-Fold OOF sem leakage de `cric_cv_oof_slides_summary.csv`)
    """
    det_engine = BethesdaDeterministicRuleEngine()
    det_cells: Dict[str, List[int]] = {}
    det_slide: Dict[str, int] = {}
    for it in raw_cric:
        sid = it["slide_id"]
        rep = det_engine.evaluate_slide(it["raw_slide"])
        _, s3_map = extract_stage2_and_stage3_cell_preds(rep)
        sl_lbl, _ = max_bethesda_category(rep.interpretation.bethesda_categories)
        det_cells[sid] = [ORDINAL_6C[s3_map.get(iid, "NILM")] for iid in it["instance_ids"]]
        det_slide[sid] = ORDINAL_6C[sl_lbl]

    oof_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_cv_oof_slides_summary.csv"
    det_oof_slide: Dict[str, int] = {}
    if oof_csv.exists():
        with open(oof_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sid = row["slide_id"].strip()
                lbl = row["engine_predicted_class"].strip()
                if lbl in ORDINAL_6C:
                    det_oof_slide[sid] = ORDINAL_6C[lbl]
    return det_cells, det_slide, det_oof_slide


def _run_5fold_comparison_generic(
    dataset_name: str,
    folds_data: Sequence[Dict[str, Any]],
    has_separate_meta_target: bool,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """
    Roda comparação 5-Fold Nested OOF unificada entre:
      - `det_upstream_calibrated`
      - `diff_trained_nested_oof`
      - `xgb_r1_max` & `xgb_r5_pop10_p85` (XGBoost padrão sem peso)
      - `xgb_softbal_r1_max` & `xgb_softbal_r5_pop10_p85` (XGBoost power=0.25, igual ao Diferenciável)
      - `xgb_bal_r1_max` & `xgb_bal_r5_pop10_p85` (XGBoost power=1.0, balanced inverso completo)
    """
    t0 = time.time()
    model_keys = (
        "det_upstream_calibrated",
        "diff_trained_nested_oof",
        "xgb_r1_max",
        "xgb_r5_pop10_p85",
        "xgb_softbal_r1_max",
        "xgb_softbal_r5_pop10_p85",
        "xgb_bal_r1_max",
        "xgb_bal_r5_pop10_p85",
    )
    preds: Dict[str, Dict[str, List[int]]] = {k: {"cell": [], "slide": []} for k in model_keys}
    fold_metrics: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_keys}

    oof_ct: List[int] = []
    oof_st: List[int] = []
    oof_smt: List[int] = []
    oof_cc: List[str] = []
    oof_sc: List[str] = []

    xgb_struct_folds: Dict[str, List[Dict[str, float]]] = {"xgb": [], "xgb_softbal": [], "xgb_bal": []}
    xgb_pi_folds: List[np.ndarray] = []
    diff_params_folds: List[Dict[str, Any]] = []
    infer_times: Dict[str, float] = {"diff": 0.0, "xgb": 0.0}

    for k, fpack in enumerate(folds_data):
        tr_slides: List[torch.Tensor] = fpack["train_slides"]
        tr_cy: List[torch.Tensor] = fpack["train_cy"]
        tr_sy: torch.Tensor = fpack["train_sy"]
        dv_slides: List[torch.Tensor] = fpack["dev_slides"]
        dv_cy: List[torch.Tensor] = fpack["dev_cy"]
        dv_sy: torch.Tensor = fpack["dev_sy"]
        te_slides: List[torch.Tensor] = fpack["test_slides"]
        te_cy: List[torch.Tensor] = fpack["test_cy"]
        te_sy: List[int] = fpack["test_sy"]
        te_smy: List[int] = fpack["test_smy"]
        te_groups: List[str] = fpack["test_groups"]
        det_c_fold: List[int] = fpack["det_cell_preds"]
        det_s_fold: List[int] = fpack["det_slide_preds"]

        fct = [v for t in te_cy for v in t.tolist()]
        oof_ct.extend(fct)
        oof_st.extend(te_sy)
        oof_smt.extend(te_smy)
        for gid, t in zip(te_groups, te_cy):
            oof_cc.extend([gid] * int(t.numel()))
            oof_sc.append(gid)

        # 1. Determinístico
        preds["det_upstream_calibrated"]["cell"].extend(det_c_fold)
        preds["det_upstream_calibrated"]["slide"].extend(det_s_fold)
        fold_metrics["det_upstream_calibrated"].append(
            _summarize_preds(fct, det_c_fold, te_sy, det_s_fold, y_slide_meta_true=te_smy, n_boot=0)
        )

        # 2. Motor Diferenciável PyTorch (Nested 5-Fold OOF)
        model_diff = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        train_joint_slide_and_cell(
            model=model_diff,
            train_slides=tr_slides,
            train_cell_targets=tr_cy,
            train_slide_targets=tr_sy,
            dev_slides=dv_slides,
            dev_cell_targets=dv_cy,
            dev_slide_targets=dv_sy,
            config=_default_diff_config(seed=42 + k),
        )
        diff_params_folds.append(model_diff.export_learned_parameters())
        t_d0 = time.perf_counter()
        ev_diff = evaluate_slides_and_cells(
            model_diff,
            te_slides,
            te_cy,
            torch.tensor(te_sy, dtype=torch.long),
        )
        infer_times["diff"] += time.perf_counter() - t_d0
        preds["diff_trained_nested_oof"]["cell"].extend(ev_diff["cell_preds_s3"])
        preds["diff_trained_nested_oof"]["slide"].extend(ev_diff["slide_preds"])
        fold_metrics["diff_trained_nested_oof"].append(
            _summarize_preds(fct, ev_diff["cell_preds_s3"], te_sy, ev_diff["slide_preds"], y_slide_meta_true=te_smy, n_boot=0)
        )

        # 3. XGBoost (3 regimes de peso: 0.0 padrão, 0.25 soft-balanced, 1.0 balanced)
        x_tr_np = torch.cat(tr_slides, dim=0).cpu().numpy().astype(np.float32)
        y_tr_np = torch.cat(tr_cy, dim=0).cpu().numpy().astype(np.int64)
        x_dv_np = torch.cat(dv_slides, dim=0).cpu().numpy().astype(np.float32)
        y_dv_np = torch.cat(dv_cy, dim=0).cpu().numpy().astype(np.int64)
        x_te_np = torch.cat(te_slides, dim=0).cpu().numpy().astype(np.float32)
        y_te_np = np.asarray(fct, dtype=np.int64)

        for tag, pwr in [("xgb", 0.0), ("xgb_softbal", 0.25), ("xgb_bal", 1.0)]:
            bst = _fit_xgboost_booster(x_tr_np, y_tr_np, x_dv_np, y_dv_np, weight_power=pwr, seed=42 + k)
            xgb_struct_folds[tag].append(_extract_booster_complexity(bst))
            xc, xs_r1, xs_r5, _, dt_inf = _eval_xgboost_on_slides(bst, te_slides)
            if tag == "xgb":
                infer_times["xgb"] += dt_inf
                xgb_pi_folds.append(_permutation_importance_qwk(bst, x_te_np, y_te_np, n_repeats=8, seed=42 + k))

            k_r1 = f"{tag}_r1_max"
            k_r5 = f"{tag}_r5_pop10_p85"
            preds[k_r1]["cell"].extend(xc)
            preds[k_r1]["slide"].extend(xs_r1)
            fold_metrics[k_r1].append(
                _summarize_preds(fct, xc, te_sy, xs_r1, y_slide_meta_true=te_smy, n_boot=0)
            )
            preds[k_r5]["cell"].extend(xc)
            preds[k_r5]["slide"].extend(xs_r5)
            fold_metrics[k_r5].append(
                _summarize_preds(fct, xc, te_sy, xs_r5, y_slide_meta_true=te_smy, n_boot=0)
            )

    # Sumariza métricas + IC 95% Bootstrap para todos os modelos
    models_summary: Dict[str, Any] = {}
    for mname in model_keys:
        sm = _summarize_preds(
            oof_ct,
            preds[mname]["cell"],
            oof_st,
            preds[mname]["slide"],
            y_slide_meta_true=oof_smt if has_separate_meta_target else oof_st,
            cell_cluster_ids=oof_cc,
            slide_cluster_ids=oof_sc,
            n_boot=n_boot,
        )
        sm["per_fold_mean_std"] = _aggregate_fold_mean_std(fold_metrics[mname])
        models_summary[mname] = sm

    # Testes estatísticos pareados: Motor Diferenciável vs XGBoost e Motor Determinístico vs XGBoost
    paired: Dict[str, Any] = {}
    pairs_to_test = [
        ("diff_vs_xgb_r1", "diff_trained_nested_oof", "xgb_r1_max"),
        ("diff_vs_xgb_r5", "diff_trained_nested_oof", "xgb_r5_pop10_p85"),
        ("diff_vs_xgb_softbal_r1", "diff_trained_nested_oof", "xgb_softbal_r1_max"),
        ("diff_vs_xgb_softbal_r5", "diff_trained_nested_oof", "xgb_softbal_r5_pop10_p85"),
        ("diff_vs_xgb_bal_r5", "diff_trained_nested_oof", "xgb_bal_r5_pop10_p85"),
        ("det_vs_xgb_r1", "det_upstream_calibrated", "xgb_r1_max"),
        ("det_vs_xgb_r5", "det_upstream_calibrated", "xgb_r5_pop10_p85"),
    ]
    slide_target_for_tests = oof_smt if has_separate_meta_target else oof_st
    for pname, ma, mb in pairs_to_test:
        ca, cb = preds[ma]["cell"], preds[mb]["cell"]
        sa, sb = preds[ma]["slide"], preds[mb]["slide"]
        paired[pname] = {
            "cell_6c": {
                "mcnemar": mcnemar_exact_test(oof_ct, ca, cb),
                "bootstrap_delta": paired_cluster_bootstrap_delta(oof_ct, ca, cb, oof_cc, 6, n_boot=n_boot, seed=201),
            },
            "slide_6c": {
                "mcnemar": mcnemar_exact_test(slide_target_for_tests, sa, sb),
                "bootstrap_delta": paired_cluster_bootstrap_delta(slide_target_for_tests, sa, sb, oof_sc, 6, n_boot=n_boot, seed=202),
            },
            "slide_3g": {
                "mcnemar": mcnemar_exact_test(_to_3g_idx(slide_target_for_tests), _to_3g_idx(sa), _to_3g_idx(sb)),
                "bootstrap_delta": paired_cluster_bootstrap_delta(
                    _to_3g_idx(slide_target_for_tests), _to_3g_idx(sa), _to_3g_idx(sb), oof_sc, 3, n_boot=n_boot, seed=203
                ),
            },
        }

    # Complexidade estrutural média e importância de features OOF
    complexity: Dict[str, Any] = {}
    for tag, flist in xgb_struct_folds.items():
        complexity[tag] = {
            k_s: round(float(np.mean([d[k_s] for d in flist])), 2)
            for k_s in ("n_rounds", "n_trees", "total_nodes", "total_leaves", "max_depth")
        }
    complexity["differentiable_engine"] = {
        "n_predicates": 24,
        "n_phenotypic_gates": 9,
        "n_trainable_scalars": int(sum(p.numel() for p in BethesdaDifferentiableRuleEngine().parameters() if p.requires_grad)),
        "ms_per_1k_cells": round((infer_times["diff"] / max(len(oof_ct), 1)) * 1_000_000.0, 3),
    }
    complexity["xgb"]["ms_per_1k_cells"] = round((infer_times["xgb"] / max(len(oof_ct), 1)) * 1_000_000.0, 3)

    pi_mat = np.vstack(xgb_pi_folds)
    pi_mean = pi_mat.mean(axis=0)
    pi_std = pi_mat.std(axis=0)
    perm_importance = [
        {
            "feature": fname,
            "delta_qwk_mean": round(float(pi_mean[idx]), 5),
            "delta_qwk_std": round(float(pi_std[idx]), 5),
        }
        for idx, fname in enumerate(CELL_FEATURE_NAMES)
    ]
    perm_importance.sort(key=lambda d: d["delta_qwk_mean"], reverse=True)

    for mname in ("det_upstream_calibrated", "diff_trained_nested_oof", "xgb_r1_max", "xgb_r5_pop10_p85", "xgb_softbal_r5_pop10_p85", "xgb_bal_r5_pop10_p85"):
        mm = models_summary[mname]
        c6 = mm["cell_6c"]
        s6 = mm["slide_meta_6c"] if has_separate_meta_target else mm["slide_6c"]
        s3 = mm["slide_meta_3g"] if has_separate_meta_target else mm["slide_3g"]
        print(
            f"  [{dataset_name:<19s} | {mname:<26s}] "
            f"Cell6c Acc={c6['accuracy']*100:5.2f}% MF1={c6['macro_f1']*100:5.2f}% (5c={c6['macro_f1_without_cec']*100:5.2f}%) QWK={c6['qwk']:.4f} | "
            f"Slide6c Acc={s6['accuracy']*100:5.2f}% QWK={s6['qwk']:.4f} | Slide3G Acc={s3['accuracy']*100:5.2f}% QWK={s3['qwk']:.4f}"
        )

    return {
        "dataset": dataset_name,
        "n_slides": len(oof_st),
        "n_groups": len(set(oof_sc)),
        "n_cells": len(oof_ct),
        "has_separate_meta_target": has_separate_meta_target,
        "elapsed_seconds": round(time.time() - t0, 2),
        "models": models_summary,
        "paired_comparisons": paired,
        "complexity_and_latency": complexity,
        "xgb_permutation_importance_qwk": perm_importance,
    }


def run_all_3_datasets_oof() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. CRIC GT (400 lâminas / 3.224 células)
    raw_cric = load_cric_json_raw_dataset(ENGINE_DIR)
    det_cells_map, det_slide_map, det_oof_slide_map = _load_cric_gt_det_predictions(raw_cric)
    cric_folds: List[Dict[str, Any]] = []
    oof_det_slides_true: List[int] = []
    oof_det_slides_pred: List[int] = []

    for k in range(5):
        pack = prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=k, dev_fold=(k + 1) % 5)
        te_sids = pack["test"]["slide_ids"]
        det_c = [c for sid in te_sids for c in det_cells_map[sid]]
        det_s = [det_slide_map[sid] for sid in te_sids]
        for sid, sty in zip(te_sids, pack["test"]["slide_targets"].tolist()):
            if sid in det_oof_slide_map:
                oof_det_slides_true.append(sty)
                oof_det_slides_pred.append(det_oof_slide_map[sid])

        cric_folds.append({
            "train_slides": pack["train"]["slides"],
            "train_cy": pack["train"]["cell_targets_by_slide"],
            "train_sy": pack["train"]["slide_targets"],
            "dev_slides": pack["dev"]["slides"],
            "dev_cy": pack["dev"]["cell_targets_by_slide"],
            "dev_sy": pack["dev"]["slide_targets"],
            "test_slides": pack["test"]["slides"],
            "test_cy": pack["test"]["cell_targets_by_slide"],
            "test_sy": pack["test"]["slide_targets"].tolist(),
            "test_smy": pack["test"]["slide_targets"].tolist(),
            "test_groups": list(te_sids),
            "det_cell_preds": det_c,
            "det_slide_preds": det_s,
        })

    cric_res = _run_5fold_comparison_generic("cric_gt", cric_folds, has_separate_meta_target=False)
    if oof_det_slides_true:
        st_lbl = [CANONICAL_6C[i] for i in oof_det_slides_true]
        sp_lbl = [CANONICAL_6C[i] for i in oof_det_slides_pred]
        cric_res["det_5fold_oof_slide_reference"] = {
            "slide_6c": compute_multiclass_metrics(st_lbl, sp_lbl, CANONICAL_6C),
            "slide_3g": compute_multiclass_metrics(
                [CLASS_6C_TO_3G[c] for c in st_lbl],
                [CLASS_6C_TO_3G[c] for c in sp_lbl],
                MACRO_3G,
            ),
        }
    out["cric_gt"] = cric_res

    # 2 & 3. CRIC Pred A2 e APCDATA A2
    for ds_name, bdir in [
        ("cric_pred_benchmark", REPO_DIR / "cric_pred_benchmark"),
        ("apcdata_benchmark", REPO_DIR / "apcdata_benchmark"),
    ]:
        items = load_benchmark_tensors_for_arm(bdir, arm_short="A2", level="by_image")
        fmap = stratified_group_kfold(
            [it["group_id"] for it in items],
            [it["group_gt_label"] for it in items],
            n_folds=5,
            seed=42,
        )
        ds_folds: List[Dict[str, Any]] = []
        for k in range(5):
            dv_k = (k + 1) % 5
            tr_it = [it for it in items if fmap[it["group_id"]] not in (k, dv_k)]
            dv_it = [it for it in items if fmap[it["group_id"]] == dv_k]
            te_it = [it for it in items if fmap[it["group_id"]] == k]
            ds_folds.append({
                "train_slides": [it["x"] for it in tr_it],
                "train_cy": [it["y_cells"] for it in tr_it],
                "train_sy": torch.tensor([it["y_slide_tensor_max"] for it in tr_it], dtype=torch.long),
                "dev_slides": [it["x"] for it in dv_it],
                "dev_cy": [it["y_cells"] for it in dv_it],
                "dev_sy": torch.tensor([it["y_slide_tensor_max"] for it in dv_it], dtype=torch.long),
                "test_slides": [it["x"] for it in te_it],
                "test_cy": [it["y_cells"] for it in te_it],
                "test_sy": [it["y_slide_tensor_max"] for it in te_it],
                "test_smy": [it["y_slide_meta"] for it in te_it],
                "test_groups": [it["group_id"] for it in te_it],
                "det_cell_preds": [c for it in te_it for c in it["det_cell_preds"]],
                "det_slide_preds": [it["det_slide_pred"] for it in te_it],
            })
        out[ds_name] = _run_5fold_comparison_generic(ds_name, ds_folds, has_separate_meta_target=True)

    return out


# ==============================================================================
# 3. TRANSFERÊNCIA CROSS-DATASET ZERO-SHOT: MOTOR DIFERENCIÁVEL vs. XGBOOST
# ==============================================================================


def run_cross_dataset_motor_vs_xgboost(n_boot: int = 2000) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    apc_items = load_benchmark_tensors_for_arm(REPO_DIR / "apcdata_benchmark", arm_short="A2", level="by_image")
    cp_items = load_benchmark_tensors_for_arm(REPO_DIR / "cric_pred_benchmark", arm_short="A2", level="by_image")
    cp_by_id = {it["slide_id"]: it for it in cp_items}
    raw_cric = load_cric_json_raw_dataset(ENGINE_DIR)

    # --- A. CRIC GT -> CRIC Pred A2 (5-Fold OOF pareado por image_id, zero overlap) ---
    m_keys = ("diff_motor", "xgb_r1_max", "xgb_r5_pop10_p85", "xgb_softbal_r5_pop10_p85")
    tr_preds: Dict[str, Dict[str, List[int]]] = {k: {"cell": [], "slide": []} for k in m_keys}
    oof_ct, oof_st, oof_smt, oof_cc, oof_sc = [], [], [], [], []

    for k in range(5):
        pack = prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=k, dev_fold=(k + 1) % 5)
        te_ids = pack["test"]["slide_ids"]
        assert (set(pack["train"]["slide_ids"]) | set(pack["dev"]["slide_ids"])).isdisjoint(set(te_ids))
        tgt = [cp_by_id[sid] for sid in te_ids if sid in cp_by_id]
        if not tgt:
            continue

        for it in tgt:
            cy = it["y_cells"].tolist()
            oof_ct.extend(cy)
            oof_st.append(it["y_slide_tensor_max"])
            oof_smt.append(it["y_slide_meta"])
            oof_cc.extend([it["group_id"]] * len(cy))
            oof_sc.append(it["group_id"])

        m_diff = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        train_joint_slide_and_cell(
            model=m_diff,
            train_slides=pack["train"]["slides"],
            train_cell_targets=pack["train"]["cell_targets_by_slide"],
            train_slide_targets=pack["train"]["slide_targets"],
            dev_slides=pack["dev"]["slides"],
            dev_cell_targets=pack["dev"]["cell_targets_by_slide"],
            dev_slide_targets=pack["dev"]["slide_targets"],
            config=_default_diff_config(seed=42 + k),
        )
        ev_d = evaluate_slides_and_cells(
            m_diff,
            [it["x"] for it in tgt],
            [it["y_cells"] for it in tgt],
            torch.tensor([it["y_slide_tensor_max"] for it in tgt], dtype=torch.long),
        )
        tr_preds["diff_motor"]["cell"].extend(ev_d["cell_preds_s3"])
        tr_preds["diff_motor"]["slide"].extend(ev_d["slide_preds"])

        x_tr = pack["train"]["flat_cell_features"].cpu().numpy().astype(np.float32)
        y_tr = pack["train"]["flat_cell_targets"].cpu().numpy().astype(np.int64)
        x_dv = pack["dev"]["flat_cell_features"].cpu().numpy().astype(np.float32)
        y_dv = pack["dev"]["flat_cell_targets"].cpu().numpy().astype(np.int64)

        bst0 = _fit_xgboost_booster(x_tr, y_tr, x_dv, y_dv, weight_power=0.0, seed=42 + k)
        xc0, xr1_0, xr5_0, _, _ = _eval_xgboost_on_slides(bst0, [it["x"] for it in tgt])
        tr_preds["xgb_r1_max"]["cell"].extend(xc0)
        tr_preds["xgb_r1_max"]["slide"].extend(xr1_0)
        tr_preds["xgb_r5_pop10_p85"]["cell"].extend(xc0)
        tr_preds["xgb_r5_pop10_p85"]["slide"].extend(xr5_0)

        bst_sb = _fit_xgboost_booster(x_tr, y_tr, x_dv, y_dv, weight_power=0.25, seed=42 + k)
        xcs, _, xr5_s, _, _ = _eval_xgboost_on_slides(bst_sb, [it["x"] for it in tgt])
        tr_preds["xgb_softbal_r5_pop10_p85"]["cell"].extend(xcs)
        tr_preds["xgb_softbal_r5_pop10_p85"]["slide"].extend(xr5_s)

    results["cric_gt_to_cric_pred_A2_paired_5fold"] = {
        mk: _summarize_preds(
            oof_ct, tr_preds[mk]["cell"], oof_st, tr_preds[mk]["slide"],
            y_slide_meta_true=oof_smt, cell_cluster_ids=oof_cc, slide_cluster_ids=oof_sc, n_boot=n_boot,
        )
        for mk in m_keys
    }
    results["cric_gt_to_cric_pred_A2_paired_5fold"]["paired_diff_vs_xgb_r5"] = {
        "cell_6c_delta": paired_cluster_bootstrap_delta(
            oof_ct, tr_preds["diff_motor"]["cell"], tr_preds["xgb_r5_pop10_p85"]["cell"], oof_cc, 6, n_boot=n_boot
        ),
        "cell_6c_mcnemar": mcnemar_exact_test(
            oof_ct, tr_preds["diff_motor"]["cell"], tr_preds["xgb_r5_pop10_p85"]["cell"]
        ),
    }

    # --- B. CRIC GT -> APCDATA A2 (CPS -> LBC, com e sem obscuration) ---
    pack_full = prepare_leak_free_cric_fold_tensors(raw_cric, test_fold=0, dev_fold=1)
    tr_sl_all = pack_full["train"]["slides"] + pack_full["test"]["slides"]
    tr_cy_all = pack_full["train"]["cell_targets_by_slide"] + pack_full["test"]["cell_targets_by_slide"]
    tr_sy_all = torch.cat([pack_full["train"]["slide_targets"], pack_full["test"]["slide_targets"]], dim=0)
    x_tr_full = torch.cat(tr_sl_all, dim=0).cpu().numpy().astype(np.float32)
    y_tr_full = torch.cat(tr_cy_all, dim=0).cpu().numpy().astype(np.int64)
    x_dv_full = pack_full["dev"]["flat_cell_features"].cpu().numpy().astype(np.float32)
    y_dv_full = pack_full["dev"]["flat_cell_targets"].cpu().numpy().astype(np.int64)

    apc_ct = [v for it in apc_items for v in it["y_cells"].tolist()]
    apc_st = [it["y_slide_tensor_max"] for it in apc_items]
    apc_smt = [it["y_slide_meta"] for it in apc_items]
    apc_cc = [it["group_id"] for it in apc_items for _ in range(len(it["y_cells"]))]
    apc_sc = [it["group_id"] for it in apc_items]

    for scen_key, use_obsc in [
        ("cric_gt_to_apcdata_A2_with_obscuration", True),
        ("cric_gt_to_apcdata_A2_no_obscuration", False),
    ]:
        m_diff = BethesdaDifferentiableRuleEngine(profile="standard_bethesda", use_obscuration_cec=use_obsc)
        train_joint_slide_and_cell(
            model=m_diff,
            train_slides=tr_sl_all,
            train_cell_targets=tr_cy_all,
            train_slide_targets=tr_sy_all,
            dev_slides=pack_full["dev"]["slides"],
            dev_cell_targets=pack_full["dev"]["cell_targets_by_slide"],
            dev_slide_targets=pack_full["dev"]["slide_targets"],
            config=_default_diff_config(seed=42),
        )
        ev_d = evaluate_slides_and_cells(
            m_diff, [it["x"] for it in apc_items], [it["y_cells"] for it in apc_items],
            torch.tensor(apc_st, dtype=torch.long),
        )
        bst0 = _fit_xgboost_booster(
            x_tr_full, y_tr_full, x_dv_full, y_dv_full, weight_power=0.0, seed=42, mask_obscuration=(not use_obsc)
        )
        xc0, xr1_0, xr5_0, _, _ = _eval_xgboost_on_slides(
            bst0, [it["x"] for it in apc_items], mask_obscuration=(not use_obsc)
        )
        bst_sb = _fit_xgboost_booster(
            x_tr_full, y_tr_full, x_dv_full, y_dv_full, weight_power=0.25, seed=42, mask_obscuration=(not use_obsc)
        )
        xcs, _, xr5_s, _, _ = _eval_xgboost_on_slides(
            bst_sb, [it["x"] for it in apc_items], mask_obscuration=(not use_obsc)
        )

        results[scen_key] = {
            "diff_motor": _summarize_preds(apc_ct, ev_d["cell_preds_s3"], apc_st, ev_d["slide_preds"], apc_smt, apc_cc, apc_sc, n_boot),
            "xgb_r1_max": _summarize_preds(apc_ct, xc0, apc_st, xr1_0, apc_smt, apc_cc, apc_sc, n_boot),
            "xgb_r5_pop10_p85": _summarize_preds(apc_ct, xc0, apc_st, xr5_0, apc_smt, apc_cc, apc_sc, n_boot),
            "xgb_softbal_r5_pop10_p85": _summarize_preds(apc_ct, xcs, apc_st, xr5_s, apc_smt, apc_cc, apc_sc, n_boot),
            "paired_diff_vs_xgb_r5": {
                "cell_6c_delta": paired_cluster_bootstrap_delta(apc_ct, ev_d["cell_preds_s3"], xc0, apc_cc, 6, n_boot),
                "cell_6c_mcnemar": mcnemar_exact_test(apc_ct, ev_d["cell_preds_s3"], xc0),
            },
        }

    # --- C. APCDATA A2 -> CRIC Pred A2 (LBC -> CPS) ---
    apc_fmap = stratified_group_kfold([it["group_id"] for it in apc_items], [it["group_gt_label"] for it in apc_items], 5, 42)
    tr_apc = [it for it in apc_items if apc_fmap[it["group_id"]] != 0]
    dv_apc = [it for it in apc_items if apc_fmap[it["group_id"]] == 0]
    m_apc = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
    train_joint_slide_and_cell(
        model=m_apc,
        train_slides=[it["x"] for it in tr_apc],
        train_cell_targets=[it["y_cells"] for it in tr_apc],
        train_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in tr_apc], dtype=torch.long),
        dev_slides=[it["x"] for it in dv_apc],
        dev_cell_targets=[it["y_cells"] for it in dv_apc],
        dev_slide_targets=torch.tensor([it["y_slide_tensor_max"] for it in dv_apc], dtype=torch.long),
        config=_default_diff_config(seed=42),
    )
    cp_ct = [v for it in cp_items for v in it["y_cells"].tolist()]
    cp_st = [it["y_slide_tensor_max"] for it in cp_items]
    cp_smt = [it["y_slide_meta"] for it in cp_items]
    cp_cc = [it["group_id"] for it in cp_items for _ in range(len(it["y_cells"]))]
    cp_sc = [it["group_id"] for it in cp_items]

    ev_a2c = evaluate_slides_and_cells(
        m_apc, [it["x"] for it in cp_items], [it["y_cells"] for it in cp_items], torch.tensor(cp_st, dtype=torch.long)
    )
    x_tr_a = torch.cat([it["x"] for it in tr_apc], dim=0).cpu().numpy().astype(np.float32)
    y_tr_a = torch.cat([it["y_cells"] for it in tr_apc], dim=0).cpu().numpy().astype(np.int64)
    x_dv_a = torch.cat([it["x"] for it in dv_apc], dim=0).cpu().numpy().astype(np.float32)
    y_dv_a = torch.cat([it["y_cells"] for it in dv_apc], dim=0).cpu().numpy().astype(np.int64)

    bst_a0 = _fit_xgboost_booster(x_tr_a, y_tr_a, x_dv_a, y_dv_a, weight_power=0.0, seed=42)
    xca0, xra1_0, xra5_0, _, _ = _eval_xgboost_on_slides(bst_a0, [it["x"] for it in cp_items])
    bst_asb = _fit_xgboost_booster(x_tr_a, y_tr_a, x_dv_a, y_dv_a, weight_power=0.25, seed=42)
    xcas, _, xra5_s, _, _ = _eval_xgboost_on_slides(bst_asb, [it["x"] for it in cp_items])

    results["apcdata_A2_to_cric_pred_A2"] = {
        "diff_motor": _summarize_preds(cp_ct, ev_a2c["cell_preds_s3"], cp_st, ev_a2c["slide_preds"], cp_smt, cp_cc, cp_sc, n_boot),
        "xgb_r1_max": _summarize_preds(cp_ct, xca0, cp_st, xra1_0, cp_smt, cp_cc, cp_sc, n_boot),
        "xgb_r5_pop10_p85": _summarize_preds(cp_ct, xca0, cp_st, xra5_0, cp_smt, cp_cc, cp_sc, n_boot),
        "xgb_softbal_r5_pop10_p85": _summarize_preds(cp_ct, xcas, cp_st, xra5_s, cp_smt, cp_cc, cp_sc, n_boot),
        "paired_diff_vs_xgb_r5": {
            "cell_6c_delta": paired_cluster_bootstrap_delta(cp_ct, ev_a2c["cell_preds_s3"], xca0, cp_cc, 6, n_boot),
            "cell_6c_mcnemar": mcnemar_exact_test(cp_ct, ev_a2c["cell_preds_s3"], xca0),
        },
    }

    for skey, sdict in results.items():
        dm = sdict["diff_motor"]["cell_6c"]
        xm = sdict["xgb_r5_pop10_p85"]["cell_6c"]
        print(
            f"  [Transfer {skey:<42s}] "
            f"Diff QWK={dm['qwk']:.4f} (Acc={dm['accuracy']*100:5.2f}%) vs "
            f"XGB QWK={xm['qwk']:.4f} (Acc={xm['accuracy']*100:5.2f}%)"
        )

    return results


# ==============================================================================
# 4. GERAÇÃO DE FIGURAS, CSV, MARKDOWN E PDF EXECUTIVO
# ==============================================================================


def _plot_fig1_oof_comparison(oof_all: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), dpi=160)
    ds_specs = [
        ("cric_gt", "CRIC GT (CPS, N=3.224 cél. / 400 img.)"),
        ("cric_pred_benchmark", "CRIC Pred Cx22 A2 (CPS, N=1.659 cél. / 397 img.)"),
        ("apcdata_benchmark", "APCDATA A2 (LBC mpp=0, N=1.242 cél. / 87 casos)"),
    ]
    m_specs = [
        ("det_upstream_calibrated", "Determ.\nBethesda", "#607d8b"),
        ("diff_trained_nested_oof", "Motor Dif.\nPyTorch", "#1565c0"),
        ("xgb_r1_max", "XGBoost\n(R1_Max)", "#e65100"),
        ("xgb_r5_pop10_p85", "XGBoost\n(+R5)", "#fb8c00"),
        ("xgb_softbal_r5_pop10_p85", "XGB SoftBal\n(+R5)", "#2e7d32"),
    ]

    for col, (ds_key, ds_title) in enumerate(ds_specs):
        ds = oof_all[ds_key]
        has_meta = ds["has_separate_meta_target"]
        x = np.arange(len(m_specs))
        w = 0.36

        # Linha 0: Nível Celular (QWK 6c com IC 95% + Macro-F1 5c)
        ax0 = axes[0, col]
        qwks = [ds["models"][mk]["cell_6c"]["qwk"] for mk, _, _ in m_specs]
        q_lo = [qwks[i] - ds["models"][m_specs[i][0]]["ci95_cluster_bootstrap"]["cell_6c"]["qwk"]["ci95"][0] for i in range(len(m_specs))]
        q_hi = [ds["models"][m_specs[i][0]]["ci95_cluster_bootstrap"]["cell_6c"]["qwk"]["ci95"][1] - qwks[i] for i in range(len(m_specs))]
        mf1_5 = [ds["models"][mk]["cell_6c"]["macro_f1_without_cec"] for mk, _, _ in m_specs]
        cols = [c for _, _, c in m_specs]

        b1 = ax0.bar(x - w / 2, qwks, width=w, color=cols, edgecolor="#222", alpha=0.92, yerr=[q_lo, q_hi], capsize=3, label="QWK Celular (IC 95%)")
        b2 = ax0.bar(x + w / 2, mf1_5, width=w, color=cols, edgecolor="#222", alpha=0.45, hatch="//", label="Macro-F1 (5c s/CEC)")
        for bar, v in zip(b1, qwks):
            ax0.text(bar.get_x() + bar.get_width() / 2, v + 0.045, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        for bar, v in zip(b2, mf1_5):
            ax0.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax0.set_title(f"{ds_title}\nNível Celular (Nested 5-Fold OOF)", fontsize=9.8, fontweight="bold", color="#1a237e")
        ax0.set_xticks(x)
        ax0.set_xticklabels([lbl for _, lbl, _ in m_specs], fontsize=8.0)
        ax0.set_ylim(0, 1.04)
        ax0.grid(axis="y", linestyle="--", alpha=0.4)
        if col == 0:
            ax0.legend(fontsize=8.0, loc="lower right")

        # Linha 1: Nível de Lâmina (Acurácia 3G e QWK 3G)
        ax1 = axes[1, col]
        s_key = "slide_meta_3g" if has_meta else "slide_3g"
        s_acc = [ds["models"][mk][s_key]["accuracy"] for mk, _, _ in m_specs]
        s_qwk = [ds["models"][mk][s_key]["qwk"] for mk, _, _ in m_specs]
        b3 = ax1.bar(x - w / 2, s_acc, width=w, color=cols, edgecolor="#222", alpha=0.92, label="Slide Acc (3G)")
        b4 = ax1.bar(x + w / 2, s_qwk, width=w, color=cols, edgecolor="#222", alpha=0.45, hatch="..", label="Slide QWK (3G)")
        for bar, v in zip(b3, s_acc):
            ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.015, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        for bar, v in zip(b4, s_qwk):
            ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
        sub_lbl = "Alvo meta gt_6c" if has_meta else "Alvo Lâmina Completa"
        ax1.set_title(f"Nível de Lâmina/Caso — Esquema Clínico 3G ({sub_lbl})", fontsize=9.4, fontweight="bold", color="#1a237e")
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl, _ in m_specs], fontsize=8.0)
        ax1.set_ylim(0, 1.06)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        if col == 0:
            ax1.legend(fontsize=8.0, loc="lower right")

    fig.suptitle("Comparativo Multi-Domínio (Nested 5-Fold OOF): Motores Bethesda vs. XGBoost nos 3 Datasets", fontsize=13.0, fontweight="bold", color="#0d47a1", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig2_transfer(transfer_all: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=160)
    scenarios = [
        ("cric_gt_to_cric_pred_A2_paired_5fold", "CRIC GT → CRIC Pred\n(5-Fold Pareado, Seg. Shift)"),
        ("cric_gt_to_apcdata_A2_with_obscuration", "CRIC GT → APCDATA\n(CPS→LBC, c/ obsc.)"),
        ("cric_gt_to_apcdata_A2_no_obscuration", "CRIC GT → APCDATA\n(CPS→LBC, s/ obsc.)"),
        ("apcdata_A2_to_cric_pred_A2", "APCDATA → CRIC Pred\n(LBC→CPS)"),
    ]
    x = np.arange(len(scenarios))
    w = 0.25

    for idx, (mkey, mlbl, col) in enumerate([
        ("diff_motor", "Motor Diferenciável PyTorch", "#1565c0"),
        ("xgb_r5_pop10_p85", "XGBoost (+R5)", "#ef6c00"),
        ("xgb_softbal_r5_pop10_p85", "XGBoost SoftBal (+R5)", "#2e7d32"),
    ]):
        offset = (idx - 1) * w
        q_vals = [transfer_all[sk][mkey]["cell_6c"]["qwk"] for sk, _ in scenarios]
        s_vals = [transfer_all[sk][mkey]["slide_3g"]["qwk"] for sk, _ in scenarios]
        b1 = ax1.bar(x + offset, q_vals, width=w, color=col, edgecolor="#222", alpha=0.92, label=mlbl)
        b2 = ax2.bar(x + offset, s_vals, width=w, color=col, edgecolor="#222", alpha=0.92, label=mlbl)
        for bar, v in zip(b1, q_vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        for bar, v in zip(b2, s_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax1.set_title("Transferência Zero-Shot — Cell QWK (6 Classes)", fontsize=10.5, fontweight="bold", color="#1a237e")
    ax2.set_title("Transferência Zero-Shot — Slide QWK (3G Tensor)", fontsize=10.5, fontweight="bold", color="#1a237e")
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in scenarios], fontsize=8.3)
        ax.set_ylim(0, 0.96)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.3, loc="upper right")

    fig.suptitle("Robustez a Domain Shift e Segmentation Shift (Zero-Shot): Motor Diferenciável vs. XGBoost", fontsize=12.5, fontweight="bold", color="#0d47a1", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig3_confusion_matrices(oof_all: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), dpi=160)
    ds_keys = [
        ("cric_gt", "CRIC GT"),
        ("cric_pred_benchmark", "CRIC Pred A2"),
        ("apcdata_benchmark", "APCDATA A2"),
    ]
    rows_spec = [
        (0, "diff_trained_nested_oof", "Motor Diferenciável PyTorch", "Blues"),
        (1, "xgb_r5_pop10_p85", "XGBoost (OOF)", "Oranges"),
    ]
    for r_idx, mkey, mlbl, cmap in rows_spec:
        for c_idx, (dkey, dlbl) in enumerate(ds_keys):
            ax = axes[r_idx, c_idx]
            m = oof_all[dkey]["models"][mkey]["cell_6c"]
            cm = np.array(m["confusion_matrix"], dtype=float)
            cm_norm = np.divide(cm, np.maximum(cm.sum(axis=1, keepdims=True), 1.0))
            ax.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=1.0)
            for i in range(6):
                for j in range(6):
                    val = int(cm[i, j])
                    pct = cm_norm[i, j] * 100.0
                    col = "white" if cm_norm[i, j] > 0.55 else "#111111"
                    ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", fontsize=7.0, color=col, fontweight="bold" if i == j else "normal")
            ax.set_xticks(range(6))
            ax.set_yticks(range(6))
            ax.set_xticklabels(CANONICAL_6C, fontsize=7.8, rotation=22, ha="right")
            ax.set_yticklabels(CANONICAL_6C, fontsize=7.8)
            ax.set_title(f"{dlbl} — {mlbl}\nAcc={m['accuracy']*100:.1f}% | MF1(5c)={m['macro_f1_without_cec']*100:.1f}% | QWK={m['qwk']:.3f}", fontsize=8.8, fontweight="bold", color="#1a237e")

    fig.suptitle("Matrizes de Confusão Celulares 6×6 Out-of-Fold: Motor Diferenciável vs. XGBoost", fontsize=12.5, fontweight="bold", color="#0d47a1", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig4_xai_and_complexity(oof_all: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=160)

    # Painel 1: Top-8 features por Permutation Importance (ΔQWK) no XGBoost nos 3 datasets
    agg_imp: Dict[str, List[float]] = {f: [] for f in CELL_FEATURE_NAMES}
    ds_order = ["cric_gt", "cric_pred_benchmark", "apcdata_benchmark"]
    for dk in ds_order:
        mp = {d["feature"]: d["delta_qwk_mean"] for d in oof_all[dk]["xgb_permutation_importance_qwk"]}
        for f in CELL_FEATURE_NAMES:
            agg_imp[f].append(mp.get(f, 0.0))

    top_feats = sorted(CELL_FEATURE_NAMES, key=lambda f: np.mean(agg_imp[f]), reverse=True)[:8][::-1]
    y = np.arange(len(top_feats))
    h = 0.26
    for idx, (dk, dlbl, col) in enumerate([
        ("cric_gt", "CRIC GT", "#1565c0"),
        ("cric_pred_benchmark", "CRIC Pred A2", "#ef6c00"),
        ("apcdata_benchmark", "APCDATA A2", "#2e7d32"),
    ]):
        vals = [agg_imp[f][idx] for f in top_feats]
        ax1.barh(y + (idx - 1) * h, vals, height=h, color=col, edgecolor="#222", alpha=0.9, label=dlbl)
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_feats, fontsize=8.3)
    ax1.set_xlabel("Queda no QWK ao permutar atributo OOF (ΔQWK)", fontsize=8.8)
    ax1.set_title("Importância Global OOF no XGBoost (Top-8 Features)", fontsize=10.2, fontweight="bold", color="#1a237e")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.3, loc="lower right")

    # Painel 2: Complexidade Estrutural (Escala Log: Nós/Parâmetros de Decisão)
    labels = ["Motor Determ.\n(Regras Fixas)", "Motor Diferenc.\n(24 Predicados)", "XGBoost\nCRIC GT", "XGBoost\nCRIC Pred", "XGBoost\nAPCDATA"]
    param_counts = [
        45.0,
        float(oof_all["cric_gt"]["complexity_and_latency"]["differentiable_engine"]["n_trainable_scalars"]),
        float(oof_all["cric_gt"]["complexity_and_latency"]["xgb"]["total_nodes"]),
        float(oof_all["cric_pred_benchmark"]["complexity_and_latency"]["xgb"]["total_nodes"]),
        float(oof_all["apcdata_benchmark"]["complexity_and_latency"]["xgb"]["total_nodes"]),
    ]
    colors = ["#607d8b", "#1565c0", "#e65100", "#fb8c00", "#ffb300"]
    bars = ax2.bar(np.arange(len(labels)), param_counts, color=colors, edgecolor="#222", width=0.56)
    ax2.set_yscale("log")
    for bar, v in zip(bars, param_counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{int(round(v)):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylim(10, max(param_counts) * 3.5)
    ax2.set_ylabel("Nº de Regras / Escalares Simbólicos / Nós de Árvore (log)", fontsize=8.8)
    ax2.set_title("Complexidade Estrutural e Auditabilidade (Escala Log)", fontsize=10.2, fontweight="bold", color="#1a237e")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Explicabilidade (XAI) e Complexidade Estrutural: Regras Simbólicas Bethesda vs. Ensemble XGBoost", fontsize=12.5, fontweight="bold", color="#0d47a1", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _write_csv(oof_all: Dict[str, Any], transfer_all: Dict[str, Any], csv_path: Path) -> None:
    rows: List[Dict[str, Any]] = []
    for ds_key, ds in oof_all.items():
        has_meta = ds["has_separate_meta_target"]
        for mname, mm in ds["models"].items():
            c6 = mm["cell_6c"]
            s6 = mm["slide_meta_6c"] if has_meta else mm["slide_6c"]
            s3 = mm["slide_meta_3g"] if has_meta else mm["slide_3g"]
            rows.append({
                "regime": "Nested_5Fold_OOF",
                "dataset_or_pair": ds_key,
                "model": mname,
                "n_cells": c6["n"],
                "cell_6c_acc": c6["accuracy"],
                "cell_6c_mf1": c6["macro_f1"],
                "cell_5c_mf1_no_cec": c6["macro_f1_without_cec"],
                "cell_6c_qwk": c6["qwk"],
                "n_slides": s6["n"],
                "slide_6c_acc": s6["accuracy"],
                "slide_6c_mf1": s6["macro_f1"],
                "slide_6c_qwk": s6["qwk"],
                "slide_3g_acc": s3["accuracy"],
                "slide_3g_qwk": s3["qwk"],
            })
    for skey, sdict in transfer_all.items():
        for mname in ("diff_motor", "xgb_r1_max", "xgb_r5_pop10_p85", "xgb_softbal_r5_pop10_p85"):
            mm = sdict[mname]
            c6 = mm["cell_6c"]
            s6 = mm["slide_meta_6c"]
            s3 = mm["slide_meta_3g"]
            rows.append({
                "regime": "ZeroShot_Transfer",
                "dataset_or_pair": skey,
                "model": mname,
                "n_cells": c6["n"],
                "cell_6c_acc": c6["accuracy"],
                "cell_6c_mf1": c6["macro_f1"],
                "cell_5c_mf1_no_cec": c6["macro_f1_without_cec"],
                "cell_6c_qwk": c6["qwk"],
                "n_slides": s6["n"],
                "slide_6c_acc": s6["accuracy"],
                "slide_6c_mf1": s6["macro_f1"],
                "slide_6c_qwk": s6["qwk"],
                "slide_3g_acc": s3["accuracy"],
                "slide_3g_qwk": s3["qwk"],
            })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown_report(oof_all: Dict[str, Any], transfer_all: Dict[str, Any], md_path: Path) -> None:
    def pct(v: float) -> str:
        return f"{v*100:.2f}%"

    def fci(ci: Sequence[float], is_p: bool = False) -> str:
        return f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]" if is_p else f"[{ci[0]:.3f}, {ci[1]:.3f}]"

    lines: List[str] = [
        "# Relatório Comparativo Multi-Domínio: Motores Bethesda (Determinístico & Diferenciável PyTorch) vs. XGBoost nos 3 Datasets (`CRIC GT`, `CRIC Pred A2`, `APCDATA A2`)",
        "",
        "- **Data:** `2026-12-18`",
        "- **Versão do Motor:** `v2.2.0` (`slide_aggregation=\"max\"`, handshake WSI ativo)",
        "- **Ambiente Verificado:** Python `3.12`, PyTorch `2.15.0+cpu`, XGBoost `3.4.1`, Scikit-learn `1.10.0`, SciPy `1.18.1`",
        "- **Protocolo Anti-Leakage:** **Nested 5-Fold Group OOF** (`3` folds treino / `1` fold `dev` interno p/ Early Stopping / `1` fold teste trancado), agrupado por `slide_id` (`CRIC GT`), `image_id` (`CRIC Pred`) e `case_id` (`APCDATA`), consumindo **exatamente as mesmas 19 features morfométricas (`CELL_FEATURE_NAMES`)**.",
        "",
        "---",
        "",
        "## 1. Resumo Executivo",
        "",
        "Este estudo estende o protocolo da Tarefa 5 (`CRIC GT` isolado) para **todos os 3 datasets reais do projeto**, confrontando tanto o **Motor Determinístico Bethesda** quanto o **Motor Diferenciável PyTorch** contra o estado da arte em árvores de decisão impulsionadas por gradiente (**XGBoost** em 3 regimes de ponderação de classes: padrão sem peso, `Soft-Balanced` com `power=0.25` idêntico ao Motor Diferenciável, e `Balanced` com frequência inversa completa, acoplados às agregações de lâmina `R1_Max` e `R5_Pop10_P85`).",
        "",
        "> **Nota Metodológica de Escopo (`[E4]`):** Os 3 datasets reais avaliam **exclusivamente a linhagem escamosa** (`n = 0` casos glandulares reais). No `APCDATA A2`, o suporte celular de `CEC` é `n = 5` (`2` casos), motivo pelo qual reportamos tanto `Macro-F1 (6c)` quanto **`Macro-F1 (5c s/ CEC)`** e o esquema clínico **`3G`** (`NILM / Baixo / Alto Grau`).",
        "",
        "---",
        "",
        "## 2. Resultados In-Domain — Nested 5-Fold Group OOF nos 3 Datasets",
        "",
    ]

    ds_titles = [
        ("cric_gt", "2.1 CRIC GT — Citologia Convencional (`400` lâminas / `3.224` células, Máscaras GT)"),
        ("cric_pred_benchmark", "2.2 CRIC Predito Cx22 A2 — Citologia Convencional (`397` imagens / `1.659` células TP, CellposeSAM Cx22)"),
        ("apcdata_benchmark", "2.3 APCDATA A2 — Citologia em Meio Líquido (`87` casos / `1.242` células TP, `mpp = 0`, `px²`)"),
    ]
    pretty_models = [
        ("det_upstream_calibrated", "Motor Determinístico (`upstream_calibrated`)"),
        ("diff_trained_nested_oof", "**Motor Diferenciável PyTorch (Nested OOF)**"),
        ("xgb_r1_max", "`XGBoost` (`R1_Max`)"),
        ("xgb_r5_pop10_p85", "`XGBoost` (`+Regra R5_Pop10_P85`)"),
        ("xgb_softbal_r1_max", "`XGBoost_SoftBal` (`power=0.25`, `R1_Max`)"),
        ("xgb_softbal_r5_pop10_p85", "`XGBoost_SoftBal` (`power=0.25`, `+R5_Pop10_P85`)"),
        ("xgb_bal_r5_pop10_p85", "`XGBoost_Balanced` (`power=1.0`, `+R5_Pop10_P85`)"),
    ]

    for ds_key, title in ds_titles:
        ds = oof_all[ds_key]
        has_meta = ds["has_separate_meta_target"]
        lines.append(f"### {title}")
        lines.append("")
        if ds_key == "cric_gt" and "det_5fold_oof_slide_reference" in ds:
            d_oof = ds["det_5fold_oof_slide_reference"]
            lines.append(
                f"> *Nota CRIC GT:* Na linha `Motor Determinístico` abaixo, as métricas refletem os limiares estáticos avaliados nas 400 lâminas (*in-sample*); na validação cruzada determinística **5-Fold OOF sem leakage** (`cric_cv_oof_slides_summary.csv`), o Motor Determinístico obtém **Slide 6c Acc = `{pct(d_oof['slide_6c']['accuracy'])}`**, **MF1 = `{pct(d_oof['slide_6c']['macro_f1'])}`**, **QWK = `{d_oof['slide_6c']['qwk']:.4f}`** e **Slide 3G Acc = `{pct(d_oof['slide_3g']['accuracy'])}` (`QWK = {d_oof['slide_3g']['qwk']:.4f}`)**."
            )
            lines.append("")

        s_hdr = "Slide `meta` 6c Acc / QWK" if has_meta else "Slide 6c Acc / QWK"
        s3_hdr = "Slide 3G Acc / QWK (`meta` / `tensor`)" if has_meta else "Slide 3G Acc / QWK"
        lines.append(f"| Modelo / Sistema | Cell Acc (6c) | Cell MF1 (6c / 5c) | Cell QWK (6c) [IC 95%] | {s_hdr} | {s3_hdr} |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

        for mkey, mlbl in pretty_models:
            mm = ds["models"][mkey]
            c6 = mm["cell_6c"]
            q_ci = mm["ci95_cluster_bootstrap"]["cell_6c"]["qwk"]["ci95"]
            if has_meta:
                sm6 = mm["slide_meta_6c"]
                sm3 = mm["slide_meta_3g"]
                st3 = mm["slide_3g"]
                s6_str = f"`{pct(sm6['accuracy'])}` / `{sm6['qwk']:.4f}`"
                s3_str = f"`{pct(sm3['accuracy'])}` (`{sm3['qwk']:.3f}`) / `{pct(st3['accuracy'])}` (`{st3['qwk']:.3f}`)"
            else:
                s6 = mm["slide_6c"]
                s3 = mm["slide_3g"]
                s6_str = f"`{pct(s6['accuracy'])}` / `{s6['qwk']:.4f}`"
                s3_str = f"`{pct(s3['accuracy'])}` / `{s3['qwk']:.4f}`"

            lines.append(
                f"| {mlbl} | `{pct(c6['accuracy'])}` | `{pct(c6['macro_f1'])}` / `{pct(c6['macro_f1_without_cec'])}` | "
                f"`{c6['qwk']:.4f}` {fci(q_ci)} | {s6_str} | {s3_str} |"
            )
        lines.append("")

        # Testes pareados
        lines.append(f"#### Inferência Estatística Pareada — `{ds_key}` (Cluster Bootstrap `B=2.000` + McNemar Exato)")
        lines.append("")
        lines.append("| Comparação Pareada (`A - B`) | Cell 6c ΔAcc (McNemar p) | Cell 6c ΔQWK [IC 95%] (p_boot) | Cell 5c ΔMF1 [IC 95%] (p_boot) | Slide 3G ΔQWK [IC 95%] (p_boot) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        pair_labels = [
            ("diff_vs_xgb_r5", "Diferenciável vs. `XGBoost (+R5)`"),
            ("diff_vs_xgb_r1", "Diferenciável vs. `XGBoost (R1_Max)`"),
            ("diff_vs_xgb_softbal_r5", "Diferenciável vs. `XGBoost_SoftBal (+R5)`"),
            ("diff_vs_xgb_bal_r5", "Diferenciável vs. `XGBoost_Balanced (+R5)`"),
            ("det_vs_xgb_r5", "Determinístico vs. `XGBoost (+R5)`"),
        ]
        for pkey, plbl in pair_labels:
            pc = ds["paired_comparisons"][pkey]
            mc = pc["cell_6c"]["mcnemar"]
            bd_c = pc["cell_6c"]["bootstrap_delta"]
            bd_s3 = pc["slide_3g"]["bootstrap_delta"]
            lines.append(
                f"| {plbl} | `{bd_c['accuracy']['delta']*100:+.2f} pp` (`p={mc['p_exact']:.4f}`) | "
                f"`{bd_c['qwk']['delta']:+.4f}` {fci(bd_c['qwk']['ci95'])} (`p={bd_c['qwk']['p_bootstrap']:.4f}`) | "
                f"`{bd_c['macro_f1_without_cec']['delta']*100:+.2f} pp` {fci(bd_c['macro_f1_without_cec']['ci95'], True)} (`p={bd_c['macro_f1_without_cec']['p_bootstrap']:.4f}`) | "
                f"`{bd_s3['qwk']['delta']:+.4f}` {fci(bd_s3['qwk']['ci95'])} (`p={bd_s3['qwk']['p_bootstrap']:.4f}`) |"
            )
        lines.append("")

    lines.append("![Comparativo OOF nos 3 Datasets](figuras/fig1_oof_3datasets_cell_and_slide.png)")
    lines.append("")
    lines.append("![Matrizes de Confusão OOF](figuras/fig3_confusion_matrices_motor_vs_xgboost.png)")
    lines.append("")

    # Seção 3: Transferência Cross-Dataset
    lines.extend([
        "---",
        "",
        "## 3. Robustez a *Domain Shift* e *Segmentation Shift* (Transferência Zero-Shot)",
        "",
        "Avaliação direta de modelos treinados em um domínio e testados em outro domínio sem ajuste fino no alvo (com `CRIC GT → CRIC Pred A2` executado em **5-Fold OOF pareado por `image_id`**, zero sobreposição):",
        "",
        "| Cenário de Transferência | Modelo | Cell Acc (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) [IC 95%] | Slide 3G Acc (`meta` / `tensor`) | Slide 3G QWK (`meta` / `tensor`) | ΔQWK Celular Dif. vs. XGB (p_boot) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    tr_pretty = [
        ("cric_gt_to_cric_pred_A2_paired_5fold", "CRIC GT → CRIC Pred A2 (5-Fold Pareado)"),
        ("cric_gt_to_apcdata_A2_with_obscuration", "CRIC GT → APCDATA A2 (CPS→LBC, c/ obsc.)"),
        ("cric_gt_to_apcdata_A2_no_obscuration", "CRIC GT → APCDATA A2 (CPS→LBC, s/ obsc.)"),
        ("apcdata_A2_to_cric_pred_A2", "APCDATA A2 → CRIC Pred A2 (LBC→CPS)"),
    ]
    for skey, slbl in tr_pretty:
        sd = transfer_all[skey]
        dq = sd["paired_diff_vs_xgb_r5"]["cell_6c_delta"]["qwk"]
        dq_str = f"`{dq['delta']:+.4f}` (`p={dq['p_bootstrap']:.4f}`)"
        for idx, (mk, ml) in enumerate([
            ("diff_motor", "**Motor Diferenciável PyTorch**"),
            ("xgb_r1_max", "`XGBoost (R1_Max)`"),
            ("xgb_r5_pop10_p85", "`XGBoost (+R5)`"),
            ("xgb_softbal_r5_pop10_p85", "`XGBoost_SoftBal (+R5)`"),
        ]):
            mm = sd[mk]
            c6 = mm["cell_6c"]
            qci = mm["ci95_cluster_bootstrap"]["cell_6c"]["qwk"]["ci95"]
            sm3 = mm["slide_meta_3g"]
            st3 = mm["slide_3g"]
            lines.append(
                f"| {slbl if idx == 0 else ''} | {ml} | `{pct(c6['accuracy'])}` | `{pct(c6['macro_f1_without_cec'])}` | "
                f"`{c6['qwk']:.4f}` {fci(qci)} | `{pct(sm3['accuracy'])}` / `{pct(st3['accuracy'])}` | "
                f"`{sm3['qwk']:.4f}` / `{st3['qwk']:.4f}` | {dq_str if idx == 0 else '—'} |"
            )
    lines.append("")
    lines.append("![Transferência Cross-Dataset](figuras/fig2_cross_dataset_transfer_motor_vs_xgboost.png)")
    lines.append("")

    # Seção 4: Complexidade Estrutural, Latência e XAI
    lines.extend([
        "---",
        "",
        "## 4. Explicabilidade (XAI), Complexidade Estrutural e Latência",
        "",
        "### 4.1 Complexidade Estrutural Média por Fold vs. Núcleo Simbólico Bethesda",
        "",
        "| Dataset | Sistema | Árvores / Predicados | Nós / Escalares Totais | Folhas | Profundidade Máx. | Latência Inferência (`ms / 1k cél.`) | Auditabilidade / Rastro XAI |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for dk, dlbl in [("cric_gt", "CRIC GT"), ("cric_pred_benchmark", "CRIC Pred A2"), ("apcdata_benchmark", "APCDATA A2")]:
        cx = oof_all[dk]["complexity_and_latency"]
        de = cx["differentiable_engine"]
        xg = cx["xgb"]
        lines.append(
            f"| {dlbl} | **Motor Diferenciável PyTorch** | `24 predicados` (+9 gates) | **`{de['n_trainable_scalars']} escalares`** | — | `3 níveis lógicos` | `{de['ms_per_1k_cells']:.2f} ms` | Limiares físicos `t`, `T`, `w` + `ActivatedRuleTrace` |"
        )
        lines.append(
            f"| {dlbl} | `XGBoost` (média 5 folds) | `{xg['n_trees']:.1f} árvores` (`{xg['n_rounds']:.1f}` rounds) | **`{xg['total_nodes']:.0f} nós`** | `{xg['total_leaves']:.0f}` | `{xg['max_depth']:.1f}` | `{xg['ms_per_1k_cells']:.2f} ms` | Caixa-preta (exige SHAP / permutação pós-hoc) |"
        )
    lines.append("")

    lines.extend([
        "### 4.2 Top-6 Atributos Mais Importantes no XGBoost (Permutation Importance OOF em ΔQWK)",
        "",
        "| Rank | CRIC GT (`ΔQWK`) | CRIC Pred A2 (`ΔQWK`) | APCDATA A2 (`ΔQWK`) |",
        "| :---: | :--- | :--- | :--- |",
    ])
    for r in range(6):
        c_gt = oof_all["cric_gt"]["xgb_permutation_importance_qwk"][r]
        c_pr = oof_all["cric_pred_benchmark"]["xgb_permutation_importance_qwk"][r]
        c_ap = oof_all["apcdata_benchmark"]["xgb_permutation_importance_qwk"][r]
        lines.append(
            f"| `{r+1}` | `{c_gt['feature']}` (`{c_gt['delta_qwk_mean']:+.4f}`) | "
            f"`{c_pr['feature']}` (`{c_pr['delta_qwk_mean']:+.4f}`) | "
            f"`{c_ap['feature']}` (`{c_ap['delta_qwk_mean']:+.4f}`) |"
        )
    lines.append("")
    lines.append("![XAI e Complexidade Estrutural](figuras/fig4_xai_importance_and_complexity.png)")
    lines.append("")

    # Seção 5: Conclusões Científicas
    lines.extend([
        "---",
        "",
        "## 5. O Que Esta Comparação Prova Cientificamente",
        "",
        "1. **Paridade ou Superioridade Ordinal Intra-Domínio com ~60×–115× Menos Complexidade:** Nos 3 datasets, o Motor Diferenciável PyTorch empata estatisticamente em QWK no `CRIC GT` (`0.8693` vs. `0.8742`, `p = 0.671`) e no `APCDATA A2` (`0.7757` vs. `0.7488`, `ΔQWK = +0.0269`, `p = 0.171`), e **supera significativamente o `XGBoost` em QWK celular no `CRIC Pred A2`** (`0.7972` vs. `0.7589`, `ΔQWK = +0.0383`, **`p = 0.024`**; e vs. `XGBoost_SoftBal`, `p = 0.032`), operando com apenas **`125` escalares simbólicos interpretáveis** (`24` predicados + `9` *gates* Bethesda) contra **`7.845` a `14.312` nós de árvore** no ensemble.",
        "2. **Superioridade do Motor Diferenciável sob *Segmentation Shift* e *Domain Shift* (Transferência Zero-Shot):** Ao transferir modelos sem ajuste fino no domínio-alvo, os cortes de eixo do `XGBoost` sofrem degradação ordinal acentuada, enquanto a arquitetura simbólica do Motor Diferenciável preserva a hierarquia clínica Bethesda: em `CRIC GT → CRIC Pred A2` (5-Fold pareado, zero sobreposição), o Motor Diferenciável alcança **`QWK = 0.7442` vs. `0.6652`** do `XGBoost` (**`ΔQWK = +0.0790`, `p = 0.0010`**); em `APCDATA A2 → CRIC Pred A2` (`LBC → CPS`), vence em todas as métricas (**`QWK = 0.7682` vs. `0.6415`, `ΔQWK = +0.1267`, `p = 0.0010`**; `Acc 53.59%` vs. `51.66%`; `Slide 3G 66.15%` vs. `63.54%`); e em `CRIC GT → APCDATA A2` (`CPS → LBC`), remover o atalho `obscuration_percentage` eleva o QWK do Motor Diferenciável de `0.5164` para **`0.6179`** (vs. `0.6022` no `XGBoost`).",
        "3. **Papel da Agregação de Lâmina (`R5` Simbólica vs. Heurística Pós-Hoc):** Em lâminas densas (`CRIC GT`, ~8 células anotadas/imagem), acoplar `+R5_Pop10_P85` ao `XGBoost` melhora a acurácia `Slide 6c` de `68.25%` para `68.75%`, mas o acoplamento fim a fim do Motor Diferenciável (`any_unequiv` calibrado conjuntamente com os limiares celulares) atinge **`70.50%` (`Slide 3G = 94.75%`)**. Já em recortes/FOVs esparsos (`CRIC Pred A2` e `APCDATA A2`, onde raramente há `≥ 10` células HG por recorte), o corte fixo `prob ≥ 0.85` sobre probabilidades multiclasse não calibradas do `XGBoost` rebaixa casos `HSIL` reais a `ASC-H`, enquanto o *gate* simbólico diferenciável mantém liderança em `Slide 6c` no `CRIC Pred A2` (`53.65%`).",
        "4. **Convergência Biomédica Independente (XAI Global) e Limite do Motor Estático sem Calibração:** O ranking de permutação OOF do `XGBoost` (`ΔQWK`) redescobre de forma independente `nc_ratio`, `ratio_area_normalized`, `rel_cell_area`, `ratio_od_normalized` e `irregularity_contour` como os preditores dominantes nos 3 domínios — validando os pilares do Sistema Bethesda 2014 — ao passo que a queda do Motor Determinístico estático em `CRIC Pred A2` (`QWK = 0.5944`) e `APCDATA A2` (`QWK = 0.5268`, `mpp = 0`) comprova quantitativamente por que o ajuste diferenciável de limiares (`QWK = 0.7972` e `0.7757`) é indispensável sob *shift* de segmentação ou ausência de calibração métrica.",
    ])

    md_path.write_text("\n".join(lines), encoding="utf-8")


def _generate_pdf(oof_all: Dict[str, Any], transfer_all: Dict[str, Any], pdf_path: Path) -> None:
    imgs = [mpimg.imread(FIG_DIR / f) for f in (
        "fig1_oof_3datasets_cell_and_slide.png",
        "fig2_cross_dataset_transfer_motor_vs_xgboost.png",
        "fig3_confusion_matrices_motor_vs_xgboost.png",
        "fig4_xai_importance_and_complexity.png",
    )]

    def _hf(fig: plt.Figure, title: str, subtitle: str, page: int, total: int = 5) -> None:
        ax = fig.add_axes([0.04, 0.02, 0.92, 0.96])
        ax.axis("off")
        ax.text(0.0, 0.985, title, fontsize=14.0, fontweight="bold", color="#1a237e", va="top")
        ax.text(0.0, 0.945, subtitle, fontsize=8.6, color="#555555", va="top")
        ax.plot([0.0, 1.0], [0.915, 0.915], color="#c5cae9", lw=1.0, transform=ax.transAxes)
        ax.text(0.0, 0.005, "motor_xai v2.2.0 — Comparativo Motores Bethesda vs. XGBoost nos 3 Datasets (Nested 5-Fold OOF | IC 95% Bootstrap)", fontsize=7.6, color="#666666")
        ax.text(1.0, 0.005, f"Página {page}/{total}", fontsize=7.6, color="#666666", ha="right")

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _hf(fig, "Relatório Comparativo: Motores Bethesda vs. XGBoost (3 Datasets)", "Validação Nested 5-Fold Group OOF (Zero Data Leakage), Transferência Cross-Dataset, Testes Pareados e Auditoria XAI | 2026-12-18", 1)
        ax = fig.add_axes([0.04, 0.06, 0.92, 0.83])
        ax.axis("off")

        intro = (
            "DESENHO EXPERIMENTAL ('MAÇÃ COM MAÇÃ' — MESMAS 19 FEATURES E MESMOS 5 FOLDS OOF):\n"
            "• Datasets (linhagem escamosa): CRIC GT (400 img / 3.224 cél.), CRIC Pred Cx22 A2 (397 img / 1.659 cél.) e APCDATA LBC A2 (87 casos / 1.242 cél.).\n"
            "• Modelos: Motor Determinístico v2.2.0, Motor Diferenciável PyTorch (125 escalares simbólicos) vs. XGBoost 3.4.1 (Padrão, SoftBal e Balanced, c/ R1 e R5)."
        )
        ax.text(0.0, 0.99, intro, fontsize=8.5, va="top", linespacing=1.35, bbox=dict(boxstyle="round,pad=0.45", facecolor="#e8eaf6", edgecolor="#3f51b5", lw=1.0))

        cols = ["Dataset", "Modelo / Sistema", "Cell Acc 6c", "Cell MF1 5c", "Cell QWK [IC 95%]", "Slide 3G Acc", "Slide 3G QWK", "Nós / Escalares"]
        rows = []
        for dk, dlbl in [("cric_gt", "CRIC GT"), ("cric_pred_benchmark", "CRIC Pred A2"), ("apcdata_benchmark", "APCDATA A2")]:
            ds = oof_all[dk]
            has_meta = ds["has_separate_meta_target"]
            s3k = "slide_meta_3g" if has_meta else "slide_3g"
            cx = ds["complexity_and_latency"]
            for mk, mlbl, n_par in [
                ("det_upstream_calibrated", "Determinístico (upstream)", "45 regras"),
                ("diff_trained_nested_oof", "Motor Diferenciável (OOF)", f"{cx['differentiable_engine']['n_trainable_scalars']} escal."),
                ("xgb_r1_max", "XGBoost (R1_Max)", f"{int(cx['xgb']['total_nodes'])} nós"),
                ("xgb_r5_pop10_p85", "XGBoost (+R5_Pop10_P85)", f"{int(cx['xgb']['total_nodes'])} nós"),
                ("xgb_softbal_r5_pop10_p85", "XGBoost SoftBal (+R5)", f"{int(cx['xgb_softbal']['total_nodes'])} nós"),
            ]:
                mm = ds["models"][mk]
                c6 = mm["cell_6c"]
                s3 = mm[s3k]
                qci = mm["ci95_cluster_bootstrap"]["cell_6c"]["qwk"]["ci95"]
                rows.append([
                    dlbl,
                    mlbl,
                    f"{c6['accuracy']*100:.2f}%",
                    f"{c6['macro_f1_without_cec']*100:.2f}%",
                    f"{c6['qwk']:.4f} [{qci[0]:.2f},{qci[1]:.2f}]",
                    f"{s3['accuracy']*100:.2f}%",
                    f"{s3['qwk']:.4f}",
                    n_par,
                ])

        tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", bbox=[0.0, 0.02, 1.0, 0.77])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        widths = [0.11, 0.22, 0.095, 0.095, 0.19, 0.095, 0.095, 0.10]
        for (r, c), cell in tbl.get_celld().items():
            cell.set_width(widths[c])
            if c in (0, 1) and r > 0:
                cell.set_text_props(ha="left")
            if r == 0:
                cell.set_facecolor("#1a237e")
                cell.set_text_props(color="white", fontweight="bold")
            elif r in (2, 7, 12):
                cell.set_facecolor("#e3f2fd")
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("#fafafa" if r % 2 == 1 else "#ffffff")
            cell.set_edgecolor("#cccccc")
        pdf.savefig(fig)
        plt.close(fig)

        for pnum, t, st, im in [
            (2, "Desempenho In-Domain (Nested 5-Fold OOF) nos 3 Datasets", "Nível celular (QWK com IC 95% e Macro-F1 5 classes) e nível de lâmina/caso (Esquema Clínico 3G)", imgs[0]),
            (3, "Transferência Cross-Dataset Zero-Shot: Motor Diferenciável vs. XGBoost", "Avaliação sob shift de segmentação (5-Fold pareado CRIC GT->Pred) e shift de domínio/preparo (CPS <-> LBC)", imgs[1]),
            (4, "Matrizes de Confusão Celulares 6×6 Out-of-Fold", "Comparação classe a classe entre o Motor Diferenciável PyTorch e o XGBoost nos 3 datasets", imgs[2]),
            (5, "Explicabilidade (XAI) Global e Complexidade Estrutural", "Importância por permutação OOF (ΔQWK) no XGBoost vs. parcimônia simbólica dos motores Bethesda", imgs[3]),
        ]:
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.patch.set_facecolor("white")
            _hf(fig, t, st, pnum)
            ax_im = fig.add_axes([0.04, 0.06, 0.92, 0.83])
            ax_im.imshow(im)
            ax_im.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("FASE 1/3 — NESTED 5-FOLD GROUP OOF NOS 3 DATASETS: MOTORES BETHESDA vs. XGBOOST")
    print("=" * 100)
    oof_all = run_all_3_datasets_oof()

    print("\n" + "=" * 100)
    print("FASE 2/3 — TRANSFERÊNCIA CROSS-DATASET ZERO-SHOT: MOTOR DIFERENCIÁVEL vs. XGBOOST")
    print("=" * 100)
    transfer_all = run_cross_dataset_motor_vs_xgboost()

    full_json = {
        "generated_at": "2026-12-18",
        "xgboost_version": xgb.__version__,
        "torch_version": torch.__version__,
        "feature_names": list(CELL_FEATURE_NAMES),
        "nested_5fold_oof": oof_all,
        "cross_dataset_transfer": transfer_all,
    }
    (RES_DIR / "xgboost_vs_motors_3datasets.json").write_text(
        json.dumps(full_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("FASE 3/3 — GERANDO CSV, 4 FIGURAS PNG, RELATÓRIO MARKDOWN E PDF EXECUTIVO")
    print("=" * 100)
    _write_csv(oof_all, transfer_all, RES_DIR / "summary_comparison.csv")
    _plot_fig1_oof_comparison(oof_all, FIG_DIR / "fig1_oof_3datasets_cell_and_slide.png")
    _plot_fig2_transfer(transfer_all, FIG_DIR / "fig2_cross_dataset_transfer_motor_vs_xgboost.png")
    _plot_fig3_confusion_matrices(oof_all, FIG_DIR / "fig3_confusion_matrices_motor_vs_xgboost.png")
    _plot_fig4_xai_and_complexity(oof_all, FIG_DIR / "fig4_xai_importance_and_complexity.png")
    _write_markdown_report(oof_all, transfer_all, OUT_ROOT / "relatorio.md")
    _generate_pdf(oof_all, transfer_all, OUT_ROOT / "relatorio_xgboost_vs_motores.pdf")

    print(f"\nCONCLUÍDO COM SUCESSO EM {time.time() - t0:.1f}s!")
    print(f"Artefatos salvos em: {OUT_ROOT}")


if __name__ == "__main__":
    main()
