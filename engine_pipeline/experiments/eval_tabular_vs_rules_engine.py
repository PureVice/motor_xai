"""
Experimento Comparativo Rigoroso: Classificadores Tabulares vs. Motor de Regras Determinístico Bethesda (Tarefa 5).

Execução (Windows PowerShell 5.1, dentro de engine_pipeline/):
    $env:PYTHONIOENCODING = "utf-8"
    python experiments/eval_tabular_vs_rules_engine.py

Cobertura do Script:
  1. Verificação transparente do ambiente Python e bibliotecas disponíveis/ausentes.
  2. Cenário A ("Maçã com Maçã"): 3.224 células / 400 lâminas CRIC com exatamente as 9 features
     do motor (cric_filtered_morphometry_cells.csv + cric_400_slides_summary.csv).
     - Validação cruzada 100% OOF com StratifiedGroupKFold(n_splits=5) agrupado por slide_id.
     - Comparação no nível celular contra engine_stage2_cell_class e engine_stage3_cell_class.
     - Agregação OOF no nível de lâmina (pior classe celular R1 e regras simples tipo R5)
       contra cric_gt_max_class e engine_predicted_class.
     - Testes estatísticos pareados: McNemar (acurácia pareada) + Bootstrap pareado por slide_id
       (B = 1.000 reamostragens) para IC 95% de ΔQWK, ΔMacro-F1 e ΔAccuracy.
  3. Cenário B ("Features Enriquecidas da Segmentação"): 3.233 núcleos / 400 imagens
     (segmentation_pipeline/resultados_testes/completo_mpp0228/nucleos.csv), mapeando
     "Normal" -> "NILM" e "Invasive Carcinoma" -> "CEC", usando as 17 features morfométricas
     com StratifiedGroupKFold(n_splits=5) agrupado por image.
  4. Comparação Sistemática de Explicabilidade (XAI):
     - Importância global OOF (permutation_importance em QWK e Macro-F1) vs regras explícitas.
     - Complexidade estrutural (nós/folhas/árvores/profundidade vs regras/limiares disparados).
     - Explicação local de 3 casos reais do CRIC no Cenário A (ambos acertam, ML acerta/Motor erra,
       Motor acerta/ML erra) com oclusão local + caminho DecisionTree vs ActivatedRuleTrace real.
     - Comparação qualitativa clínica e regulatória.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ENGINE_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = ENGINE_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine  # noqa: E402
from schemas.models import BoundingBox, CellInstance, SlideInputData  # noqa: E402

# Ordem clínica estrita para QWK e matrizes 6x6
CANONICAL_CLASSES: List[str] = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
CLASS_TO_IDX: Dict[str, int] = {c: idx for idx, c in enumerate(CANONICAL_CLASSES)}
IDX_LIST: List[int] = list(range(len(CANONICAL_CLASSES)))
K_CLASSES = len(CANONICAL_CLASSES)
_QWK_WEIGHTS = ((np.arange(K_CLASSES)[:, None] - np.arange(K_CLASSES)[None, :]) ** 2) / float((K_CLASSES - 1) ** 2)

SCENARIO_A_FEATURES: List[str] = [
    "area_nuclear",
    "area_cell",
    "ratio_area_normalized",
    "nc_ratio",
    "ratio_od_normalized",
    "solidity",
    "irregularity_contour",
    "has_perinuclear_halo",
    "num_nuclei",
]

SCENARIO_B_FEATURES: List[str] = [
    "cel_area",
    "nc_ratio",
    "cel_solidity",
    "cel_irregularity",
    "nuc_area",
    "nuc_perim",
    "nuc_solidity",
    "nuc_irregularity",
    "nuc_circularity",
    "axis_ratio",
    "od",
    "cv_od",
    "iod",
    "entropy",
    "halo",
    "is_orphan",
    "maturity",
]

MATURITY_ENCODING: Dict[str, int] = {
    "indefinido": -1,
    "basal": 0,
    "parabasal": 1,
    "intermediaria": 2,
    "superficial": 3,
}

CLINICAL_CUTOFFS: List[Tuple[str, int]] = [
    (">= ASC-US (Triagem)", 1),
    (">= LSIL (Lesão Intraep.)", 2),
    (">= ASC-H (Alto Grau)", 3),
    (">= HSIL (Lesão Franca)", 4),
]

RANDOM_STATE = 42
N_SPLITS = 5
BOOTSTRAP_RESAMPLES = 1000
PERM_REPEATS = 10


# ==============================================================================
# 1. VERIFICAÇÃO DE AMBIENTE E FÁBRICA DE MODELOS
# ==============================================================================


def check_environment() -> Dict[str, Optional[str]]:
    """Verifica versões disponíveis e documenta pacotes ausentes com transparência."""
    import scipy
    import sklearn

    versions: Dict[str, Optional[str]] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for pkg in ["xgboost", "lightgbm", "catboost", "shap"]:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[pkg] = None
    return versions


def get_model_specs(has_xgboost: bool) -> List[Dict[str, Any]]:
    """Retorna lista de especificações de classificadores tabulares determinísticos."""
    specs: List[Dict[str, Any]] = []

    if has_xgboost:
        import xgboost as xgb

        specs.append({
            "name": "XGBoost",
            "use_sample_weight": False,
            "factory": lambda: xgb.XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        })
        specs.append({
            "name": "XGBoost_Balanced",
            "use_sample_weight": True,
            "factory": lambda: xgb.XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        })

    specs.extend([
        {
            "name": "HistGB",
            "use_sample_weight": False,
            "factory": lambda: HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=6,
                learning_rate=0.08,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "name": "HistGB_Balanced",
            "use_sample_weight": True,
            "factory": lambda: HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=6,
                learning_rate=0.08,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "name": "GradientBoosting",
            "use_sample_weight": False,
            "factory": lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.08,
                    random_state=RANDOM_STATE,
                )),
            ]),
        },
        {
            "name": "RandomForest",
            "use_sample_weight": False,
            "factory": lambda: RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        },
        {
            "name": "RandomForest_Balanced",
            "use_sample_weight": False,
            "factory": lambda: RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        },
        {
            "name": "DecisionTree_d5",
            "use_sample_weight": False,
            "factory": lambda: DecisionTreeClassifier(
                max_depth=5,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "name": "DecisionTree_d5_Bal",
            "use_sample_weight": False,
            "factory": lambda: DecisionTreeClassifier(
                max_depth=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        },
    ])
    return specs


# ==============================================================================
# 2. MÉTRICAS CLÍNICAS E ESTATÍSTICAS
# ==============================================================================


def fast_cm_6x6(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Matriz de confusão 6x6 vetorizada equivalente a confusion_matrix(..., labels=0..5)."""
    return np.bincount(y_true * K_CLASSES + y_pred, minlength=K_CLASSES * K_CLASSES).reshape(K_CLASSES, K_CLASSES)


def fast_qwk_from_cm(cm: np.ndarray) -> float:
    """QWK exato na ordem clínica 0..5 a partir da matriz 6x6."""
    n = cm.sum()
    if n == 0:
        return 0.0
    row_t = cm.sum(axis=1)
    col_t = cm.sum(axis=0)
    expected = np.outer(row_t, col_t) / float(n)
    den = (_QWK_WEIGHTS * expected).sum()
    return float(1.0 - ((_QWK_WEIGHTS * cm).sum() / den)) if den > 0 else 1.0


def fast_macro_f1_from_cm(cm: np.ndarray) -> float:
    """Macro-F1 exato (zero_division=0) a partir da matriz 6x6."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    return float(f1s.mean())


def fast_acc_from_cm(cm: np.ndarray) -> float:
    """Acurácia exata a partir da matriz 6x6."""
    n = cm.sum()
    return float(np.diag(cm).sum() / n) if n > 0 else 0.0


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """QWK obrigatoriamente na ordem clínica CANONICAL_CLASSES (0..5)."""
    return float(
        cohen_kappa_score(
            y_true,
            y_pred,
            labels=IDX_LIST,
            weights="quadratic",
        )
    )


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    infer_ms_per_1k: Optional[float] = None,
) -> Dict[str, Any]:
    """Calcula métricas globais, por classe (P, R, F1) e 4 cortes clínicos."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=IDX_LIST, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=IDX_LIST, average="weighted", zero_division=0))
    qwk = compute_qwk(y_true, y_pred)

    roc_auc_ovr: Optional[float] = None
    if y_prob is not None:
        try:
            roc_auc_ovr = float(
                roc_auc_score(
                    y_true,
                    y_prob,
                    multi_class="ovr",
                    average="macro",
                    labels=IDX_LIST,
                )
            )
        except ValueError:
            roc_auc_ovr = None

    cm = confusion_matrix(y_true, y_pred, labels=IDX_LIST)
    prec, rec, f1_cls, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=IDX_LIST, zero_division=0
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for idx, cname in enumerate(CANONICAL_CLASSES):
        per_class[cname] = {
            "support": int(supp[idx]),
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_cls[idx]),
        }

    cutoffs: Dict[str, Dict[str, float]] = {}
    for label, thr in CLINICAL_CUTOFFS:
        yt_bin = y_true >= thr
        yp_bin = y_pred >= thr
        tp = int(np.sum(yt_bin & yp_bin))
        tn = int(np.sum((~yt_bin) & (~yp_bin)))
        fp = int(np.sum((~yt_bin) & yp_bin))
        fn = int(np.sum(yt_bin & (~yp_bin)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        cutoffs[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
        }

    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "qwk": qwk,
        "roc_auc_ovr_macro": roc_auc_ovr,
        "infer_ms_per_1k": infer_ms_per_1k,
        "confusion_matrix": cm,
        "per_class": per_class,
        "cutoffs": cutoffs,
    }


def align_proba_columns(raw_prob: np.ndarray, model_classes: np.ndarray) -> np.ndarray:
    """Alinha probabilidades preditas à ordem canônica 0..5."""
    aligned = np.zeros((raw_prob.shape[0], K_CLASSES), dtype=float)
    for col_idx, cls_val in enumerate(model_classes):
        c_int = int(cls_val)
        if 0 <= c_int < K_CLASSES:
            aligned[:, c_int] = raw_prob[:, col_idx]
    return aligned


# ==============================================================================
# 3. EXTRAÇÃO DE COMPLEXIDADE ESTRUTURAL E PERMUTAÇÃO OOF EM LOTE
# ==============================================================================


def extract_tree_complexity(estimator: Any, model_name: str) -> Dict[str, float]:
    """Extrai número de árvores, nós, folhas e profundidade máxima sem iteração lenta."""
    clf = estimator.named_steps["clf"] if isinstance(estimator, Pipeline) else estimator

    if model_name.startswith("DecisionTree"):
        t = clf.tree_
        return {
            "n_trees": 1.0,
            "total_nodes": float(t.node_count),
            "total_leaves": float(t.n_leaves),
            "max_depth": float(t.max_depth),
        }

    if model_name.startswith("RandomForest"):
        nodes = sum(est.tree_.node_count for est in clf.estimators_)
        leaves = sum(est.tree_.n_leaves for est in clf.estimators_)
        max_d = max(est.tree_.max_depth for est in clf.estimators_)
        return {
            "n_trees": float(len(clf.estimators_)),
            "total_nodes": float(nodes),
            "total_leaves": float(leaves),
            "max_depth": float(max_d),
        }

    if model_name == "GradientBoosting":
        ests = clf.estimators_.ravel()
        nodes = sum(est.tree_.node_count for est in ests)
        leaves = sum(est.tree_.n_leaves for est in ests)
        max_d = max(est.tree_.max_depth for est in ests)
        return {
            "n_trees": float(len(ests)),
            "total_nodes": float(nodes),
            "total_leaves": float(leaves),
            "max_depth": float(max_d),
        }

    if model_name.startswith("HistGB"):
        n_trees = 0
        nodes = 0
        leaves = 0
        max_d = 0
        for iter_preds in clf._predictors:
            for pred in iter_preds:
                n_trees += 1
                nd = pred.nodes
                nodes += int(len(nd))
                leaves += int(nd["is_leaf"].sum())
                max_d = max(max_d, int(nd["depth"].max()))
        return {
            "n_trees": float(n_trees),
            "total_nodes": float(nodes),
            "total_leaves": float(leaves),
            "max_depth": float(max_d),
        }

    if model_name.startswith("XGBoost"):
        df_t = clf.get_booster().trees_to_dataframe()
        n_trees = int(df_t["Tree"].nunique())
        total_nodes = int(len(df_t))
        total_leaves = int((df_t["Feature"] == "Leaf").sum())
        ids = df_t["ID"].to_numpy()
        yes = df_t["Yes"].to_numpy()
        no = df_t["No"].to_numpy()
        depths_map: Dict[str, int] = {}
        max_depth = 0
        for i in range(total_nodes):
            nid = ids[i]
            d = depths_map.get(nid, 0)
            if d > max_depth:
                max_depth = d
            y_child = yes[i]
            n_child = no[i]
            if isinstance(y_child, str):
                depths_map[y_child] = d + 1
            if isinstance(n_child, str):
                depths_map[n_child] = d + 1
        return {
            "n_trees": float(n_trees),
            "total_nodes": float(total_nodes),
            "total_leaves": float(total_leaves),
            "max_depth": float(max_depth),
        }

    return {"n_trees": 0.0, "total_nodes": 0.0, "total_leaves": 0.0, "max_depth": 0.0}


def compute_batched_permutation_importance(
    clf: Any,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_repeats: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula permutation importance OOF para QWK e Macro-F1 em uma única chamada em lote
    de predict(), reduzindo overhead de FFI/OpenMP sem alterar o algoritmo matemático.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X_te.shape

    base_pred = clf.predict(X_te)
    base_cm = fast_cm_6x6(y_te, base_pred)
    base_qwk = fast_qwk_from_cm(base_cm)
    base_f1 = fast_macro_f1_from_cm(base_cm)

    batches = np.empty((n_features * n_repeats * n_samples, n_features), dtype=X_te.dtype)
    cursor = 0
    for f_idx in range(n_features):
        for _ in range(n_repeats):
            block = X_te.copy()
            block[:, f_idx] = rng.permutation(block[:, f_idx])
            batches[cursor : cursor + n_samples] = block
            cursor += n_samples

    batch_preds = clf.predict(batches)

    qwk_drops = np.empty((n_features, n_repeats), dtype=float)
    f1_drops = np.empty((n_features, n_repeats), dtype=float)
    cursor = 0
    for f_idx in range(n_features):
        for rep in range(n_repeats):
            yp_r = batch_preds[cursor : cursor + n_samples]
            cursor += n_samples
            cm_r = fast_cm_6x6(y_te, yp_r)
            qwk_drops[f_idx, rep] = base_qwk - fast_qwk_from_cm(cm_r)
            f1_drops[f_idx, rep] = base_f1 - fast_macro_f1_from_cm(cm_r)

    return qwk_drops.mean(axis=1), f1_drops.mean(axis=1)


# ==============================================================================
# 4. PIPELINE DE VALIDAÇÃO CRUZADA 100% OOF (ZERO DATA LEAKAGE)
# ==============================================================================


def run_oof_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: List[str],
    model_specs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Executa StratifiedGroupKFold(n_splits=5) gerando predições 100% OOF,
    tempos de inferência, importâncias de permutação OOF e complexidade estrutural.
    """
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(sgkf.split(X, y, groups))

    # Verificações formais de Zero Data Leakage e integridade dos folds
    all_test_idx: List[int] = []
    for fold_id, (tr_idx, te_idx) in enumerate(splits):
        overlap = set(groups[tr_idx]) & set(groups[te_idx])
        assert len(overlap) == 0, f"Vazamento de grupo detectado no fold {fold_id}: {overlap}"
        assert len(np.unique(y[tr_idx])) == K_CLASSES, f"Fold {fold_id} treino sem todas as classes"
        assert len(np.unique(y[te_idx])) == K_CLASSES, f"Fold {fold_id} teste sem todas as classes"
        all_test_idx.extend(te_idx.tolist())
    assert len(all_test_idx) == len(y) and len(set(all_test_idx)) == len(y), "OOF incompleto ou duplicado"

    fold_of_sample = np.empty(len(y), dtype=int)
    for fold_id, (_, te_idx) in enumerate(splits):
        fold_of_sample[te_idx] = fold_id

    results: Dict[str, Any] = {}
    for spec in model_specs:
        mname = spec["name"]
        oof_pred = np.empty(len(y), dtype=int)
        oof_prob = np.empty((len(y), K_CLASSES), dtype=float)
        total_infer_sec = 0.0
        total_fit_sec = 0.0

        fold_estimators: List[Any] = []
        fold_train_medians: List[np.ndarray] = []
        pi_qwk_folds: List[np.ndarray] = []
        pi_f1_folds: List[np.ndarray] = []
        struct_folds: List[Dict[str, float]] = []

        for fold_id, (tr_idx, te_idx) in enumerate(splits):
            clf = spec["factory"]()
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]

            t_fit0 = time.perf_counter()
            if spec["use_sample_weight"]:
                sw = compute_sample_weight("balanced", y_tr)
                clf.fit(X_tr, y_tr, sample_weight=sw)
            else:
                clf.fit(X_tr, y_tr)
            total_fit_sec += time.perf_counter() - t_fit0

            if fold_id == 0:
                _ = clf.predict_proba(X_te[: min(16, len(X_te))])

            t_inf0 = time.perf_counter()
            raw_prob = clf.predict_proba(X_te)
            total_infer_sec += time.perf_counter() - t_inf0

            classes_attr = clf.named_steps["clf"].classes_ if isinstance(clf, Pipeline) else clf.classes_
            aligned_prob = align_proba_columns(raw_prob, classes_attr)
            oof_prob[te_idx] = aligned_prob
            oof_pred[te_idx] = np.argmax(aligned_prob, axis=1)

            qwk_imp, f1_imp = compute_batched_permutation_importance(
                clf, X_te, y_te, n_repeats=PERM_REPEATS, seed=RANDOM_STATE + fold_id
            )
            pi_qwk_folds.append(qwk_imp)
            pi_f1_folds.append(f1_imp)

            struct_folds.append(extract_tree_complexity(clf, mname))
            fold_estimators.append(clf)
            fold_train_medians.append(np.nanmedian(X_tr, axis=0))

        infer_ms_per_1k = (total_infer_sec / len(y)) * 1000.0 * 1000.0
        metrics = compute_all_metrics(y, oof_pred, oof_prob, infer_ms_per_1k=infer_ms_per_1k)

        pi_qwk_mat = np.vstack(pi_qwk_folds)
        pi_f1_mat = np.vstack(pi_f1_folds)
        struct_avg = {
            k: float(np.mean([sf[k] for sf in struct_folds]))
            for k in struct_folds[0].keys()
        }

        results[mname] = {
            "metrics": metrics,
            "oof_pred": oof_pred,
            "oof_prob": oof_prob,
            "fit_sec_total": total_fit_sec,
            "infer_ms_per_1k": infer_ms_per_1k,
            "perm_imp_qwk_mean": np.mean(pi_qwk_mat, axis=0),
            "perm_imp_qwk_std": np.std(pi_qwk_mat, axis=0),
            "perm_imp_f1_mean": np.mean(pi_f1_mat, axis=0),
            "perm_imp_f1_std": np.std(pi_f1_mat, axis=0),
            "structure": struct_avg,
            "fold_estimators": fold_estimators,
            "fold_train_medians": fold_train_medians,
            "fold_of_sample": fold_of_sample,
            "feature_names": feature_names,
        }

    return {"splits": splits, "fold_of_sample": fold_of_sample, "models": results}


# ==============================================================================
# 5. AGREGAÇÃO POR LÂMINA (CENÁRIO A) E TESTES ESTATÍSTICOS PAREADOS
# ==============================================================================


def aggregate_oof_slides(
    slide_ids_cells: np.ndarray,
    slide_ids_ordered: List[str],
    cell_pred: np.ndarray,
    cell_prob: np.ndarray,
    rule_mode: str,
) -> np.ndarray:
    """
    Agrega predições celulares OOF por slide_id:
      - 'R1_max': pior classe celular ordinal (NILM < ASC-US < LSIL < ASC-H < HSIL < CEC)
      - 'R5_pop10': se max == HSIL(4) e count(HSIL) < 10, rebaixa para ASC-H(3)
      - 'R5_pop10_prob85': se max == HSIL(4), confirma HSIL se count(HSIL) >= 10 ou max P(HSIL) >= 0.85,
                           caso contrário rebaixa para ASC-H(3)
    """
    hsil_idx = CLASS_TO_IDX["HSIL"]
    asch_idx = CLASS_TO_IDX["ASC-H"]

    by_slide: Dict[str, List[int]] = {}
    for idx, sid in enumerate(slide_ids_cells):
        by_slide.setdefault(str(sid), []).append(idx)

    preds: List[int] = []
    for sid in slide_ids_ordered:
        idxs = by_slide[sid]
        c_preds = cell_pred[idxs]
        max_cls = int(np.max(c_preds))

        if rule_mode == "R1_max":
            preds.append(max_cls)
        elif rule_mode == "R5_pop10":
            if max_cls == hsil_idx:
                n_hsil = int(np.sum(c_preds == hsil_idx))
                preds.append(hsil_idx if n_hsil >= 10 else asch_idx)
            else:
                preds.append(max_cls)
        elif rule_mode == "R5_pop10_prob85":
            if max_cls == hsil_idx:
                n_hsil = int(np.sum(c_preds == hsil_idx))
                max_p_hsil = float(np.max(cell_prob[idxs, hsil_idx]))
                preds.append(hsil_idx if (n_hsil >= 10 or max_p_hsil >= 0.85) else asch_idx)
            else:
                preds.append(max_cls)
        else:
            raise ValueError(f"Modo desconhecido: {rule_mode}")

    return np.array(preds, dtype=int)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Teste de McNemar para acurácia pareada (A vs B)."""
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    n11 = int(np.sum(ok_a & ok_b))
    n10 = int(np.sum(ok_a & (~ok_b)))  # A acerta, B erra
    n01 = int(np.sum((~ok_a) & ok_b))  # B acerta, A erra
    n00 = int(np.sum((~ok_a) & (~ok_b)))

    discordant = n10 + n01
    if discordant == 0:
        return {
            "n11": n11, "n10": n10, "n01": n01, "n00": n00,
            "chi2_edwards": 0.0, "p_value": 1.0, "method": "no_discordant_pairs",
        }

    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / discordant if abs(n10 - n01) >= 1 else 0.0
    p_exact = float(binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "chi2_edwards": float(chi2),
        "p_value": p_exact,
        "method": "exact_binomial_twosided",
    }


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    pred_ml: np.ndarray,
    pred_eng: np.ndarray,
    group_ids: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Bootstrap pareado por slide_id (1.000 reamostragens de cluster com reposição).
    Calcula Δ = ML - Motor para QWK, Macro-F1 e Accuracy, com IC 95% percentil.
    """
    unique_groups = np.unique(group_ids)
    n_groups = len(unique_groups)

    # Pré-computa matrizes de confusão 6x6 por grupo para bootstrap O(B * n_groups) ultrarrápido e exato
    cm_ml_per_g = np.zeros((n_groups, K_CLASSES, K_CLASSES), dtype=np.int64)
    cm_eng_per_g = np.zeros((n_groups, K_CLASSES, K_CLASSES), dtype=np.int64)
    for g_idx, g_val in enumerate(unique_groups):
        mask = group_ids == g_val
        cm_ml_per_g[g_idx] = fast_cm_6x6(y_true[mask], pred_ml[mask])
        cm_eng_per_g[g_idx] = fast_cm_6x6(y_true[mask], pred_eng[mask])

    cm_ml_obs = cm_ml_per_g.sum(axis=0)
    cm_eng_obs = cm_eng_per_g.sum(axis=0)
    obs_dqwk = fast_qwk_from_cm(cm_ml_obs) - fast_qwk_from_cm(cm_eng_obs)
    obs_df1 = fast_macro_f1_from_cm(cm_ml_obs) - fast_macro_f1_from_cm(cm_eng_obs)
    obs_dacc = fast_acc_from_cm(cm_ml_obs) - fast_acc_from_cm(cm_eng_obs)

    rng = np.random.default_rng(seed)
    dqwk_boot = np.empty(n_resamples, dtype=float)
    df1_boot = np.empty(n_resamples, dtype=float)
    dacc_boot = np.empty(n_resamples, dtype=float)

    for b in range(n_resamples):
        counts = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
        cm_ml_b = np.tensordot(counts, cm_ml_per_g, axes=(0, 0))
        cm_eng_b = np.tensordot(counts, cm_eng_per_g, axes=(0, 0))

        dqwk_boot[b] = fast_qwk_from_cm(cm_ml_b) - fast_qwk_from_cm(cm_eng_b)
        df1_boot[b] = fast_macro_f1_from_cm(cm_ml_b) - fast_macro_f1_from_cm(cm_eng_b)
        dacc_boot[b] = fast_acc_from_cm(cm_ml_b) - fast_acc_from_cm(cm_eng_b)

    def _summarize(obs: float, arr: np.ndarray) -> Dict[str, float]:
        ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
        p_two = 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))
        return {
            "observed": float(obs),
            "boot_mean": float(np.mean(arr)),
            "ci95_low": float(ci_lo),
            "ci95_high": float(ci_hi),
            "p_two_sided": min(1.0, p_two),
        }

    return {
        "n_groups": n_groups,
        "n_resamples": n_resamples,
        "delta_qwk": _summarize(obs_dqwk, dqwk_boot),
        "delta_macro_f1": _summarize(obs_df1, df1_boot),
        "delta_accuracy": _summarize(obs_dacc, dacc_boot),
    }


# ==============================================================================
# 6. EXECUÇÃO DO MOTOR DE REGRAS (LATÊNCIA, COMPLEXIDADE E RASTROS REAIS)
# ==============================================================================


def build_slides_from_cric_csv(df_cells: pd.DataFrame) -> Dict[str, SlideInputData]:
    """Reconstrói os 400 objetos SlideInputData a partir das 9 features do Cenário A."""
    slides: Dict[str, SlideInputData] = {}
    for slide_id, grp in df_cells.groupby("slide_id", sort=False):
        cells: List[CellInstance] = []
        for _, row in grp.iterrows():
            is_orphan = pd.isna(row["area_cell"])
            an = float(row["area_nuclear"])
            ac = None if is_orphan else float(row["area_cell"])
            nc = None if is_orphan else float(row["nc_ratio"])
            sol = float(row["solidity"])
            od_approx = float(row["ratio_od_normalized"]) * 0.49
            cells.append(
                CellInstance(
                    instance_id=str(row["instance_id"]),
                    patch_id=str(slide_id),
                    bbox=BoundingBox(
                        ymin=float(row["bbox_ymin"]),
                        xmin=float(row["bbox_xmin"]),
                        ymax=float(row["bbox_ymax"]),
                        xmax=float(row["bbox_xmax"]),
                    ),
                    area_nuclear=an,
                    area_cell=ac,
                    nc_ratio=nc,
                    solidity=sol,
                    irregularity_contour=float(row["irregularity_contour"]),
                    optical_density_mean=od_approx,
                    chromatin_entropy=3.35,
                    has_perinuclear_halo=bool(row["has_perinuclear_halo"]),
                    num_nuclei=int(row["num_nuclei"]),
                )
            )
        slides[str(slide_id)] = SlideInputData(
            slide_id=str(slide_id),
            cells=cells,
            squamous_cellularity_count=8000,
        )
    return slides


def extract_rebuilt_cell_preds(
    engine: BethesdaDeterministicRuleEngine,
    slide: SlideInputData,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Extrai predições individuais de Estágio 2 e Estágio 3 de uma lâmina reconstruída."""
    data = slide.model_copy(deep=True) if hasattr(slide, "model_copy") else slide.copy(deep=True)
    traces = []
    th, is_rej, _ = engine._stage_0_preanalytic_gate(data, traces)
    if is_rej:
        empty = {c.instance_id: "NILM" for c in data.cells}
        return empty, dict(empty)
    engine._stage_1_internal_calibration(data, th, traces)
    sq, _ = engine._stage_2_morphometry_evaluation(data, th, traces)
    conf, _ = engine._stage_3_uncertainty_and_differential(data, sq, traces)
    conf_vals = {c.value if hasattr(c, "value") else str(c) for c in conf}
    hsil_conf = "HSIL" in conf_vals

    s2 = {c.instance_id: "NILM" for c in data.cells}
    s3 = {c.instance_id: "NILM" for c in data.cells}
    for item in sq:
        cid = item["cell"].instance_id
        cat = item["category"].value if hasattr(item["category"], "value") else str(item["category"])
        if cat == "CANDIDATA_ALTO_GRAU":
            s2[cid] = "HSIL"
            s3[cid] = "HSIL" if hsil_conf else "ASC-H"
        elif cat == "CANDIDATA_ASC_H":
            s2[cid] = "ASC-H"
            s3[cid] = "ASC-H"
        elif cat == "LSIL":
            s2[cid] = "LSIL"
            s3[cid] = "LSIL" if "LSIL" in conf_vals else "ASC-US"
        else:
            s2[cid] = "HSIL" if cat == "HSIL com características suspeitas de invasão" else cat
            s3[cid] = s2[cid]
    return s2, s3


def count_yaml_leaf_params(obj: Any) -> int:
    """Conta folhas escalares no arquivo config/thresholds.yaml."""
    if isinstance(obj, dict):
        return sum(count_yaml_leaf_params(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_yaml_leaf_params(v) for v in obj)
    return 1


def benchmark_and_profile_rules_engine(df_cells: pd.DataFrame) -> Dict[str, Any]:
    """
    Executa BethesdaDeterministicRuleEngine.evaluate_slide() nas 400 lâminas CRIC reconstruídas
    e nos JSONs mockados reais, coletando latência, complexidade de regras e consistência.
    """
    config_path = ENGINE_DIR / "config" / "thresholds.yaml"
    rules_py_path = ENGINE_DIR / "engine" / "rules_engine.py"
    engine = BethesdaDeterministicRuleEngine(config_path)

    rules_src = rules_py_path.read_text(encoding="utf-8")
    declared_rule_ids = sorted(set(re.findall(r'rule_id\s*=\s*"([^"]+)"', rules_src)))
    with open(config_path, "r", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)
    yaml_threshold_leaves = count_yaml_leaf_params(yaml_cfg.get("calibrated_thresholds", {})) + count_yaml_leaf_params(
        yaml_cfg.get("bethesda_universal_constants", {})
    )

    rebuilt_slides = build_slides_from_cric_csv(df_cells)
    slide_list = list(rebuilt_slides.values())
    total_cells = sum(len(s.cells) for s in slide_list)

    _ = engine.evaluate_slide(
        slide_list[0].model_copy(deep=True) if hasattr(slide_list[0], "model_copy") else slide_list[0].copy(deep=True)
    )

    pass_times: List[float] = []
    rules_per_slide: List[int] = []
    instance_rules_per_slide: List[int] = []
    stage_counts: Dict[int, int] = {s: 0 for s in range(7)}
    rebuilt_s2_map: Dict[str, str] = {}
    rebuilt_s3_map: Dict[str, str] = {}

    for rep in range(3):
        copies = [
            s.model_copy(deep=True) if hasattr(s, "model_copy") else s.copy(deep=True)
            for s in slide_list
        ]
        t0 = time.perf_counter()
        reports = [engine.evaluate_slide(c) for c in copies]
        dt = time.perf_counter() - t0
        pass_times.append(dt)

        if rep == 0:
            for rpt in reports:
                rules_per_slide.append(rpt.audit_log.rules_fired_count)
                inst_cnt = sum(1 for tr in rpt.audit_log.rules_fired if tr.target_level == "INSTANCE")
                instance_rules_per_slide.append(inst_cnt)
                for tr in rpt.audit_log.rules_fired:
                    stage_counts[tr.stage] = stage_counts.get(tr.stage, 0) + 1
            for s in slide_list:
                s2_p, s3_p = extract_rebuilt_cell_preds(engine, s)
                rebuilt_s2_map.update(s2_p)
                rebuilt_s3_map.update(s3_p)

    median_sec = float(np.median(pass_times))
    ms_per_1k_cells_cric = (median_sec / total_cells) * 1000.0 * 1000.0
    ms_per_slide_cric = (median_sec / len(slide_list)) * 1000.0

    mock_dir = ENGINE_DIR / "data" / "mocked_jsons"
    mock_files = sorted(mock_dir.glob("*.json")) if mock_dir.exists() else []
    mock_bench: Optional[Dict[str, Any]] = None
    if mock_files:
        raw_mocks = [json.loads(p.read_text(encoding="utf-8")) for p in mock_files]
        mock_cells_total = sum(len(m.get("cells", [])) for m in raw_mocks)
        _ = engine.evaluate_slide(raw_mocks[0])
        mock_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            for rm in raw_mocks:
                _ = engine.evaluate_slide(rm)
            mock_times.append(time.perf_counter() - t0)
        med_mock_sec = float(np.median(mock_times))
        mock_bench = {
            "n_slides": len(raw_mocks),
            "n_cells": mock_cells_total,
            "ms_per_slide": (med_mock_sec / len(raw_mocks)) * 1000.0,
            "ms_per_1k_cells": (med_mock_sec / max(1, mock_cells_total)) * 1000.0 * 1000.0,
        }

    s2_match = sum(
        1 for _, r in df_cells.iterrows() if rebuilt_s2_map.get(str(r["instance_id"])) == r["engine_stage2_cell_class"]
    )
    s3_match = sum(
        1 for _, r in df_cells.iterrows() if rebuilt_s3_map.get(str(r["instance_id"])) == r["engine_stage3_cell_class"]
    )

    return {
        "engine": engine,
        "rebuilt_slides": rebuilt_slides,
        "rebuilt_s2_map": rebuilt_s2_map,
        "rebuilt_s3_map": rebuilt_s3_map,
        "rebuilt_s2_agreement": s2_match / len(df_cells),
        "rebuilt_s3_agreement": s3_match / len(df_cells),
        "declared_rule_ids_count": len(declared_rule_ids),
        "yaml_threshold_leaves": yaml_threshold_leaves,
        "cric_rebuilt_ms_per_slide": ms_per_slide_cric,
        "cric_rebuilt_ms_per_1k_cells": ms_per_1k_cells_cric,
        "avg_rules_per_slide": float(np.mean(rules_per_slide)),
        "avg_instance_rules_per_slide": float(np.mean(instance_rules_per_slide)),
        "avg_instance_rules_per_cell": float(np.sum(instance_rules_per_slide) / total_cells),
        "stage_counts_400_slides": stage_counts,
        "mock_bench": mock_bench,
    }


# ==============================================================================
# 7. EXPLICABILIDADE LOCAL (3 CASOS REAIS DO CRIC NO CENÁRIO A)
# ==============================================================================


def describe_decision_tree_path(
    dt_clf: DecisionTreeClassifier,
    x_row: np.ndarray,
    feature_names: List[str],
) -> List[str]:
    """Extrai os predicados exatos percorridos pela DecisionTree para uma célula."""
    t = dt_clf.tree_
    node_indicator = dt_clf.decision_path(x_row.reshape(1, -1))
    node_index = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
    steps: List[str] = []
    for nid in node_index:
        if t.feature[nid] >= 0:
            fname = feature_names[int(t.feature[nid])]
            thr = float(t.threshold[nid])
            val = float(x_row[int(t.feature[nid])])
            op = "<=" if (not math.isnan(val) and val <= thr) else ">"
            steps.append(f"{fname}={val:.4g} {op} {thr:.4g}")
        else:
            vals = t.value[nid][0]
            leaf_cls = CANONICAL_CLASSES[int(np.argmax(vals))]
            steps.append(f"Folha -> {leaf_cls} (dist={[int(round(v)) if v >= 1 else round(float(v), 3) for v in vals]})")
    return steps


def explain_local_cases(
    df_cells: pd.DataFrame,
    X: np.ndarray,
    y_true: np.ndarray,
    y_eng_s3: np.ndarray,
    feature_names: List[str],
    champ_name: str,
    champ_res: Dict[str, Any],
    dt_res: Dict[str, Any],
    engine_profile: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Seleciona e detalha 3 casos reais do CRIC (Ambos acertam, ML acerta/Motor erra, Motor acerta/ML erra)."""
    y_ml = champ_res["oof_pred"]
    p_ml = champ_res["oof_prob"]
    rebuilt_s2 = engine_profile["rebuilt_s2_map"]
    rebuilt_s3 = engine_profile["rebuilt_s3_map"]

    consistent_mask = np.array([
        (rebuilt_s2.get(str(r["instance_id"])) == r["engine_stage2_cell_class"])
        and (rebuilt_s3.get(str(r["instance_id"])) == r["engine_stage3_cell_class"])
        for _, r in df_cells.iterrows()
    ])

    ml_ok = y_ml == y_true
    eng_ok = y_eng_s3 == y_true

    # Caso 1: Ambos acertam (preferir lesão >= LSIL)
    c1_mask = consistent_mask & ml_ok & eng_ok & (y_true >= CLASS_TO_IDX["LSIL"])
    if not np.any(c1_mask):
        c1_mask = consistent_mask & ml_ok & eng_ok
    c1_idxs = np.where(c1_mask)[0]
    c1_idx = int(c1_idxs[np.argmax([p_ml[i, y_true[i]] for i in c1_idxs])])

    # Caso 2: ML acerta e Motor erra (preferir caso em que Motor disparou categoria positiva incorreta para mostrar ActivatedRuleTrace)
    c2_mask_trace = consistent_mask & ml_ok & (~eng_ok) & (y_eng_s3 >= CLASS_TO_IDX["ASC-US"])
    c2_mask = c2_mask_trace if np.any(c2_mask_trace) else (consistent_mask & ml_ok & (~eng_ok))
    c2_idxs = np.where(c2_mask)[0]
    c2_idx = int(c2_idxs[np.argmax([p_ml[i, y_true[i]] + 0.1 * abs(int(y_true[i]) - int(y_eng_s3[i])) for i in c2_idxs])])

    # Caso 3: Motor acerta e ML erra (preferir lesão positiva para mostrar ActivatedRuleTrace INSTANCE)
    c3_mask_trace = consistent_mask & (~ml_ok) & eng_ok & (y_true >= CLASS_TO_IDX["ASC-US"])
    c3_mask = c3_mask_trace if np.any(c3_mask_trace) else (consistent_mask & (~ml_ok) & eng_ok)
    c3_idxs = np.where(c3_mask)[0]
    c3_idx = int(c3_idxs[np.argmax([p_ml[i, y_ml[i]] + 0.1 * abs(int(y_true[i]) - int(y_ml[i])) for i in c3_idxs])])

    selected = [
        ("CASO 1 — AMBOS ACERTAM (ML OOF == GT == Motor Estágio 3)", c1_idx),
        ("CASO 2 — ML ACERTA E MOTOR ERRA (ML OOF == GT != Motor Estágio 3)", c2_idx),
        ("CASO 3 — MOTOR ACERTA E ML ERRA (Motor Estágio 3 == GT != ML OOF)", c3_idx),
    ]

    engine: BethesdaDeterministicRuleEngine = engine_profile["engine"]
    rebuilt_slides: Dict[str, SlideInputData] = engine_profile["rebuilt_slides"]

    local_explanations: List[Dict[str, Any]] = []
    for title, idx in selected:
        row = df_cells.iloc[idx]
        slide_id = str(row["slide_id"])
        inst_id = str(row["instance_id"])
        fold_id = int(champ_res["fold_of_sample"][idx])

        clf_oof = champ_res["fold_estimators"][fold_id]
        medians = champ_res["fold_train_medians"][fold_id]
        x_row = X[idx].copy()

        pred_cls_idx = int(y_ml[idx])
        gt_cls_idx = int(y_true[idx])
        eng_s2_str = str(row["engine_stage2_cell_class"])
        eng_s3_str = str(row["engine_stage3_cell_class"])

        base_probs = p_ml[idx]
        occlusions: List[Tuple[str, float, float]] = []
        for f_i, fname in enumerate(feature_names):
            x_pert = x_row.copy()
            x_pert[f_i] = medians[f_i]
            p_pert = align_proba_columns(
                clf_oof.predict_proba(x_pert.reshape(1, -1)),
                clf_oof.named_steps["clf"].classes_ if isinstance(clf_oof, Pipeline) else clf_oof.classes_,
            )[0]
            delta_pred = float(base_probs[pred_cls_idx] - p_pert[pred_cls_idx])
            delta_gt = float(base_probs[gt_cls_idx] - p_pert[gt_cls_idx])
            occlusions.append((fname, delta_pred, delta_gt))
        occlusions.sort(key=lambda t: abs(t[1]), reverse=True)

        dt_clf = dt_res["fold_estimators"][fold_id]
        dt_pred_idx = int(dt_res["oof_pred"][idx])
        dt_path = describe_decision_tree_path(dt_clf, x_row, feature_names)

        slide_obj = rebuilt_slides[slide_id]
        slide_copy = slide_obj.model_copy(deep=True) if hasattr(slide_obj, "model_copy") else slide_obj.copy(deep=True)
        report = engine.evaluate_slide(slide_copy)
        inst_traces = [tr for tr in report.audit_log.rules_fired if tr.target_id == inst_id]
        slide_traces = [
            tr for tr in report.audit_log.rules_fired
            if tr.target_level == "SLIDE" and tr.stage in (1, 3, 4)
        ]

        local_explanations.append({
            "title": title,
            "slide_id": slide_id,
            "instance_id": inst_id,
            "cric_image_id": int(row["cric_image_id"]),
            "cric_cell_id": int(row["cric_cell_id"]),
            "features": {fname: (None if pd.isna(row[fname]) else row[fname]) for fname in feature_names},
            "gt": CANONICAL_CLASSES[gt_cls_idx],
            "champ_name": champ_name,
            "ml_pred": CANONICAL_CLASSES[pred_cls_idx],
            "ml_probs": {CANONICAL_CLASSES[k]: float(base_probs[k]) for k in IDX_LIST},
            "occlusions": occlusions,
            "dt_pred": CANONICAL_CLASSES[dt_pred_idx],
            "dt_path": dt_path,
            "engine_s2": eng_s2_str,
            "engine_s3": eng_s3_str,
            "engine_slide_pred": report.interpretation.bethesda_categories,
            "calibration": report.audit_log.calibration,
            "inst_traces": inst_traces,
            "slide_traces": slide_traces,
        })

    return local_explanations


# ==============================================================================
# 8. FORMATAÇÃO E IMPRESSÃO DO RELATÓRIO CIENTÍFICO
# ==============================================================================


def print_header(title: str) -> None:
    print("\n" + "=" * 112, flush=True)
    print(f"  {title}", flush=True)
    print("=" * 112, flush=True)


def print_global_comparison_table(rows: List[Tuple[str, Dict[str, Any]]]) -> None:
    hdr = (
        f"  {'Modelo / Sistema':<28} | {'Acc':>6} | {'BalAcc':>6} | {'Mac-F1':>6} | "
        f"{'Wgt-F1':>6} | {'QWK':>6} | {'AUC-OvR':>7} | {'ms/1k cél':>10}"
    )
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows:
        auc_str = f"{m['roc_auc_ovr_macro']:.4f}" if m.get("roc_auc_ovr_macro") is not None else "   N/A "
        ms_val = m.get("infer_ms_per_1k")
        ms_str = f"{ms_val:>10.2f}" if ms_val is not None else "       N/A"
        print(
            f"  {name:<28} | {m['accuracy']*100:>5.2f}% | {m['balanced_accuracy']*100:>5.2f}% | "
            f"{m['macro_f1']*100:>5.2f}% | {m['weighted_f1']*100:>5.2f}% | {m['qwk']:>6.4f} | "
            f"{auc_str:>7} | {ms_str}"
        )
    print("-" * len(hdr), flush=True)


def print_per_class_table(title: str, rows: List[Tuple[str, Dict[str, Any]]]) -> None:
    print(f"\n  [{title}]")
    hdr = f"  {'Modelo':<24} | " + " | ".join(f"{c + ' (P/R/F1)':^19}" for c in CANONICAL_CLASSES)
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows:
        parts = []
        for c in CANONICAL_CLASSES:
            pc = m["per_class"][c]
            parts.append(f"{pc['precision']*100:5.1f}/{pc['recall']*100:5.1f}/{pc['f1']*100:5.1f}")
        print(f"  {name:<24} | " + " | ".join(parts))
    print("-" * len(hdr), flush=True)


def print_cutoffs_table(title: str, rows: List[Tuple[str, Dict[str, Any]]]) -> None:
    print(f"\n  [{title}]")
    for cutoff_label, _ in CLINICAL_CUTOFFS:
        print(f"    -- {cutoff_label} --")
        hdr = f"    {'Modelo':<28} | {'Sens.':>7} | {'Espec.':>7} | {'VPP':>7} | {'VPN':>7} | {'TP':>5} | {'FP':>5} | {'FN':>5} | {'TN':>5}"
        print("    " + "-" * (len(hdr) - 4))
        print(hdr)
        print("    " + "-" * (len(hdr) - 4))
        for name, m in rows:
            c = m["cutoffs"][cutoff_label]
            print(
                f"    {name:<28} | {c['sensitivity']*100:>6.2f}% | {c['specificity']*100:>6.2f}% | "
                f"{c['ppv']*100:>6.2f}% | {c['npv']*100:>6.2f}% | {c['tp']:>5d} | {c['fp']:>5d} | {c['fn']:>5d} | {c['tn']:>5d}"
            )
    sys.stdout.flush()


def print_confusion_matrix(name: str, cm: np.ndarray) -> None:
    print(f"\n  Matriz de Confusão 6x6 — {name} (Linhas: GT | Colunas: Pred):")
    hdr = f"    {'GT \\ Pred':<10} | " + " | ".join(f"{c:>6}" for c in CANONICAL_CLASSES) + " | Total"
    print("    " + "-" * (len(hdr) - 4))
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    for i, cname in enumerate(CANONICAL_CLASSES):
        vals = " | ".join(f"{int(cm[i, j]):>6d}" for j in range(len(CANONICAL_CLASSES)))
        print(f"    {cname:<10} | {vals} | {int(np.sum(cm[i])):>5d}")
    print("    " + "-" * (len(hdr) - 4), flush=True)


def print_bootstrap_report(title: str, mcnemar: Dict[str, Any], boot: Dict[str, Any]) -> None:
    print(f"\n  [{title}]")
    print(
        f"    McNemar (pares discordantes ML_ok/Eng_err={mcnemar['n10']}, Eng_ok/ML_err={mcnemar['n01']}, "
        f"ambos_ok={mcnemar['n11']}, ambos_err={mcnemar['n00']}): "
        f"chi2_Edwards={mcnemar['chi2_edwards']:.3f}, p={mcnemar['p_value']:.4e} ({mcnemar['method']})"
    )
    print(f"    Bootstrap Pareado por slide_id (N_clusters={boot['n_groups']}, B={boot['n_resamples']}):")
    for mkey, label in [
        ("delta_qwk", "ΔQWK (ML - Motor)"),
        ("delta_macro_f1", "ΔMacro-F1 (ML - Motor)"),
        ("delta_accuracy", "ΔAccuracy (ML - Motor)"),
    ]:
        s = boot[mkey]
        print(
            f"      • {label:<24}: obs={s['observed']:+.4f} | "
            f"IC 95%=[{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}] | p_boot={s['p_two_sided']:.4f}"
        )
    sys.stdout.flush()


def main() -> None:
    t_start = time.perf_counter()
    print_header("EXPERIMENTO TAREFA 5: CLASSIFICADORES TABULARES vs. MOTOR DE REGRAS BETHESDA")

    env = check_environment()
    has_xgb = env["xgboost"] is not None
    print("  [1. AMBIENTE E PACOTES DISPONÍVEIS / AUSENTES]")
    print(f"  • Python:          {env['python']}")
    print(f"  • NumPy / Pandas:  {env['numpy']} / {env['pandas']}")
    print(f"  • SciPy / Sklearn: {env['scipy']} / {env['scikit-learn']}")
    print(f"  • xgboost:         {env['xgboost'] or 'AUSENTE'}")
    print(f"  • lightgbm:        {env['lightgbm'] or 'AUSENTE (não instalado)'}")
    print(f"  • catboost:        {env['catboost'] or 'AUSENTE (não instalado)'}")
    print(f"  • shap:            {env['shap'] or 'AUSENTE (não instalado; XAI local por oclusão OOF + caminho árvore)'}")
    print("  • HistGradientBoostingClassifier: DISPONÍVEL nativamente via scikit-learn 1.9 (Fast Gradient Boosting histogram-based)", flush=True)

    cric_cells_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
    cric_slides_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_400_slides_summary.csv"
    seg_nucleos_csv = WORKSPACE_DIR / "segmentation_pipeline" / "resultados_testes" / "completo_mpp0228" / "nucleos.csv"

    for p in [cric_cells_csv, cric_slides_csv, seg_nucleos_csv]:
        if not p.exists():
            raise FileNotFoundError(f"Arquivo obrigatório não encontrado: {p}")

    model_specs = get_model_specs(has_xgboost=has_xgb)

    # ==========================================================================
    # CENÁRIO A — COMPARAÇÃO JUSTA ("MAÇÃ COM MAÇÃ", 9 FEATURES)
    # ==========================================================================
    print_header("2. CENÁRIO A — COMPARAÇÃO JUSTA ('MAÇÃ COM MAÇÃ' | 3.224 CÉLULAS, 400 LÂMINAS, 9 FEATURES)")
    df_a = pd.read_csv(cric_cells_csv)
    df_a_slides = pd.read_csv(cric_slides_csv)

    X_a_df = df_a[SCENARIO_A_FEATURES].copy()
    X_a_df["has_perinuclear_halo"] = X_a_df["has_perinuclear_halo"].astype(int)
    X_a = X_a_df.to_numpy(dtype=float)
    y_a = df_a["cric_canonical_class"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups_a = df_a["slide_id"].to_numpy()
    y_eng_s2 = df_a["engine_stage2_cell_class"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    y_eng_s3 = df_a["engine_stage3_cell_class"].map(CLASS_TO_IDX).to_numpy(dtype=int)

    print(f"  • Instâncias: {len(df_a)} células em {df_a['slide_id'].nunique()} lâminas | Features ({len(SCENARIO_A_FEATURES)}): {SCENARIO_A_FEATURES}")
    print(f"  • Nulos por feature: area_cell={int(df_a['area_cell'].isna().sum())} (núcleos órfãos), demais=0")
    print(f"  • Distribuição GT: {df_a['cric_canonical_class'].value_counts().reindex(CANONICAL_CLASSES).to_dict()}")
    print("  • Validação: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) agrupado por slide_id (100% OOF).", flush=True)

    cv_a = run_oof_benchmark(X_a, y_a, groups_a, SCENARIO_A_FEATURES, model_specs)

    engine_profile = benchmark_and_profile_rules_engine(df_a)
    m_eng_s2 = compute_all_metrics(y_a, y_eng_s2, y_prob=None, infer_ms_per_1k=engine_profile["cric_rebuilt_ms_per_1k_cells"])
    m_eng_s3 = compute_all_metrics(y_a, y_eng_s3, y_prob=None, infer_ms_per_1k=engine_profile["cric_rebuilt_ms_per_1k_cells"])

    print(
        f"  • Latência Motor (evaluate_slide sobre 400 lâminas CRIC reconstruídas / 3.224 cél.): "
        f"{engine_profile['cric_rebuilt_ms_per_slide']:.2f} ms/lâmina | "
        f"{engine_profile['cric_rebuilt_ms_per_1k_cells']:.2f} ms/1.000 cél. "
        f"(acordo reconstrução vs CSV: S2={engine_profile['rebuilt_s2_agreement']*100:.2f}%, S3={engine_profile['rebuilt_s3_agreement']*100:.2f}%)"
    )
    if engine_profile["mock_bench"]:
        mb = engine_profile["mock_bench"]
        print(
            f"  • Latência Motor (lote mockado real: {mb['n_slides']} JSONs / {mb['n_cells']} cél.): "
            f"{mb['ms_per_slide']:.2f} ms/lâmina | {mb['ms_per_1k_cells']:.2f} ms/1.000 cél."
        )
    print("  • Nota sobre latência: modelos ML medem apenas predict_proba() tabular; Motor inclui validação Pydantic + 6 estágios + laudo Bethesda/INCA.", flush=True)

    rows_a_cell: List[Tuple[str, Dict[str, Any]]] = [
        ("Motor_Regras_Stage2 (CSV)", m_eng_s2),
        ("Motor_Regras_Stage3 (CSV)", m_eng_s3),
    ] + [(mname, cv_a["models"][mname]["metrics"]) for mname in cv_a["models"]]

    print("\n  [2.1 DESEMPENHO GLOBAL — NÍVEL CELULAR CENÁRIO A (N = 3.224)]")
    print_global_comparison_table(rows_a_cell)
    print_per_class_table("2.2 MÉTRICAS POR CLASSE (PRECISION% / RECALL% / F1%) — NÍVEL CELULAR CENÁRIO A", rows_a_cell)

    best_qwk_name = max(cv_a["models"], key=lambda m: cv_a["models"][m]["metrics"]["qwk"])
    best_f1_name = max(cv_a["models"], key=lambda m: cv_a["models"][m]["metrics"]["macro_f1"])
    best_acc_name = max(cv_a["models"], key=lambda m: cv_a["models"][m]["metrics"]["accuracy"])
    print(
        f"\n  • Destaques OOF Celular Cenário A: "
        f"Melhor QWK={best_qwk_name} ({cv_a['models'][best_qwk_name]['metrics']['qwk']:.4f}) | "
        f"Melhor Macro-F1={best_f1_name} ({cv_a['models'][best_f1_name]['metrics']['macro_f1']*100:.2f}%) | "
        f"Melhor Acc={best_acc_name} ({cv_a['models'][best_acc_name]['metrics']['accuracy']*100:.2f}%)"
    )

    selected_cut_names = list(dict.fromkeys([
        "Motor_Regras_Stage2 (CSV)",
        "Motor_Regras_Stage3 (CSV)",
        best_qwk_name,
        best_f1_name,
        best_acc_name,
        "HistGB",
        "RandomForest",
        "DecisionTree_d5",
    ]))
    rows_a_cut = [r for r in rows_a_cell if r[0] in selected_cut_names]
    print_cutoffs_table("2.3 CORTES CLÍNICOS BINÁRIOS — NÍVEL CELULAR CENÁRIO A", rows_a_cut)

    print_confusion_matrix("Motor_Regras_Stage3 (CSV)", m_eng_s3["confusion_matrix"])
    print_confusion_matrix(f"{best_qwk_name} (OOF)", cv_a["models"][best_qwk_name]["metrics"]["confusion_matrix"])
    if best_f1_name != best_qwk_name:
        print_confusion_matrix(f"{best_f1_name} (OOF)", cv_a["models"][best_f1_name]["metrics"]["confusion_matrix"])

    # ==========================================================================
    # CENÁRIO A — NÍVEL DE LÂMINA (N = 400 LÂMINAS)
    # ==========================================================================
    print_header("3. CENÁRIO A — AGREGAÇÃO OOF NO NÍVEL DE LÂMINA (N = 400 LÂMINAS)")
    slide_ids_ordered = df_a_slides["slide_id"].astype(str).tolist()
    y_slide_gt = df_a_slides["cric_gt_max_class"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    y_slide_eng = df_a_slides["engine_predicted_class"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    m_slide_eng = compute_all_metrics(y_slide_gt, y_slide_eng, y_prob=None, infer_ms_per_1k=None)

    slide_agg_rows: List[Tuple[str, Dict[str, Any]]] = [("Motor_Regras_Slide (CSV)", m_slide_eng)]
    slide_preds_store: Dict[str, np.ndarray] = {"Motor_Regras_Slide (CSV)": y_slide_eng}

    for mname, res in cv_a["models"].items():
        for rule_mode, suffix in [
            ("R1_max", "R1_Max"),
            ("R5_pop10", "R5_Pop10"),
            ("R5_pop10_prob85", "R5_Pop10_P85"),
        ]:
            spred = aggregate_oof_slides(groups_a, slide_ids_ordered, res["oof_pred"], res["oof_prob"], rule_mode)
            tag = f"{mname}+{suffix}"
            slide_agg_rows.append((tag, compute_all_metrics(y_slide_gt, spred)))
            slide_preds_store[tag] = spred

    print("  [3.1 DESEMPENHO GLOBAL — NÍVEL DE LÂMINA CENÁRIO A (N = 400)]")
    print_global_comparison_table(slide_agg_rows)

    best_slide_qwk = max(
        [r for r in slide_agg_rows if r[0] != "Motor_Regras_Slide (CSV)"],
        key=lambda r: r[1]["qwk"],
    )[0]
    best_slide_f1 = max(
        [r for r in slide_agg_rows if r[0] != "Motor_Regras_Slide (CSV)"],
        key=lambda r: r[1]["macro_f1"],
    )[0]
    print(
        f"\n  • Destaques Lâmina Cenário A: "
        f"Melhor QWK={best_slide_qwk} ({dict(slide_agg_rows)[best_slide_qwk]['qwk']:.4f}) | "
        f"Melhor Macro-F1={best_slide_f1} ({dict(slide_agg_rows)[best_slide_f1]['macro_f1']*100:.2f}%)"
    )

    slide_focus = list(dict.fromkeys([
        "Motor_Regras_Slide (CSV)",
        best_slide_qwk,
        best_slide_f1,
        f"{best_qwk_name}+R1_Max",
        f"{best_qwk_name}+R5_Pop10",
        f"{best_qwk_name}+R5_Pop10_P85",
    ]))
    rows_slide_focus = [r for r in slide_agg_rows if r[0] in slide_focus]
    print_per_class_table("3.2 POR CLASSE — NÍVEL DE LÂMINA CENÁRIO A", rows_slide_focus)
    print_cutoffs_table("3.3 CORTES CLÍNICOS BINÁRIOS — NÍVEL DE LÂMINA CENÁRIO A", rows_slide_focus)
    print_confusion_matrix("Motor_Regras_Slide (CSV)", m_slide_eng["confusion_matrix"])
    print_confusion_matrix(best_slide_qwk, dict(slide_agg_rows)[best_slide_qwk]["confusion_matrix"])

    # ==========================================================================
    # TESTES ESTATÍSTICOS PAREADOS (CENÁRIO A)
    # ==========================================================================
    print_header("4. TESTES ESTATÍSTICOS PAREADOS (MELHOR ML vs. MOTOR DE REGRAS — CENÁRIO A)")
    cell_eval_candidates = list(dict.fromkeys([best_qwk_name, best_f1_name, best_acc_name]))
    for mname in cell_eval_candidates:
        pred_ml = cv_a["models"][mname]["oof_pred"]
        mcn_s3 = mcnemar_test(y_a, pred_ml, y_eng_s3)
        boot_s3 = paired_cluster_bootstrap(y_a, pred_ml, y_eng_s3, groups_a)
        print_bootstrap_report(f"Nível Celular (N=3.224): {mname} (OOF) vs. Motor_Regras_Stage3", mcn_s3, boot_s3)

        mcn_s2 = mcnemar_test(y_a, pred_ml, y_eng_s2)
        boot_s2 = paired_cluster_bootstrap(y_a, pred_ml, y_eng_s2, groups_a)
        print_bootstrap_report(f"Nível Celular (N=3.224): {mname} (OOF) vs. Motor_Regras_Stage2", mcn_s2, boot_s2)

    slide_eval_candidates = list(dict.fromkeys([best_slide_qwk, best_slide_f1]))
    slide_groups_arr = np.array(slide_ids_ordered)
    for stag in slide_eval_candidates:
        spred = slide_preds_store[stag]
        mcn_sl = mcnemar_test(y_slide_gt, spred, y_slide_eng)
        boot_sl = paired_cluster_bootstrap(y_slide_gt, spred, y_slide_eng, slide_groups_arr)
        print_bootstrap_report(f"Nível Lâmina (N=400): {stag} vs. Motor_Regras_Slide", mcn_sl, boot_sl)

    # ==========================================================================
    # CENÁRIO B — FEATURES ENRIQUECIDAS DA SEGMENTAÇÃO (3.233 NÚCLEOS, 17 FEATURES)
    # ==========================================================================
    print_header("5. CENÁRIO B — FEATURES ENRIQUECIDAS DA SEGMENTAÇÃO (3.233 NÚCLEOS, 400 IMAGENS, 17 FEATURES)")
    df_b = pd.read_csv(seg_nucleos_csv)
    df_b["canonical_class"] = df_b["bethesda_class"].replace({
        "Normal": "NILM",
        "Invasive Carcinoma": "CEC",
    })
    assert set(df_b["canonical_class"].unique()) == set(CANONICAL_CLASSES), "Classes inesperadas no Cenário B"

    X_b_df = df_b[SCENARIO_B_FEATURES].copy()
    X_b_df["is_orphan"] = X_b_df["is_orphan"].astype(int)
    X_b_df["maturity"] = X_b_df["maturity"].astype(str).str.strip().map(MATURITY_ENCODING)
    assert X_b_df["maturity"].isna().sum() == 0, "Valor inesperado em maturity"

    X_b = X_b_df.to_numpy(dtype=float)
    y_b = df_b["canonical_class"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups_b = df_b["image"].to_numpy()

    print(f"  • Instâncias: {len(df_b)} núcleos em {df_b['image'].nunique()} imagens | Features ({len(SCENARIO_B_FEATURES)}): {SCENARIO_B_FEATURES}")
    print(f"  • Nulos: halo={int(df_b['halo'].isna().sum())}, cel_area/nc_ratio/cel_solidity/cel_irregularity={int(df_b['cel_area'].isna().sum())}")
    print(f"  • Distribuição GT: {df_b['canonical_class'].value_counts().reindex(CANONICAL_CLASSES).to_dict()}")
    print("  • Validação: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) agrupado por image (100% OOF).", flush=True)

    cv_b = run_oof_benchmark(X_b, y_b, groups_b, SCENARIO_B_FEATURES, model_specs)
    rows_b_cell = [(mname, cv_b["models"][mname]["metrics"]) for mname in cv_b["models"]]

    print("\n  [5.1 DESEMPENHO GLOBAL — NÍVEL CELULAR CENÁRIO B (N = 3.233)]")
    print_global_comparison_table(rows_b_cell)
    print_per_class_table("5.2 MÉTRICAS POR CLASSE (PRECISION% / RECALL% / F1%) — CENÁRIO B", rows_b_cell)

    best_b_qwk = max(cv_b["models"], key=lambda m: cv_b["models"][m]["metrics"]["qwk"])
    best_b_f1 = max(cv_b["models"], key=lambda m: cv_b["models"][m]["metrics"]["macro_f1"])
    best_b_acc = max(cv_b["models"], key=lambda m: cv_b["models"][m]["metrics"]["accuracy"])
    print(
        f"\n  • Destaques OOF Cenário B: "
        f"Melhor QWK={best_b_qwk} ({cv_b['models'][best_b_qwk]['metrics']['qwk']:.4f}) | "
        f"Melhor Macro-F1={best_b_f1} ({cv_b['models'][best_b_f1]['metrics']['macro_f1']*100:.2f}%) | "
        f"Melhor Acc={best_b_acc} ({cv_b['models'][best_b_acc]['metrics']['accuracy']*100:.2f}%)"
    )

    rows_b_cut = [
        r for r in rows_b_cell
        if r[0] in list(dict.fromkeys([best_b_qwk, best_b_f1, best_b_acc, "HistGB", "RandomForest", "DecisionTree_d5"]))
    ]
    print_cutoffs_table("5.3 CORTES CLÍNICOS BINÁRIOS — CENÁRIO B", rows_b_cut)
    print_confusion_matrix(f"Cenário B — {best_b_qwk} (OOF)", cv_b["models"][best_b_qwk]["metrics"]["confusion_matrix"])

    print("\n  [5.4 IMPACTO DAS FEATURES ENRIQUECIDAS (CENÁRIO A 9 feat. vs. CENÁRIO B 17 feat.)]")
    for mname in cv_a["models"]:
        ma = cv_a["models"][mname]["metrics"]
        mb = cv_b["models"][mname]["metrics"]
        print(
            f"    • {mname:<22}: Acc {ma['accuracy']*100:5.2f}% -> {mb['accuracy']*100:5.2f}% ({(mb['accuracy']-ma['accuracy'])*100:+.2f} pp) | "
            f"Macro-F1 {ma['macro_f1']*100:5.2f}% -> {mb['macro_f1']*100:5.2f}% ({(mb['macro_f1']-ma['macro_f1'])*100:+.2f} pp) | "
            f"QWK {ma['qwk']:.4f} -> {mb['qwk']:.4f} ({mb['qwk']-ma['qwk']:+.4f})"
        )

    # ==========================================================================
    # COMPARAÇÃO SISTEMÁTICA DE EXPLICABILIDADE (XAI)
    # ==========================================================================
    print_header("6. COMPARAÇÃO SISTEMÁTICA DE EXPLICABILIDADE (XAI)")

    print(f"  [6.1 IMPORTÂNCIA GLOBAL OOF (PERMUTATION IMPORTANCE, {N_SPLITS} FOLDS x {PERM_REPEATS} REPETIÇÕES)]")
    print("  A) Cenário A (9 features) — Queda média em QWK e Macro-F1 ao permutar cada feature:")
    pi_focus_models = list(dict.fromkeys([best_qwk_name, best_f1_name, "HistGB", "GradientBoosting", "RandomForest", "DecisionTree_d5"]))
    for mname in pi_focus_models:
        r = cv_a["models"][mname]
        order = np.argsort(r["perm_imp_qwk_mean"])[::-1]
        top_str = ", ".join(
            f"{SCENARIO_A_FEATURES[i]} (ΔQWK={r['perm_imp_qwk_mean'][i]:+.4f}±{r['perm_imp_qwk_std'][i]:.4f}, "
            f"ΔF1={r['perm_imp_f1_mean'][i]:+.4f})"
            for i in order[:5]
        )
        print(f"    • {mname:<20}: {top_str}")

    print("\n  B) Cenário B (17 features) — Top-6 features por ΔQWK OOF:")
    pi_focus_b = list(dict.fromkeys([best_b_qwk, best_b_f1, "HistGB", "GradientBoosting", "RandomForest", "DecisionTree_d5"]))
    for mname in pi_focus_b:
        r = cv_b["models"][mname]
        order = np.argsort(r["perm_imp_qwk_mean"])[::-1]
        top_str = ", ".join(
            f"{SCENARIO_B_FEATURES[i]} (ΔQWK={r['perm_imp_qwk_mean'][i]:+.4f}, ΔF1={r['perm_imp_f1_mean'][i]:+.4f})"
            for i in order[:6]
        )
        print(f"    • {mname:<20}: {top_str}")

    print("\n  C) Confronto com o Motor de Regras Determinístico (config/thresholds.yaml + rules_engine.py):")
    print("    • Variáveis centrais explícitas no Motor (Estágio 2 - Pipeline Upstream CRIC):")
    print("      1) nc_ratio (D2): eixo Alto Grau (N/C >= 0.48 direto; >= 0.35 se rel_ac < 7.5; >= 0.56/0.64/0.50 para HSIL; >= 0.62/0.68 inequívoco)")
    print("      2) ratio_area_normalized (D1 = An/A_ref): eixo Epidérmico (ASC-US >= 1.65; LSIL >= 2.00; HPV >= 2.60)")
    print("      3) ratio_od_normalized (D3 = OD/OD_ref): hipercromasia (LSIL >= 0.74/0.86; HSIL >= 1.00/1.20/1.45; Inequívoco >= 1.40/1.60)")
    print("      4) solidity / irregularity_contour (M2/D4): núcleo órfão ASC-H (>= 0.75); LSIL Ic >= 0.050; CEC Ic >= 0.065/0.11")
    print("      5) has_perinuclear_halo & num_nuclei (D7/M6): citopatia clássica de HPV -> LSIL")
    print("      6) area_cell (M5) e area_nuclear (M1): cálculo de rel_ac, calibração intra-lâmina A_ref e detecção de núcleo órfão (area_cell=None)")

    print("\n  [6.2 COMPLEXIDADE ESTRUTURAL (MODELOS TABULARES MÉDIA/FOLD vs. MOTOR DE REGRAS)]")
    shdr = f"  {'Modelo / Sistema':<26} | {'Árvores/Regras':>16} | {'Nós / Predicados':>18} | {'Folhas':>10} | {'Prof. Máx':>10}"
    print("-" * len(shdr))
    print(shdr)
    print("-" * len(shdr))
    for mname, res in cv_a["models"].items():
        st = res["structure"]
        print(
            f"  CenA {mname:<21} | {st['n_trees']:>16.1f} | {st['total_nodes']:>18.1f} | "
            f"{st['total_leaves']:>10.1f} | {st['max_depth']:>10.1f}"
        )
    for mname in list(dict.fromkeys([best_b_qwk, best_b_f1, "HistGB", "RandomForest", "DecisionTree_d5"])):
        st = cv_b["models"][mname]["structure"]
        print(
            f"  CenB {mname:<21} | {st['n_trees']:>16.1f} | {st['total_nodes']:>18.1f} | "
            f"{st['total_leaves']:>10.1f} | {st['max_depth']:>10.1f}"
        )
    print("-" * len(shdr))
    print(
        f"  Motor_Regras (Estático)    | {engine_profile['declared_rule_ids_count']:>3d} rule_ids decl. | "
        f"{engine_profile['yaml_threshold_leaves']:>4d} params YAML  | {'N/A (DAG)':>10} | {'Estágios 0-6':>10}"
    )
    print(
        f"  Motor_Regras (Dinâm. CRIC) | {engine_profile['avg_rules_per_slide']:>5.2f} regras/lâm. | "
        f"{engine_profile['avg_instance_rules_per_cell']:>5.3f} reg/cél (S2) | {'Determiníst.':>10} | {'3-5 cond/cél':>10}"
    )
    print(f"    • Disparos acumulados por estágio nas 400 lâminas CRIC: {engine_profile['stage_counts_400_slides']}", flush=True)

    print("\n  [6.3 EXPLICAÇÃO LOCAL COMPARATIVA (3 CASOS REAIS DO CRIC — CENÁRIO A)]")
    local_cases = explain_local_cases(
        df_cells=df_a,
        X=X_a,
        y_true=y_a,
        y_eng_s3=y_eng_s3,
        feature_names=SCENARIO_A_FEATURES,
        champ_name=best_qwk_name,
        champ_res=cv_a["models"][best_qwk_name],
        dt_res=cv_a["models"]["DecisionTree_d5"],
        engine_profile=engine_profile,
    )
    for lc in local_cases:
        print("\n  " + "-" * 106)
        print(f"  {lc['title']}")
        print(
            f"  slide_id={lc['slide_id']} | instance_id={lc['instance_id']} | "
            f"cric_image_id={lc['cric_image_id']} | cric_cell_id={lc['cric_cell_id']}"
        )
        feat_str = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}"
            for k, v in lc["features"].items()
        )
        print(f"  • Features reais: {feat_str}")
        print(
            f"  • Ground Truth={lc['gt']} | {lc['champ_name']} OOF={lc['ml_pred']} | "
            f"DecisionTree_d5 OOF={lc['dt_pred']} | Motor S2={lc['engine_s2']} | Motor S3={lc['engine_s3']} | "
            f"Laudo Lâmina Motor={lc['engine_slide_pred']}"
        )
        probs_str = ", ".join(f"{k}:{v:.3f}" for k, v in lc["ml_probs"].items())
        print(f"  • Probabilidades OOF ({lc['champ_name']}): [{probs_str}]")
        occ_str = ", ".join(
            f"{fn}: ΔP(pred)={dp:+.4f}, ΔP(GT)={dg:+.4f}" for fn, dp, dg in lc["occlusions"][:5]
        )
        print(f"  • Contribuição Local ML (oclusão p/ mediana do fold, top-5): {occ_str}")
        print(f"  • Caminho DecisionTree_d5 OOF: {' -> '.join(lc['dt_path'])}")
        cal = lc["calibration"]
        if cal:
            print(
                f"  • Calibração Intra-Lâmina Motor (Estágio 1): método={cal.calibration_method}, "
                f"n_ref={cal.reference_cells_count}, A_ref={cal.median_nuclear_area_um2} {cal.calibration_unit}, "
                f"OD_ref={cal.median_optical_density}"
            )
        if lc["inst_traces"]:
            for tr in lc["inst_traces"]:
                print(
                    f"  • ActivatedRuleTrace [INSTANCE, Estágio {tr.stage}] {tr.rule_id} "
                    f"({tr.operator} | limiar={tr.threshold_value}): {tr.description}"
                )
        else:
            print(
                "  • ActivatedRuleTrace [INSTANCE]: Nenhum critério positivo de atipia foi atingido no Estágio 2 "
                "(ex.: N/C abaixo dos cortes de alto grau e/ou A_rel/H_rel abaixo dos cortes ASC-US/LSIL) -> célula classificada como NILM."
            )
        r5_traces = [tr for tr in lc["slide_traces"] if tr.stage == 3 and tr.rule_id.startswith("R5")]
        for tr in r5_traces:
            print(f"  • ActivatedRuleTrace [SLIDE, Estágio 3 R5] {tr.rule_id}: {tr.description}")

    print("\n  [6.4 COMPARAÇÃO QUALITATIVA CLÍNICA / REGULATÓRIA]")
    qual_rows = [
        (
            "Fidelidade Explicativa",
            "Post-hoc aproximada (permutação/oclusão/SHAP) em ensembles (XGB/HistGB/RF); "
            "DT(depth=5) é intrínseca mas cortes numéricos não carregam semântica citológica.",
            "Intrínseca e exata por construção (derivação simbólica direta de thresholds.yaml -> ActivatedRuleTrace)."
        ),
        (
            "Auditabilidade Determinística",
            "Requer versionamento do pickle/semente; decisão é soma de dezenas/centenas de árvores opacas "
            "sem rastro médico-legal padronizado.",
            "100% determinística com AuditLog, regra disparada, valor medido, operador, limiar e laudo canônico Bethesda/INCA (6 blocos)."
        ),
        (
            "Cobertura Ontológica",
            "Restrita às 6 classes escamosas do conjunto de treino CRIC (NILM..CEC); "
            "não modela glandular (AGC/AIS/Adeno), adequabilidade, ZT, microrganismos ou idade >= 45.",
            "18 categorias canônicas (escamosa, glandular c/ origem, outras malignidades), Camada A (adequabilidade revogável) e Camada D."
        ),
        (
            "Invariância Cross-Lab sem Retreino",
            "Sensível a mudança de escala (px² vs µm²), coloração ou preparo (CPS vs CML); "
            "exige calibração externa ou retreino para novo microscópio/scanner.",
            "Invariante via Estágio 1 (calibração intra-lâmina por células intermediárias A_ref/OD_ref/E_ref), mpp opcional e perfis CPS/CML."
        ),
    ]
    for dim, ml_txt, eng_txt in qual_rows:
        print(f"    • {dim}:")
        print(f"      - ML Tabular:     {ml_txt}")
        print(f"      - Motor Regras:   {eng_txt}")

    elapsed = time.perf_counter() - t_start
    print_header(f"FIM DA EXECUÇÃO EXPERIMENTAL — DURAÇÃO TOTAL: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
