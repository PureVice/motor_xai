"""
Utilitários compartilhados para avaliação desacoplada de benchmarks externos
(`apcdata_benchmark`, `cric_pred_benchmark` e congêneres no contrato `SlideInputData`).

Garantia arquitetural (Invariante 1): ZERO import de `segmentation_pipeline/`.
Consome exclusivamente os JSONs `SlideInputData` e CSVs de metadados (`metadata/`).
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = ENGINE_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from schemas.models import SlideInputData  # noqa: E402

CANONICAL_6C: List[str] = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORDINAL_6C: Dict[str, int] = {c: i for i, c in enumerate(CANONICAL_6C)}

MACRO_3G: List[str] = ["NILM", "Baixo Grau", "Alto Grau"]
ORDINAL_3G: Dict[str, int] = {c: i for i, c in enumerate(MACRO_3G)}

CLASS_6C_TO_3G: Dict[str, str] = {
    "NILM": "NILM",
    "ASC-US": "Baixo Grau",
    "LSIL": "Baixo Grau",
    "ASC-H": "Alto Grau",
    "HSIL": "Alto Grau",
    "CEC": "Alto Grau",
}

ARMS_MAP: Dict[str, str] = {
    "A1": "arm_a1_only_tp_uncalibrated",
    "A2": "arm_a2_only_tp_calibrated",
    "B1": "arm_b1_all_masks_uncalibrated",
    "B2": "arm_b2_all_masks_calibrated",
}


def normalize_bethesda_label(raw: Optional[str]) -> Optional[str]:
    """Normaliza rótulos (ex.: SCC -> CEC, HSIL com invasão -> HSIL) para as 6 classes canônicas."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    upper = s.upper()
    if upper in ("SCC", "CEC", "SQUAMOUS CELL CARCINOMA"):
        return "CEC"
    if upper.startswith("HSIL"):
        return "HSIL"
    if upper in ("ASC-H", "ASCH"):
        return "ASC-H"
    if upper == "LSIL":
        return "LSIL"
    if upper in ("ASC-US", "ASCUS"):
        return "ASC-US"
    if upper == "NILM":
        return "NILM"
    return None


def max_bethesda_category(categories: Sequence[str]) -> Tuple[str, bool]:
    """
    Extrai a categoria escamosa de maior gravidade (Regra R1) e sinaliza se houve
    qualquer achado glandular emitido (rastreio P1.3 de FPs glandulares).
    """
    has_glandular = False
    best_cls = "NILM"
    best_ord = 0
    for cat in categories:
        low = str(cat).lower()
        if any(tok in low for tok in ("agc", "ais", "adenocarcinoma")):
            has_glandular = True
            continue
        norm = normalize_bethesda_label(cat)
        if norm is not None and ORDINAL_6C[norm] > best_ord:
            best_ord = ORDINAL_6C[norm]
            best_cls = norm
    return best_cls, has_glandular


def extract_stage2_and_stage3_cell_preds(report: Any) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Extrai as predições celulares no Estágio 2 e pós-Estágio 3 (Regra R5) a partir do
    `audit_log.rules_fired` de um `BethesdaDiagnosticReport`, espelhando o protocolo CRIC.
    """
    s2_preds: Dict[str, str] = {}
    s3_preds: Dict[str, str] = {}
    unequivocal_hsil_ids = set()

    rule_to_cat = {
        "R2A_BASAL_CEC_KERATINIZING": "CEC",
        "R2A_BASAL_CEC_DIATHESIS": "CEC",
        "R2A_BASAL_HSIL_SUSPECT_INVASION": "HSIL",
        "R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL": "HSIL",
        "R2A_BASAL_HIGH_GRADE": "HSIL",
        "R2A_BASAL_QUALITATIVE_ASCH": "ASC-H",
        "R2A_EPID_LSIL": "LSIL",
        "R2A_EPID_ASCUS": "ASC-US",
        "R2A_EPID_UNCERTAINTY_ROUTED_ASCUS": "ASC-US",
    }

    r5_downgrade_hg = False
    r5_downgrade_lg = False
    for tr in report.audit_log.rules_fired:
        if tr.stage == 2 and tr.target_level == "INSTANCE" and tr.target_id:
            cat = rule_to_cat.get(tr.rule_id)
            if cat is not None:
                prev = s2_preds.get(tr.target_id, "NILM")
                if ORDINAL_6C[cat] > ORDINAL_6C[prev]:
                    s2_preds[tr.target_id] = cat
                if tr.rule_id in ("R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL", "R2A_BASAL_HSIL_SUSPECT_INVASION"):
                    unequivocal_hsil_ids.add(tr.target_id)
        elif tr.stage == 3:
            if tr.rule_id == "R5_HIGH_GRADE_DOWNGRADE_ASCH":
                r5_downgrade_hg = True
            elif tr.rule_id == "R5_LOW_GRADE_DOWNGRADE_ASCUS":
                r5_downgrade_lg = True

    for cid, c2 in s2_preds.items():
        if r5_downgrade_hg and c2 == "HSIL" and cid not in unequivocal_hsil_ids:
            s3_preds[cid] = "ASC-H"
        elif r5_downgrade_lg and c2 == "LSIL":
            s3_preds[cid] = "ASC-US"
        else:
            s3_preds[cid] = c2

    return s2_preds, s3_preds


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def compute_confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], k: int) -> List[List[int]]:
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < k and 0 <= p < k:
            cm[t][p] += 1
    return cm


def compute_qwk(cm: Sequence[Sequence[int]]) -> float:
    k = len(cm)
    n = sum(sum(r) for r in cm)
    if n == 0 or k < 2:
        return 0.0
    row_sums = [sum(cm[i]) for i in range(k)]
    col_sums = [sum(cm[r][j] for r in range(k)) for j in range(k)]
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / float((k - 1) ** 2)
            num += w * cm[i][j]
            den += w * (row_sums[i] * col_sums[j] / float(n))
    return round(1.0 - num / den, 4) if den > 1e-12 else 0.0


def compute_mcc(cm: Sequence[Sequence[int]]) -> float:
    k = len(cm)
    n = sum(sum(r) for r in cm)
    if n == 0:
        return 0.0
    c = sum(cm[i][i] for i in range(k))
    t_k = [sum(cm[i]) for i in range(k)]
    p_k = [sum(cm[r][i] for r in range(k)) for i in range(k)]
    cov_xy = c * n - sum(t_k[i] * p_k[i] for i in range(k))
    cov_xx = n * n - sum(p_k[i] ** 2 for i in range(k))
    cov_yy = n * n - sum(t_k[i] ** 2 for i in range(k))
    denom = math.sqrt(max(cov_xx * cov_yy, 0.0))
    return round(cov_xy / denom, 4) if denom > 1e-12 else 0.0


def compute_multiclass_metrics(
    y_true_labels: Sequence[str],
    y_pred_labels: Sequence[str],
    classes: Sequence[str] = CANONICAL_6C,
) -> Dict[str, Any]:
    k = len(classes)
    idx_map = {c: i for i, c in enumerate(classes)}
    yt = [idx_map[c] for c in y_true_labels]
    yp = [idx_map[c] for c in y_pred_labels]
    n = len(yt)
    cm = compute_confusion_matrix(yt, yp, k)
    exact = sum(cm[i][i] for i in range(k))
    adj = sum(cm[i][j] for i in range(k) for j in range(k) if abs(i - j) <= 1)
    under = sum(cm[i][j] for i in range(k) for j in range(k) if j < i)
    over = sum(cm[i][j] for i in range(k) for j in range(k) if j > i)
    mae = sum(abs(i - j) * cm[i][j] for i in range(k) for j in range(k)) / float(n) if n else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    recalls, f1s, precs, f1s_no_cec = [], [], [], []
    for i, cname in enumerate(classes):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(k)) - tp
        tn = n - tp - fn - fp
        support = tp + fn
        pred_cnt = tp + fp
        rec = tp / support if support > 0 else 0.0
        prec = tp / pred_cnt if pred_cnt > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "support": support,
            "predicted": pred_cnt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": round(rec, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "f1_score": round(f1, 4),
        }
        if support > 0:
            recalls.append(rec)
            f1s.append(f1)
            precs.append(prec)
            if cname != "CEC":
                f1s_no_cec.append(f1)

    # Cortes clínicos binários quando classes == CANONICAL_6C
    cutoffs: Dict[str, Dict[str, Any]] = {}
    if list(classes) == CANONICAL_6C:
        for cname, thr in [
            ("corte1_ge_ascus", 1),
            ("corte2_ge_lsil", 2),
            ("corte3_ge_asch", 3),
            ("corte4_ge_hsil", 4),
        ]:
            cutoffs[cname] = compute_binary_metrics([v >= thr for v in yt], [v >= thr for v in yp])

    out = {
        "n": n,
        "exact_matches": exact,
        "accuracy": round(exact / n, 4) if n else 0.0,
        "accuracy_ci95": list(wilson_ci(exact, n)),
        "adjacent_accuracy": round(adj / n, 4) if n else 0.0,
        "balanced_accuracy": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "macro_precision": round(sum(precs) / len(precs), 4) if precs else 0.0,
        "qwk": compute_qwk(cm),
        "mcc": compute_mcc(cm),
        "ordinal_mae": round(mae, 4),
        "under_calling_rate": round(under / n, 4) if n else 0.0,
        "over_calling_rate": round(over / n, 4) if n else 0.0,
        "confusion_matrix": cm,
        "classes": list(classes),
        "per_class": per_class,
        "binary_cutoffs": cutoffs,
    }
    if list(classes) == CANONICAL_6C:
        out["macro_f1_without_cec"] = round(sum(f1s_no_cec) / len(f1s_no_cec), 4) if f1s_no_cec else 0.0
    return out


def _metrics_from_cms_batch(cms: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Calcula (accuracy, macro_f1, qwk, macro_f1_without_cec) vetorizados sobre batch `(B, k, k)`."""
    k = cms.shape[1]
    n_tot = cms.sum(axis=(1, 2)).astype(np.float64)
    acc = np.trace(cms, axis1=1, axis2=2) / np.maximum(n_tot, 1.0)

    tp = np.diagonal(cms, axis1=1, axis2=2).astype(np.float64)
    support = cms.sum(axis=2).astype(np.float64)
    pred_cnt = cms.sum(axis=1).astype(np.float64)
    prec = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    valid = support > 0
    mf1 = (f1 * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)

    mf1_no_cec: Optional[np.ndarray] = None
    if k == 6:
        v5 = valid[:, :5]
        mf1_no_cec = (f1[:, :5] * v5).sum(axis=1) / np.maximum(v5.sum(axis=1), 1.0)

    idx = np.arange(k, dtype=np.float64)
    w = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)
    num = (cms * w[None, :, :]).sum(axis=(1, 2))
    expected = (support[:, :, None] * pred_cnt[:, None, :]) / np.maximum(n_tot[:, None, None], 1.0)
    den = (expected * w[None, :, :]).sum(axis=(1, 2))
    qwk = np.where(den > 1e-12, 1.0 - num / np.maximum(den, 1e-12), 0.0)
    return acc, mf1, qwk, mf1_no_cec


def _build_cluster_cms(
    y_true_idx: Sequence[int],
    y_pred_idx: Sequence[int],
    cluster_ids: Sequence[str],
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pré-computa matrizes de confusão `(C, k, k)` por cluster único."""
    yt = np.asarray(y_true_idx, dtype=np.int64)
    yp = np.asarray(y_pred_idx, dtype=np.int64)
    c_map: Dict[str, int] = {}
    c_idx = np.empty(len(cluster_ids), dtype=np.int64)
    for pos, cid in enumerate(cluster_ids):
        if cid not in c_map:
            c_map[cid] = len(c_map)
        c_idx[pos] = c_map[cid]
    n_clusters = len(c_map)
    cluster_cms = np.zeros((n_clusters, num_classes, num_classes), dtype=np.int64)
    np.add.at(cluster_cms, (c_idx, yt, yp), 1)
    return cluster_cms, cluster_cms.sum(axis=0, keepdims=True)


def cluster_bootstrap_ci(
    y_true_idx: Sequence[int],
    y_pred_idx: Sequence[int],
    cluster_ids: Sequence[str],
    num_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Estima Intervalos de Confiança de 95% (percentil 2,5%–97,5%) via Bootstrap
    reamostrado por cluster (`case_id` / `slide_id` / `image_id`).
    """
    if len(y_true_idx) == 0:
        return {}
    cluster_cms, full_cm = _build_cluster_cms(y_true_idx, y_pred_idx, cluster_ids, num_classes)
    n_clusters = cluster_cms.shape[0]
    p_acc, p_mf1, p_qwk, p_mf1_5 = _metrics_from_cms_batch(full_cm)

    rng = np.random.default_rng(seed)
    acc_b = np.empty(n_boot, dtype=np.float64)
    mf1_b = np.empty(n_boot, dtype=np.float64)
    qwk_b = np.empty(n_boot, dtype=np.float64)
    mf1_5_b = np.empty(n_boot, dtype=np.float64) if num_classes == 6 else None

    chunk = 400
    for start in range(0, n_boot, chunk):
        b_len = min(chunk, n_boot - start)
        draws = rng.integers(0, n_clusters, size=(b_len, n_clusters))
        boot_cms = cluster_cms[draws].sum(axis=1)
        a_c, m_c, q_c, m5_c = _metrics_from_cms_batch(boot_cms)
        acc_b[start : start + b_len] = a_c
        mf1_b[start : start + b_len] = m_c
        qwk_b[start : start + b_len] = q_c
        if mf1_5_b is not None and m5_c is not None:
            mf1_5_b[start : start + b_len] = m5_c

    def _pack(point: float, arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "point": round(float(point), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }

    res: Dict[str, Any] = {
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "accuracy": _pack(p_acc[0], acc_b),
        "macro_f1": _pack(p_mf1[0], mf1_b),
        "qwk": _pack(p_qwk[0], qwk_b),
    }
    if mf1_5_b is not None and p_mf1_5 is not None:
        res["macro_f1_without_cec"] = _pack(p_mf1_5[0], mf1_5_b)
    return res


def paired_cluster_bootstrap_delta(
    y_true_idx: Sequence[int],
    pred_a_idx: Sequence[int],
    pred_b_idx: Sequence[int],
    cluster_ids: Sequence[str],
    num_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Calcula Δ = métrica(A) - métrica(B), IC 95% e p-valor bicaudal via Bootstrap pareado
    sobre exatamente as mesmas reamostragens de clusters.
    """
    if len(y_true_idx) == 0:
        return {}
    cms_a, full_a = _build_cluster_cms(y_true_idx, pred_a_idx, cluster_ids, num_classes)
    cms_b, full_b = _build_cluster_cms(y_true_idx, pred_b_idx, cluster_ids, num_classes)
    n_clusters = cms_a.shape[0]

    pa_acc, pa_mf1, pa_qwk, pa_mf1_5 = _metrics_from_cms_batch(full_a)
    pb_acc, pb_mf1, pb_qwk, pb_mf1_5 = _metrics_from_cms_batch(full_b)

    rng = np.random.default_rng(seed)
    da_b = np.empty(n_boot, dtype=np.float64)
    dm_b = np.empty(n_boot, dtype=np.float64)
    dq_b = np.empty(n_boot, dtype=np.float64)
    dm5_b = np.empty(n_boot, dtype=np.float64) if num_classes == 6 else None

    chunk = 400
    for start in range(0, n_boot, chunk):
        b_len = min(chunk, n_boot - start)
        draws = rng.integers(0, n_clusters, size=(b_len, n_clusters))
        aa, am, aq, am5 = _metrics_from_cms_batch(cms_a[draws].sum(axis=1))
        ba, bm, bq, bm5 = _metrics_from_cms_batch(cms_b[draws].sum(axis=1))
        da_b[start : start + b_len] = aa - ba
        dm_b[start : start + b_len] = am - bm
        dq_b[start : start + b_len] = aq - bq
        if dm5_b is not None and am5 is not None and bm5 is not None:
            dm5_b[start : start + b_len] = am5 - bm5

    def _pack_delta(delta_pt: float, arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_val = min(
            1.0,
            2.0 * min(
                float(np.sum(arr <= 0.0) + 1) / float(n_boot + 1),
                float(np.sum(arr >= 0.0) + 1) / float(n_boot + 1),
            ),
        )
        return {
            "delta": round(float(delta_pt), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_bootstrap": round(p_val, 4),
        }

    out: Dict[str, Any] = {
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "accuracy": _pack_delta(float(pa_acc[0] - pb_acc[0]), da_b),
        "macro_f1": _pack_delta(float(pa_mf1[0] - pb_mf1[0]), dm_b),
        "qwk": _pack_delta(float(pa_qwk[0] - pb_qwk[0]), dq_b),
    }
    if dm5_b is not None and pa_mf1_5 is not None and pb_mf1_5 is not None:
        out["macro_f1_without_cec"] = _pack_delta(float(pa_mf1_5[0] - pb_mf1_5[0]), dm5_b)
    return out


def mcnemar_exact_test(
    y_true_idx: Sequence[int],
    pred_a_idx: Sequence[int],
    pred_b_idx: Sequence[int],
) -> Dict[str, Any]:
    """
    Teste pareado de McNemar (χ² de Edwards com correção de continuidade + p-valor binomial exato bicaudal).
    """
    b = 0  # A certo, B errado
    c = 0  # A errado, B certo
    for yt, pa, pb in zip(y_true_idx, pred_a_idx, pred_b_idx):
        ok_a = (yt == pa)
        ok_b = (yt == pb)
        if ok_a and not ok_b:
            b += 1
        elif ok_b and not ok_a:
            c += 1

    n_disc = b + c
    if n_disc == 0:
        return {"b_a_only": 0, "c_b_only": 0, "n_discordant": 0, "chi2_edwards": 0.0, "p_exact": 1.0}

    diff = abs(b - c)
    chi2 = ((max(0.0, diff - 1.0)) ** 2) / float(n_disc)
    k_min = min(b, c)
    log_half_n = -float(n_disc) * math.log(2.0)
    log_n_fact = math.lgamma(n_disc + 1)
    tail = 0.0
    for i in range(k_min + 1):
        log_p = log_n_fact - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n
        tail += math.exp(log_p)
    p_exact = min(1.0, 2.0 * tail)
    return {
        "b_a_only": int(b),
        "c_b_only": int(c),
        "n_discordant": int(n_disc),
        "chi2_edwards": round(chi2, 4),
        "p_exact": round(p_exact, 6),
    }


def compute_binary_metrics(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1 = (2 * ppv * sens / (ppv + sens)) if (ppv + sens) else 0.0
    denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1_score": round(f1, 4),
        "mcc": round(mcc, 4),
    }


def load_benchmark_metadata(benchmark_dir: Path) -> Dict[str, Any]:
    """Carrega manifest, mapeamento de imagens/casos e mapeamento célula->GT."""
    manifest = json.loads((benchmark_dir / "manifest.json").read_text(encoding="utf-8"))

    image_meta: Dict[str, Dict[str, Any]] = {}
    case_meta: Dict[str, Dict[str, Any]] = {}
    with open(benchmark_dir / "metadata" / "image_to_case_mapping.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"]
            case_id = row["case_id"]
            gt_img = normalize_bethesda_label(row.get("gt_image_6c"))
            gt_case = normalize_bethesda_label(row.get("gt_case_6c"))
            image_meta[img_id] = {
                "image_id": img_id,
                "case_id": case_id,
                "n_tp": int(row.get("n_tp") or 0),
                "n_fp": int(row.get("n_fp") or 0),
                "n_tp_with_nucleus": int(row.get("n_tp_with_nucleus") or 0),
                "gt_6c": gt_img,
                "gt_3g": CLASS_6C_TO_3G[gt_img] if gt_img else None,
                "gt_case_6c": gt_case,
                "gt_driver_has_nucleus": str(row.get("gt_driver_has_nucleus", "")).lower() == "true",
            }
            if case_id not in case_meta:
                case_meta[case_id] = {
                    "case_id": case_id,
                    "gt_6c": gt_case,
                    "gt_3g": CLASS_6C_TO_3G[gt_case] if gt_case else None,
                    "n_images": int(row.get("n_images_in_case") or 1),
                    "image_ids": [],
                }
            case_meta[case_id]["image_ids"].append(img_id)

    # Mapeamento (arm_full, level, slide_key) -> {instance_id: gt_6c}
    cell_gt_index: Dict[Tuple[str, str, str], Dict[str, str]] = defaultdict(dict)
    with open(benchmark_dir / "metadata" / "cell_instance_mapping.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("is_tp", "")).lower() != "true":
                continue
            gt_c = normalize_bethesda_label(row.get("gt_class_6c"))
            if gt_c is None:
                continue
            arm = row["arm"]
            lvl = row["level"]
            key = row["image_id"] if lvl == "by_image" else row["case_id"]
            cell_gt_index[(arm, lvl, key)][row["instance_id"]] = gt_c

    return {
        "manifest": manifest,
        "image_meta": image_meta,
        "case_meta": case_meta,
        "cell_gt_index": cell_gt_index,
        "levels": manifest.get("protocol", {}).get("levels", ["by_image"]),
    }


def load_slide_payload(json_path: Path, override_rule_profile: Optional[str] = None) -> Dict[str, Any]:
    """Lê um payload JSON de `slide_inputs/` com override opcional de `rule_profile`."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if override_rule_profile is not None:
        payload["rule_profile"] = override_rule_profile
    return payload


def stratified_group_kfold(
    group_ids: Sequence[str],
    group_labels: Sequence[str],
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Particionamento K-Fold estratificado em nível de grupo (`case_id` ou `image_id`),
    garantindo disjunção estrita de grupos entre folds e equilíbrio de classes.
    """
    rng = random.Random(seed)
    by_label: Dict[str, List[str]] = defaultdict(list)
    seen = set()
    for gid, lbl in zip(group_ids, group_labels):
        if gid in seen:
            continue
        seen.add(gid)
        by_label[lbl].append(gid)

    fold_assign: Dict[str, int] = {}
    fold_sizes = [0] * n_folds
    # Ordena classes da mais rara para a mais frequente para preservar representatividade
    for lbl in sorted(by_label.keys(), key=lambda c: (len(by_label[c]), ORDINAL_6C.get(c, 99))):
        glist = list(by_label[lbl])
        rng.shuffle(glist)
        start_fold = int(np.argmin(fold_sizes))
        for idx, gid in enumerate(glist):
            f = (start_fold + idx) % n_folds
            fold_assign[gid] = f
            fold_sizes[f] += 1
    return fold_assign
