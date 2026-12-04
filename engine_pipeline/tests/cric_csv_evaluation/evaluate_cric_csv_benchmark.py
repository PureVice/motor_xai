"""
Avaliação Estatística Restrita aos 400 JSONs de Morfometria vs. Classes Correspondentes
Selecionadas no CSV/JSON Original do CRIC.

Objetivo:
Responder diretamente à pergunta: "O sistema classifica corretamente a classe de acordo com as morfometrias?"
utilizando EXCLUSIVAMENTE as células que estão presentes nos 400 JSONs de morfometria
(data/cric_morfometry/*.json) e selecionando no CSV original (data/cric_original_files/classifications.csv)
apenas as anotações correspondentes a essas células (descartando células do CSV que não fazem parte dos JSONs).

Fluxo Executado pelo Script:
  1. Seleciona no CSV original (11.534 linhas) somente as 3.224 células que existem nos 400 JSONs
     de morfometria por pareamento espacial injetivo 1-para-1 (BoundingBox da célula no JSON vs.
     coordenadas nucleus_x, nucleus_y no CSV) e salva o CSV filtrado auditável em:
     `tests/cric_csv_evaluation/results/cric_filtered_morphometry_cells.csv`.
  2. Avalia o motor SOMENTE sobre esses dados correspondentes aos 400 JSONs em duas visões:
     - VISÃO A — Nível de Lâmina / JSON (N = 400 JSONs, composto apenas pelas células do próprio JSON):
       Compara o laudo final do motor (`evaluate_slide`) com o Ground Truth derivado exclusivamente
       das células presentes naquele JSON (gravidade máxima Bethesda R1/R2/R3).
     - VISÃO B — Nível de Célula Individual (N = 3.224 células dos 400 JSONs, além do subconjunto
       estrito de N = 3.119 células cujo ponto nuclear (x, y) cai estritamente dentro da BoundingBox):
       Compara a classificação atribuída pelo motor a cada célula a partir de suas morfometrias
       contra a classe anotada para aquela mesma célula no CSV original do CRIC.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import GlandularBethesdaCategory, SlideInputData


# Ordem canônica de gravidade escamosa no Sistema Bethesda (0 a 5)
CANONICAL_CLASSES: List[str] = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORDINAL_MAP: Dict[str, int] = {c: idx for idx, c in enumerate(CANONICAL_CLASSES)}
ORDINAL_MAP["HSIL com características suspeitas de invasão"] = ORDINAL_MAP["HSIL"]

GLANDULAR_CATEGORIES: Set[str] = {
    c.value for c in GlandularBethesdaCategory if c != GlandularBethesdaCategory.NILM
}

CSV_LABEL_TO_CANONICAL: Dict[str, str] = {
    "Negative for intraepithelial lesion": "NILM",
    "ASC-US": "ASC-US",
    "LSIL": "LSIL",
    "ASC-H": "ASC-H",
    "HSIL": "HSIL",
    "SCC": "CEC",
}


def is_glandular_category(cat: str) -> bool:
    """Indica se a categoria pertence à linhagem glandular (AGC / AIS / Adenocarcinoma)."""
    return (cat in GLANDULAR_CATEGORIES) or cat.startswith(("AGC", "AIS", "Adenocarcinoma"))


def normalize_squamous_category(cat: str) -> Optional[str]:
    """Normaliza variantes da linhagem escamosa para as 6 classes do CRIC; retorna None para não-escamosas."""
    if cat == "HSIL com características suspeitas de invasão":
        return "HSIL"
    if cat in ORDINAL_MAP:
        return cat
    return None


def normalize_engine_category(cat: str) -> Optional[str]:
    """Compatibilidade: delega para `normalize_squamous_category` sem silenciar categorias não-escamosas como NILM."""
    return normalize_squamous_category(cat)


def separate_squamous_and_glandular(
    categories: List[str]
) -> Tuple[List[str], List[str], List[str]]:
    """Separa categorias em (escamosas_normalizadas, glandulares_brutas, outras_nao_escamosas)."""
    squamous: List[str] = []
    glandular: List[str] = []
    other: List[str] = []
    for cat in categories:
        sq = normalize_squamous_category(cat)
        if sq is not None:
            squamous.append(sq)
        elif is_glandular_category(cat):
            glandular.append(cat)
        else:
            other.append(cat)
    return squamous, glandular, other


def aggregate_bethesda_slide_categories(cell_categories: List[str]) -> Tuple[str, List[str]]:
    """
    Aplica as Regras Formais R1, R2 e R3 do Sistema Bethesda à projeção escamosa das categorias:
      - Retorna (max_severity_single_class, canonical_bethesda_set_list)
      - Categorias glandulares/não-escamosas são separadas e não são convertidas em "NILM" na
        normalização individual; na ausência de achado escamoso anormal, a projeção escamosa é NILM.
    """
    if not cell_categories:
        return "NILM", ["NILM"]

    norm_cats, _, _ = separate_squamous_and_glandular(cell_categories)
    active_set = set(norm_cats) - {"NILM"}
    if not active_set:
        return "NILM", ["NILM"]

    max_cat = max(active_set, key=lambda c: ORDINAL_MAP[c])
    has_hsil_plus = any(ORDINAL_MAP[c] >= ORDINAL_MAP["HSIL"] for c in active_set)
    has_lsil = "LSIL" in active_set
    has_asch = "ASC-H" in active_set

    if has_hsil_plus:
        return max_cat, [max_cat]
    if has_lsil and has_asch:
        return "ASC-H", ["LSIL", "ASC-H"]
    return max_cat, [max_cat]


def wilson_confidence_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Calcula o Intervalo de Confiança de 95% de Wilson para uma proporção binomial."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def compute_confusion_matrix(y_true: List[int], y_pred: List[int], num_classes: int = 6) -> List[List[int]]:
    """Retorna matriz de confusão KxK onde linha = Ground Truth (CRIC filtrado) e coluna = Predito pelo Motor."""
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def compute_cohen_kappas(conf_matrix: List[List[int]]) -> Dict[str, float]:
    """Calcula Kappa de Cohen Não-Ponderado, Ponderado Linear e Ponderado Quadrático (QWK)."""
    k = len(conf_matrix)
    n = sum(sum(row) for row in conf_matrix)
    if n == 0:
        return {"unweighted_kappa": 0.0, "linear_weighted_kappa": 0.0, "quadratic_weighted_kappa": 0.0}

    row_totals = [sum(conf_matrix[i]) for i in range(k)]
    col_totals = [sum(conf_matrix[i][j] for i in range(k)) for j in range(k)]

    def _weighted_kappa(power: int) -> float:
        num = 0.0
        den = 0.0
        max_dist = float((k - 1) ** power) if power > 0 else 1.0
        for i in range(k):
            for j in range(k):
                w = (0.0 if i == j else 1.0) if power == 0 else ((abs(i - j) ** power) / max_dist)
                expected = (row_totals[i] * col_totals[j]) / float(n)
                num += w * conf_matrix[i][j]
                den += w * expected
        if den == 0.0:
            return 1.0
        return round(1.0 - (num / den), 4)

    return {
        "unweighted_kappa": _weighted_kappa(0),
        "linear_weighted_kappa": _weighted_kappa(1),
        "quadratic_weighted_kappa": _weighted_kappa(2),
    }


def compute_multiclass_mcc(conf_matrix: List[List[int]]) -> float:
    """Calcula o Coeficiente de Correlação de Matthews (MCC) generalizado para K classes."""
    k = len(conf_matrix)
    n = sum(sum(row) for row in conf_matrix)
    if n == 0:
        return 0.0

    t_k = [sum(conf_matrix[i]) for i in range(k)]
    p_k = [sum(conf_matrix[i][j] for i in range(k)) for j in range(k)]
    c = sum(conf_matrix[i][i] for i in range(k))

    sum_tk_pk = sum(t_k[i] * p_k[i] for i in range(k))
    sum_tk_sq = sum(t_k[i] ** 2 for i in range(k))
    sum_pk_sq = sum(p_k[i] ** 2 for i in range(k))

    cov_xy = (c * n) - sum_tk_pk
    cov_xx = (n ** 2) - sum_tk_sq
    cov_yy = (n ** 2) - sum_pk_sq

    denom = math.sqrt(float(cov_xx) * float(cov_yy))
    if denom == 0.0:
        return 0.0
    return round(cov_xy / denom, 4)


def compute_multiclass_metrics(y_true: List[int], y_pred: List[int], class_names: List[str]) -> Dict[str, Any]:
    """Calcula todas as métricas estatísticas multiclasse, por classe, ordinais e de viés."""
    k = len(class_names)
    n = len(y_true)
    conf = compute_confusion_matrix(y_true, y_pred, k)

    exact_matches = sum(conf[i][i] for i in range(k))
    acc = exact_matches / n if n > 0 else 0.0
    acc_ci_low, acc_ci_high = wilson_confidence_interval(exact_matches, n)

    per_class: Dict[str, Dict[str, Any]] = {}
    recalls: List[float] = []
    precisions: List[float] = []
    specificities: List[float] = []
    f1s: List[float] = []
    supports: List[int] = []

    for i, cname in enumerate(class_names):
        tp = conf[i][i]
        fn = sum(conf[i]) - tp
        fp = sum(conf[r][i] for r in range(k)) - tp
        tn = n - tp - fn - fp

        supp = tp + fn
        pred_cnt = tp + fp

        sens = tp / supp if supp > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / pred_cnt if pred_cnt > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        youden_j = sens + spec - 1.0

        per_class[cname] = {
            "support_true": supp,
            "predicted_count": pred_cnt,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "sensitivity_recall": round(sens, 4),
            "sensitivity_ci95": wilson_confidence_interval(tp, supp),
            "specificity": round(spec, 4),
            "precision_ppv": round(ppv, 4),
            "precision_ci95": wilson_confidence_interval(tp, pred_cnt),
            "npv": round(npv, 4),
            "f1_score": round(f1, 4),
            "youden_index_j": round(youden_j, 4),
        }

        recalls.append(sens)
        precisions.append(ppv)
        specificities.append(spec)
        f1s.append(f1)
        supports.append(supp)

    macro_recall = sum(recalls) / k if k > 0 else 0.0
    macro_precision = sum(precisions) / k if k > 0 else 0.0
    macro_specificity = sum(specificities) / k if k > 0 else 0.0
    macro_f1 = sum(f1s) / k if k > 0 else 0.0

    weighted_recall = sum(r * s for r, s in zip(recalls, supports)) / n if n > 0 else 0.0
    weighted_precision = sum(p * s for p, s in zip(precisions, supports)) / n if n > 0 else 0.0
    weighted_specificity = sum(sp * s for sp, s in zip(specificities, supports)) / n if n > 0 else 0.0
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / n if n > 0 else 0.0

    kappas = compute_cohen_kappas(conf)
    mcc = compute_multiclass_mcc(conf)

    adjacent_matches = sum(1 for t, p in zip(y_true, y_pred) if abs(t - p) <= 1)
    mae_ordinal = sum(abs(t - p) for t, p in zip(y_true, y_pred)) / n if n > 0 else 0.0
    mean_signed_diff = sum((p - t) for t, p in zip(y_true, y_pred)) / n if n > 0 else 0.0
    undercalled = sum(1 for t, p in zip(y_true, y_pred) if p < t)
    overcalled = sum(1 for t, p in zip(y_true, y_pred) if p > t)

    return {
        "n_total": n,
        "exact_match_count": exact_matches,
        "overall_accuracy": round(acc, 4),
        "overall_accuracy_ci95": (acc_ci_low, acc_ci_high),
        "balanced_accuracy": round(macro_recall, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall_sensitivity": round(macro_recall, 4),
        "macro_specificity": round(macro_specificity, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_precision, 4),
        "weighted_recall": round(weighted_recall, 4),
        "weighted_specificity": round(weighted_specificity, 4),
        "weighted_f1": round(weighted_f1, 4),
        "multiclass_mcc": mcc,
        **kappas,
        "adjacent_accuracy_pm1": round(adjacent_matches / n, 4) if n > 0 else 0.0,
        "adjacent_match_count": adjacent_matches,
        "ordinal_mae": round(mae_ordinal, 4),
        "mean_signed_ordinal_diff": round(mean_signed_diff, 4),
        "undercalled_count": undercalled,
        "undercalled_rate": round(undercalled / n, 4) if n > 0 else 0.0,
        "overcalled_count": overcalled,
        "overcalled_rate": round(overcalled / n, 4) if n > 0 else 0.0,
        "confusion_matrix": conf,
        "class_names": class_names,
        "per_class": per_class,
    }


def compute_binary_cutoff_metrics(y_true_ord: List[int], y_pred_ord: List[int], threshold_ord: int, label: str) -> Dict[str, Any]:
    """Calcula métricas estatísticas para um corte clínico binário (>= threshold_ord vs. < threshold_ord)."""
    n = len(y_true_ord)
    y_t = [t >= threshold_ord for t in y_true_ord]
    y_p = [p >= threshold_ord for p in y_pred_ord]

    tp = sum(1 for t, p in zip(y_t, y_p) if t and p)
    tn = sum(1 for t, p in zip(y_t, y_p) if not t and not p)
    fp = sum(1 for t, p in zip(y_t, y_p) if not t and p)
    fn = sum(1 for t, p in zip(y_t, y_p) if t and not p)

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    acc = (tp + tn) / n if n > 0 else 0.0
    bal_acc = 0.5 * (sens + spec)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    youden = sens + spec - 1.0

    mcc_denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0 else 0.0

    if fp == 0 or fn == 0 or tp == 0 or tn == 0:
        dor = ((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5))
    else:
        dor = (tp * tn) / (fp * fn)

    mcnemar_chi2 = ((abs(fp - fn) - 1.0) ** 2) / (fp + fn) if (fp + fn) > 0 else 0.0

    return {
        "cutoff_label": label,
        "threshold_ordinal": threshold_ord,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "prevalence_true": round((tp + fn) / n, 4) if n > 0 else 0.0,
        "positive_rate_pred": round((tp + fp) / n, 4) if n > 0 else 0.0,
        "sensitivity": round(sens, 4),
        "sensitivity_ci95": wilson_confidence_interval(tp, tp + fn),
        "specificity": round(spec, 4),
        "specificity_ci95": wilson_confidence_interval(tn, tn + fp),
        "ppv": round(ppv, 4),
        "ppv_ci95": wilson_confidence_interval(tp, tp + fp),
        "npv": round(npv, 4),
        "npv_ci95": wilson_confidence_interval(tn, tn + fn),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "f1_score": round(f1, 4),
        "youden_j": round(youden, 4),
        "mcc": round(mcc, 4),
        "diagnostic_odds_ratio": round(dor, 2),
        "mcnemar_chi2": round(mcnemar_chi2, 2),
    }


def quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def load_cric_csv_annotations(csv_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Carrega o CSV original do CRIC indexado por slide_id (image_filename sem extensão)."""
    slides_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_filename = row["image_filename"].strip()
            slide_id = Path(img_filename).stem
            raw_label = row["bethesda_system"].strip()
            canonical_label = CSV_LABEL_TO_CANONICAL[raw_label]
            slides_map[slide_id].append({
                "image_id": int(row["image_id"]),
                "image_filename": img_filename,
                "cell_id": int(row["cell_id"]),
                "raw_bethesda": raw_label,
                "canonical_bethesda": canonical_label,
                "ordinal": ORDINAL_MAP[canonical_label],
                "x": float(row["nucleus_x"]),
                "y": float(row["nucleus_y"]),
            })
    return slides_map


def match_json_cells_injective_1to1(
    json_cells: List[Any],
    csv_cells: List[Dict[str, Any]]
) -> List[Tuple[Any, Dict[str, Any], float, bool]]:
    """
    Seleciona no CSV original EXATAMENTE as células que correspondem às células do JSON de morfometria,
    usando pareamento espacial injetivo 1-para-1 (sem repetição de cell_id do CSV):
      - Prioriza candidatos do CSV cujo ponto nuclear (nucleus_x, nucleus_y) esteja contido
        dentro da BoundingBox (xmin..xmax, ymin..ymax) da célula segmentada no JSON.
      - Minimiza a distância euclidiana entre (nucleus_x, nucleus_y) e o centro da BoundingBox.
    """
    candidate_WaitList: List[Tuple[float, float, bool, int, int]] = []
    for j_idx, jc in enumerate(json_cells):
        bb = jc.bbox if hasattr(jc, "bbox") else jc["bbox"]
        xmin = bb.xmin if hasattr(bb, "xmin") else bb["xmin"]
        xmax = bb.xmax if hasattr(bb, "xmax") else bb["xmax"]
        ymin = bb.ymin if hasattr(bb, "ymin") else bb["ymin"]
        ymax = bb.ymax if hasattr(bb, "ymax") else bb["ymax"]

        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)

        for c_idx, cc in enumerate(csv_cells):
            is_inside = (xmin <= cc["x"] <= xmax) and (ymin <= cc["y"] <= ymax)
            dist = math.hypot(cc["x"] - cx, cc["y"] - cy)
            # Custo penaliza pares fora da bbox para garantir prioridade máxima aos pontos contidos na bbox
            cost = dist if is_inside else (10000.0 + dist)
            candidate_WaitList.append((cost, dist, is_inside, j_idx, c_idx))

    candidate_WaitList.sort(key=lambda item: item[0])
    used_json_indices = set()
    used_csv_indices = set()
    matched_by_j_idx: Dict[int, Tuple[Any, Dict[str, Any], float, bool]] = {}

    for _, dist, is_inside, j_idx, c_idx in candidate_WaitList:
        if j_idx not in used_json_indices and c_idx not in used_csv_indices:
            used_json_indices.add(j_idx)
            used_csv_indices.add(c_idx)
            matched_by_j_idx[j_idx] = (json_cells[j_idx], csv_cells[c_idx], dist, is_inside)

    return [matched_by_j_idx[i] for i in range(len(json_cells))]


def extract_stage2_cell_predictions(
    engine: BethesdaDeterministicRuleEngine,
    raw_slide: Dict[str, Any]
) -> Tuple[SlideInputData, Dict[str, str], Dict[str, str]]:
    """
    Executa os Estágios 0, 1, 2 e 3 do motor sobre uma cópia dos dados da lâmina para extrair:
      1) `stage2_preds`: a classe individual atribuída pelo Estágio 2 a cada célula com base em sua morfometria.
      2) `stage3_preds`: a classe individual pós-Estágio 3 (onde candidatas a HSIL em lâminas com < 10 células
         sem flag inequívoca são rebaixadas para ASC-H pela Regra R5, refletindo o comportamento real do motor).
    """
    if hasattr(SlideInputData, "model_validate"):
        data = SlideInputData.model_validate(raw_slide)
    else:
        data = SlideInputData.parse_obj(raw_slide)

    rules_trace = []
    active_thresholds, is_rejected, _ = engine._stage_0_preanalytic_gate(data, rules_trace)
    if is_rejected:
        empty_map = {c.instance_id: "NILM" for c in data.cells}
        return data, dict(empty_map), dict(empty_map)

    engine._stage_1_internal_calibration(data, active_thresholds, rules_trace)
    sq_candidates, _ = engine._stage_2_morphometry_evaluation(data, active_thresholds, rules_trace)
    confirmed_sq, _ = engine._stage_3_uncertainty_and_differential(data, sq_candidates, rules_trace)

    confirmed_values = {c.value if hasattr(c, "value") else str(c) for c in confirmed_sq}
    hsil_confirmed_on_slide = ("HSIL" in confirmed_values)

    stage2_preds: Dict[str, str] = {c.instance_id: "NILM" for c in data.cells}
    stage3_preds: Dict[str, str] = {c.instance_id: "NILM" for c in data.cells}

    for item in sq_candidates:
        cid = item["cell"].instance_id
        cat = item["category"]
        cat_str = cat.value if hasattr(cat, "value") else str(cat)

        if cat_str == "CANDIDATA_ALTO_GRAU":
            mapped_s2 = "HSIL"
            mapped_s3 = "HSIL" if hsil_confirmed_on_slide else "ASC-H"
        elif cat_str == "CANDIDATA_ASC_H":
            mapped_s2 = "ASC-H"
            mapped_s3 = "ASC-H"
        elif cat_str == "HSIL com características suspeitas de invasão":
            mapped_s2 = "HSIL"
            mapped_s3 = "HSIL"
        elif cat_str == "LSIL":
            mapped_s2 = "LSIL"
            mapped_s3 = "LSIL" if "LSIL" in confirmed_values else "ASC-US"
        else:
            mapped_s2 = normalize_squamous_category(cat_str)
            if mapped_s2 is None:
                raise ValueError(f"Categoria escamosa inesperada no Estágio 2: '{cat_str}'")
            mapped_s3 = mapped_s2

        if ORDINAL_MAP.get(mapped_s2, 0) >= ORDINAL_MAP.get(stage2_preds.get(cid, "NILM"), 0):
            stage2_preds[cid] = mapped_s2
        if ORDINAL_MAP.get(mapped_s3, 0) >= ORDINAL_MAP.get(stage3_preds.get(cid, "NILM"), 0):
            stage3_preds[cid] = mapped_s3

    return data, stage2_preds, stage3_preds


def run_matched_morphometry_evaluation() -> Dict[str, Any]:
    config_path = ROOT_DIR / "config" / "thresholds.yaml"
    csv_path = ROOT_DIR / "data" / "cric_original_files" / "classifications.csv"
    morf_dir = ROOT_DIR / "data" / "cric_morfometry"

    engine = BethesdaDeterministicRuleEngine(config_path)
    csv_slides_map = load_cric_csv_annotations(csv_path)
    morf_files = sorted(glob.glob(str(morf_dir / "*.json")))

    if not morf_files:
        raise FileNotFoundError(f"Nenhum JSON encontrado em {morf_dir}")

    # 1. Vetores da Visão A: Nível de Lâmina (N = 400 JSONs, Ground Truth = SOMENTE as células contidas no JSON)
    y_true_slide_ord: List[int] = []
    y_pred_slide_ord: List[int] = []
    exact_set_match_count = 0
    pred_in_slide_cell_classes_count = 0

    # 2. Vetores da Visão B1: Todas as 3.224 células presentes nos 400 JSONs (pareadas 1-para-1 no CSV)
    y_true_cell_all_ord: List[int] = []
    y_pred_cell_s2_all_ord: List[int] = []
    y_pred_cell_s3_all_ord: List[int] = []

    # 3. Vetores da Visão B2: Subconjunto estrito de 3.119 células com (nucleus_x, nucleus_y) dentro da BBox
    y_true_cell_strict_ord: List[int] = []
    y_pred_cell_s2_strict_ord: List[int] = []

    matching_distances: List[float] = []
    filtered_csv_rows: List[Dict[str, Any]] = []
    slide_records: List[Dict[str, Any]] = []
    glandular_fp_slides: List[Dict[str, Any]] = []
    glandular_fp_by_category: Dict[str, int] = defaultdict(int)
    other_non_squamous_slides: List[Dict[str, Any]] = []

    morpho_by_true_class: Dict[str, Dict[str, List[float]]] = {
        c: defaultdict(list) for c in CANONICAL_CLASSES
    }

    for fpath in morf_files:
        with open(fpath, "r", encoding="utf-8") as fp:
            raw_slide = json.load(fp)

        slide_id = raw_slide["slide_id"]
        csv_cells = csv_slides_map.get(slide_id, [])
        if not csv_cells:
            raise KeyError(f"Slide {slide_id} não encontrado em {csv_path}")

        # Executa o motor sobre o JSON da lâmina
        report = engine.evaluate_slide(raw_slide)
        pred_cats_raw = list(report.interpretation.bethesda_categories)
        _, glandular_cats, other_non_sq_cats = separate_squamous_and_glandular(pred_cats_raw)
        pred_max_cat, pred_canonical_set = aggregate_bethesda_slide_categories(pred_cats_raw)
        pred_ord = ORDINAL_MAP[pred_max_cat]

        # Extrai predições celulares e faz o pareamento 1-para-1 com o CSV original
        calibrated_data, stage2_preds, stage3_preds = extract_stage2_cell_predictions(engine, raw_slide)
        matched_pairs = match_json_cells_injective_1to1(calibrated_data.cells, csv_cells)

        json_matched_true_cats: List[str] = []
        for jc, csv_c, dist, is_in in matched_pairs:
            matching_distances.append(dist)
            true_c_cat = csv_c["canonical_bethesda"]
            pred_c_s2 = stage2_preds.get(jc.instance_id, "NILM")
            pred_c_s3 = stage3_preds.get(jc.instance_id, "NILM")

            json_matched_true_cats.append(true_c_cat)
            y_true_cell_all_ord.append(ORDINAL_MAP[true_c_cat])
            y_pred_cell_s2_all_ord.append(ORDINAL_MAP[pred_c_s2])
            y_pred_cell_s3_all_ord.append(ORDINAL_MAP[pred_c_s3])

            if is_in:
                y_true_cell_strict_ord.append(ORDINAL_MAP[true_c_cat])
                y_pred_cell_s2_strict_ord.append(ORDINAL_MAP[pred_c_s2])

            ic_val = jc.irregularity_contour if jc.irregularity_contour is not None else (1.0 - jc.solidity)
            filtered_csv_rows.append({
                "slide_id": slide_id,
                "instance_id": jc.instance_id,
                "cric_image_id": csv_c["image_id"],
                "cric_cell_id": csv_c["cell_id"],
                "nucleus_x": int(csv_c["x"]),
                "nucleus_y": int(csv_c["y"]),
                "bbox_xmin": jc.bbox.xmin,
                "bbox_ymin": jc.bbox.ymin,
                "bbox_xmax": jc.bbox.xmax,
                "bbox_ymax": jc.bbox.ymax,
                "is_nucleus_inside_bbox": is_in,
                "centroid_distance_px": round(dist, 2),
                "area_nuclear": jc.area_nuclear,
                "area_cell": jc.area_cell,
                "ratio_area_normalized": jc.ratio_area_normalized,
                "nc_ratio": jc.nc_ratio,
                "ratio_od_normalized": jc.ratio_od_normalized,
                "solidity": jc.solidity,
                "irregularity_contour": round(float(ic_val), 4),
                "has_perinuclear_halo": jc.has_perinuclear_halo,
                "num_nuclei": jc.num_nuclei,
                "cric_original_bethesda": csv_c["raw_bethesda"],
                "cric_canonical_class": true_c_cat,
                "engine_stage2_cell_class": pred_c_s2,
                "engine_stage3_cell_class": pred_c_s3,
                "exact_cell_match_stage2": (true_c_cat == pred_c_s2),
            })

            m_bucket = morpho_by_true_class[true_c_cat]
            if jc.ratio_area_normalized is not None:
                m_bucket["ratio_area_normalized"].append(float(jc.ratio_area_normalized))
            if jc.nc_ratio is not None:
                m_bucket["nc_ratio"].append(float(jc.nc_ratio))
            if jc.ratio_od_normalized is not None:
                m_bucket["ratio_od_normalized"].append(float(jc.ratio_od_normalized))
            if jc.solidity is not None:
                m_bucket["solidity"].append(float(jc.solidity))
            m_bucket["irregularity_contour"].append(float(ic_val))
            m_bucket["has_halo_or_multinuc"].append(
                1.0 if (jc.has_perinuclear_halo or jc.num_nuclei > 1 or jc.is_binucleated) else 0.0
            )

        # Ground Truth da Lâmina calculado EXCLUSIVAMENTE sobre as células contidas neste JSON
        gt_json_max_cat, gt_json_canonical_set = aggregate_bethesda_slide_categories(json_matched_true_cats)
        gt_json_ord = ORDINAL_MAP[gt_json_max_cat]

        y_true_slide_ord.append(gt_json_ord)
        y_pred_slide_ord.append(pred_ord)

        if glandular_cats:
            for gcat in glandular_cats:
                glandular_fp_by_category[gcat] += 1
            glandular_fp_slides.append({
                "slide_id": slide_id,
                "cric_image_id": csv_cells[0]["image_id"],
                "cric_gt_max_class": gt_json_max_cat,
                "squamous_projected_class": pred_max_cat,
                "glandular_predicted_categories": glandular_cats,
                "engine_predicted_raw_categories": pred_cats_raw,
            })
        if other_non_sq_cats:
            other_non_squamous_slides.append({
                "slide_id": slide_id,
                "cric_image_id": csv_cells[0]["image_id"],
                "cric_gt_max_class": gt_json_max_cat,
                "other_non_squamous_categories": other_non_sq_cats,
                "engine_predicted_raw_categories": pred_cats_raw,
            })

        if set(pred_canonical_set) == set(gt_json_canonical_set) and not glandular_cats and not other_non_sq_cats:
            exact_set_match_count += 1
        if pred_max_cat in set(json_matched_true_cats):
            pred_in_slide_cell_classes_count += 1

        slide_records.append({
            "slide_id": slide_id,
            "image_filename": f"{slide_id}.png",
            "cric_image_id": csv_cells[0]["image_id"],
            "json_cells_count": len(calibrated_data.cells),
            "cric_gt_max_class": gt_json_max_cat,
            "cric_gt_bethesda_set": ";".join(gt_json_canonical_set),
            "cric_gt_unique_cell_classes": ";".join(sorted(set(json_matched_true_cats), key=lambda c: ORDINAL_MAP[c])),
            "engine_predicted_class": pred_max_cat,
            "engine_predicted_raw_categories": ";".join(pred_cats_raw),
            "has_glandular_false_positive": bool(glandular_cats),
            "glandular_fp_categories": ";".join(glandular_cats),
            "exact_match": (pred_ord == gt_json_ord),
            "pred_class_present_among_json_cells": (pred_max_cat in set(json_matched_true_cats)),
        })

    glandular_fp_count = len(glandular_fp_slides)
    glandular_fp_rate = round(glandular_fp_count / len(morf_files), 4) if morf_files else 0.0

    # Métricas Visão A: Lâmina / JSON (somente células contidas nos 400 JSONs)
    slide_metrics = compute_multiclass_metrics(y_true_slide_ord, y_pred_slide_ord, CANONICAL_CLASSES)
    slide_metrics["exact_bethesda_set_match_count"] = exact_set_match_count
    slide_metrics["exact_bethesda_set_match_rate"] = round(exact_set_match_count / len(morf_files), 4)
    slide_metrics["pred_present_in_json_cells_count"] = pred_in_slide_cell_classes_count
    slide_metrics["pred_present_in_json_cells_rate"] = round(pred_in_slide_cell_classes_count / len(morf_files), 4)
    slide_metrics["glandular_false_positives_count"] = glandular_fp_count
    slide_metrics["glandular_false_positives_rate"] = glandular_fp_rate
    slide_metrics["glandular_false_positive_slides"] = glandular_fp_slides
    slide_metrics["binary_cutoffs"] = [
        compute_binary_cutoff_metrics(y_true_slide_ord, y_pred_slide_ord, 1, "Corte 1: Triagem (>= ASC-US vs. NILM)"),
        compute_binary_cutoff_metrics(y_true_slide_ord, y_pred_slide_ord, 2, "Corte 2: Lesão Intraepitelial (>= LSIL vs. < LSIL)"),
        compute_binary_cutoff_metrics(y_true_slide_ord, y_pred_slide_ord, 3, "Corte 3: Alto Grau / Colposcopia (>= ASC-H vs. < ASC-H)"),
        compute_binary_cutoff_metrics(y_true_slide_ord, y_pred_slide_ord, 4, "Corte 4: Lesão Franca Alto Grau (>= HSIL vs. < HSIL)"),
    ]

    # Métricas Visão B1: Célula Individual — Estágio 2 (todas as 3.224 células dos 400 JSONs)
    cell_s2_metrics = compute_multiclass_metrics(y_true_cell_all_ord, y_pred_cell_s2_all_ord, CANONICAL_CLASSES)
    cell_s2_metrics["binary_cutoffs"] = [
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s2_all_ord, 1, "Corte 1 Celular: Atipia Epitelial (>= ASC-US vs. NILM)"),
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s2_all_ord, 2, "Corte 2 Celular: Lesão Intraepitelial (>= LSIL vs. < LSIL)"),
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s2_all_ord, 3, "Corte 3 Celular: Eixo Alto Grau (>= ASC-H vs. < ASC-H)"),
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s2_all_ord, 4, "Corte 4 Celular: Morfologia HSIL+ (>= HSIL vs. < HSIL)"),
    ]

    # Métricas Visão B2: Célula Individual — Pós-Estágio 3 / Regra R5 (todas as 3.224 células dos 400 JSONs)
    cell_s3_metrics = compute_multiclass_metrics(y_true_cell_all_ord, y_pred_cell_s3_all_ord, CANONICAL_CLASSES)
    cell_s3_metrics["binary_cutoffs"] = [
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s3_all_ord, 1, "Corte 1 Celular (Pós-R5): Atipia (>= ASC-US vs. NILM)"),
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s3_all_ord, 2, "Corte 2 Celular (Pós-R5): Lesão (>= LSIL vs. < LSIL)"),
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s3_all_ord, 3, "Corte 3 Celular (Pós-R5): Alto Grau (>= ASC-H vs. < ASC-H)"),
        compute_binary_cutoff_metrics(y_true_cell_all_ord, y_pred_cell_s3_all_ord, 4, "Corte 4 Celular (Pós-R5): HSIL+ (>= HSIL vs. < HSIL)"),
    ]

    # Métricas Visão B3: Subconjunto Estrito In-BBox (N = 3.119 células estritamente dentro da BBox)
    cell_strict_metrics = compute_multiclass_metrics(y_true_cell_strict_ord, y_pred_cell_s2_strict_ord, CANONICAL_CLASSES)

    morphometry_summary_by_class: Dict[str, Any] = {}
    for cname in CANONICAL_CLASSES:
        feats = morpho_by_true_class[cname]
        summary_c: Dict[str, Any] = {"n_cells": len(feats["nc_ratio"])}
        for fname in ["ratio_area_normalized", "nc_ratio", "ratio_od_normalized", "solidity", "irregularity_contour"]:
            vals = sorted(feats[fname])
            if vals:
                summary_c[fname] = {
                    "median": round(quantile(vals, 0.50), 4),
                    "q25": round(quantile(vals, 0.25), 4),
                    "q75": round(quantile(vals, 0.75), 4),
                    "p90": round(quantile(vals, 0.90), 4),
                    "mean": round(statistics.mean(vals), 4),
                }
        halo_vals = feats["has_halo_or_multinuc"]
        summary_c["classic_hpv_cytopathy_rate"] = round(sum(halo_vals) / len(halo_vals), 4) if halo_vals else 0.0
        morphometry_summary_by_class[cname] = summary_c

    return {
        "metadata": {
            "engine_version": engine.engine_version,
            "config_path": str(config_path.relative_to(ROOT_DIR)),
            "csv_ground_truth_path": str(csv_path.relative_to(ROOT_DIR)),
            "morphometry_dir": str(morf_dir.relative_to(ROOT_DIR)),
            "total_morphometry_jsons": len(morf_files),
            "total_matched_cells_in_jsons": len(filtered_csv_rows),
            "strict_inside_bbox_cells_count": len(y_true_cell_strict_ord),
            "strict_inside_bbox_rate": round(len(y_true_cell_strict_ord) / len(filtered_csv_rows), 4),
            "median_centroid_distance_px": round(statistics.median(matching_distances), 2),
            "glandular_false_positives_count": glandular_fp_count,
            "glandular_false_positives_rate": glandular_fp_rate,
        },
        "glandular_false_positives_count": glandular_fp_count,
        "glandular_false_positives_rate": glandular_fp_rate,
        "glandular_false_positives_by_category": dict(glandular_fp_by_category),
        "glandular_false_positive_slides": glandular_fp_slides,
        "other_non_squamous_categories_count": len(other_non_squamous_slides),
        "other_non_squamous_category_slides": other_non_squamous_slides,
        "slide_level_matched_json_only": slide_metrics,
        "cell_level_stage2_matched_json_only": cell_s2_metrics,
        "cell_level_stage3_matched_json_only": cell_s3_metrics,
        "cell_level_strict_inside_bbox_only": cell_strict_metrics,
        "morphometry_distribution_by_true_cric_class": morphometry_summary_by_class,
        "filtered_csv_rows": filtered_csv_rows,
        "slide_predictions_log": slide_records,
    }


def _format_confusion_matrix_ascii(conf: List[List[int]], class_names: List[str]) -> str:
    lines: List[str] = []
    header = f"{'GT (JSON/CSV) \\ Pred':<20} | " + " | ".join(f"{c:>7}" for c in class_names) + " |   Total"
    sep = "-" * len(header)
    lines.append(sep)
    lines.append(header)
    lines.append(sep)
    for i, cname in enumerate(class_names):
        row_str = " | ".join(f"{conf[i][j]:>7d}" for j in range(len(class_names)))
        row_tot = sum(conf[i])
        lines.append(f"{cname:<20} | {row_str} | {row_tot:>7d}")
    lines.append(sep)
    col_tots = [sum(conf[r][c] for r in range(len(class_names))) for c in range(len(class_names))]
    col_str = " | ".join(f"{ct:>7d}" for ct in col_tots)
    grand_tot = sum(col_tots)
    lines.append(f"{'Total Predito':<20} | {col_str} | {grand_tot:>7d}")
    lines.append(sep)
    return "\n".join(lines)


def _print_level_block(title: str, m: Dict[str, Any]) -> None:
    print("\n" + "=" * 105)
    print(f"  {title}")
    print("=" * 105)
    acc_ci = m["overall_accuracy_ci95"]
    print(f"  • Amostras Avaliadas (N):                    {m['n_total']}")
    print(f"  • Acurácia Global (Exact Match 6 classes):   {m['exact_match_count']}/{m['n_total']} ({m['overall_accuracy']*100:.2f}%) [IC 95%: {acc_ci[0]*100:.2f}% - {acc_ci[1]*100:.2f}%]")
    if "exact_bethesda_set_match_rate" in m:
        print(f"  • Concordância Estrita de Conjunto Bethesda: {m['exact_bethesda_set_match_count']}/{m['n_total']} ({m['exact_bethesda_set_match_rate']*100:.2f}%)")
        print(f"  • Classe Predita Presente nas Células JSON:  {m['pred_present_in_json_cells_count']}/{m['n_total']} ({m['pred_present_in_json_cells_rate']*100:.2f}%)")
    print(f"  • Acurácia Adjacente (±1 nível ordinal):     {m['adjacent_match_count']}/{m['n_total']} ({m['adjacent_accuracy_pm1']*100:.2f}%)")
    print(f"  • Acurácia Balanceada (Macro-Recall):        {m['balanced_accuracy']*100:.2f}%")
    print(f"  • F1-Score Macro / Ponderado (Weighted):     {m['macro_f1']*100:.2f}%  /  {m['weighted_f1']*100:.2f}%")
    print(f"  • Precisão Macro / Ponderada (Weighted):     {m['macro_precision']*100:.2f}%  /  {m['weighted_precision']*100:.2f}%")
    print(f"  • Especificidade Média (Macro / Weighted):   {m['macro_specificity']*100:.2f}%  /  {m['weighted_specificity']*100:.2f}%")
    print(f"  • Coeficiente de Matthews Multiclasse (MCC): {m['multiclass_mcc']:.4f}")
    print(f"  • Kappa de Cohen Não-Ponderado (Nominal):    {m['unweighted_kappa']:.4f}")
    print(f"  • Kappa de Cohen Ponderado Linear:           {m['linear_weighted_kappa']:.4f}")
    print(f"  • Kappa de Cohen Ponderado Quadrático (QWK): {m['quadratic_weighted_kappa']:.4f}")
    print(f"  • Erro Médio Absoluto Ordinal (MAE):         {m['ordinal_mae']:.4f} níveis (Viés direcional médio: {m['mean_signed_ordinal_diff']:+.4f})")
    print(f"  • Taxa de Subdiagnóstico (Under-calling):    {m['undercalled_count']}/{m['n_total']} ({m['undercalled_rate']*100:.2f}%)")
    print(f"  • Taxa de Superdiagnóstico (Over-calling):   {m['overcalled_count']}/{m['n_total']} ({m['overcalled_rate']*100:.2f}%)")

    print("\n  [MATRIZ DE CONFUSÃO 6x6 — Linhas: Classe Real das Células no JSON | Colunas: Predição do Motor]")
    for line in _format_confusion_matrix_ascii(m["confusion_matrix"], m["class_names"]).splitlines():
        print("  " + line)

    print("\n  [DESEMPENHO DETALHADO POR CLASSE BETHESDA]")
    hdr = f"  {'Classe':<10} | {'N Real':>7} | {'N Pred':>7} | {'TP':>5} | {'FP':>5} | {'FN':>5} | {'Sens (Recall)':>14} | {'Especif.':>9} | {'VPP (Prec)':>11} | {'VPN':>8} | {'F1-Score':>9} | {'Youden J':>8}"
    print("  " + "-" * (len(hdr) - 2))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for cname in m["class_names"]:
        pc = m["per_class"][cname]
        print(
            f"  {cname:<10} | {pc['support_true']:>7d} | {pc['predicted_count']:>7d} | "
            f"{pc['TP']:>5d} | {pc['FP']:>5d} | {pc['FN']:>5d} | "
            f"{pc['sensitivity_recall']*100:>13.2f}% | {pc['specificity']*100:>8.2f}% | "
            f"{pc['precision_ppv']*100:>10.2f}% | {pc['npv']*100:>7.2f}% | "
            f"{pc['f1_score']*100:>8.2f}% | {pc['youden_index_j']:>+8.4f}"
        )
    print("  " + "-" * (len(hdr) - 2))

    if "binary_cutoffs" in m:
        print("\n  [DESEMPENHO NOS CORTES CLÍNICOS BINÁRIOS DO SISTEMA BETHESDA]")
        bhdr = f"  {'Corte Clínico':<56} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'TN':>4} | {'Sens.':>7} | {'Espec.':>7} | {'VPP':>7} | {'VPN':>7} | {'F1':>7} | {'MCC':>7}"
        print("  " + "-" * (len(bhdr) - 2))
        print(bhdr)
        print("  " + "-" * (len(bhdr) - 2))
        for bc in m["binary_cutoffs"]:
            print(
                f"  {bc['cutoff_label']:<56} | {bc['TP']:>4d} | {bc['FP']:>4d} | {bc['FN']:>4d} | {bc['TN']:>4d} | "
                f"{bc['sensitivity']*100:>6.2f}% | {bc['specificity']*100:>6.2f}% | "
                f"{bc['ppv']*100:>6.2f}% | {bc['npv']*100:>6.2f}% | "
                f"{bc['f1_score']*100:>6.2f}% | {bc['mcc']:>+7.4f}"
            )
        print("  " + "-" * (len(bhdr) - 2))


def generate_markdown_report(results: Dict[str, Any]) -> str:
    meta = results["metadata"]
    sl = results["slide_level_matched_json_only"]
    cs2 = results["cell_level_stage2_matched_json_only"]
    cs3 = results["cell_level_stage3_matched_json_only"]
    cstrict = results["cell_level_strict_inside_bbox_only"]
    morph = results["morphometry_distribution_by_true_cric_class"]
    glandular_fp_count = results.get("glandular_false_positives_count", 0)
    glandular_fp_rate = results.get("glandular_false_positives_rate", 0.0)
    glandular_fp_by_cat = results.get("glandular_false_positives_by_category", {})
    glandular_fp_slides = results.get("glandular_false_positive_slides", [])

    lines: List[str] = [
        "# Relatório de Avaliação Estatística Restrita aos 400 JSONs de Morfometria vs. Classes Correspondentes no CSV Original CRIC",
        "",
        "## 1. Seleção Estrita das Células Correspondentes nos 400 JSONs de Morfometria",
        f"- **Versão do Motor**: `{meta['engine_version']}` (`{meta['config_path']}`)",
        f"- **Arquivos Avaliados**: `{meta['total_morphometry_jsons']}` JSONs em `{meta['morphometry_dir']}`",
        f"- **Células Selecionadas no CSV Original (`{meta['csv_ground_truth_path']}`)**: Foram filtradas **somente as `{meta['total_matched_cells_in_jsons']}` células que estão contidas nos 400 JSONs de morfometria** (pareamento injetivo 1-para-1 entre a `BoundingBox` de cada célula do JSON e as coordenadas `nucleus_x, nucleus_y` do CSV original).",
        f"- **Subconjunto Estrito In-BBox**: `{meta['strict_inside_bbox_cells_count']}/{meta['total_matched_cells_in_jsons']}` células (`{meta['strict_inside_bbox_rate']*100:.2f}%`) possuem o ponto nuclear `(nucleus_x, nucleus_y)` estritamente dentro da `BoundingBox` (distância mediana ao centroide = `{meta['median_centroid_distance_px']} px`).",
        f"- **Falsos Positivos Glandulares (`glandular_false_positives_count`)**: `{glandular_fp_count}/{meta['total_morphometry_jsons']}` lâminas (`{glandular_fp_rate*100:.2f}%`)",
        "- **CSV Filtrado Exportado**: `tests/cric_csv_evaluation/results/cric_filtered_morphometry_cells.csv`",
        "",
        "---",
        "",
        "## 2. Síntese das Métricas Estatísticas (Exclusivamente Células Presentes nos 400 JSONs)",
        "",
        "| Métrica Estatística | Visão A: Por Lâmina/JSON (N=400 JSONs) | Visão B1: Por Célula — Estágio 2 (N=3.224) | Visão B2: Por Célula — Pós-Regra R5 (N=3.224) | Visão B3: Por Célula Estrita In-BBox (N=3.119) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Acurácia Global (Exact Match 6 classes)** | **`{sl['overall_accuracy']*100:.2f}%`** ({sl['exact_match_count']}/400) | **`{cs2['overall_accuracy']*100:.2f}%`** ({cs2['exact_match_count']}/3224) | **`{cs3['overall_accuracy']*100:.2f}%`** ({cs3['exact_match_count']}/3224) | **`{cstrict['overall_accuracy']*100:.2f}%`** ({cstrict['exact_match_count']}/3119) |",
        f"| **IC 95% (Wilson) da Acurácia** | `[{sl['overall_accuracy_ci95'][0]*100:.2f}%, {sl['overall_accuracy_ci95'][1]*100:.2f}%]` | `[{cs2['overall_accuracy_ci95'][0]*100:.2f}%, {cs2['overall_accuracy_ci95'][1]*100:.2f}%]` | `[{cs3['overall_accuracy_ci95'][0]*100:.2f}%, {cs3['overall_accuracy_ci95'][1]*100:.2f}%]` | `[{cstrict['overall_accuracy_ci95'][0]*100:.2f}%, {cstrict['overall_accuracy_ci95'][1]*100:.2f}%]` |",
        f"| **Acurácia Adjacente (±1 nível ordinal)** | `{sl['adjacent_accuracy_pm1']*100:.2f}%` | `{cs2['adjacent_accuracy_pm1']*100:.2f}%` | `{cs3['adjacent_accuracy_pm1']*100:.2f}%` | `{cstrict['adjacent_accuracy_pm1']*100:.2f}%` |",
        f"| **Acurácia Balanceada (Macro-Recall)** | `{sl['balanced_accuracy']*100:.2f}%` | `{cs2['balanced_accuracy']*100:.2f}%` | `{cs3['balanced_accuracy']*100:.2f}%` | `{cstrict['balanced_accuracy']*100:.2f}%` |",
        f"| **Macro F1-Score** | `{sl['macro_f1']*100:.2f}%` | `{cs2['macro_f1']*100:.2f}%` | `{cs3['macro_f1']*100:.2f}%` | `{cstrict['macro_f1']*100:.2f}%` |",
        f"| **Weighted F1-Score** | `{sl['weighted_f1']*100:.2f}%` | `{cs2['weighted_f1']*100:.2f}%` | `{cs3['weighted_f1']*100:.2f}%` | `{cstrict['weighted_f1']*100:.2f}%` |",
        f"| **Macro Precisão (VPP)** | `{sl['macro_precision']*100:.2f}%` | `{cs2['macro_precision']*100:.2f}%` | `{cs3['macro_precision']*100:.2f}%` | `{cstrict['macro_precision']*100:.2f}%` |",
        f"| **Macro Especificidade** | `{sl['macro_specificity']*100:.2f}%` | `{cs2['macro_specificity']*100:.2f}%` | `{cs3['macro_specificity']*100:.2f}%` | `{cstrict['macro_specificity']*100:.2f}%` |",
        f"| **Matthews Correlation Coefficient (MCC)** | `{sl['multiclass_mcc']:.4f}` | `{cs2['multiclass_mcc']:.4f}` | `{cs3['multiclass_mcc']:.4f}` | `{cstrict['multiclass_mcc']:.4f}` |",
        f"| **Kappa de Cohen Não-Ponderado** | `{sl['unweighted_kappa']:.4f}` | `{cs2['unweighted_kappa']:.4f}` | `{cs3['unweighted_kappa']:.4f}` | `{cstrict['unweighted_kappa']:.4f}` |",
        f"| **Kappa de Cohen Ponderado Linear** | `{sl['linear_weighted_kappa']:.4f}` | `{cs2['linear_weighted_kappa']:.4f}` | `{cs3['linear_weighted_kappa']:.4f}` | `{cstrict['linear_weighted_kappa']:.4f}` |",
        f"| **Quadratic Weighted Kappa (QWK)** | `{sl['quadratic_weighted_kappa']:.4f}` | `{cs2['quadratic_weighted_kappa']:.4f}` | `{cs3['quadratic_weighted_kappa']:.4f}` | `{cstrict['quadratic_weighted_kappa']:.4f}` |",
        f"| **Erro Médio Absoluto Ordinal (MAE)** | `{sl['ordinal_mae']:.4f}` | `{cs2['ordinal_mae']:.4f}` | `{cs3['ordinal_mae']:.4f}` | `{cstrict['ordinal_mae']:.4f}` |",
        f"| **Taxa de Subdiagnóstico (Under-calling)** | `{sl['undercalled_rate']*100:.2f}%` ({sl['undercalled_count']}/400) | `{cs2['undercalled_rate']*100:.2f}%` ({cs2['undercalled_count']}/3224) | `{cs3['undercalled_rate']*100:.2f}%` ({cs3['undercalled_count']}/3224) | `{cstrict['undercalled_rate']*100:.2f}%` ({cstrict['undercalled_count']}/3119) |",
        f"| **Taxa de Superdiagnóstico (Over-calling)** | `{sl['overcalled_rate']*100:.2f}%` ({sl['overcalled_count']}/400) | `{cs2['overcalled_rate']*100:.2f}%` ({cs2['overcalled_count']}/3224) | `{cs3['overcalled_rate']*100:.2f}%` ({cs3['overcalled_count']}/3224) | `{cstrict['overcalled_rate']*100:.2f}%` ({cstrict['overcalled_count']}/3119) |",
        "",
    ]

    for lvl_title, m in [
        ("3. Visão A — Avaliação por Lâmina/JSON Usando Exclusivamente as Células do JSON (N = 400 JSONs)", sl),
        ("4. Visão B1 — Avaliação por Célula Individual dos JSONs no Estágio 2 (N = 3.224 Células)", cs2),
        ("5. Visão B2 — Avaliação por Célula Individual dos JSONs Pós-Estágio 3 / Regra R5 (N = 3.224 Células)", cs3),
    ]:
        lines.extend([
            "---",
            "",
            f"## {lvl_title}",
            "",
            "### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)",
            "```text",
            _format_confusion_matrix_ascii(m["confusion_matrix"], m["class_names"]),
            "```",
            "",
            "### Métricas por Classe Bethesda",
            "",
            "| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cname in m["class_names"]:
            pc = m["per_class"][cname]
            lines.append(
                f"| **{cname}** | {pc['support_true']} | {pc['predicted_count']} | {pc['TP']} | {pc['FP']} | {pc['FN']} | {pc['TN']} | "
                f"`{pc['sensitivity_recall']*100:.2f}%` | `{pc['specificity']*100:.2f}%` | `{pc['precision_ppv']*100:.2f}%` | "
                f"`{pc['npv']*100:.2f}%` | `{pc['f1_score']*100:.2f}%` | `{pc['youden_index_j']:+.4f}` |"
            )
        lines.extend([
            "",
            "### Cortes Clínicos Binários (Bethesda TBS 2014)",
            "",
            "| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\\chi^2$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for bc in m["binary_cutoffs"]:
            lines.append(
                f"| **{bc['cutoff_label']}** | {bc['TP']} | {bc['FP']} | {bc['FN']} | {bc['TN']} | "
                f"`{bc['sensitivity']*100:.2f}%` | `{bc['specificity']*100:.2f}%` | `{bc['ppv']*100:.2f}%` | `{bc['npv']*100:.2f}%` | "
                f"`{bc['f1_score']*100:.2f}%` | `{bc['balanced_accuracy']*100:.2f}%` | `{bc['mcc']:+.4f}` | `{bc['diagnostic_odds_ratio']}` | `{bc['mcnemar_chi2']}` |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 6. Diagnóstico Morfométrico das 3.224 Células dos JSONs por Classe Real do CRIC",
        "",
        "| Classe Real CRIC | N Células no JSON | $A_{rel}$ Mediana (IIQ) | $N/C$ Mediana (IIQ) | $H_{rel}$ Mediana (IIQ) | Solidez $S_n$ Mediana (IIQ) | Irreg. $I_c$ Mediana (IIQ) | % Halo/Multinuc. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cname in CANONICAL_CLASSES:
        mc = morph[cname]
        arel = mc["ratio_area_normalized"]
        nc = mc["nc_ratio"]
        od = mc["ratio_od_normalized"]
        sol = mc["solidity"]
        ic = mc["irregularity_contour"]
        lines.append(
            f"| **{cname}** | {mc['n_cells']} | "
            f"`{arel['median']:.3f}` ({arel['q25']:.3f}–{arel['q75']:.3f}) | "
            f"`{nc['median']:.3f}` ({nc['q25']:.3f}–{nc['q75']:.3f}) | "
            f"`{od['median']:.3f}` ({od['q25']:.3f}–{od['q75']:.3f}) | "
            f"`{sol['median']:.3f}` ({sol['q25']:.3f}–{sol['q75']:.3f}) | "
            f"`{ic['median']:.3f}` ({ic['q25']:.3f}–{ic['q75']:.3f}) | "
            f"`{mc['classic_hpv_cytopathy_rate']*100:.1f}%` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 7. Rastreamento Explícito de Falsos Positivos Glandulares (`glandular_false_positives_count` / `glandular_false_positive_slides`)",
        "",
        f"- **Total de lâminas CRIC com emissão glandular (`glandular_false_positives_count`)**: `{glandular_fp_count}/{meta['total_morphometry_jsons']}` (`{glandular_fp_rate*100:.2f}%`)",
    ])
    if glandular_fp_by_cat:
        cat_summary = ", ".join(f"`{k}`: {v}" for k, v in sorted(glandular_fp_by_cat.items()))
        lines.append(f"- **Distribuição por categoria glandular**: {cat_summary}")
    if glandular_fp_slides:
        lines.extend([
            "",
            "| Slide ID | CRIC Image ID | GT Escamoso CRIC | Projeção Escamosa Motor | Categorias Glandulares Emitidas | Categorias Brutas do Motor |",
            "| :--- | :---: | :---: | :---: | :--- | :--- |",
        ])
        for item in glandular_fp_slides:
            g_str = "; ".join(item["glandular_predicted_categories"])
            raw_str = "; ".join(item["engine_predicted_raw_categories"])
            lines.append(
                f"| `{item['slide_id']}` | {item['cric_image_id']} | `{item['cric_gt_max_class']}` | "
                f"`{item['squamous_projected_class']}` | `{g_str}` | `{raw_str}` |"
            )
    else:
        lines.append("- **Lâminas afetadas (`glandular_false_positive_slides`)**: Nenhuma lâmina apresentou falso-positivo glandular.")

    return "\n".join(lines) + "\n"


def main() -> None:
    results = run_matched_morphometry_evaluation()
    meta = results["metadata"]

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Salva o CSV filtrado contendo SOMENTE as 3.224 células presentes nos 400 JSONs de morfometria
    filtered_csv_path = out_dir / "cric_filtered_morphometry_cells.csv"
    rows = results["filtered_csv_rows"]
    if rows:
        with open(filtered_csv_path, "w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Salva o CSV de 400 linhas (1 linha por JSON/lâmina)
    slides_csv_path = out_dir / "cric_400_slides_summary.csv"
    slide_rows = results["slide_predictions_log"]
    if slide_rows:
        with open(slides_csv_path, "w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(slide_rows[0].keys()))
            writer.writeheader()
            writer.writerows(slide_rows)

    # Remove filtered_csv_rows do JSON de resumo apenas para mantê-lo enxuto, ou mantém completo
    json_out = out_dir / "cric_csv_evaluation_report.json"
    md_out = out_dir / "cric_csv_evaluation_report.md"

    with open(json_out, "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)

    with open(md_out, "w", encoding="utf-8") as fp:
        fp.write(generate_markdown_report(results))

    print("=" * 105)
    print("  AVALIAÇÃO RESTRITA AOS 400 JSONS DE MORFOMETRIA (APENAS CÉLULAS PRESENTES NOS JSONS)")
    print("=" * 105)
    print(f"  • Versão do Motor:                              {meta['engine_version']} ({meta['config_path']})")
    print(f"  • Total de JSONs de Morfometria Avaliados:      {meta['total_morphometry_jsons']} JSONs ({meta['morphometry_dir']})")
    print(f"  • Células dos JSONs Selecionadas no CSV (1:1):  {meta['total_matched_cells_in_jsons']} células (descartadas as 8.310 células sem morfometria)")
    print(f"  • Células Estritamente Dentro da BBox:          {meta['strict_inside_bbox_cells_count']}/{meta['total_matched_cells_in_jsons']} ({meta['strict_inside_bbox_rate']*100:.2f}%)")
    print(f"  • Falsos Positivos Glandulares (Lâminas CRIC):  {results['glandular_false_positives_count']}/{meta['total_morphometry_jsons']} ({results['glandular_false_positives_rate']*100:.2f}%)")

    _print_level_block(
        "VISÃO A — POR LÂMINA / JSON (N = 400 JSONs | Ground Truth = Apenas Células Contidas no JSON)",
        results["slide_level_matched_json_only"]
    )
    _print_level_block(
        "VISÃO B1 — POR CÉLULA DOS JSONS (N = 3.224 Células | Classificação Morfométrica Estágio 2 vs. CSV)",
        results["cell_level_stage2_matched_json_only"]
    )
    _print_level_block(
        "VISÃO B2 — POR CÉLULA DOS JSONS (N = 3.224 Células | Classificação Pós-Estágio 3 / Regra R5 vs. CSV)",
        results["cell_level_stage3_matched_json_only"]
    )

    print("\n" + "=" * 105)
    print("  [ARQUIVOS GERADOS]")
    print(f"  • CSV Filtrado (3.224 células dos JSONs): {filtered_csv_path.relative_to(ROOT_DIR)}")
    print(f"  • Relatório JSON estruturado:             {json_out.relative_to(ROOT_DIR)}")
    print(f"  • Relatório Markdown/Tabelas:             {md_out.relative_to(ROOT_DIR)}")
    print("=" * 105)


if __name__ == "__main__":
    main()
