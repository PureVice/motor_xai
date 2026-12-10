"""
Script de Validação Científica e Estatística do Motor de Regras Determinístico Bethesda
sobre a Amostra Estratificada de 35 JSONs Mockados e seu Ground Truth Normativo.
Localização: tests/validation/evaluate_groundtruth.py

Executa e avalia rigorosamente:
  1. NÍVEL CELULAR (N = 287 células hipotéticas nos 35 JSONs):
     - Comparação célula a célula entre o gabarito Bethesda esperado e a saída do motor
       no Estágio 2 (Morfometria Pura) e no Estágio 3 (Pós-Regra R5 Populacional/Incerteza).
     - Matriz de Confusão 6x6, Acurácia Global (IC 95% de Wilson), Acurácia Balanceada,
       Macro F1-Score, Matthews Correlation Coefficient (MCC) e Quadratic Weighted Kappa (QWK).
  2. NÍVEL DE CLUSTERS GLANDULARES 3D (Ramo 2B):
     - Verificação de concordância nas categorias glandulares (AGC, AGC favor neoplasia, AIS, Adenocarcinoma).
  3. NÍVEL DE LÂMINA INTEIRA (N = 35 lâminas estratificadas em 7 estratos clínicos):
     - Concordância Exata de Categorias Bethesda (incluindo coexistência R3 LSIL+ASC-H e R4 Escamoso+Glandular).
     - Concordância do Portão Pré-Analítico (Estágio 0) e Adequabilidade c/ Revogação (Camada A).
     - Métricas estratificadas por partição (DEV_CALIBRATION vs. TEST_HOLDOUT) e pelos 7 estratos.
     - Sensibilidade, Especificidade, VPP, VPN e F1-Score nos 4 Cortes Clínicos do Bethesda (TBS 2014).
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import (
    AdequacyStatus,
    GeneralCategorization,
    GlandularBethesdaCategory,
    OtherMalignantBethesdaCategory,
    SlideInputData,
    SquamousBethesdaCategory,
)

CANONICAL_CELL_CLASSES: List[str] = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
CELL_ORDINAL_MAP: Dict[str, int] = {c: idx for idx, c in enumerate(CANONICAL_CELL_CLASSES)}
CELL_ORDINAL_MAP["HSIL com características suspeitas de invasão"] = CELL_ORDINAL_MAP["HSIL"]

SLIDE_ORDINAL_SEVERITY: Dict[str, int] = {
    "NILM": 0,
    "ASC-US": 1,
    "LSIL": 2,
    "ASC-H": 3,
    "AGC (sem outra especificação / NOS)": 3,
    "AGC (origem endocervical)": 3,
    "AGC (origem endometrial)": 3,
    "AGC favorecendo neoplasia": 4,
    "HSIL": 4,
    "AIS": 4,
    "HSIL com características suspeitas de invasão": 5,
    "CEC": 5,
    "Adenocarcinoma": 5,
    "Adenocarcinoma endocervical": 5,
    "Adenocarcinoma endometrial": 5,
    "Adenocarcinoma extrauterino": 5,
    "Adenocarcinoma (sem outra especificação / NOS)": 5,
    "Outras neoplasias malignas": 5,
}


def normalize_cell_category(cat: str) -> str:
    """Agrupa subcategorias celulares nas 6 classes escamosas canônicas para a matriz 6x6."""
    if cat == "HSIL com características suspeitas de invasão":
        return "HSIL"
    if cat in CELL_ORDINAL_MAP:
        return cat
    return "NILM"


def get_max_slide_severity(categories: List[str]) -> int:
    if not categories:
        return 0
    severities: List[int] = []
    for c in categories:
        if c in SLIDE_ORDINAL_SEVERITY:
            severities.append(SLIDE_ORDINAL_SEVERITY[c])
        elif c.startswith("Outras neoplasias malignas"):
            severities.append(SLIDE_ORDINAL_SEVERITY["Outras neoplasias malignas"])
        else:
            severities.append(0)
    return max(severities)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Intervalo de Confiança de Wilson a 95% para proporção binomial."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def compute_confusion_matrix(y_true: List[int], y_pred: List[int], k: int = 6) -> List[List[int]]:
    matrix = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < k and 0 <= p < k:
            matrix[t][p] += 1
    return matrix


def compute_mcc(conf: List[List[int]]) -> float:
    """Coeficiente de Correlação de Matthews (MCC) generalizado para K classes."""
    k = len(conf)
    n = sum(sum(r) for r in conf)
    if n == 0:
        return 0.0
    c = sum(conf[i][i] for i in range(k))
    t_k = [sum(conf[i]) for i in range(k)]
    p_k = [sum(conf[r][i] for r in range(k)) for i in range(k)]
    cov_xy = c * n - sum(t_k[i] * p_k[i] for i in range(k))
    cov_xx = n * n - sum(t * t for t in t_k)
    cov_yy = n * n - sum(p * p for p in p_k)
    denom = math.sqrt(float(cov_xx) * float(cov_yy))
    return round(cov_xy / denom, 4) if denom > 0 else 0.0


def compute_multiclass_stats(conf: List[List[int]], class_names: List[str]) -> Dict[str, Any]:
    k = len(class_names)
    n = sum(sum(r) for r in conf)
    if n == 0:
        return {}

    exact = sum(conf[i][i] for i in range(k))
    acc = exact / n
    ci_low, ci_high = wilson_ci(exact, n)

    per_class = {}
    recalls, precisions, specificities, f1s = [], [], [], []

    for i, cname in enumerate(class_names):
        tp = conf[i][i]
        fn = sum(conf[i]) - tp
        fp = sum(conf[r][i] for r in range(k)) - tp
        tn = n - tp - fn - fp

        supp = tp + fn
        pred_cnt = tp + fp

        sens = tp / supp if supp > 0 else 1.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        ppv = tp / pred_cnt if pred_cnt > 0 else 1.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0

        per_class[cname] = {
            "support": supp,
            "predicted": pred_cnt,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(ppv, 4),
            "f1_score": round(f1, 4),
        }
        if supp > 0:
            recalls.append(sens)
            precisions.append(ppv)
            specificities.append(spec)
            f1s.append(f1)

    # Quadratic Weighted Kappa (QWK)
    num, den = 0.0, 0.0
    row_t = [sum(conf[i]) for i in range(k)]
    col_t = [sum(conf[r][i] for r in range(k)) for i in range(k)]
    max_d2 = float((k - 1) ** 2)
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / max_d2
            e = (row_t[i] * col_t[j]) / float(n)
            num += w * conf[i][j]
            den += w * e
    qwk = round(1.0 - (num / den), 4) if den > 0 else 1.0

    return {
        "n": n,
        "exact_matches": exact,
        "accuracy": round(acc, 4),
        "accuracy_ci95": (ci_low, ci_high),
        "macro_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "macro_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "macro_specificity": round(sum(specificities) / len(specificities), 4) if specificities else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "mcc": compute_mcc(conf),
        "qwk": qwk,
        "per_class": per_class,
        "matrix": conf,
    }


def compute_binary_cutoff_metrics(y_true_bin: List[bool], y_pred_bin: List[bool]) -> Dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t and p)
    tn = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if (not t) and (not p))
    fp = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t and (not p))

    sens = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 1.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1": round(f1, 4),
    }


def extract_engine_cell_and_cluster_predictions(
    engine: BethesdaDeterministicRuleEngine,
    raw_slide: Dict[str, Any]
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """
    Executa os Estágios 0, 1, 2 e 3 sobre o JSON da lâmina para obter:
      - `stage2_cell_preds`: predição individual de cada célula no Estágio 2 (morfometria direta).
      - `stage3_cell_preds`: predição individual pós-Regra R5 no Estágio 3.
      - `cluster_preds`: predição individual de cada cluster glandular no Ramo 2B.
    """
    data = SlideInputData.model_validate(raw_slide) if hasattr(SlideInputData, "model_validate") else SlideInputData.parse_obj(raw_slide)
    traces = []
    active_thresholds, is_rej, _ = engine._stage_0_preanalytic_gate(data, traces)
    if is_rej:
        empty_c = {c.instance_id: "NILM" for c in data.cells}
        empty_cl = {cl.cluster_id: "NILM" for cl in data.clusters}
        return empty_c, empty_c, empty_cl

    engine._stage_1_internal_calibration(data, active_thresholds, traces)
    sq_candidates, gl_candidates = engine._stage_2_morphometry_evaluation(data, active_thresholds, traces)
    confirmed_sq, _ = engine._stage_3_uncertainty_and_differential(data, sq_candidates, traces)

    confirmed_values = {c.value if hasattr(c, "value") else str(c) for c in confirmed_sq}
    hsil_confirmed = ("HSIL" in confirmed_values)

    stage2_cell_preds = {c.instance_id: "NILM" for c in data.cells}
    stage3_cell_preds = {c.instance_id: "NILM" for c in data.cells}
    cluster_preds = {cl.cluster_id: "NILM" for cl in data.clusters}

    for item in sq_candidates:
        cid = item["cell"].instance_id
        cat = item["category"]
        cat_str = cat.value if hasattr(cat, "value") else str(cat)

        if cat_str == "CANDIDATA_ALTO_GRAU":
            stage2_cell_preds[cid] = "HSIL"
            stage3_cell_preds[cid] = "HSIL" if hsil_confirmed else "ASC-H"
        elif cat_str == "CANDIDATA_ASC_H":
            stage2_cell_preds[cid] = "ASC-H"
            stage3_cell_preds[cid] = "ASC-H"
        elif cat_str == "LSIL":
            stage2_cell_preds[cid] = "LSIL"
            stage3_cell_preds[cid] = "LSIL" if ("LSIL" in confirmed_values) else "ASC-US"
        else:
            stage2_cell_preds[cid] = cat_str
            stage3_cell_preds[cid] = cat_str

    for g_item in gl_candidates:
        cl_obj = g_item.get("cluster")
        if cl_obj is not None:
            cat = g_item["category"]
            cluster_preds[cl_obj.cluster_id] = cat.value if hasattr(cat, "value") else str(cat)

    return stage2_cell_preds, stage3_cell_preds, cluster_preds


def print_confusion_matrix_ascii(conf: List[List[int]], classes: List[str]):
    header = f"{'GT \\ Pred':<10} | " + " | ".join(f"{c:>7}" for c in classes) + " | Total"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    col_totals = [0] * len(classes)
    for i, rname in enumerate(classes):
        row_str = f"{rname:<10} | " + " | ".join(f"{conf[i][j]:>7}" for j in range(len(classes)))
        print(f"{row_str} | {sum(conf[i]):>5}")
        for j in range(len(classes)):
            col_totals[j] += conf[i][j]
    print("-" * len(header))
    tot_str = f"{'Total Pred':<10} | " + " | ".join(f"{col_totals[j]:>7}" for j in range(len(classes)))
    print(f"{tot_str} | {sum(col_totals):>5}")
    print("-" * len(header))


def run_benchmark(gt_path: Path, config_path: Path) -> Dict[str, Any]:
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_bundle = json.load(f)

    engine = BethesdaDeterministicRuleEngine(config_path)
    samples = gt_bundle["samples"]

    cell_y_true_s2: List[int] = []
    cell_y_pred_s2: List[int] = []
    cell_y_true_s3: List[int] = []
    cell_y_pred_s3: List[int] = []
    cell_exact_raw_s2 = 0
    cell_exact_raw_s3 = 0
    total_cells_evaluated = 0
    cell_mismatches: List[Dict[str, Any]] = []

    cluster_matches = 0
    total_clusters_evaluated = 0

    slide_evals: List[Dict[str, Any]] = []
    slide_y_true_ord: List[int] = []
    slide_y_pred_ord: List[int] = []

    emitted_bethesda_categories: Set[str] = set()
    emitted_adequacy_statuses: Set[str] = set()
    emitted_general_categorizations: Set[str] = set()
    triggered_rule_ids: Set[str] = set()

    for s in samples:
        slide_id = s["slide_id"]
        json_path = ROOT_DIR / s["file_path"]
        with open(json_path, "r", encoding="utf-8") as f:
            raw_slide = json.load(f)

        # 1. Executa motor na lâmina inteira
        report = engine.evaluate_slide(raw_slide)
        pred_adequacy = report.adequacy.status.value if hasattr(report.adequacy.status, "value") else str(report.adequacy.status)
        pred_revocation = bool(report.adequacy.revocation_applied)
        pred_cats = list(report.interpretation.bethesda_categories) if report.interpretation else []

        emitted_adequacy_statuses.add(pred_adequacy)
        if report.general_categorization:
            emitted_general_categorizations.add(report.general_categorization.value)
        for c_em in pred_cats:
            emitted_bethesda_categories.add(c_em)
        for tr in report.audit_log.rules_fired:
            triggered_rule_ids.add(tr.rule_id)

        exp_slide = s["expected_slide_ground_truth"]
        exp_adequacy = exp_slide["adequacy_status"]
        exp_revocation = bool(exp_slide["revocation_applied"])
        exp_cats = list(exp_slide["bethesda_categories"])

        adequacy_ok = (pred_adequacy == exp_adequacy)
        revocation_ok = (pred_revocation == exp_revocation)
        cats_ok = (pred_cats == exp_cats)
        full_slide_ok = adequacy_ok and revocation_ok and cats_ok

        if not raw_slide.get("is_broken", False) and exp_adequacy == "SATISFATÓRIA PARA AVALIAÇÃO":
            slide_y_true_ord.append(get_max_slide_severity(exp_cats))
            slide_y_pred_ord.append(get_max_slide_severity(pred_cats))

        slide_evals.append({
            "sample_index": s["sample_index"],
            "slide_id": slide_id,
            "split": s["split"],
            "stratum": s["stratum"],
            "title": s.get("title", ""),
            "expected_adequacy": exp_adequacy,
            "predicted_adequacy": pred_adequacy,
            "adequacy_match": adequacy_ok,
            "expected_revocation": exp_revocation,
            "predicted_revocation": pred_revocation,
            "revocation_match": revocation_ok,
            "expected_categories": exp_cats,
            "predicted_categories": pred_cats,
            "categories_match": cats_ok,
            "full_slide_match": full_slide_ok,
        })

        # 2. Executa avaliação individual de células e clusters
        s2_preds, s3_preds, cl_preds = extract_engine_cell_and_cluster_predictions(engine, raw_slide)

        for c_gt in s["expected_cells_ground_truth"]:
            cid = c_gt["instance_id"]
            exp_c2_raw = c_gt["expected_stage2_class"]
            exp_c3_raw = c_gt["expected_stage3_class"]
            pred_c2_raw = s2_preds.get(cid, "NILM")
            pred_c3_raw = s3_preds.get(cid, "NILM")

            total_cells_evaluated += 1
            if exp_c2_raw == pred_c2_raw:
                cell_exact_raw_s2 += 1
            if exp_c3_raw == pred_c3_raw:
                cell_exact_raw_s3 += 1
            else:
                cell_mismatches.append({
                    "slide_id": slide_id,
                    "instance_id": cid,
                    "expected_s3": exp_c3_raw,
                    "predicted_s3": pred_c3_raw,
                })

            cell_y_true_s2.append(CELL_ORDINAL_MAP[normalize_cell_category(exp_c2_raw)])
            cell_y_pred_s2.append(CELL_ORDINAL_MAP[normalize_cell_category(pred_c2_raw)])

            cell_y_true_s3.append(CELL_ORDINAL_MAP[normalize_cell_category(exp_c3_raw)])
            cell_y_pred_s3.append(CELL_ORDINAL_MAP[normalize_cell_category(pred_c3_raw)])

        for cl_gt in s.get("expected_clusters_ground_truth", []):
            clid = cl_gt["cluster_id"]
            exp_cl = cl_gt["expected_category"]
            pred_cl = cl_preds.get(clid, "NILM")
            total_clusters_evaluated += 1
            if exp_cl == pred_cl:
                cluster_matches += 1

    conf_s2 = compute_confusion_matrix(cell_y_true_s2, cell_y_pred_s2, len(CANONICAL_CELL_CLASSES))
    conf_s3 = compute_confusion_matrix(cell_y_true_s3, cell_y_pred_s3, len(CANONICAL_CELL_CLASSES))
    stats_cell_s2 = compute_multiclass_stats(conf_s2, CANONICAL_CELL_CLASSES)
    stats_cell_s3 = compute_multiclass_stats(conf_s3, CANONICAL_CELL_CLASSES)

    conf_slide = compute_confusion_matrix(slide_y_true_ord, slide_y_pred_ord, 6)
    stats_slide_ord = compute_multiclass_stats(conf_slide, ["N0_NILM", "N1_ASCUS", "N2_LSIL", "N3_ASCH_AGC", "N4_HSIL_AIS", "N5_INVASOR"])

    # Cortes clínicos binários sobre as lâminas satisfatórias
    sat_slides = [r for r in slide_evals if r["expected_adequacy"] == "SATISFATÓRIA PARA AVALIAÇÃO"]
    cutoffs = {
        "corte_1_triagem_ge_ascus": compute_binary_cutoff_metrics(
            [get_max_slide_severity(r["expected_categories"]) >= 1 for r in sat_slides],
            [get_max_slide_severity(r["predicted_categories"]) >= 1 for r in sat_slides],
        ),
        "corte_2_lesao_ge_lsil": compute_binary_cutoff_metrics(
            [get_max_slide_severity(r["expected_categories"]) >= 2 for r in sat_slides],
            [get_max_slide_severity(r["predicted_categories"]) >= 2 for r in sat_slides],
        ),
        "corte_3_alto_grau_ge_asch": compute_binary_cutoff_metrics(
            [get_max_slide_severity(r["expected_categories"]) >= 3 for r in sat_slides],
            [get_max_slide_severity(r["predicted_categories"]) >= 3 for r in sat_slides],
        ),
        "corte_4_glandular": compute_binary_cutoff_metrics(
            [any("AGC" in c or "AIS" in c or "Adenocarcinoma" in c for c in r["expected_categories"]) for r in sat_slides],
            [any("AGC" in c or "AIS" in c or "Adenocarcinoma" in c for c in r["predicted_categories"]) for r in sat_slides],
        ),
    }

    # Impressão detalhada no terminal
    print("=" * 96)
    print(f"RELATÓRIO DE VALIDAÇÃO CIENTÍFICA DO MOTOR DETERMINÍSTICO BETHESDA ({len(samples)} JSONS ESTRATIFICADOS)")
    print("=" * 96)
    print(f"• Ground Truth Avaliado: {gt_path}")
    print(f"• Configuração do Motor: {config_path}")
    print(f"• Amostra Total:         {len(samples)} lâminas | {total_cells_evaluated} células | {total_clusters_evaluated} clusters glandulares 3D")

    print("\n" + "=" * 96)
    print(f"1. DESEMPENHO NO NÍVEL CELULAR — ESTÁGIO 2 MORFOMÉTRICO (N = {total_cells_evaluated} CÉLULAS)")
    print("=" * 96)
    print_confusion_matrix_ascii(conf_s2, CANONICAL_CELL_CLASSES)
    print(f"• Acurácia Exata Celular (Estágio 2):     {cell_exact_raw_s2}/{total_cells_evaluated} ({stats_cell_s2['accuracy']*100:.2f}%) [IC 95%: {stats_cell_s2['accuracy_ci95'][0]*100:.1f}% - {stats_cell_s2['accuracy_ci95'][1]*100:.1f}%]")
    print(f"• Acurácia Exata Celular (Pós-Regra R5):  {cell_exact_raw_s3}/{total_cells_evaluated} ({stats_cell_s3['accuracy']*100:.2f}%) [IC 95%: {stats_cell_s3['accuracy_ci95'][0]*100:.1f}% - {stats_cell_s3['accuracy_ci95'][1]*100:.1f}%]")
    print(f"• Acurácia Balanceada (Macro Recall):     {stats_cell_s2['macro_recall']*100:.2f}%")
    print(f"• Macro Precisão (VPP):                   {stats_cell_s2['macro_precision']*100:.2f}%")
    print(f"• Macro F1-Score:                         {stats_cell_s2['macro_f1']*100:.2f}%")
    print(f"• Matthews Correlation Coefficient (MCC): {stats_cell_s2['mcc']:.4f}")
    print(f"• Quadratic Weighted Kappa (QWK):         {stats_cell_s2['qwk']:.4f}")

    print("\n[MÉTRICAS POR CLASSE CELULAR BETHESDA — ESTÁGIO 2]")
    print(f"{'Classe':<10} | {'Suporte':>7} | {'Preditos':>8} | {'Sensib(Rec)':>11} | {'Especif':>8} | {'Precisão':>9} | {'F1-Score':>8}")
    print("-" * 76)
    for cname in CANONICAL_CELL_CLASSES:
        pc = stats_cell_s2["per_class"][cname]
        print(f"{cname:<10} | {pc['support']:>7} | {pc['predicted']:>8} | {pc['sensitivity']*100:>10.1f}% | {pc['specificity']*100:>7.1f}% | {pc['precision']*100:>8.1f}% | {pc['f1_score']*100:>7.1f}%")
    print("-" * 76)

    print("\n" + "=" * 96)
    print(f"2. DESEMPENHO NO NÍVEL DE CLUSTERS GLANDULARES 3D (N = {total_clusters_evaluated} CLUSTERS)")
    print("=" * 96)
    print(f"• Concordância Exata em Clusters Glandulares (AGC / AIS / Adenocarcinoma): {cluster_matches}/{total_clusters_evaluated} ({cluster_matches/total_clusters_evaluated*100:.2f}%)")

    print("\n" + "=" * 96)
    print(f"3. DESEMPENHO NO NÍVEL DE LÂMINA INTEIRA (N = {len(slide_evals)} LÂMINAS ESTRATIFICADAS)")
    print("=" * 96)
    n_sl = len(slide_evals)
    cat_matches = sum(1 for r in slide_evals if r["categories_match"])
    adeq_matches = sum(1 for r in slide_evals if r["adequacy_match"])
    rev_matches = sum(1 for r in slide_evals if r["revocation_match"])
    full_matches = sum(1 for r in slide_evals if r["full_slide_match"])

    print(f"• Concordância Global Completa (Adequabilidade + Revogação + Categorias): {full_matches}/{n_sl} ({full_matches/n_sl*100:.2f}%)")
    print(f"• Concordância Exata de Categorias Bethesda (R1, R2, R3, R4, R5):         {cat_matches}/{n_sl} ({cat_matches/n_sl*100:.2f}%)")
    print(f"• Concordância de Adequabilidade da Amostra (Camada A / Estágio 0):       {adeq_matches}/{n_sl} ({adeq_matches/n_sl*100:.2f}%)")
    print(f"• Concordância da Regra de Revogação de Insatisfatoriedade:               {rev_matches}/{n_sl} ({rev_matches/n_sl*100:.2f}%)")
    print(f"• Quadratic Weighted Kappa (QWK) de Lâmina:                               {stats_slide_ord['qwk']:.4f}")

    print("\n[DESEMPENHO POR PARTIÇÃO EXPERIMENTAL]")
    for sp in ["DEV_CALIBRATION", "TEST_HOLDOUT"]:
        sub = [r for r in slide_evals if r["split"] == sp]
        sub_ok = sum(1 for r in sub if r["full_slide_match"])
        print(f"  -> {sp:<16} (n={len(sub):>2}): {sub_ok}/{len(sub)} ({sub_ok/len(sub)*100:.1f}%) de concordância exata")

    print("\n[DESEMPENHO POR ESTRATO CLÍNICO BETHESDA]")
    strata_names = sorted(list({r["stratum"] for r in slide_evals}))
    for st in strata_names:
        sub = [r for r in slide_evals if r["stratum"] == st]
        sub_ok = sum(1 for r in sub if r["full_slide_match"])
        print(f"  -> {st:<32} (n={len(sub)}): {sub_ok}/{len(sub)} ({sub_ok/len(sub)*100:.1f}%)")

    print("\n[DESEMPENHO NOS 4 CORTES CLÍNICOS BINÁRIOS DO SISTEMA BETHESDA (TBS 2014)]")
    print(f"{'Corte Clínico':<42} | {'Sensib':>8} | {'Especif':>8} | {'VPP':>8} | {'VPN':>8} | {'F1-Score':>8}")
    print("-" * 96)
    cutoff_labels = [
        ("Corte 1: Triagem (>= ASC-US vs. NILM)", "corte_1_triagem_ge_ascus"),
        ("Corte 2: Lesão Intraepitelial (>= LSIL)", "corte_2_lesao_ge_lsil"),
        ("Corte 3: Alto Grau / Colposcopia (>= ASC-H)", "corte_3_alto_grau_ge_asch"),
        ("Corte 4: Atipia/Lesão Glandular (AGC/AIS+)", "corte_4_glandular"),
    ]
    for label, key in cutoff_labels:
        c = cutoffs[key]
        print(f"{label:<42} | {c['sensitivity']*100:>7.1f}% | {c['specificity']*100:>7.1f}% | {c['ppv']*100:>7.1f}% | {c['npv']*100:>7.1f}% | {c['f1']*100:>7.1f}%")
    print("-" * 96)

    print(f"\n[TABELA AUDITÁVEL DAS {n_sl} LÂMINAS ESTRATIFICADAS: GROUND TRUTH vs. MOTOR]")
    print(f"{'#':<3} | {'Slide ID':<13} | {'Adequabilidade Predita':<28} | {'GT Categorias':<30} | {'Motor Categorias':<30} | {'Status'}")
    print("-" * 120)
    for r in slide_evals:
        adeq_short = (
            "REJEITADA (ESTÁGIO 0)"
            if "REJEITADA" in r["predicted_adequacy"]
            else ("INSATISFATÓRIA" if "INSATISFATÓRIA" in r["predicted_adequacy"] else "SATISFATÓRIA" + (" [REVOGADA]" if r["predicted_revocation"] else ""))
        )
        gt_c = ", ".join(r["expected_categories"]) if r["expected_categories"] else "[BLOQUEADA/SEM LAUDO]"
        pr_c = ", ".join(r["predicted_categories"]) if r["predicted_categories"] else "[BLOQUEADA/SEM LAUDO]"
        st_icon = "OK" if r["full_slide_match"] else "ERRO"
        print(f"{r['sample_index']:02d}  | {r['slide_id']:<13} | {adeq_short:<28} | {gt_c[:30]:<30} | {pr_c[:30]:<30} | {st_icon}")
    print("-" * 120)

    # Auditoria formal de cobertura ontológica (Caixa-Branca)
    with open(ROOT_DIR / "engine" / "rules_engine.py", "r", encoding="utf-8") as rf:
        engine_code = rf.read()
    all_engine_rules = set(re.findall(r'rule_id="([A-Z0-9_]+)"', engine_code))
    for dyn_r in [
        "R2A_BASAL_CEC_DIATHESIS",
        "R2A_BASAL_CEC_KERATINIZING",
        "R2B_GLAND_AGC_ENDOCERVICAL",
        "R2B_GLAND_AGC_ENDOMETRIAL",
        "R2B_GLAND_AGC_NOS",
    ]:
        all_engine_rules.add(dyn_r)

    all_bethesda_cats = (
        {c.value for c in SquamousBethesdaCategory} |
        {c.value for c in GlandularBethesdaCategory} |
        {c.value for c in OtherMalignantBethesdaCategory}
    )
    all_adeq_statuses = {a.value for a in AdequacyStatus}
    all_gen_cats = {g.value for g in GeneralCategorization}

    print("\n" + "=" * 96)
    print("4. AUDITORIA DE COMPLETUDE ONTOLÓGICA E COBERTURA DE REGRAS (PARTICIONAMENTO ÓTIMO)")
    print("=" * 96)
    print(f"• Categorias Canônicas Bethesda Cobertas: {len(emitted_bethesda_categories)}/{len(all_bethesda_cats)} ({len(emitted_bethesda_categories)/len(all_bethesda_cats)*100:.1f}%)")
    print(f"• Estados de Adequabilidade Cobertos:     {len(emitted_adequacy_statuses)}/{len(all_adeq_statuses)} ({len(emitted_adequacy_statuses)/len(all_adeq_statuses)*100:.1f}%)")
    print(f"• Categorizações Gerais Cobertas:         {len(emitted_general_categorizations)}/{len(all_gen_cats)} ({len(emitted_general_categorizations)/len(all_gen_cats)*100:.1f}%)")
    print(f"• Regras Formais (rule_id) Disparadas:    {len(triggered_rule_ids)}/{len(all_engine_rules)} ({len(triggered_rule_ids)/len(all_engine_rules)*100:.1f}%)")

    results_payload = {
        "summary": {
            "total_slides": n_sl,
            "total_cells": total_cells_evaluated,
            "total_clusters": total_clusters_evaluated,
            "slide_full_accuracy": round(full_matches / n_sl, 4),
            "slide_categories_accuracy": round(cat_matches / n_sl, 4),
            "slide_adequacy_accuracy": round(adeq_matches / n_sl, 4),
            "slide_qwk": stats_slide_ord["qwk"],
            "cell_stage2_accuracy": stats_cell_s2["accuracy"],
            "cell_stage3_accuracy": stats_cell_s3["accuracy"],
            "cell_macro_f1": stats_cell_s2["macro_f1"],
            "cell_mcc": stats_cell_s2["mcc"],
            "cell_qwk": stats_cell_s2["qwk"],
            "cluster_accuracy": round(cluster_matches / total_clusters_evaluated, 4) if total_clusters_evaluated > 0 else 1.0,
            "bethesda_categories_coverage": f"{len(emitted_bethesda_categories)}/{len(all_bethesda_cats)}",
            "engine_rules_coverage": f"{len(triggered_rule_ids)}/{len(all_engine_rules)}",
        },
        "cell_metrics_stage2": stats_cell_s2,
        "cell_metrics_stage3": stats_cell_s3,
        "clinical_cutoffs": cutoffs,
        "slides_audit": slide_evals,
        "cell_mismatches": cell_mismatches,
    }

    out_report_json = gt_path.parent / "validation_30_evaluation_report.json"
    with open(out_report_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    print(f"\n-> Relatório JSON auditável salvo em: {out_report_json}")
    return results_payload


def main():
    val_dir = Path(__file__).resolve().parent
    gt_file = val_dir / "mocked_30_ground_truth.json"
    cfg_file = ROOT_DIR / "config" / "thresholds.yaml"

    if not gt_file.exists():
        print(f"Arquivo {gt_file} não encontrado. Executando gerador primeiro...")
        from generate_stratified_mock_dataset import main as gen_main
        gen_main()

    res = run_benchmark(gt_file, cfg_file)
    assert res["summary"]["slide_full_accuracy"] == 1.0, "Divergência detectada no nível de lâmina!"
    assert res["summary"]["cell_stage2_accuracy"] == 1.0, "Divergência detectada no Estágio 2 celular!"
    assert res["summary"]["cell_stage3_accuracy"] == 1.0, "Divergência detectada no Estágio 3 celular!"
    assert res["summary"]["cluster_accuracy"] == 1.0, "Divergência detectada nos clusters glandulares!"
    print("\n[SUCESSO ABSOLUTO: 100% DE CONCORDÂNCIA CELULAR, GLANDULAR E DE LÂMINA COM O SISTEMA BETHESDA]")


if __name__ == "__main__":
    main()
