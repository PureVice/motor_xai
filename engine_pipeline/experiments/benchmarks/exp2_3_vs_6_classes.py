"""
Experimento 2 — Análise 3 Macro-Classes (Esquema 3A) vs. 6 Classes Bethesda e Decomposição de Erros.

Análogo ao `eval_3_vs_6_classes.py` do CRIC:
  - Compara granularidade de 6 classes vs. 3 níveis clínicos de risco
    (`NILM`, `Baixo Grau = {ASC-US, LSIL}`, `Alto Grau = {ASC-H, HSIL, CEC}`).
  - Quantifica a taxa de erros graves/extremos (`NILM <-> Alto Grau`), falsos negativos de alto grau
    (`FN_AltoGrau`) e a degradação causada por falsos positivos de segmentação (`A2 -> B2`).
"""

from __future__ import annotations

from typing import Any, Dict, List


def analyze_3_vs_6_from_exp1(exp1_result: Dict[str, Any]) -> Dict[str, Any]:
    """Consolida métricas 3 vs. 6 classes e erros extremos a partir dos resultados do Exp 1."""
    dataset = exp1_result["dataset"]
    summary: Dict[str, Any] = {"dataset": dataset, "by_level": {}}

    for level, level_runs in exp1_result["runs"].items():
        rows: List[Dict[str, Any]] = []
        for run_key, res in level_runs.items():
            s6 = res["slide_6c"]
            s3 = res["slide_3g"]
            c6 = res["cell_s3_6c"]
            c3 = res["cell_s3_3g"]

            cm3_slide = s3["confusion_matrix"]
            # Erros extremos em 3G: NILM (0) <-> Alto Grau (2)
            extreme_fn_slide = cm3_slide[2][0]  # Alto Grau real -> predito NILM
            extreme_fp_slide = cm3_slide[0][2]  # NILM real -> predito Alto Grau
            n_hg_slide = sum(cm3_slide[2])
            fn_hg_to_non_hg_slide = cm3_slide[2][0] + cm3_slide[2][1]

            cm3_cell = c3["confusion_matrix"]
            extreme_fn_cell = cm3_cell[2][0]
            extreme_fp_cell = cm3_cell[0][2]

            rows.append({
                "run_key": run_key,
                "arm": res["arm"],
                "rule_profile": res["rule_profile"],
                "slide_n": s6["n"],
                "slide_6c_acc": s6["accuracy"],
                "slide_6c_mf1": s6["macro_f1"],
                "slide_6c_qwk": s6["qwk"],
                "slide_3g_acc": s3["accuracy"],
                "slide_3g_mf1": s3["macro_f1"],
                "slide_3g_qwk": s3["qwk"],
                "slide_gain_acc_pp": round((s3["accuracy"] - s6["accuracy"]) * 100.0, 2),
                "slide_gain_mf1_pp": round((s3["macro_f1"] - s6["macro_f1"]) * 100.0, 2),
                "slide_extreme_fn_hg_as_nilm": extreme_fn_slide,
                "slide_extreme_fp_nilm_as_hg": extreme_fp_slide,
                "slide_hg_total": n_hg_slide,
                "slide_hg_recall": round(cm3_slide[2][2] / n_hg_slide, 4) if n_hg_slide else 0.0,
                "slide_hg_fn_total": fn_hg_to_non_hg_slide,
                "cell_n": c6["n"],
                "cell_6c_acc": c6["accuracy"],
                "cell_6c_mf1": c6["macro_f1"],
                "cell_6c_qwk": c6["qwk"],
                "cell_3g_acc": c3["accuracy"],
                "cell_3g_mf1": c3["macro_f1"],
                "cell_3g_qwk": c3["qwk"],
                "cell_extreme_fn_hg_as_nilm": extreme_fn_cell,
                "cell_extreme_fp_nilm_as_hg": extreme_fp_cell,
                "glandular_fp_count": res["glandular_fp_count"],
            })

        # Impacto direto de ruído FP da segmentação (A2 vs B2 sob upstream_wsi_calibrated e upstream_calibrated)
        fp_impact = {}
        for prof in ("upstream_calibrated", "upstream_wsi_calibrated", "standard_bethesda"):
            k_a2 = f"A2__{prof}"
            k_b2 = f"B2__{prof}"
            if k_a2 in level_runs and k_b2 in level_runs:
                a2 = level_runs[k_a2]
                b2 = level_runs[k_b2]
                fp_impact[prof] = {
                    "delta_slide_6c_acc_pp": round((b2["slide_6c"]["accuracy"] - a2["slide_6c"]["accuracy"]) * 100.0, 2),
                    "delta_slide_3g_acc_pp": round((b2["slide_3g"]["accuracy"] - a2["slide_3g"]["accuracy"]) * 100.0, 2),
                    "delta_slide_6c_qwk": round(b2["slide_6c"]["qwk"] - a2["slide_6c"]["qwk"], 4),
                    "delta_slide_over_calling_pp": round(
                        (b2["slide_6c"]["over_calling_rate"] - a2["slide_6c"]["over_calling_rate"]) * 100.0, 2
                    ),
                    "delta_glandular_fp": b2["glandular_fp_count"] - a2["glandular_fp_count"],
                }

        summary["by_level"][level] = {
            "comparison_rows": rows,
            "segmentation_fp_impact_a2_to_b2": fp_impact,
        }

    return summary
