"""
Experimento 1 — Avaliação Fatorial 2×2 × Perfis do Motor Determinístico Bethesda (v2.2.0).

Análogo aos benchmarks CRIC (`evaluate_cric_csv_benchmark.py` + `eval_original_vs_calibrado_2x2.py`),
executado sobre os 4 braços fatoriais (`A1`, `A2`, `B1`, `B2`) e perfis:
  - `upstream_calibrated` (todos os 4 braços A1, A2, B1, B2)
  - `upstream_wsi_calibrated` (opt-in WSI nos braços calibrados A2, B2)
  - `standard_bethesda` (normativo padrão TBS 2014 nos braços calibrados A2, B2)

Mede desempenho em nível celular (Estágio 2 e Pós-R5), por imagem (`by_image`) e por caso (`by_case`
quando disponível), contabilizando FPs glandulares (P1.3), lâminas vazias (`cells=[]`) e cobertura de `rule_id`s.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ENGINE_DIR = Path(__file__).resolve().parents[2]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine  # noqa: E402
from experiments.benchmarks.common import (  # noqa: E402
    ARMS_MAP,
    CANONICAL_6C,
    CLASS_6C_TO_3G,
    MACRO_3G,
    compute_multiclass_metrics,
    extract_stage2_and_stage3_cell_preds,
    load_benchmark_metadata,
    load_slide_payload,
    max_bethesda_category,
)


def evaluate_arm_profile(
    benchmark_dir: Path,
    meta: Dict[str, Any],
    engine: BethesdaDeterministicRuleEngine,
    arm_short: str,
    level: str,
    profile_override: Optional[str],
) -> Dict[str, Any]:
    arm_full = ARMS_MAP[arm_short]
    slide_dir = benchmark_dir / "slide_inputs" / arm_full / level
    if not slide_dir.exists():
        return {}

    slide_meta = meta["image_meta"] if level == "by_image" else meta["case_meta"]
    cell_gt_index = meta["cell_gt_index"]

    y_slide_true_6c: List[str] = []
    y_slide_pred_6c: List[str] = []
    y_cell_true_6c: List[str] = []
    y_cell_pred_s2_6c: List[str] = []
    y_cell_pred_s3_6c: List[str] = []

    glandular_fp_slides: List[str] = []
    empty_slides = 0
    total_slides = 0
    rules_fired_set = set()
    per_slide_records: List[Dict[str, Any]] = []

    for json_path in sorted(slide_dir.glob("*.json")):
        key = json_path.stem
        smeta = slide_meta.get(key)
        if smeta is None:
            continue

        total_slides += 1
        payload = load_slide_payload(json_path, override_rule_profile=profile_override)
        n_cells = len(payload.get("cells") or [])
        if n_cells == 0:
            empty_slides += 1

        report = engine.evaluate_slide(payload)
        for tr in report.audit_log.rules_fired:
            rules_fired_set.add(tr.rule_id)

        pred_slide, has_gland_fp = max_bethesda_category(report.interpretation.bethesda_categories)
        if has_gland_fp:
            glandular_fp_slides.append(key)

        gt_slide = smeta.get("gt_6c")
        if gt_slide is not None:
            y_slide_true_6c.append(gt_slide)
            y_slide_pred_6c.append(pred_slide)
            per_slide_records.append({
                "id": key,
                "gt_6c": gt_slide,
                "pred_6c": pred_slide,
                "gt_3g": CLASS_6C_TO_3G[gt_slide],
                "pred_3g": CLASS_6C_TO_3G[pred_slide],
                "n_cells_payload": n_cells,
                "has_glandular_fp": has_gland_fp,
            })

        # Avaliação celular (apenas células TP com rótulo conhecido no mapeamento)
        gt_cells = cell_gt_index.get((arm_full, level, key), {})
        if gt_cells:
            s2_map, s3_map = extract_stage2_and_stage3_cell_preds(report)
            payload_ids = {c["instance_id"] for c in (payload.get("cells") or [])}
            for inst_id, gt_c in gt_cells.items():
                if inst_id not in payload_ids:
                    continue
                y_cell_true_6c.append(gt_c)
                y_cell_pred_s2_6c.append(s2_map.get(inst_id, "NILM"))
                y_cell_pred_s3_6c.append(s3_map.get(inst_id, "NILM"))

    slide_6c = compute_multiclass_metrics(y_slide_true_6c, y_slide_pred_6c, CANONICAL_6C)
    slide_3g = compute_multiclass_metrics(
        [CLASS_6C_TO_3G[c] for c in y_slide_true_6c],
        [CLASS_6C_TO_3G[c] for c in y_slide_pred_6c],
        MACRO_3G,
    )
    cell_s2_6c = compute_multiclass_metrics(y_cell_true_6c, y_cell_pred_s2_6c, CANONICAL_6C)
    cell_s3_6c = compute_multiclass_metrics(y_cell_true_6c, y_cell_pred_s3_6c, CANONICAL_6C)
    cell_s3_3g = compute_multiclass_metrics(
        [CLASS_6C_TO_3G[c] for c in y_cell_true_6c],
        [CLASS_6C_TO_3G[c] for c in y_cell_pred_s3_6c],
        MACRO_3G,
    )

    return {
        "arm": arm_short,
        "level": level,
        "rule_profile": profile_override or "default_payload",
        "total_slides_processed": total_slides,
        "evaluable_slides": len(y_slide_true_6c),
        "empty_slides": empty_slides,
        "glandular_fp_count": len(glandular_fp_slides),
        "glandular_fp_slides_sample": glandular_fp_slides[:10],
        "unique_rules_fired_count": len(rules_fired_set),
        "slide_6c": slide_6c,
        "slide_3g": slide_3g,
        "cell_s2_6c": cell_s2_6c,
        "cell_s3_6c": cell_s3_6c,
        "cell_s3_3g": cell_s3_3g,
        "per_slide_records": per_slide_records,
    }


def run_exp1_for_dataset(dataset_name: str, benchmark_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    meta = load_benchmark_metadata(benchmark_dir)
    engine = BethesdaDeterministicRuleEngine()
    levels: List[str] = meta["levels"]

    # Matriz de execuções:
    # - A1, B1: upstream_calibrated (sem calibração externa WSI)
    # - A2, B2: upstream_calibrated, upstream_wsi_calibrated (opt-in WSI) e standard_bethesda (normativo TBS)
    configs: List[Tuple[str, str]] = [
        ("A1", "upstream_calibrated"),
        ("A2", "upstream_calibrated"),
        ("A2", "upstream_wsi_calibrated"),
        ("A2", "standard_bethesda"),
        ("B1", "upstream_calibrated"),
        ("B2", "upstream_calibrated"),
        ("B2", "upstream_wsi_calibrated"),
        ("B2", "standard_bethesda"),
    ]

    runs: Dict[str, Any] = {}
    for level in levels:
        runs[level] = {}
        for arm_short, prof in configs:
            run_key = f"{arm_short}__{prof}"
            res = evaluate_arm_profile(benchmark_dir, meta, engine, arm_short, level, prof)
            runs[level][run_key] = res
            s6 = res["slide_6c"]
            s3 = res["slide_3g"]
            c3 = res["cell_s3_6c"]
            print(
                f"  [Exp1 {dataset_name} | {level:<8s} | {run_key:<30s}] "
                f"Slide6c Acc={s6['accuracy']*100:5.2f}% MF1={s6['macro_f1']*100:5.2f}% QWK={s6['qwk']:.4f} | "
                f"Slide3g Acc={s3['accuracy']*100:5.2f}% QWK={s3['qwk']:.4f} | "
                f"CellS3 Acc={c3['accuracy']*100:5.2f}% MF1={c3['macro_f1']*100:5.2f}% QWK={c3['qwk']:.4f} | "
                f"GlandFP={res['glandular_fp_count']}"
            )

    return {
        "dataset": dataset_name,
        "benchmark_dir": str(benchmark_dir),
        "levels": levels,
        "elapsed_seconds": round(time.time() - t0, 2),
        "runs": runs,
    }


if __name__ == "__main__":
    repo = ENGINE_DIR.parent
    for ds in ("apcdata_benchmark", "cric_pred_benchmark"):
        bdir = repo / ds
        if bdir.exists():
            print("=" * 100)
            print(f"EXECUTANDO EXP 1: {ds}")
            print("=" * 100)
            run_exp1_for_dataset(ds, bdir)
