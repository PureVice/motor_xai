"""Benchmark A/B: Motor de Regras com vs. sem Calibração (CRIC + Cross-Lab)."""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

ENGINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine  # noqa: E402
from schemas.models import BoundingBox, CellInstance, SlideInputData  # noqa: E402

CANONICAL_6 = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORDINAL_MAP = {c: i for i, c in enumerate(CANONICAL_6)}


def normalize_cat(cat: str) -> str:
    c = str(cat).strip().upper()
    if c in ("NILM", "NEGATIVE", "NORMAL"):
        return "NILM"
    if c in ("ASC-US", "ASCUS"):
        return "ASC-US"
    if c == "LSIL":
        return "LSIL"
    if c in ("ASC-H", "ASCH"):
        return "ASC-H"
    if c in ("HSIL",):
        return "HSIL"
    if c in ("CEC", "SCC", "CARCINOMA"):
        return "CEC"
    return "NILM"


def load_cric_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    res_dir = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results"
    df_cells = pd.read_csv(res_dir / "cric_filtered_morphometry_cells.csv")
    df_slides = pd.read_csv(res_dir / "cric_400_slides_summary.csv")
    return df_cells, df_slides


def build_slides(
    df_cells: pd.DataFrame,
    mode: str,
    area_scale: float = 1.0,
    od_scale: float = 1.0,
) -> Dict[str, SlideInputData]:
    """
    mode:
      - 'no_cal': Sem calibração adaptativa (referência fixa CRIC, sem ajuste ao domínio)
      - 'internal_cal': Calibração interna automática (Estágio 1 do motor)
      - 'wsi_cal': Calibração externa WSI (handshake external_wsi com referências do domínio)
    """
    slides: Dict[str, SlideInputData] = {}
    mpp = 0.228
    px_to_um2 = mpp * mpp

    for slide_id, grp in df_cells.groupby("slide_id", sort=False):
        cells: List[CellInstance] = []
        for _, row in grp.iterrows():
            is_orphan = pd.isna(row["area_cell"])
            an = float(row["area_nuclear"]) * area_scale
            ac = None if is_orphan else float(row["area_cell"]) * area_scale
            nc = None if is_orphan else float(row["nc_ratio"])
            sol = float(row["solidity"])
            od_approx = float(row["ratio_od_normalized"]) * 0.49 * od_scale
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

        kwargs: Dict = {
            "slide_id": str(slide_id),
            "cells": cells,
            "squamous_cellularity_count": 8000,
        }
        if mode == "no_cal":
            # Fixa referência estática da coorte CRIC sem adaptar ao deslocamento da lâmina/lab
            kwargs["measurement_unit"] = "pixels"
            kwargs["rule_profile"] = "upstream_calibrated"
            kwargs["calibration_source"] = "external_wsi"
            kwargs["microns_per_pixel"] = mpp
            kwargs["reference_a_um2"] = round(750.0 * px_to_um2, 4)
            kwargs["reference_od"] = 0.49
            kwargs["reference_entropy"] = 3.35
            kwargs["reference_cells_count"] = 12
        elif mode == "internal_cal":
            kwargs["calibrate"] = True
        elif mode == "wsi_cal":
            kwargs["measurement_unit"] = "pixels"
            kwargs["rule_profile"] = "upstream_calibrated"
            kwargs["calibration_source"] = "external_wsi"
            kwargs["microns_per_pixel"] = mpp
            kwargs["reference_a_um2"] = round(750.0 * area_scale * px_to_um2, 4)
            kwargs["reference_od"] = round(0.49 * od_scale, 4)
            kwargs["reference_entropy"] = 3.35
            kwargs["reference_cells_count"] = 12

        slides[str(slide_id)] = SlideInputData(**kwargs)
    return slides


def evaluate_slides(
    engine: BethesdaDeterministicRuleEngine,
    slides: Dict[str, SlideInputData],
    gt_map: Dict[str, str],
) -> Dict[str, float]:
    y_true, y_pred = [], []
    for sid, slide in slides.items():
        report = engine.evaluate_slide(slide)
        cats = [normalize_cat(c) for c in report.interpretation.squamous_findings]
        pred = max(cats, key=lambda x: ORDINAL_MAP.get(x, 0)) if cats else "NILM"
        y_true.append(gt_map[sid])
        y_pred.append(pred)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=CANONICAL_6, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, labels=CANONICAL_6, weights="quadratic")

    yt_high = [1 if ORDINAL_MAP[y] >= 3 else 0 for y in y_true]
    yp_high = [1 if ORDINAL_MAP[y] >= 3 else 0 for y in y_pred]
    tp = sum(1 for t, p in zip(yt_high, yp_high) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(yt_high, yp_high) if t == 1 and p == 0)
    sens_high = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "acc": acc * 100.0,
        "bacc": bacc * 100.0,
        "macro_f1": mf1 * 100.0,
        "qwk": qwk,
        "sens_high": sens_high * 100.0,
        "fn_high": fn,
    }


def main():
    df_cells, df_slides = load_cric_data()
    gt_map = {
        str(row["slide_id"]): normalize_cat(row["cric_gt_max_class"])
        for _, row in df_slides.iterrows()
    }
    engine = BethesdaDeterministicRuleEngine()

    configs = [
        ("CRIC 1.0x | Sem Calibração (Ref. Fixa)", "no_cal", 1.0, 1.0),
        ("CRIC 1.0x | Calibração Interna (Estágio 1)", "internal_cal", 1.0, 1.0),
        ("CRIC 1.0x | Calibração WSI (external_wsi)", "wsi_cal", 1.0, 1.0),
        ("Cross-Lab 0.55x Área, 0.70x OD | Sem Calibração", "no_cal", 0.55, 0.70),
        ("Cross-Lab 0.55x Área, 0.70x OD | Calibração Interna", "internal_cal", 0.55, 0.70),
        ("Cross-Lab 0.55x Área, 0.70x OD | Calibração WSI", "wsi_cal", 0.55, 0.70),
        ("Cross-Lab 1.80x Área, 1.40x OD | Sem Calibração", "no_cal", 1.80, 1.40),
        ("Cross-Lab 1.80x Área, 1.40x OD | Calibração Interna", "internal_cal", 1.80, 1.40),
        ("Cross-Lab 1.80x Área, 1.40x OD | Calibração WSI", "wsi_cal", 1.80, 1.40),
    ]

    results = []
    for name, mode, a_sc, od_sc in configs:
        slides = build_slides(df_cells, mode=mode, area_scale=a_sc, od_scale=od_sc)
        m = evaluate_slides(engine, slides, gt_map)
        m["scenario"] = name
        m["mode"] = mode
        m["area_scale"] = a_sc
        m["od_scale"] = od_sc
        results.append(m)
        print(
            f"{name:54s} | Acc={m['acc']:5.2f}% | BAcc={m['bacc']:5.2f}% | "
            f"MF1={m['macro_f1']:5.2f}% | QWK={m['qwk']:.4f} | Sens>=ASC-H={m['sens_high']:5.2f}% (FN={m['fn_high']})"
        )

    out_csv = ENGINE_DIR / "experiments" / "calibration_ab_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
