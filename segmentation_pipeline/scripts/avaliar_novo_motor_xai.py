"""Benchmark integrado lado a lado: `calibration.py` + `extract.py` (Fase 2) vs. Legado (`S0`)
no novo `motor_xai` (`origin/main` 678b317 / thresholds.yaml v2.2.0).

Executa no dataset CRIC Cervix (400 imagens, 3.233 células segmentadas, mpp = 0,228 µm/px):
  1. Comparação direta nas 400 imagens e por célula (pareamento 1-para-1 ao GT do CRIC):
     - S0 (`calibrate=False`, código legado) -> motor_xai 678b317 As-Is
     - W1a (`calibrate=True`, 1 campo + LabPrior CV 10-fold) -> motor_xai 678b317 As-Is
     - W1b (`calibrate=True`, Pseudo-WSI fold ~40 campos) -> motor_xai 678b317 As-Is
     - W1b (`calibrate=True`) -> motor_xai Normativo preservando calibração WSI (sem sobrescrita CRIC)
     - W1b (`calibrate=True`) -> motor_xai Regras 2A preservando calibração WSI (sem âncora 0.49)
     - Pseudo-WSIs agregadas (`patches_to_json` nos 10 folds)
  2. Auditoria exata de sobrescrita / handshake entre `calibration.py` e `motor_xai` 678b317.
  3. Invariância Fase 2 sob perturbação de domínio `S3` + vinhetamento radial 25% + glare `z=12`:
     - Mede estabilidade de `OD`, `H_rel`, `E_rel` (normalizada por I0), `P9` e `P10`
     - Mede estabilidade diagnóstica do novo `motor_xai` antes vs. depois do *domain shift*
  4. Simulação controlada de troca de laboratório/corante (`OD_ref = 0.27` e `OD_ref = 0.88`)
     para quantificar o viés da âncora fixa do CRIC (`0.49`) em dados não-CRIC.

Uso:
    python scripts/avaliar_novo_motor_xai.py                # roda nas 400 imagens (usa cache JSON se existir)
    python scripts/avaliar_novo_motor_xai.py --recompute    # regenera os 400 JSONs do zero
    python scripts/avaliar_novo_motor_xai.py --n-images 40  # amostra rápida de 40 imagens
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import gc
import importlib.util
import io
import json
import math
from pathlib import Path
import pickle
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration import LabPrior, SlideCalibration, SlideCalibrator
from extract import Patch, get_motor_xai_engine, patches_to_json, resolve_motor_xai_dir
from scripts.cric_io import (
    CLASS_ORDER,
    CRIC_DIR,
    CRIC_MPP,
    HIGH_GRADE,
    SEVERITY,
    load_cric_polygons,
    select_stratified_images,
    to_builtin,
    write_yolo_label_file,
)


def _load_engine_helpers(engine_dir: Optional[str] = None):
    """Carrega módulos do engine_pipeline externo sob demanda (evitando colisão com tests/ local)."""
    motor_dir = resolve_motor_xai_dir(engine_dir=engine_dir)
    if motor_dir is None:
        raise FileNotFoundError(
            "Este script é um benchmark de integração entre segmentation_pipeline e engine_pipeline, "
            "mas o diretório 'engine_pipeline' não foi encontrado. "
            "Passe --engine-dir /caminho/para/engine_pipeline ou defina ENGINE_PIPELINE_DIR."
        )
    if str(motor_dir) not in sys.path:
        sys.path.insert(0, str(motor_dir))
    from schemas.models import InternalCalibrationSummary, SlideInputData

    bench_path = motor_dir / "tests" / "cric_csv_evaluation" / "evaluate_cric_csv_benchmark.py"
    spec = importlib.util.spec_from_file_location("_engine_cric_csv_benchmark", bench_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {bench_path}")
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)
    return (
        motor_dir,
        InternalCalibrationSummary,
        SlideInputData,
        bench_mod.CANONICAL_CLASSES,
        bench_mod.ORDINAL_MAP,
        bench_mod.aggregate_bethesda_slide_categories,
        bench_mod.compute_binary_cutoff_metrics,
        bench_mod.compute_multiclass_metrics,
        bench_mod.extract_stage2_cell_predictions,
    )


InternalCalibrationSummary = None
SlideInputData = None
CANONICAL_CLASSES = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORDINAL_MAP = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
aggregate_bethesda_slide_categories = None
compute_binary_cutoff_metrics = None
compute_multiclass_metrics = None
extract_stage2_cell_predictions = None

GT_MAP_TO_CANONICAL = {
    "Normal": "NILM",
    "ASC-US": "ASC-US",
    "LSIL": "LSIL",
    "ASC-H": "ASC-H",
    "HSIL": "HSIL",
    "Invasive Carcinoma": "CEC",
}


def load_folds(folds_dir: Path) -> Dict[int, List[str]]:
    folds = {}
    for f in range(10):
        df_f = pd.read_csv(folds_dir / f"fold_{f}.csv")
        folds[f] = df_f["image_filename"].tolist()
    return folds


def _to_slide_input(raw_slide: Dict[str, Any]) -> SlideInputData:
    if hasattr(SlideInputData, "model_validate"):
        return SlideInputData.model_validate(raw_slide)
    return SlideInputData.parse_obj(raw_slide)


def evaluate_with_preserved_wsi(
    engine: Any,
    raw_slide: Dict[str, Any],
    wsi_ref_meta: Dict[str, Any],
    use_upstream_stage2_thresholds: bool = False,
) -> Tuple[Any, Dict[str, str], Dict[str, str]]:
    """Executa o `motor_xai` preservando integralmente os `ratio_*` calibrados por `calibration.py`
    (sem descarte silencioso nem encolhimento de 50-70% para constantes fixas do CRIC).
    Não altera nenhum arquivo do repositório `motor_xai`.
    """
    slide_copy = copy.deepcopy(raw_slide)
    if not use_upstream_stage2_thresholds:
        # Remove sufixo _C apenas na cópia para o Stage 2 usar os limiares normativos em µm² do Bethesda
        id_map = {}
        for idx, c in enumerate(slide_copy.get("cells", []), start=1):
            old_id = c["instance_id"]
            if "_ORPHAN_N" in old_id:
                new_id = f"ORPH_{idx:05d}"
            else:
                new_id = f"CELL_{idx:05d}"
            id_map[new_id] = old_id
            c["instance_id"] = new_id
    else:
        id_map = {c["instance_id"]: c["instance_id"] for c in slide_copy.get("cells", [])}

    orig_stage1 = engine._stage_1_internal_calibration

    def _preserved_stage1(data: SlideInputData, active_thresholds: Dict[str, Any], rules_trace: List[Any]):
        fuzzy_cfg = active_thresholds.get("fuzzy_parameters", {})
        f_nc = fuzzy_cfg.get("nc_high_grade", {"threshold_t": 0.50, "scale_s": 0.08})
        f_area = fuzzy_cfg.get("ratio_area_lsil", {"threshold_t": 3.00, "scale_s": 0.40})
        f_irreg = fuzzy_cfg.get("irregularity_high_grade", {"threshold_t": 0.12, "scale_s": 0.03})
        f_hyper = fuzzy_cfg.get("hyperchromasia_high_grade", {"threshold_t": 1.50, "scale_s": 0.15})

        a_ref = float(wsi_ref_meta.get("a_ref") or 35.0)
        od_ref = float(wsi_ref_meta.get("od_ref") or 0.5)
        e_ref = float(wsi_ref_meta.get("e_ref") or 3.3)
        n_ref = int(wsi_ref_meta.get("n_ref") or 0)

        for cell in data.cells:
            if cell.ratio_area_normalized is None:
                cell.ratio_area_normalized = round(cell.area_nuclear / max(a_ref, 1.0), 3)
            if cell.ratio_od_normalized is None:
                cell.ratio_od_normalized = round(cell.optical_density_mean / max(od_ref, 0.01), 3)
            if cell.ratio_entropy_normalized is None:
                cell.ratio_entropy_normalized = round(cell.chromatin_entropy / max(e_ref, 0.01), 3)
            if cell.irregularity_contour is None:
                cell.irregularity_contour = round(max(0.0, 1.0 - cell.solidity), 4)
            if cell.irregularity_contour_cell is None:
                cell.irregularity_contour_cell = round(max(0.0, 1.0 - cell.solidity_cell), 4)
            if cell.iod is None:
                cell.iod = round(cell.area_nuclear * cell.optical_density_mean, 2)
            nc_val = cell.nc_ratio if cell.nc_ratio is not None else 0.0
            irreg_val = cell.irregularity_contour or 0.0
            from engine.rules_engine import _compute_fuzzy_membership
            cell.fuzzy_scores = {
                "mu_nc_high": _compute_fuzzy_membership(nc_val, f_nc["threshold_t"], f_nc["scale_s"]),
                "mu_area_lsil": _compute_fuzzy_membership(cell.ratio_area_normalized, f_area["threshold_t"], f_area["scale_s"]),
                "mu_irregularity_high": _compute_fuzzy_membership(irreg_val, f_irreg["threshold_t"], f_irreg["scale_s"]),
                "mu_hyperchromasia_high": _compute_fuzzy_membership(cell.ratio_od_normalized, f_hyper["threshold_t"], f_hyper["scale_s"]),
            }
        summary = InternalCalibrationSummary(
            reference_cells_count=n_ref,
            median_nuclear_area_um2=round(a_ref, 2),
            median_optical_density=round(od_ref, 2),
            median_chromatin_entropy=round(e_ref, 2),
            is_fallback_used=False,
            calibration_unit="um2",
            calibration_method="upstream_wsi_preserved",
        )
        engine._last_calibration_summary = summary
        engine._last_calibrated_slide_id = data.slide_id
        engine._last_px_anchor_area = max(a_ref, 1.0)
        engine._last_is_upstream_pipeline = bool(use_upstream_stage2_thresholds)
        return summary

    engine._stage_1_internal_calibration = _preserved_stage1
    try:
        report = engine.evaluate_slide(slide_copy)
        _, s2_raw, s3_raw = extract_stage2_cell_predictions(engine, slide_copy)
    finally:
        engine._stage_1_internal_calibration = orig_stage1

    s2_mapped = {id_map.get(k, k): v for k, v in s2_raw.items()}
    s3_mapped = {id_map.get(k, k): v for k, v in s3_raw.items()}
    return report, s2_mapped, s3_mapped


def match_cell_gt_by_centroid(json_dict: Dict[str, Any], gt_nuc_df: pd.DataFrame) -> Dict[str, str]:
    """Pareia cada CellInstance de `Patch.to_json` ao polígono GT mais próximo do CRIC."""
    out = {}
    if gt_nuc_df.empty:
        return out
    gx = gt_nuc_df["gt_nx"].to_numpy(float)
    gy = gt_nuc_df["gt_ny"].to_numpy(float)
    gcls = gt_nuc_df["bethesda_system"].tolist()
    used = set()
    # Greedy closest pair inside cell bbox first
    pairs = []
    for c in json_dict["cells"]:
        bb = c["bbox"]
        cx = 0.5 * (bb["xmin"] + bb["xmax"])
        cy = 0.5 * (bb["ymin"] + bb["ymax"])
        for j in range(len(gx)):
            inside = (bb["xmin"] <= gx[j] <= bb["xmax"]) and (bb["ymin"] <= gy[j] <= bb["ymax"])
            d = math.hypot(gx[j] - cx, gy[j] - cy)
            cost = d if inside else (10000.0 + d)
            pairs.append((cost, c["instance_id"], j))
    pairs.sort()
    done_iids = set()
    for _, iid, j in pairs:
        if iid not in done_iids and j not in used:
            done_iids.add(iid)
            used.add(j)
            out[iid] = GT_MAP_TO_CANONICAL.get(str(gcls[j]), "NILM")
    return out


def perturb_rgb_beer_lambert(
    rgb: np.ndarray,
    i0_base: float,
    alpha_gain: float,
    gamma_stain: float,
    wb_cast: Tuple[float, float, float],
    glare_frac: float,
    vignette_strength: float,
    black_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Perturbação óptica completa: Beer-Lambert (α, γ, white balance) + vinhetamento radial + black-level z + glare 255."""
    arr = rgb.astype(np.float64)
    h, w = arr.shape[:2]
    i0_b = max(float(i0_base), 200.0)
    ratio = np.clip(arr / i0_b, 1.0 / 255.0, 1.05)
    attenuated = np.where(ratio <= 1.0, np.power(np.clip(ratio, 1e-4, 1.0), gamma_stain), ratio)
    cast = np.asarray(wb_cast, dtype=np.float64)[None, None, :]
    if vignette_strength > 0:
        xs = np.linspace(-1.0, 1.0, w)[None, :]
        ys = np.linspace(-1.0, 1.0, h)[:, None]
        v_map = np.clip(1.0 - 0.5 * vignette_strength * (xs ** 2 + ys ** 2), 0.50, 1.05)[:, :, None]
    else:
        v_map = 1.0
    out = black_level + alpha_gain * v_map * cast * i0_b * attenuated
    out = np.clip(np.rint(out), 1, 254).astype(np.uint8)
    if glare_frac > 0:
        lum = out.mean(axis=2)
        bright = lum >= float(np.percentile(lum, 88))
        gx_n = np.linspace(-1.0, 1.0, w)[None, :]
        gy_n = np.linspace(-1.0, 1.0, h)[:, None]
        cx_g = float(rng.uniform(-0.5, 0.5))
        cy_g = float(rng.uniform(-0.5, 0.5))
        spot = np.exp(-((gx_n - cx_g) ** 2 + (gy_n - cy_g) ** 2) / 0.12)
        bright_scores = spot[bright]
        if len(bright_scores) > 0:
            q_thr = float(np.percentile(bright_scores, max(0.0, 100.0 * (1.0 - min(glare_frac / 0.12, 0.90)))))
            glare_mask = bright & (spot >= q_thr)
            out[glare_mask, :] = 255
    return out


def _merge_patch_jsons(
    slide_id: str,
    specimen_type: str,
    patch_jsons: Sequence[Dict[str, Any]],
    mpp: Optional[float] = None,
) -> Dict[str, Any]:
    """Agrega JSONs de múltiplos patches no formato `patches_to_json()` sem recomputar máscaras."""
    cells, clusters = [], []
    obs_vals = []
    organisms = set()
    reactive = set()
    sq_count = 0
    tz_count = 0
    diath = False
    for pj in patch_jsons:
        cells.extend(pj.get("cells", []))
        clusters.extend(pj.get("clusters", []))
        sq_count += int(pj.get("squamous_cellularity_count", 0))
        tz_count += int(pj.get("transformation_zone_cells_count", 0))
        obs_vals.append(float(pj.get("obscuration_percentage", 0.0)))
        diath = diath or bool(pj.get("has_tumor_diathesis", False))
        organisms.update(pj.get("detected_organisms", []))
        reactive.update(pj.get("reactive_changes", []))
    out: Dict[str, Any] = {
        "slide_id": slide_id,
        "specimen_type": specimen_type,
        "squamous_cellularity_count": sq_count,
        "obscuration_percentage": round(float(np.mean(obs_vals)) if obs_vals else 0.0, 2),
        "transformation_zone_cells_count": tz_count,
        "has_tumor_diathesis": diath,
        "detected_organisms": sorted(organisms),
        "reactive_changes": sorted(reactive),
        "cells": cells,
        "clusters": clusters,
    }
    if mpp is not None and mpp > 0:
        out["microns_per_pixel"] = float(mpp)
    return out


def auc_mw(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def _worker_phase1_patch(task: Tuple[str, str, str, str, Any]) -> Tuple[str, str, Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    fn, st, im_p_str, lb_p_str, gt_n = task
    cal = SlideCalibrator(specimen_type="CONVENTIONAL", estimate_flat_field=True)
    pt = Patch(Path(im_p_str), Path(lb_p_str), (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True)
    j_s0 = pt.to_json(slide_id=st, specimen_type="CONVENTIONAL")
    cell_gt = match_cell_gt_by_centroid(j_s0, gt_n)
    summary = cal.summarize_patch(pt, patch_id=st)
    del pt
    return fn, st, summary, j_s0, cell_gt


def _worker_phase2_fold(
    task: Tuple[int, List[Tuple[str, str, str, str, Dict[str, Any], Dict[str, Any]]], SlideCalibration, LabPrior]
) -> Tuple[int, List[Tuple[str, SlideCalibration, Dict[str, Any], Dict[str, Any]]], Dict[str, Any], Dict[str, Any]]:
    f_id, items, fold_cal, prior_cv = task
    cal_cv_obj = SlideCalibrator(specimen_type="CONVENTIONAL", prior=prior_cv)
    keep_pts = (f_id == 0)
    pts_f = []
    per_fn = []
    j_s0_list, j_w1b_list = [], []
    for fn, st, im_p_str, lb_p_str, summary, j_s0 in items:
        pt = Patch(Path(im_p_str), Path(lb_p_str), (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True)
        cal_single = cal_cv_obj.fit_summaries([summary], slide_id=st)
        j_w1a = pt.to_json(slide_id=st, specimen_type="CONVENTIONAL", calibration=cal_single)
        j_w1b = pt.to_json(slide_id=st, specimen_type="CONVENTIONAL", calibration=fold_cal)
        per_fn.append((fn, cal_single, j_w1a, j_w1b))
        j_s0_list.append(j_s0)
        j_w1b_list.append(j_w1b)
        if keep_pts:
            pts_f.append(pt)
        else:
            del pt

    if keep_pts:
        wsi_s0 = patches_to_json(pts_f, slide_id=f"PWSI_FOLD_{f_id}", specimen_type="CONVENTIONAL", calibrate=False)
        wsi_cal = patches_to_json(
            pts_f, slide_id=f"PWSI_FOLD_{f_id}", specimen_type="CONVENTIONAL", calibration=fold_cal
        )
        del pts_f
    else:
        wsi_s0 = _merge_patch_jsons(f"PWSI_FOLD_{f_id}", "CONVENTIONAL", j_s0_list)
        wsi_cal = _merge_patch_jsons(f"PWSI_FOLD_{f_id}", "CONVENTIONAL", j_w1b_list, mpp=CRIC_MPP)
    gc.collect()
    return f_id, per_fn, wsi_s0, wsi_cal


def _worker_s3_slide(
    task: Tuple[int, List[Tuple[str, str, str, str, Any, Optional[float]]], Dict[str, Any]]
) -> Tuple[int, SlideCalibration, SlideCalibration, List[Dict[str, Any]]]:
    s_idx, items, prof = task
    orig_pts, pert_pts = [], []
    with tempfile.TemporaryDirectory() as sub_dir:
        sub = Path(sub_dir)
        for j_idx, (fn, st, im_o_str, lb_p_str, gt_n, cached_i0) in enumerate(items):
            im_o = Path(im_o_str)
            lb_p = Path(lb_p_str)
            pt_o = Patch(im_o, lb_p, (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True)
            orig_pts.append(pt_o)
            arr_o = np.asarray(Image.open(im_o).convert("RGB"))
            i0_base = cached_i0 if cached_i0 is not None else pt_o.estimate_i0()
            rng_img = np.random.default_rng(2026 + s_idx * 100 + j_idx)
            arr_p = perturb_rgb_beer_lambert(
                arr_o, i0_base or 244.0,
                alpha_gain=prof["alpha"], gamma_stain=prof["gamma"], wb_cast=prof["cast"],
                glare_frac=prof["glare"], vignette_strength=prof["vig"], black_level=prof["z"], rng=rng_img,
            )
            im_p = sub / fn
            Image.fromarray(arr_p).save(im_p)
            pert_pts.append(Patch(im_p, lb_p, (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True))

        cal_o = SlideCalibrator(specimen_type="CONVENTIONAL", estimate_flat_field=True).fit(orig_pts, slide_id=f"S3O_{s_idx}")
        cal_p = SlideCalibrator(
            specimen_type="CONVENTIONAL", estimate_flat_field=True, black_level=prof["z"]
        ).fit(pert_pts, slide_id=f"S3P_{s_idx}")

        patch_rows = []
        for (fn, st, _, _, gt_n, _), p_o, p_p in zip(items, orig_pts, pert_pts):
            j_s0_o = p_o.to_json(slide_id=st, specimen_type="CONVENTIONAL")
            j_s0_p = p_p.to_json(slide_id=st, specimen_type="CONVENTIONAL")
            j_ca_o = p_o.to_json(slide_id=st, specimen_type="CONVENTIONAL", calibration=cal_o)
            j_ca_p = p_p.to_json(slide_id=st, specimen_type="CONVENTIONAL", calibration=cal_p)
            pm_s0_o = p_o.patch_metrics(i0=p_o.estimate_i0())
            pm_s0_p = p_p.patch_metrics(i0=p_p.estimate_i0())
            pm_ca_o = p_o.patch_metrics(calibration=cal_o)
            pm_ca_p = p_p.patch_metrics(calibration=cal_p)
            patch_rows.append({
                "fn": fn,
                "st": st,
                "gt_n": gt_n,
                "j_s0_o": j_s0_o,
                "j_s0_p": j_s0_p,
                "j_ca_o": j_ca_o,
                "j_ca_p": j_ca_p,
                "pm_s0_o": pm_s0_o,
                "pm_s0_p": pm_s0_p,
                "pm_ca_o": pm_ca_o,
                "pm_ca_p": pm_ca_p,
            })
    del orig_pts, pert_pts
    gc.collect()
    return s_idx, cal_o, cal_p, patch_rows


def run_evaluation(
    out_dir: Path,
    n_images: int = 400,
    recompute: bool = False,
    engine_dir: Optional[str] = None,
) -> None:
    global InternalCalibrationSummary, SlideInputData, CANONICAL_CLASSES, ORDINAL_MAP
    global aggregate_bethesda_slide_categories, compute_binary_cutoff_metrics
    global compute_multiclass_metrics, extract_stage2_cell_predictions
    (
        motor_dir,
        InternalCalibrationSummary,
        SlideInputData,
        CANONICAL_CLASSES,
        ORDINAL_MAP,
        aggregate_bethesda_slide_categories,
        compute_binary_cutoff_metrics,
        compute_multiclass_metrics,
        extract_stage2_cell_predictions,
    ) = _load_engine_helpers(engine_dir=engine_dir)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"_json_cache_{n_images}.pkl"

    print("=" * 95)
    print(f" AVALIAÇÃO NO NOVO MOTOR_XAI (678b317) — CRIC ({n_images} imagens) + S3 + VINHETAMENTO")
    print("=" * 95)

    cyto_df, nuc_df = load_cric_polygons()
    selected_imgs = select_stratified_images(cyto_df, target_total=None if n_images >= 400 else n_images)
    strat40_imgs = select_stratified_images(cyto_df, target_total=40)
    folds = load_folds(CRIC_DIR / "stratified_folds")

    calibrator_default = SlideCalibrator(specimen_type="CONVENTIONAL")

    if cache_path.exists() and not recompute:
        print(f"\n[1/4] Carregando JSONs reais cacheados em {cache_path.name}...")
        saved = pickle.loads(cache_path.read_bytes())
        records_400 = saved["records_400"]
        fold_cals = saved["fold_cals"]
        fold_priors = saved["fold_priors"]
        pseudo_wsis_s0 = saved["pseudo_wsis_s0"]
        pseudo_wsis_cal = saved["pseudo_wsis_cal"]
    else:
        print(f"\n[1/4] Construindo patches e JSONs reais (`extract.py` S0 vs Fase 2) em {len(selected_imgs)} imagens...", flush=True)
        n_workers_p1 = min(10, max(1, (os.cpu_count() or 6) - 2))
        n_workers_p2 = min(10, max(1, (os.cpu_count() or 6) - 2))

        records_400: Dict[str, Dict[str, Any]] = {}
        patch_paths: Dict[str, Tuple[str, str, str]] = {}

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_p = Path(tmpd)
            tasks_p1 = []
            for fn in selected_imgs:
                st = Path(fn).stem
                im_p = CRIC_DIR / fn
                lb_p = tmp_p / f"{st}.txt"
                with Image.open(im_p) as im:
                    w_i, h_i = im.size
                gt_n, _ = write_yolo_label_file(
                    lb_p, cyto_df[cyto_df["image_filename"] == fn], nuc_df[nuc_df["image_filename"] == fn], w_i, h_i
                )
                patch_paths[fn] = (st, str(im_p), str(lb_p))
                tasks_p1.append((fn, st, str(im_p), str(lb_p), gt_n))

            done_cnt = 0
            with ProcessPoolExecutor(max_workers=n_workers_p1) as ex:
                futs = [ex.submit(_worker_phase1_patch, t) for t in tasks_p1]
                for fut in as_completed(futs):
                    fn, st, summary, j_s0, cell_gt = fut.result()
                    records_400[fn] = {
                        "fname": fn,
                        "stem": st,
                        "summary": summary,
                        "j_s0": j_s0,
                        "cell_gt": cell_gt,
                    }
                    done_cnt += 1
                    if done_cnt % 40 == 0 or done_cnt == len(tasks_p1):
                        print(f"   Extração S0 + sumários: {done_cnt}/{len(tasks_p1)} ({time.time()-t0:.1f}s)", flush=True)

            # Cross-validation 10-fold (ou fold único quando n_images < 400)
            fold_cals: Dict[int, SlideCalibration] = {}
            fold_priors: Dict[int, LabPrior] = {}
            img_to_fold = {}
            if len(selected_imgs) >= 400:
                for f_id, f_imgs in folds.items():
                    for fn in f_imgs:
                        img_to_fold[fn] = f_id
            else:
                for idx_i, fn in enumerate(selected_imgs):
                    img_to_fold[fn] = idx_i % 5

            n_folds = 10 if len(selected_imgs) >= 400 else 5
            fold_buckets = {f: [fn for fn in selected_imgs if img_to_fold[fn] == f] for f in range(n_folds)}
            tasks_p2 = []
            for f_id in range(n_folds):
                train_cals = []
                for k, imgs_k in fold_buckets.items():
                    if k != f_id and imgs_k:
                        train_cals.append(
                            calibrator_default.fit_summaries(
                                [records_400[fn]["summary"] for fn in imgs_k], slide_id=f"TR_{k}"
                            )
                        )
                prior_cv = LabPrior.from_calibrations(train_cals, name=f"cv_prior_{f_id}")
                fold_priors[f_id] = prior_cv
                cal_cv_obj = SlideCalibrator(specimen_type="CONVENTIONAL", prior=prior_cv)
                test_sums = [records_400[fn]["summary"] for fn in fold_buckets[f_id]]
                cal_fold = cal_cv_obj.fit_summaries(test_sums, slide_id=f"WSI_FOLD_{f_id}")
                fold_cals[f_id] = cal_fold
                fold_items = [
                    (
                        fn,
                        records_400[fn]["stem"],
                        patch_paths[fn][1],
                        patch_paths[fn][2],
                        records_400[fn]["summary"],
                        records_400[fn]["j_s0"],
                    )
                    for fn in fold_buckets[f_id]
                ]
                tasks_p2.append((f_id, fold_items, cal_fold, prior_cv))

            pseudo_wsis_s0_map, pseudo_wsis_cal_map = {}, {}
            with ProcessPoolExecutor(max_workers=n_workers_p2) as ex2:
                futs2 = [ex2.submit(_worker_phase2_fold, t) for t in tasks_p2]
                done_f = 0
                for fut2 in as_completed(futs2):
                    f_id, per_fn, wsi_s0, wsi_cal = fut2.result()
                    for fn, cal_single, j_w1a, j_w1b in per_fn:
                        records_400[fn]["fold_id"] = f_id
                        records_400[fn]["cal_w1a"] = cal_single
                        records_400[fn]["cal_w1b"] = fold_cals[f_id]
                        records_400[fn]["j_w1a"] = j_w1a
                        records_400[fn]["j_w1b"] = j_w1b
                    gt_cells_map = {}
                    for fn in fold_buckets[f_id]:
                        gt_cells_map.update(records_400[fn]["cell_gt"])
                    pseudo_wsis_s0_map[f_id] = (f_id, wsi_s0, gt_cells_map)
                    pseudo_wsis_cal_map[f_id] = (f_id, wsi_cal, gt_cells_map)
                    done_f += 1
                    print(f"   Folds W1a/W1b/Pseudo-WSI: {done_f}/{n_folds} ({time.time()-t0:.1f}s)", flush=True)

            pseudo_wsis_s0 = [pseudo_wsis_s0_map[f] for f in range(n_folds)]
            pseudo_wsis_cal = [pseudo_wsis_cal_map[f] for f in range(n_folds)]

        cache_path.write_bytes(
            pickle.dumps({
                "records_400": records_400,
                "fold_cals": fold_cals,
                "fold_priors": fold_priors,
                "pseudo_wsis_s0": pseudo_wsis_s0,
                "pseudo_wsis_cal": pseudo_wsis_cal,
            })
        )
        gc.collect()

    # ------------------------------------------------------------------
    # [2/4] Avaliação completa no novo motor_xai (678b317) + Auditoria
    # ------------------------------------------------------------------
    print("\n[2/4] Avaliando no novo `motor_xai` (678b317) e comparando regimes...")
    engine = get_motor_xai_engine(engine_dir=motor_dir)

    # Handshake audit: does 678b317 overwrite calibration.py outputs?
    handshake_stats = {
        "n_patches_tested": len(records_400),
        "n_overwrote_a_ref_w1b": 0,
        "n_overwrote_od_ref_w1b": 0,
        "abs_diff_a_ref_w1b": [],
        "abs_diff_od_ref_w1b": [],
        "abs_diff_e_ref_w1b": [],
        "cell_abs_diff_h_rel_w1b": [],
        "cell_abs_diff_a_rel_w1b": [],
        "cell_maturity_changed_count": 0,
        "false_atrophic_slides_s0": 0,
        "false_atrophic_slides_w1b": 0,
        "glandular_false_pos_s0": 0,
        "glandular_false_pos_w1a": 0,
        "glandular_false_pos_w1b": 0,
        "glandular_false_pos_m2_norm": 0,
        "calib_methods_w1b": Counter(),
        "examples_overwrite": [],
    }

    def eval_regime(mode_name: str, payload_key: str, mode_kind: str) -> Dict[str, Any]:
        y_true_slide, y_pred_slide = [], []
        y_true_cell, y_pred_s2, y_pred_s3 = [], [], []
        glandular_hits = 0
        atrophic_hits = 0
        diffs_examples = []

        for fn, rec in records_400.items():
            raw = rec[payload_key]
            cell_gt = rec["cell_gt"]
            if not cell_gt:
                continue

            if mode_kind == "as_is":
                rep = engine.evaluate_slide(raw)
                cal_data, s2_preds, s3_preds = extract_stage2_cell_predictions(engine, raw)
            elif mode_kind == "preserved_normative":
                cal_obj = rec["cal_w1b"]
                wsi_meta = {
                    "n_ref": cal_obj.n_ref_inliers,
                    "a_ref": cal_obj.a_ref,
                    "od_ref": cal_obj.od_ref,
                    "e_ref": cal_obj.e_ref,
                }
                rep, s2_preds, s3_preds = evaluate_with_preserved_wsi(
                    engine, raw, wsi_meta, use_upstream_stage2_thresholds=False
                )
                cal_data = None
            elif mode_kind == "preserved_cric_stage2":
                cal_obj = rec["cal_w1b"]
                wsi_meta = {
                    "n_ref": cal_obj.n_ref_inliers,
                    "a_ref": cal_obj.a_ref,
                    "od_ref": cal_obj.od_ref,
                    "e_ref": cal_obj.e_ref,
                }
                rep, s2_preds, s3_preds = evaluate_with_preserved_wsi(
                    engine, raw, wsi_meta, use_upstream_stage2_thresholds=True
                )
                cal_data = None
            else:
                raise ValueError(mode_kind)

            cats = rep.interpretation.bethesda_categories
            if any(("AGC" in c or "AIS" in c or "Adenocarcinoma" in c) for c in cats):
                glandular_hits += 1
            if "Atrofia" in rep.interpretation.reactive_changes:
                atrophic_hits += 1

            pred_cat, _ = aggregate_bethesda_slide_categories(cats)
            true_cat, _ = aggregate_bethesda_slide_categories(list(cell_gt.values()))
            y_true_slide.append(ORDINAL_MAP[true_cat])
            y_pred_slide.append(ORDINAL_MAP[pred_cat])

            for iid, tcls in cell_gt.items():
                y_true_cell.append(ORDINAL_MAP[tcls])
                y_pred_s2.append(ORDINAL_MAP[s2_preds.get(iid, "NILM")])
                y_pred_s3.append(ORDINAL_MAP[s3_preds.get(iid, "NILM")])

            if payload_key == "j_w1b" and mode_kind == "as_is" and cal_data is not None:
                eng_cal = rep.audit_log.calibration
                our_cal = rec["cal_w1b"]
                handshake_stats["calib_methods_w1b"][eng_cal.calibration_method] += 1
                if abs(eng_cal.median_nuclear_area_um2 - (our_cal.a_ref or 0)) > 1.0:
                    handshake_stats["n_overwrote_a_ref_w1b"] += 1
                if abs(eng_cal.median_optical_density - (our_cal.od_ref or 0)) > 0.02:
                    handshake_stats["n_overwrote_od_ref_w1b"] += 1
                if our_cal.a_ref:
                    handshake_stats["abs_diff_a_ref_w1b"].append(abs(eng_cal.median_nuclear_area_um2 - our_cal.a_ref))
                if our_cal.od_ref:
                    handshake_stats["abs_diff_od_ref_w1b"].append(abs(eng_cal.median_optical_density - our_cal.od_ref))
                if our_cal.e_ref:
                    handshake_stats["abs_diff_e_ref_w1b"].append(abs(eng_cal.median_chromatin_entropy - our_cal.e_ref))

                orig_by_id = {c["instance_id"]: c for c in raw["cells"]}
                for c_after in cal_data.cells:
                    c_before = orig_by_id.get(c_after.instance_id)
                    if c_before:
                        if c_before.get("ratio_od_normalized") is not None and c_after.ratio_od_normalized is not None:
                            handshake_stats["cell_abs_diff_h_rel_w1b"].append(
                                abs(float(c_after.ratio_od_normalized) - float(c_before["ratio_od_normalized"]))
                            )
                        if c_before.get("ratio_area_normalized") is not None and c_after.ratio_area_normalized is not None:
                            handshake_stats["cell_abs_diff_a_rel_w1b"].append(
                                abs(float(c_after.ratio_area_normalized) - float(c_before["ratio_area_normalized"]))
                            )
                        if (c_before.get("cellular_maturity") or "") != (c_after.cellular_maturity or ""):
                            handshake_stats["cell_maturity_changed_count"] += 1

                if len(handshake_stats["examples_overwrite"]) < 5 and our_cal.od_ref and abs(eng_cal.median_optical_density - our_cal.od_ref) > 0.03:
                    handshake_stats["examples_overwrite"].append({
                        "patch": rec["stem"][:12],
                        "our_a_ref": round(our_cal.a_ref, 2),
                        "engine_a_ref": round(eng_cal.median_nuclear_area_um2, 2),
                        "our_od_ref": round(our_cal.od_ref, 3),
                        "engine_od_ref": round(eng_cal.median_optical_density, 3),
                        "engine_method": eng_cal.calibration_method,
                    })

        if payload_key == "j_s0" and mode_kind == "as_is":
            handshake_stats["false_atrophic_slides_s0"] = atrophic_hits
            handshake_stats["glandular_false_pos_s0"] = glandular_hits
        elif payload_key == "j_w1a" and mode_kind == "as_is":
            handshake_stats["glandular_false_pos_w1a"] = glandular_hits
        elif payload_key == "j_w1b" and mode_kind == "as_is":
            handshake_stats["false_atrophic_slides_w1b"] = atrophic_hits
            handshake_stats["glandular_false_pos_w1b"] = glandular_hits
        elif mode_kind == "preserved_normative":
            handshake_stats["glandular_false_pos_m2_norm"] = glandular_hits

        m_slide = compute_multiclass_metrics(y_true_slide, y_pred_slide, CANONICAL_CLASSES)
        m_cell_s2 = compute_multiclass_metrics(y_true_cell, y_pred_s2, CANONICAL_CLASSES)
        m_cell_s3 = compute_multiclass_metrics(y_true_cell, y_pred_s3, CANONICAL_CLASSES)
        cut_ascus = compute_binary_cutoff_metrics(y_true_cell, y_pred_s3, 1, ">=ASC-US")
        cut_lsil = compute_binary_cutoff_metrics(y_true_cell, y_pred_s3, 2, ">=LSIL")
        cut_asch = compute_binary_cutoff_metrics(y_true_cell, y_pred_s3, 3, ">=ASC-H")
        cut_hsil = compute_binary_cutoff_metrics(y_true_cell, y_pred_s3, 4, ">=HSIL")

        return {
            "regime": mode_name,
            "slide_metrics": m_slide,
            "cell_s2_metrics": m_cell_s2,
            "cell_s3_metrics": m_cell_s3,
            "cutoffs_cell_s3": {
                "ascus": cut_ascus, "lsil": cut_lsil, "asch": cut_asch, "hsil": cut_hsil,
            },
            "glandular_false_pos_count": glandular_hits,
            "atrophic_slides_count": atrophic_hits,
        }

    regimes = [
        ("S0_Legado -> Motor_678b317 (As-Is)", "j_s0", "as_is"),
        ("W1a_1Campo_Prior -> Motor_678b317 (As-Is)", "j_w1a", "as_is"),
        ("W1b_WSI_Fold -> Motor_678b317 (As-Is)", "j_w1b", "as_is"),
        ("W1b_WSI_Fold -> Motor_Preservando_WSI + Regras_Bethesda_Pur", "j_w1b", "preserved_normative"),
        ("W1b_WSI_Fold -> Motor_Preservando_WSI + Regras_CRIC_678b317", "j_w1b", "preserved_cric_stage2"),
    ]
    regime_results = [eval_regime(name, pk, mk) for name, pk, mk in regimes]

    # Pseudo-WSI aggregated slide check (10 folds)
    pwsi_summary = []
    for f_id, wsi_s0, gt_map in pseudo_wsis_s0:
        wsi_cal = next(w for fid, w, _ in pseudo_wsis_cal if fid == f_id)
        cal_obj = fold_cals[f_id]
        r_s0 = engine.evaluate_slide(wsi_s0)
        r_cal_asis = engine.evaluate_slide(wsi_cal)
        r_cal_pres, _, _ = evaluate_with_preserved_wsi(
            engine, wsi_cal,
            {"n_ref": cal_obj.n_ref_inliers, "a_ref": cal_obj.a_ref, "od_ref": cal_obj.od_ref, "e_ref": cal_obj.e_ref},
            use_upstream_stage2_thresholds=False,
        )
        gt_cat, _ = aggregate_bethesda_slide_categories(list(gt_map.values()))
        pwsi_summary.append({
            "fold": f_id,
            "gt": gt_cat,
            "s0_pred": ";".join(r_s0.interpretation.bethesda_categories),
            "cal_asis_pred": ";".join(r_cal_asis.interpretation.bethesda_categories),
            "cal_asis_eng_od_ref": r_cal_asis.audit_log.calibration.median_optical_density,
            "our_od_ref": round(cal_obj.od_ref or 0.0, 3),
            "cal_pres_pred": ";".join(r_cal_pres.interpretation.bethesda_categories),
        })

    # ------------------------------------------------------------------
    # [3/4] Domain Shift S3 + Vinhetamento Radial 25% + Glare z=12 (40 imgs)
    # ------------------------------------------------------------------
    print("\n[3/4] Avaliando Fase 2 sob perturbação S3 + vinhetamento 25% + glare z=12 (40 imagens)...")
    rng_p = np.random.default_rng(2026)
    perm40 = list(rng_p.permutation(strat40_imgs))
    slides_s3 = [perm40[i : i + 8] for i in range(0, 40, 8)]
    profiles = [
        {"alpha": 0.84, "gamma": 1.32, "cast": (1.00, 0.91, 0.78), "glare": 0.015, "vig": 0.25, "z": 12.0},
        {"alpha": 0.96, "gamma": 0.72, "cast": (0.95, 0.99, 1.00), "glare": 0.025, "vig": 0.20, "z": 10.0},
        {"alpha": 0.88, "gamma": 1.22, "cast": (1.00, 0.95, 0.86), "glare": 0.010, "vig": 0.28, "z": 14.0},
        {"alpha": 1.02, "gamma": 0.78, "cast": (1.00, 1.00, 0.96), "glare": 0.030, "vig": 0.18, "z": 8.0},
        {"alpha": 0.82, "gamma": 1.28, "cast": (1.00, 0.89, 0.75), "glare": 0.005, "vig": 0.25, "z": 12.0},
    ]

    s3_rows = []
    p9_p10_rows = []
    s3_xai_flips = {"s0_asis": 0, "cal_asis": 0, "cal_pres_norm": 0, "total": 0}

    with tempfile.TemporaryDirectory() as tmp3:
        tmp3_p = Path(tmp3)
        s3_tasks = []
        for s_idx, (sl_imgs, prof) in enumerate(zip(slides_s3, profiles)):
            s3_items = []
            for fn in sl_imgs:
                st = Path(fn).stem
                im_o = CRIC_DIR / fn
                with Image.open(im_o) as im_tmp:
                    w_i, h_i = im_tmp.size
                lb_p = tmp3_p / f"{st}.txt"
                gt_n, _ = write_yolo_label_file(
                    lb_p, cyto_df[cyto_df["image_filename"] == fn], nuc_df[nuc_df["image_filename"] == fn], w_i, h_i
                )
                i0_cached = records_400[fn]["summary"]["bg_info"]["clean_glass_i0"] if fn in records_400 else None
                s3_items.append((fn, st, str(im_o), str(lb_p), gt_n, i0_cached))
            s3_tasks.append((s_idx, s3_items, prof))

        with ProcessPoolExecutor(max_workers=min(5, len(s3_tasks))) as ex3:
            s3_results = sorted(ex3.map(_worker_s3_slide, s3_tasks), key=lambda x: x[0])

        for s_idx, cal_o, cal_p, patch_rows in s3_results:
            for row in patch_rows:
                j_s0_o, j_s0_p = row["j_s0_o"], row["j_s0_p"]
                j_ca_o, j_ca_p = row["j_ca_o"], row["j_ca_p"]
                pm_s0_o, pm_s0_p = row["pm_s0_o"], row["pm_s0_p"]
                pm_ca_o, pm_ca_p = row["pm_ca_o"], row["pm_ca_p"]

                p9_p10_rows.append({
                    "patch": row["st"],
                    "p9_s0_o": pm_s0_o["P9"]["dirty_fraction"],
                    "p9_s0_p": pm_s0_p["P9"]["dirty_fraction"],
                    "p9_cal_o": pm_ca_o["P9"]["dirty_fraction"],
                    "p9_cal_p": pm_ca_p["P9"]["dirty_fraction"],
                    "sharp_s0_o": pm_s0_o["P10"]["sharpness_var"],
                    "sharp_s0_p": pm_s0_p["P10"]["sharpness_var"],
                    "sharp_cal_o": pm_ca_o["P10"]["sharpness_var"],
                    "sharp_cal_p": pm_ca_p["P10"]["sharpness_var"],
                })

                # motor_xai diagnostic stability before vs after domain shift
                r_s0_o = aggregate_bethesda_slide_categories(engine.evaluate_slide(j_s0_o).interpretation.bethesda_categories)[0]
                r_s0_p = aggregate_bethesda_slide_categories(engine.evaluate_slide(j_s0_p).interpretation.bethesda_categories)[0]
                r_ca_o = aggregate_bethesda_slide_categories(engine.evaluate_slide(j_ca_o).interpretation.bethesda_categories)[0]
                r_ca_p = aggregate_bethesda_slide_categories(engine.evaluate_slide(j_ca_p).interpretation.bethesda_categories)[0]

                r_m2_o, _, _ = evaluate_with_preserved_wsi(
                    engine, j_ca_o, {"n_ref": cal_o.n_ref_inliers, "a_ref": cal_o.a_ref, "od_ref": cal_o.od_ref, "e_ref": cal_o.e_ref}
                )
                r_m2_p, _, _ = evaluate_with_preserved_wsi(
                    engine, j_ca_p, {"n_ref": cal_p.n_ref_inliers, "a_ref": cal_p.a_ref, "od_ref": cal_p.od_ref, "e_ref": cal_p.e_ref}
                )
                c_m2_o = aggregate_bethesda_slide_categories(r_m2_o.interpretation.bethesda_categories)[0]
                c_m2_p = aggregate_bethesda_slide_categories(r_m2_p.interpretation.bethesda_categories)[0]

                s3_xai_flips["total"] += 1
                if r_s0_o != r_s0_p: s3_xai_flips["s0_asis"] += 1
                if r_ca_o != r_ca_p: s3_xai_flips["cal_asis"] += 1
                if c_m2_o != c_m2_p: s3_xai_flips["cal_pres_norm"] += 1

                cell_gt_s3 = match_cell_gt_by_centroid(j_s0_o, row["gt_n"])
                ms0_o = {c["instance_id"]: c for c in j_s0_o["cells"]}
                ms0_p = {c["instance_id"]: c for c in j_s0_p["cells"]}
                mca_o = {c["instance_id"]: c for c in j_ca_o["cells"]}
                mca_p = {c["instance_id"]: c for c in j_ca_p["cells"]}

                for iid, tcls in cell_gt_s3.items():
                    s3_rows.append({
                        "bethesda": tcls,
                        "od_s0_o": ms0_o[iid]["optical_density_mean"], "od_s0_p": ms0_p[iid]["optical_density_mean"],
                        "h_s0_o": ms0_o[iid]["ratio_od_normalized"], "h_s0_p": ms0_p[iid]["ratio_od_normalized"],
                        "h_cal_o": mca_o[iid]["ratio_od_normalized"], "h_cal_p": mca_p[iid]["ratio_od_normalized"],
                        "e_s0_o": ms0_o[iid]["ratio_entropy_normalized"], "e_s0_p": ms0_p[iid]["ratio_entropy_normalized"],
                        "e_cal_o": mca_o[iid]["ratio_entropy_normalized"], "e_cal_p": mca_p[iid]["ratio_entropy_normalized"],
                    })
            print(f"   Slide S3 {s_idx+1}/{len(s3_results)} concluído ({time.time()-t0:.1f}s)", flush=True)

    df_s3 = pd.DataFrame(s3_rows)
    df_p910 = pd.DataFrame(p9_p10_rows)

    def s3_stab(co: str, cp: str, lbl: str) -> dict:
        vo = df_s3[co].to_numpy(float)
        vp = df_s3[cp].to_numpy(float)
        m = np.isfinite(vo) & np.isfinite(vp) & (vo > 0)
        vo, vp = vo[m], vp[m]
        mape = 100.0 * float(np.mean(np.abs(vp - vo) / vo))
        mu_o, mu_p = vo.mean(), vp.mean()
        ccc = float((2.0 * np.mean((vo - mu_o) * (vp - mu_p))) / (vo.var() + vp.var() + (mu_o - mu_p) ** 2 + 1e-12))
        hg = df_s3["bethesda"].isin(["ASC-H", "HSIL", "CEC"]).to_numpy()[m]
        nm = (df_s3["bethesda"] == "NILM").to_numpy()[m]
        return {
            "feature": lbl,
            "mape_pct": round(mape, 2),
            "ccc": round(ccc, 4),
            "auc_antes": round(auc_mw(vo[hg], vo[nm]), 4),
            "auc_depois": round(auc_mw(vp[hg], vp[nm]), 4),
        }

    s3_stability_table = [
        s3_stab("od_s0_o", "od_s0_p", "OD bruta (S0)"),
        s3_stab("h_s0_o", "h_s0_p", "H_rel (S0 Legado)"),
        s3_stab("h_cal_o", "h_cal_p", "H_rel (Fase 2 WSI + Flat-Field/Glare)"),
        s3_stab("e_s0_o", "e_s0_p", "E_rel (S0 Legado)"),
        s3_stab("e_cal_o", "e_cal_p", "E_rel (Fase 2 Normalizada por I0)"),
    ]

    # ------------------------------------------------------------------
    # [4/4] Teste de Troca de Laboratório (Fora da âncora CRIC OD_ref=0.49)
    # ------------------------------------------------------------------
    print("\n[4/4] Quantificando impacto da âncora CRIC (OD=0.49) em laboratórios externos simulados...")
    cross_lab_rows = []
    # Use W1b calibrated patches and scale all OD & entropy uniformly to simulate a light-stain (0.55x -> OD_ref ~ 0.27)
    # and heavy-stain (1.80x -> OD_ref ~ 0.88) external lab, preserving true biological ratios H_rel = ODn / OD_ref!
    for lab_label, od_mult in [("Lab_Claro (OD_ref ~ 0.27)", 0.55), ("Lab_CRIC (1.0x, OD_ref ~ 0.48)", 1.00), ("Lab_Escuro (OD_ref ~ 0.87)", 1.80)]:
        yt_c, yp_asis, yp_pres_norm, yp_pres_cric = [], [], [], []
        hrel_err_asis = []
        for fn, rec in records_400.items():
            cell_gt = rec["cell_gt"]
            if not cell_gt:
                continue
            raw_ext = copy.deepcopy(rec["j_w1b"])
            for c in raw_ext["cells"]:
                c["optical_density_mean"] = round(float(c["optical_density_mean"]) * od_mult, 4)
                c["iod"] = round(float(c["area_nuclear"]) * float(c["optical_density_mean"]), 2)
                # ratio_od_normalized stays invariant in physical reality!
            cal_obj = rec["cal_w1b"]
            wsi_meta = {
                "n_ref": cal_obj.n_ref_inliers,
                "a_ref": cal_obj.a_ref,
                "od_ref": (cal_obj.od_ref or 0.48) * od_mult,
                "e_ref": cal_obj.e_ref,
            }
            _, s2_a, s3_a = extract_stage2_cell_predictions(engine, raw_ext)
            cal_d = _to_slide_input(raw_ext)
            engine._stage_1_internal_calibration(cal_d, engine._get_specimen_profile("conventional"), [])
            for cell_eng, cell_orig in zip(cal_d.cells, raw_ext["cells"]):
                if cell_orig.get("ratio_od_normalized") is not None and cell_eng.ratio_od_normalized is not None:
                    hrel_err_asis.append(abs(float(cell_eng.ratio_od_normalized) - float(cell_orig["ratio_od_normalized"])))

            _, _, s3_pn = evaluate_with_preserved_wsi(engine, raw_ext, wsi_meta, use_upstream_stage2_thresholds=False)
            _, _, s3_pc = evaluate_with_preserved_wsi(engine, raw_ext, wsi_meta, use_upstream_stage2_thresholds=True)
            for iid, tcls in cell_gt.items():
                yt_c.append(ORDINAL_MAP[tcls])
                yp_asis.append(ORDINAL_MAP[s3_a.get(iid, "NILM")])
                yp_pres_norm.append(ORDINAL_MAP[s3_pn.get(iid, "NILM")])
                yp_pres_cric.append(ORDINAL_MAP[s3_pc.get(iid, "NILM")])

        m_a = compute_multiclass_metrics(yt_c, yp_asis, CANONICAL_CLASSES)
        m_pn = compute_multiclass_metrics(yt_c, yp_pres_norm, CANONICAL_CLASSES)
        m_pc = compute_multiclass_metrics(yt_c, yp_pres_cric, CANONICAL_CLASSES)
        cut_a_hs = compute_binary_cutoff_metrics(yt_c, yp_asis, 4, ">=HSIL")
        cut_pc_hs = compute_binary_cutoff_metrics(yt_c, yp_pres_cric, 4, ">=HSIL")
        cross_lab_rows.append({
            "lab": lab_label,
            "mean_abs_hrel_distortion_motor_asis": round(float(np.mean(hrel_err_asis)), 3),
            "acc_motor_asis": m_a["overall_accuracy"],
            "qwk_motor_asis": m_a["quadratic_weighted_kappa"],
            "hsil_sens_motor_asis": cut_a_hs["sensitivity"],
            "hsil_spec_motor_asis": cut_a_hs["specificity"],
            "acc_preservando_wsi_cric_rules": m_pc["overall_accuracy"],
            "qwk_preservando_wsi_cric_rules": m_pc["quadratic_weighted_kappa"],
            "hsil_sens_preservando_wsi": cut_pc_hs["sensitivity"],
            "hsil_spec_preservando_wsi": cut_pc_hs["specificity"],
            "acc_preservando_wsi_norm_bethesda": m_pn["overall_accuracy"],
            "qwk_preservando_wsi_norm_bethesda": m_pn["quadratic_weighted_kappa"],
        })

    summary = {
        "n_images": len(records_400),
        "elapsed_seconds": round(time.time() - t0, 2),
        "regimes": regime_results,
        "handshake_audit": {
            "n_overwrote_a_ref_w1b": handshake_stats["n_overwrote_a_ref_w1b"],
            "n_overwrote_od_ref_w1b": handshake_stats["n_overwrote_od_ref_w1b"],
            "mean_abs_diff_a_ref": round(float(np.mean(handshake_stats["abs_diff_a_ref_w1b"])), 2) if handshake_stats["abs_diff_a_ref_w1b"] else 0.0,
            "mean_abs_diff_od_ref": round(float(np.mean(handshake_stats["abs_diff_od_ref_w1b"])), 4) if handshake_stats["abs_diff_od_ref_w1b"] else 0.0,
            "mean_abs_diff_e_ref": round(float(np.mean(handshake_stats["abs_diff_e_ref_w1b"])), 4) if handshake_stats["abs_diff_e_ref_w1b"] else 0.0,
            "mean_abs_diff_cell_h_rel": round(float(np.mean(handshake_stats["cell_abs_diff_h_rel_w1b"])), 4) if handshake_stats["cell_abs_diff_h_rel_w1b"] else 0.0,
            "cell_maturity_changed_count": handshake_stats["cell_maturity_changed_count"],
            "calib_methods_w1b": dict(handshake_stats["calib_methods_w1b"]),
            "false_atrophic_slides_s0": handshake_stats["false_atrophic_slides_s0"],
            "false_atrophic_slides_w1b": handshake_stats["false_atrophic_slides_w1b"],
            "glandular_false_pos_s0": handshake_stats["glandular_false_pos_s0"],
            "glandular_false_pos_w1a": handshake_stats["glandular_false_pos_w1a"],
            "glandular_false_pos_w1b": handshake_stats["glandular_false_pos_w1b"],
            "glandular_false_pos_m2_norm": handshake_stats["glandular_false_pos_m2_norm"],
            "examples_overwrite": handshake_stats["examples_overwrite"],
        },
        "pseudo_wsis": pwsi_summary,
        "s3_vignette_glare_stability": s3_stability_table,
        "p9_p10_s3_delta": {
            "p9_abs_delta_s0_mean": round(float(np.abs(df_p910["p9_s0_p"] - df_p910["p9_s0_o"]).mean()), 4),
            "p9_abs_delta_cal_mean": round(float(np.abs(df_p910["p9_cal_p"] - df_p910["p9_cal_o"]).mean()), 4),
            "sharp_rel_drop_s0_med_pct": round(float(((df_p910["sharp_s0_p"] - df_p910["sharp_s0_o"]) / df_p910["sharp_s0_o"]).median() * 100), 2),
            "sharp_rel_drop_cal_med_pct": round(float(((df_p910["sharp_cal_p"] - df_p910["sharp_cal_o"]) / df_p910["sharp_cal_o"]).median() * 100), 2),
        },
        "s3_xai_flips": s3_xai_flips,
        "cross_lab_domain_shift": cross_lab_rows,
    }
    (out_dir / "resumo_benchmark_motor_xai.json").write_text(
        json.dumps(to_builtin(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nBenchmark concluído em {summary['elapsed_seconds']}s -> {out_dir / 'resumo_benchmark_motor_xai.json'}")
    print("\n--- RESUMO POR REGIME (CÉLULA S3 / LÂMINA) ---")
    for rg in regime_results:
        sm, cm = rg["slide_metrics"], rg["cell_s3_metrics"]
        print(f"  {rg['regime']:<58} | Slide Acc={sm['overall_accuracy']*100:.2f}% QWK={sm['quadratic_weighted_kappa']:.4f} | "
              f"Cell Acc={cm['overall_accuracy']*100:.2f}% QWK={cm['quadratic_weighted_kappa']:.4f} MacroF1={cm['macro_f1']*100:.2f}% | "
              f"AGC/AIS={rg['glandular_false_pos_count']}")
    print("\n--- S3 + VINHETAMENTO 25% + GLARE ---")
    print(pd.DataFrame(s3_stability_table).to_string(index=False))
    print("  Flips diagnósticos S3:", s3_xai_flips)
    print("\n--- CROSS-LAB OD SHIFT ---")
    print(pd.DataFrame(cross_lab_rows).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "resultados_testes" / "motor_xai_integracao"))
    ap.add_argument("--n-images", type=int, default=400)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument(
        "--engine-dir",
        default=None,
        help="caminho opcional para engine_pipeline (padrão: ENGINE_PIPELINE_DIR ou ../engine_pipeline)",
    )
    args = ap.parse_args()
    run_evaluation(Path(args.out), n_images=args.n_images, recompute=args.recompute, engine_dir=args.engine_dir)
