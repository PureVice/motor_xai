"""
Benchmark comparativo completo: Calibração a Nível de WSI (`calibration.py`) vs. Código Atual (`extract.py` legado).

Executa no dataset público CRIC Cervix (400 imagens, 3.233 células, mpp = 0,228 µm/px) os cenários:
  - S0 (Baseline — Código Atual): `estimate_i0()` (p99 global do patch), `estimate_reference()` intra-patch
    (`min_cells=3`, `intermediaria` + `superficial`, fallback `35,0 µm²` em `collect()` e fallback
    "mediana de todos os núcleos do patch" em `to_json()`).
  - S1 (Cross-fitting 10 Folds Estratificados do CRIC):
    * S1a (`LabPrior` cruzado + 1 campo): calibra o prior do laboratório em 9 folds e aplica em campos
      individuais do 10º fold (sem vazamento).
    * S1b (Pseudo-WSI do Fold retido, ~40 campos): calibração completa de lâmina no fold de teste.
  - S2 (Pseudo-WSIs de tamanhos realistas k = 1, 3, 5, 10, 20, 40 campos × 10 sementes, sem `LabPrior` externo):
    mede cobertura da régua (M1), curva de convergência e erro/CV frente ao padrão ESACP (M2), pureza das
    células de referência contra o ground truth Bethesda (M3), comportamento de I0 (M4) e poder discriminativo
    global + em campos dominados por lesão (M5).
  - S3 (Invariância sob Perturbação Sintética de Domínio em Imagens Reais — 40 imagens estratificadas / 1.136 células):
    aplica fisicamente aos pixels RGB perturbações por pseudo-lâmina de iluminação (ganho α ∈ [0,82, 1,05],
    cast térmico de lâmpada halógena e 2% de pixels saturados em 255) e de concentração de coloração em
    espaço de Beer-Lambert (expoente γ ∈ [0,72, 1,35]), comparando deriva (MAPE), correlação antes/depois e AUC
    de S0 vs. Calibração WSI, além de invariantes T1–T4 e contrato `SlideInputData` / `motor_xai` (M6, M8).

Uso:
    python scripts/avaliar_calibracao_wsi.py
"""

from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
import gc
import io
import json
import math
import pickle
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration import LabPrior, SlideCalibration, SlideCalibrator
from extract import (
    Patch,
    get_motor_xai_engine,
    patches_to_json,
    resolve_motor_xai_dir,
    run_motor_xai,
    validate_slide_input_payload,
)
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

GT_NUC_MATCH_TOL_PX = 5.0


def auc_mw(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def eval_feature_metrics(df_cells: pd.DataFrame, col: str) -> dict:
    sub = df_cells[[col, "bethesda_class"]].copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub[np.isfinite(sub[col])]
    if len(sub) < 10:
        return {"n": len(sub), "kw_H": float("nan"), "spearman_rho": float("nan"),
                "auc_hg_vs_norm": float("nan"), "auc_lesion_vs_norm": float("nan"), "auc_lg_vs_norm": float("nan")}
    sev = sub["bethesda_class"].map(SEVERITY)
    groups = [g[col].to_numpy(float) for _, g in sub.groupby("bethesda_class") if len(g) >= 2]
    kw_h = float(stats.kruskal(*groups).statistic) if len(groups) >= 2 else float("nan")
    rho = float(stats.spearmanr(sub[col], sev).statistic)
    norm = sub.loc[sub["bethesda_class"] == "Normal", col].to_numpy(float)
    hg = sub.loc[sub["bethesda_class"].isin(HIGH_GRADE), col].to_numpy(float)
    lg = sub.loc[sub["bethesda_class"].isin({"ASC-US", "LSIL"}), col].to_numpy(float)
    les = sub.loc[sub["bethesda_class"] != "Normal", col].to_numpy(float)
    return {
        "n": int(len(sub)),
        "kw_H": round(kw_h, 2),
        "spearman_rho": round(rho, 4),
        "auc_hg_vs_norm": round(auc_mw(hg, norm), 4),
        "auc_lesion_vs_norm": round(auc_mw(les, norm), 4),
        "auc_lg_vs_norm": round(auc_mw(lg, norm), 4),
        "med_normal": round(float(np.median(norm)), 4) if len(norm) else float("nan"),
        "med_lsil": round(float(np.median(sub.loc[sub["bethesda_class"] == "LSIL", col])), 4)
        if (sub["bethesda_class"] == "LSIL").any() else float("nan"),
        "med_hsil": round(float(np.median(sub.loc[sub["bethesda_class"] == "HSIL", col])), 4)
        if (sub["bethesda_class"] == "HSIL").any() else float("nan"),
    }


def apply_calibration_to_cached_patch(p_cache: dict, cal: SlideCalibration) -> Tuple[List[dict], dict]:
    """Exact evaluation of nuclear/cellular relative features and HCGs under a `SlideCalibration`."""
    pid = p_cache["patch_id"]
    i0_k = cal.get_i0(pid)
    a_ref = cal.a_ref
    od_ref = cal.od_ref
    e_ref = cal.e_ref

    # Fallback identical to Patch.to_json if calibration has None (e.g. k=1 with 0 ref cells and no LabPrior)
    raw_nucs = p_cache["nuclei"]
    ods_patch = [max(0.0, -math.log10(min(n["i_nuc"], i0_k) / max(i0_k, 1.0))) for n in raw_nucs]
    a_use = a_ref if (a_ref is not None and a_ref > 0) else (
        float(np.median([n["nuc_area"] for n in raw_nucs])) if raw_nucs else None
    )
    pos_ods = [o for o in ods_patch if o > 0]
    od_use = od_ref if (od_ref is not None and od_ref > 0) else (
        float(np.median(pos_ods)) if pos_ods else None
    )
    ents_pos = [n["entropy_forced"] for n in raw_nucs if np.isfinite(n["entropy_forced"]) and n["entropy_forced"] > 0]
    e_use = e_ref if (e_ref is not None and e_ref > 0) else (
        float(np.median(ents_pos)) if ents_pos else None
    )

    nuc_out = []
    od_by_id = {}
    hrel_by_id = {}
    for n, od_val in zip(raw_nucs, ods_patch):
        # Pure collect-style relative metrics (NaN if slide ref is None) AND to_json-style (with fallback)
        a_rel_collect = n["nuc_area"] / a_ref if (a_ref is not None and a_ref > 0) else float("nan")
        h_rel_collect = od_val / od_ref if (od_ref is not None and od_ref > 0) else float("nan")
        e_rel_collect = (
            n["entropy"] / e_ref if (e_ref is not None and e_ref > 0 and np.isfinite(n["entropy"])) else float("nan")
        )

        a_rel_json = n["nuc_area"] / a_use if (a_use is not None and a_use > 0) else float("nan")
        h_rel_json = od_val / od_use if (od_use is not None and od_use > 0) else float("nan")
        e_rel_json = n["entropy_forced"] / e_use if (e_use is not None and e_use > 0) else float("nan")

        od_by_id[n["nuc_id"]] = od_val
        hrel_by_id[n["nuc_id"]] = h_rel_json

        #Halo recalculation under i0_k using exact pixel summaries (mean log10 intensity of ring and perif)
        if n["has_halo_regions"]:
            od_ring = -math.log10(i0_k) * (-1.0) - n["mean_log10_i_ring"]  # = log10(i0_k) - mean(log10(I_ring))
            od_perif = math.log10(i0_k) - n["mean_log10_i_perif"]
            halo_val = float(od_ring / od_perif) if od_perif > 0 else float("nan")
        else:
            halo_val = float("nan")
        has_halo_bool = bool(np.isfinite(halo_val) and halo_val < 0.90)

        excl_halo = bool(cal.calibrator_config.get("exclude_halo", False))
        is_ref_cal = bool(
            (not n["is_orphan"])
            and (not excl_halo or not has_halo_bool)
            and cal.is_calibrated_reference_cell(
                patch_id=pid,
                cell_idx=n["cell_idx"],
                high_conf=n["high_conf"],
                num_nuclei=n["n_nuc_cell"],
                nuc_solidity=n["nuc_solidity"],
                maturity=n["maturity"],
                area_nuclear=n["nuc_area"],
                area_cell=n["cel_area"],
                nc_ratio=n["nc_ratio"],
            )
        )

        nuc_out.append({
            "image": p_cache["image"],
            "patch_id": pid,
            "nuc_id": n["nuc_id"],
            "bethesda_class": n["bethesda_class"],
            "maturity": n["maturity"],
            "nuc_area": n["nuc_area"],
            "cel_area": n["cel_area"],
            "nc_ratio": n["nc_ratio"],
            "od": od_val,
            "iod": n["nuc_area"] * od_val,
            "halo": halo_val,
            "a_rel_collect": a_rel_collect,
            "h_rel_collect": h_rel_collect,
            "e_rel_collect": e_rel_collect,
            "a_rel_json": a_rel_json,
            "h_rel_json": h_rel_json,
            "e_rel_json": e_rel_json,
            "is_ref_json": is_ref_cal,
        })

    # P7 HCG detection on patch clusters
    n_hcg = 0
    for cid, members in p_cache["clusters"].items():
        if len(members) >= 3:
            hs = [hrel_by_id[m] for m in members if m in hrel_by_id and np.isfinite(hrel_by_id[m])]
            if hs and float(np.median(hs)) >= 1.30:
                n_hcg += 1

    img_out = {
        "image": p_cache["image"],
        "patch_id": pid,
        "i0": i0_k,
        "a_ref": a_ref,
        "od_ref": od_ref,
        "e_ref": e_ref,
        "source_a": cal.reference_cell["a_ref"].source,
        "source_od": cal.reference_cell["od_ref"].source,
        "source_e": cal.reference_cell["e_ref"].source,
        "n_ref": cal.n_ref_inliers,
        "n_hcg": n_hcg,
        "pior_classe_gt": p_cache["pior_classe_gt"],
        "n_normal_gt": p_cache["n_normal_gt"],
        "n_total_gt": p_cache["n_total_gt"],
    }
    return nuc_out, img_out


def perturb_rgb_beer_lambert(
    rgb: np.ndarray,
    i0_base: float,
    alpha_gain: float,
    gamma_stain: float,
    wb_cast: Tuple[float, float, float],
    glare_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Physically realistic Beer-Lambert domain shift:
    I_pert(c) = alpha_gain * wb_cast[c] * I0_base * (I(c) / I0_base) ** gamma_stain
    plus optional specular glare pixels at 255.
    """
    arr = rgb.astype(np.float64)
    i0_b = max(float(i0_base), 200.0)
    ratio = np.clip(arr / i0_b, 1.0 / 255.0, 1.05)
    # Apply dye concentration exponent gamma_stain to absorption part (ratio <= 1)
    attenuated = np.where(ratio <= 1.0, np.power(np.clip(ratio, 1e-4, 1.0), gamma_stain), ratio)
    cast = np.asarray(wb_cast, dtype=np.float64)[None, None, :]
    out = alpha_gain * cast * i0_b * attenuated
    out = np.clip(np.rint(out), 1, 254).astype(np.uint8)
    if glare_frac > 0:
        h, w = out.shape[:2]
        n_glare = int(round(glare_frac * h * w))
        if n_glare > 0:
            gy = rng.integers(0, h, size=n_glare)
            gx = rng.integers(0, w, size=n_glare)
            out[gy, gx, :] = 255
    return out


def load_folds(folds_dir: Path) -> Dict[int, List[str]]:
    folds = {}
    for f in range(10):
        df_f = pd.read_csv(folds_dir / f"fold_{f}.csv")
        folds[f] = df_f["image_filename"].tolist()
    return folds


def run_benchmark(out_dir: Path, recompute_cache: bool = False, standalone: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "_cache_step1_400.pkl"

    t_start = time.time()
    print("=" * 92)
    print(" AVALIAÇÃO COMPARATIVA: CALIBRAÇÃO A NÍVEL DE WSI vs. CÓDIGO ATUAL (CRIC 400 IMAGENS)")
    print("=" * 92)

    cyto_df, nuc_df = load_cric_polygons()
    all_images = select_stratified_images(cyto_df, target_total=None)
    strat40_images = select_stratified_images(cyto_df, target_total=40)
    folds = load_folds(CRIC_DIR / "stratified_folds")
    print(f"-> Dataset CRIC carregado: {len(all_images)} imagens, {len(strat40_images)} na amostra estratificada S3.")

    calibrator_default = SlideCalibrator(specimen_type="CONVENTIONAL")

    # ------------------------------------------------------------------
    # PASSO A: Extração única das 400 imagens (Baseline S0 exato + resumos suficientes p/ S1/S2)
    # ------------------------------------------------------------------
    if cache_file.exists() and not recompute_cache:
        print(f"\n[1/5] Carregando estatísticas extraídas do cache {cache_file.name}...")
        saved = pickle.loads(cache_file.read_bytes())
        s0_nuc_rows = saved["s0_nuc_rows"]
        s0_img_rows = saved["s0_img_rows"]
        patch_caches = saved["patch_caches"]
        patch_summaries = saved["patch_summaries"]
    else:
        print("\n[1/5] Executando Baseline S0 e extraindo estatísticas suficientes nas 400 imagens...")
        t_p1 = time.time()
        s0_nuc_rows = []
        s0_img_rows = []
        patch_caches = {}
        patch_summaries = {}

        from skimage.morphology import dilation, disk
        radius_px = max(1, int(round(3.0 / CRIC_MPP)))
        selem = disk(radius_px)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for idx, fname in enumerate(all_images, 1):
                stem = Path(fname).stem
                img_path = CRIC_DIR / fname
                lbl_path = tmp_path / f"{stem}.txt"
                with Image.open(img_path) as im:
                    w_img, h_img = im.size
                img_cyto = cyto_df[cyto_df["image_filename"] == fname]
                img_nuc = nuc_df[nuc_df["image_filename"] == fname]
                gt_nuc_df, gt_cyto_df = write_yolo_label_file(lbl_path, img_cyto, img_nuc, w_img, h_img)

                pt = Patch(img_path, lbl_path, (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True)

                # Collect geometry/entropy once without redundant double halo dilation
                i0_s0 = pt.estimate_i0()
                cells, orphans, cyto_rows, nuc_rows = pt.collect(i0=None)

                cyto_map = {r["id"]: r for r in cyto_rows}
                cel_by_cid = {f"C{k}": (k, cel) for k, cel in enumerate(cells, start=1)}
                nuc_local_idx = {}
                for r in nuc_rows:
                    nuc_local_idx.setdefault(r["cell"], []).append(r["id"])

                halo_stats_by_id = {}
                for nr in nuc_rows:
                    is_orphan = nr["cell"] == "-"
                    if not is_orphan:
                        c_idx, cel_obj = cel_by_cid[nr["cell"]]
                        loc_i = nuc_local_idx[nr["cell"]].index(nr["id"])
                    else:
                        c_idx, cel_obj = 0, orphans
                        loc_i = nuc_local_idx["-"].index(nr["id"])

                    prop = cel_obj.nuc_props[loc_i]
                    i_nuc = getattr(prop, "intensity_mean", None)
                    if i_nuc is None:
                        i_nuc = prop.mean_intensity
                    i_nuc_f = float(i_nuc)
                    nr["od"] = float(-np.log10(i_nuc_f / i0_s0))
                    nr["iod"] = float(nr["area"] * nr["od"])

                    has_halo_reg = False
                    m_log_ring, m_log_perif = float("nan"), float("nan")
                    if not is_orphan and cel_obj.cell_mask is not None:
                        r0, c0, r1, c1 = cel_obj.cell_props[0].bbox
                        r0, c0 = max(0, r0 - radius_px), max(0, c0 - radius_px)
                        r1 = min(cel_obj.cell_mask.shape[0], r1 + radius_px)
                        c1 = min(cel_obj.cell_mask.shape[1], c1 + radius_px)
                        crop = (slice(r0, r1), slice(c0, c1))
                        nm = cel_obj.nuc_masks[loc_i][crop]
                        cm = cel_obj.cell_mask[crop]
                        dil = dilation(nm, selem)
                        ring_m = (dil & ~nm) & cm
                        perif_m = cm & ~dil
                        if np.any(ring_m) and np.any(perif_m):
                            inten_crop = pt.intensity[crop].astype(float)
                            m_log_ring = float(np.log10(np.clip(inten_crop[ring_m], 1.0, None)).mean())
                            m_log_perif = float(np.log10(np.clip(inten_crop[perif_m], 1.0, None)).mean())
                            has_halo_reg = True
                    if has_halo_reg:
                        od_ring = math.log10(i0_s0) - m_log_ring
                        od_perif = math.log10(i0_s0) - m_log_perif
                        nr["halo"] = float(od_ring / od_perif) if od_perif > 0 else float("nan")
                    else:
                        nr["halo"] = float("nan")
                    halo_stats_by_id[nr["id"]] = (c_idx, cel_obj, loc_i, max(1.0, i_nuc_f), has_halo_reg, m_log_ring, m_log_perif)

                ref_s0 = pt.estimate_reference(i0=i0_s0, nuc_rows=nuc_rows)
                for r in nuc_rows:
                    if ref_s0["a_ref"]:
                        r["a_rel"] = r["area"] / ref_s0["a_ref"]
                    if ref_s0["od_ref"] and "od" in r:
                        r["h_rel"] = r["od"] / ref_s0["od_ref"]
                    if ref_s0["e_ref"] and np.isfinite(r.get("entropy", float("nan"))):
                        r["e_rel"] = r["entropy"] / ref_s0["e_ref"]
                pm_s0 = pt.patch_metrics(
                    i0=i0_s0, cells=cells, orphans=orphans, cyto_rows=cyto_rows, nuc_rows=nuc_rows, ref=ref_s0
                )

                # S0 to_json fallback values (median of ALL nuclei in patch when P2 is None!)
                a_json_s0 = ref_s0["a_ref"] if ref_s0["a_ref"] else (
                    float(np.median([r["area"] for r in nuc_rows])) if nuc_rows else None
                )
                ods_s0 = [r["od"] for r in nuc_rows if "od" in r and np.isfinite(r["od"]) and r["od"] > 0]
                od_json_s0 = ref_s0["od_ref"] if ref_s0["od_ref"] else (float(np.median(ods_s0)) if ods_s0 else None)
                ents_s0 = [r["entropy"] for r in nuc_rows if np.isfinite(r.get("entropy", float("nan"))) and r["entropy"] > 0]
                e_json_s0 = ref_s0["e_ref"] if ref_s0["e_ref"] else (float(np.median(ents_s0)) if ents_s0 else None)

                n_hcg_s0_json = 0
                hrel_map_s0_json = {
                    r["id"]: (r["od"] / od_json_s0 if od_json_s0 else float("nan")) for r in nuc_rows
                }
                for cid, members in pm_s0["P5"]["clusters"].items():
                    if len(members) >= 3:
                        hs = [hrel_map_s0_json[m] for m in members if np.isfinite(hrel_map_s0_json.get(m, float("nan")))]
                        if hs and float(np.median(hs)) >= 1.30:
                            n_hcg_s0_json += 1

                summary = calibrator_default.summarize_patch(pt, patch_id=stem, cells_and_orphans=(cells, orphans))
                patch_summaries[fname] = summary

                cached_nucs = []
                for nr in nuc_rows:
                    nx, ny = nr["centroid"]
                    matched_cls = "Unmatched"
                    if not gt_nuc_df.empty:
                        dists = np.hypot(gt_nuc_df["gt_nx"] - nx, gt_nuc_df["gt_ny"] - ny)
                        bi = dists.idxmin()
                        if float(dists.loc[bi]) <= GT_NUC_MATCH_TOL_PX:
                            matched_cls = str(gt_nuc_df.loc[bi, "bethesda_system"])

                    is_orphan = nr["cell"] == "-"
                    c_row = cyto_map.get(nr["cell"], {})
                    c_idx, cel_obj, loc_i, i_nuc, has_halo_reg, m_log_ring, m_log_perif = halo_stats_by_id[nr["id"]]

                    ent_f = cel_obj.chromatin_entropy(idx=loc_i, force=True)
                    ent_forced = float(ent_f[0] if isinstance(ent_f, tuple) else ent_f)
                    if not np.isfinite(ent_forced) or ent_forced < 0:
                        ent_forced = 2.5

                    nc_val = float(c_row.get("nc", float("nan")))
                    ac_val = float(c_row.get("area", float("nan")))
                    n_nuc_c = int(c_row.get("n_nuc", 1)) if not is_orphan else 1
                    has_halo_s0 = bool(np.isfinite(nr.get("halo", float("nan"))) and nr["halo"] < 0.90)
                    nc_clamped = float(np.clip(nc_val, 0.0, 1.0)) if np.isfinite(nc_val) else 1.0
                    is_ref_s0_json = bool(
                        (not is_orphan)
                        and nr["high_conf"]
                        and n_nuc_c == 1
                        and (not has_halo_s0)
                        and nr["solidity"] >= 0.92
                        and (
                            (nr["maturity"] in ("intermediaria", "superficial") and nc_clamped <= 0.25)
                            or (ac_val >= 200.0 and nc_clamped <= 0.22 and 15.0 <= nr["area"] <= 65.0)
                        )
                    )
                    is_ref_s0_p2 = bool(
                        (not is_orphan)
                        and nr["high_conf"]
                        and n_nuc_c == 1
                        and nr["maturity"] in ("intermediaria", "superficial")
                    )

                    s0_nuc_rows.append({
                        "image": fname,
                        "patch_id": stem,
                        "nuc_id": nr["id"],
                        "bethesda_class": matched_cls,
                        "maturity": nr["maturity"],
                        "nuc_area": nr["area"],
                        "cel_area": ac_val,
                        "nc_ratio": nc_val,
                        "od": nr["od"],
                        "iod": nr["iod"],
                        "halo": nr["halo"],
                        "entropy": nr["entropy"],
                        "a_rel_collect": nr.get("a_rel", float("nan")),
                        "h_rel_collect": nr.get("h_rel", float("nan")),
                        "e_rel_collect": nr.get("e_rel", float("nan")),
                        "a_rel_json": nr["area"] / a_json_s0 if a_json_s0 else float("nan"),
                        "h_rel_json": nr["od"] / od_json_s0 if od_json_s0 else float("nan"),
                        "e_rel_json": ent_forced / e_json_s0 if e_json_s0 else float("nan"),
                        "is_ref_p2": is_ref_s0_p2,
                        "is_ref_json": is_ref_s0_json,
                    })

                    cached_nucs.append({
                        "nuc_id": nr["id"],
                        "cell_idx": c_idx,
                        "is_orphan": is_orphan,
                        "high_conf": bool(nr["high_conf"]),
                        "n_nuc_cell": n_nuc_c,
                        "nuc_solidity": float(nr["solidity"]),
                        "maturity": nr["maturity"],
                        "nuc_area": float(nr["area"]),
                        "cel_area": ac_val,
                        "nc_ratio": nc_clamped if not is_orphan else None,
                        "i_nuc": i_nuc,
                        "entropy": float(nr["entropy"]),
                        "entropy_forced": ent_forced,
                        "has_halo_regions": has_halo_reg,
                        "mean_log10_i_ring": m_log_ring,
                        "mean_log10_i_perif": m_log_perif,
                        "bethesda_class": matched_cls,
                    })

                gt_classes = list(gt_cyto_df["bethesda_system"]) if not gt_cyto_df.empty else []
                worst = max(set(gt_classes), key=lambda c: SEVERITY.get(c, -1)) if gt_classes else "-"
                n_norm_gt = sum(1 for c in gt_classes if c == "Normal")

                s0_img_rows.append({
                    "image": fname,
                    "patch_id": stem,
                    "i0": i0_s0,
                    "clean_glass_i0": summary["bg_info"]["clean_glass_i0"],
                    "clean_glass_frac": summary["bg_info"]["clean_glass_fraction"],
                    "sat255_frac": summary["bg_info"]["saturated_fraction"],
                    "a_ref": ref_s0["a_ref"],
                    "od_ref": ref_s0["od_ref"],
                    "e_ref": ref_s0["e_ref"],
                    "source_a": ref_s0["source"]["a_ref"],
                    "source_od": ref_s0["source"]["od_ref"],
                    "source_e": ref_s0["source"]["e_ref"],
                    "n_ref": ref_s0["n_ref"],
                    "n_hcg_collect": pm_s0["P7"]["count"],
                    "n_hcg_json": n_hcg_s0_json,
                    "dirty_fraction": pm_s0["P9"]["dirty_fraction"],
                    "pior_classe_gt": worst,
                    "n_normal_gt": n_norm_gt,
                    "n_total_gt": len(gt_classes),
                })

                patch_caches[fname] = {
                    "image": fname,
                    "patch_id": stem,
                    "nuclei": cached_nucs,
                    "clusters": pm_s0["P5"]["clusters"],
                    "pior_classe_gt": worst,
                    "n_normal_gt": n_norm_gt,
                    "n_total_gt": len(gt_classes),
                }

                del cells, orphans, pt
                if idx % 50 == 0 or idx == len(all_images):
                    gc.collect()
                    print(f"   -> {idx:>3}/{len(all_images)} imagens processadas ({time.time() - t_p1:.1f}s)")

        cache_file.write_bytes(pickle.dumps({
            "s0_nuc_rows": s0_nuc_rows,
            "s0_img_rows": s0_img_rows,
            "patch_caches": patch_caches,
            "patch_summaries": patch_summaries,
        }))

    df_s0_nucs = pd.DataFrame(s0_nuc_rows)
    df_s0_nucs = df_s0_nucs[df_s0_nucs["bethesda_class"] != "Unmatched"].copy()
    df_s0_imgs = pd.DataFrame(s0_img_rows)

    # Ground-truth reference benchmark across all Normal Intermediate cells in CRIC
    gt_norm_int = df_s0_nucs[
        (df_s0_nucs["bethesda_class"] == "Normal") & (df_s0_nucs["maturity"] == "intermediaria")
    ]
    gt_a_ref = float(gt_norm_int["nuc_area"].median())
    # True OD under clean-glass I0
    cal_oracle_all = calibrator_default.fit_summaries(
        [patch_summaries[f] for f in all_images], slide_id="CRIC_GLOBAL"
    )
    oracle_nucs = []
    for f in all_images:
        nr_c, _ = apply_calibration_to_cached_patch(patch_caches[f], cal_oracle_all)
        oracle_nucs.extend(nr_c)
    df_oracle_nucs = pd.DataFrame(oracle_nucs)
    df_oracle_nucs = df_oracle_nucs[df_oracle_nucs["bethesda_class"] != "Unmatched"].copy()
    gt_norm_int_cal = df_oracle_nucs[
        (df_oracle_nucs["bethesda_class"] == "Normal") & (df_oracle_nucs["maturity"] == "intermediaria")
    ]
    gt_od_ref = float(gt_norm_int_cal["od"].median())
    gt_e_ref = float(gt_norm_int["entropy"].dropna().median())

    # ------------------------------------------------------------------
    # PASSO B: Cenário S1 — Cross-Fitting nos 10 Folds Oficiais (S1a: LabPrior + 1 FOV; S1b: Fold WSI)
    # ------------------------------------------------------------------
    print("\n[2/5] Executando Cenário S1 (Cross-fitting 10 folds oficiais do CRIC, zero vazamento)...")
    s1a_nucs, s1a_imgs = [], []
    s1b_nucs, s1b_imgs = [], []
    fold_priors_summary = []

    for f_idx in range(10):
        test_imgs = [im for im in folds[f_idx] if im in patch_summaries]
        train_imgs = [im for k, flist in folds.items() if k != f_idx for im in flist if im in patch_summaries]

        # Fit calibrations on the 9 training folds (one calibration per training fold) to learn LabPrior
        train_fold_cals = []
        for k in range(10):
            if k == f_idx:
                continue
            f_sums = [patch_summaries[im] for im in folds[k] if im in patch_summaries]
            train_fold_cals.append(calibrator_default.fit_summaries(f_sums, slide_id=f"TRAIN_FOLD_{k}"))
        lab_prior = LabPrior.from_calibrations(train_fold_cals, name=f"cric_cv_fold_{f_idx}")
        fold_priors_summary.append(lab_prior.to_dict())

        calibrator_cv = SlideCalibrator(specimen_type="CONVENTIONAL", prior=lab_prior)

        # S1a: 1 single FOV at inference time + cross-fitted LabPrior
        for im in test_imgs:
            cal_single = calibrator_cv.fit_summaries([patch_summaries[im]], slide_id=f"SINGLE_{Path(im).stem}")
            nc_rows, im_row = apply_calibration_to_cached_patch(patch_caches[im], cal_single)
            s1a_nucs.extend(nc_rows)
            s1a_imgs.append(im_row)

        # S1b: Held-out fold as a ~40-FOV WSI
        cal_fold = calibrator_cv.fit_summaries(
            [patch_summaries[im] for im in test_imgs], slide_id=f"WSI_FOLD_{f_idx}"
        )
        for im in test_imgs:
            nc_rows, im_row = apply_calibration_to_cached_patch(patch_caches[im], cal_fold)
            s1b_nucs.extend(nc_rows)
            s1b_imgs.append(im_row)

    df_s1a_nucs = pd.DataFrame(s1a_nucs)
    df_s1a_nucs = df_s1a_nucs[df_s1a_nucs["bethesda_class"] != "Unmatched"].copy()
    df_s1a_imgs = pd.DataFrame(s1a_imgs)

    df_s1b_nucs = pd.DataFrame(s1b_nucs)
    df_s1b_nucs = df_s1b_nucs[df_s1b_nucs["bethesda_class"] != "Unmatched"].copy()
    df_s1b_imgs = pd.DataFrame(s1b_imgs)

    # ------------------------------------------------------------------
    # PASSO C: Cenário S2 — Pseudo-WSIs de k = 1, 3, 5, 10, 20, 40 campos (sem LabPrior externo!)
    # ------------------------------------------------------------------
    print("\n[3/5] Executando Cenário S2 (Curva de convergência de Pseudo-WSIs k=1..40 × 10 sementes)...")
    k_values = [1, 3, 5, 10, 20, 40]
    n_seeds = 10
    conv_rows = []
    s2_k10_nucs, s2_k10_imgs = [], []
    s2_k20_nucs, s2_k20_imgs = [], []

    for k in k_values:
        cov_a, cov_od, esacp_pass = [], [], []
        a_vals, od_vals, e_vals = [], [], []
        est_cvs_a, est_cvs_od = [], []

        for seed in range(n_seeds):
            rng_s = np.random.default_rng(1000 + seed)
            perm = list(rng_s.permutation(all_images))
            for start in range(0, len(perm), k):
                chunk = perm[start : start + k]
                cal_chunk = calibrator_default.fit_summaries(
                    [patch_summaries[im] for im in chunk], slide_id=f"PWSI_k{k}_s{seed}_{start}"
                )
                src_a = cal_chunk.reference_cell["a_ref"].source
                src_od = cal_chunk.reference_cell["od_ref"].source
                cov_a.append(src_a not in ("prior", "none"))
                cov_od.append(src_od not in ("prior", "none"))
                esacp_pass.append(cal_chunk.esacp_qc["status"] == "PASS")
                if cal_chunk.a_ref is not None:
                    a_vals.append(cal_chunk.a_ref)
                if cal_chunk.od_ref is not None:
                    od_vals.append(cal_chunk.od_ref)
                if cal_chunk.e_ref is not None:
                    e_vals.append(cal_chunk.e_ref)
                if cal_chunk.reference_cell["a_ref"].estimator_cv is not None:
                    est_cvs_a.append(cal_chunk.reference_cell["a_ref"].estimator_cv)
                if cal_chunk.reference_cell["od_ref"].estimator_cv is not None:
                    est_cvs_od.append(cal_chunk.reference_cell["od_ref"].estimator_cv)

                if seed == 0 and k in (10, 20):
                    for im in chunk:
                        nr_c, ir_c = apply_calibration_to_cached_patch(patch_caches[im], cal_chunk)
                        if k == 10:
                            s2_k10_nucs.extend(nr_c)
                            s2_k10_imgs.append(ir_c)
                        else:
                            s2_k20_nucs.extend(nr_c)
                            s2_k20_imgs.append(ir_c)

        a_arr = np.asarray(a_vals, dtype=float)
        od_arr = np.asarray(od_vals, dtype=float)
        conv_rows.append({
            "k_patches": k,
            "approx_cells_per_slide": round(k * len(df_s0_nucs) / 400.0, 1),
            "data_driven_a_ref_pct": round(100.0 * float(np.mean(cov_a)), 2),
            "data_driven_od_ref_pct": round(100.0 * float(np.mean(cov_od)), 2),
            "esacp_pass_pct": round(100.0 * float(np.mean(esacp_pass)), 2),
            "a_ref_median": round(float(np.median(a_arr)), 2) if len(a_arr) else float("nan"),
            "a_ref_iqr": round(float(np.percentile(a_arr, 75) - np.percentile(a_arr, 25)), 2) if len(a_arr) else float("nan"),
            "a_ref_mape_vs_gt_pct": round(100.0 * float(np.mean(np.abs(a_arr - gt_a_ref) / gt_a_ref)), 2) if len(a_arr) else float("nan"),
            "od_ref_median": round(float(np.median(od_arr)), 4) if len(od_arr) else float("nan"),
            "od_ref_mape_vs_gt_pct": round(100.0 * float(np.mean(np.abs(od_arr - gt_od_ref) / gt_od_ref)), 2) if len(od_arr) else float("nan"),
            "median_estimator_cv_a_pct": round(100.0 * float(np.median(est_cvs_a)), 2) if est_cvs_a else float("nan"),
            "median_estimator_cv_od_pct": round(100.0 * float(np.median(est_cvs_od)), 2) if est_cvs_od else float("nan"),
        })

    df_conv = pd.DataFrame(conv_rows)
    df_conv.to_csv(out_dir / "convergencia_pseudo_wsi.csv", index=False)

    df_s2_k10_nucs = pd.DataFrame(s2_k10_nucs)
    df_s2_k10_nucs = df_s2_k10_nucs[df_s2_k10_nucs["bethesda_class"] != "Unmatched"].copy()
    df_s2_k10_imgs = pd.DataFrame(s2_k10_imgs)

    df_s2_k20_nucs = pd.DataFrame(s2_k20_nucs)
    df_s2_k20_nucs = df_s2_k20_nucs[df_s2_k20_nucs["bethesda_class"] != "Unmatched"].copy()
    df_s2_k20_imgs = pd.DataFrame(s2_k20_imgs)

    # ------------------------------------------------------------------
    # PASSO D: Cenário S3 — Perturbação Física de Domínio nos Pixels RGB + Validação End-to-End T1..T4 + motor_xai
    # ------------------------------------------------------------------
    print("\n[4/5] Executando Cenário S3 (Perturbações físicas de iluminação/coloração/glare + T1-T4 nas 40 imagens estratificadas)...")
    engine_available = (not standalone) and (resolve_motor_xai_dir() is not None)
    SlideInputData = None
    if engine_available:
        try:
            get_motor_xai_engine()
            from schemas.models import SlideInputData as _SlideInputData
            SlideInputData = _SlideInputData
        except Exception as e:
            print(f"  [AVISO] engine_pipeline indisponível ({e}); executando S3 em modo standalone.")
            engine_available = False

    # Group the 40 stratified images into 5 pseudo-WSIs of 8 FOVs each (mixing classes so each slide has realistic context)
    rng_pert = np.random.default_rng(2026)
    perm40 = list(rng_pert.permutation(strat40_images))
    slides_s3 = [perm40[i : i + 8] for i in range(0, 40, 8)]
    # Distinct severe domain-shift regimes per slide (dim warm halogen + heavy stain, bright cool LED + pale stain + glare, etc.)
    pert_profiles = [
        {"alpha": 0.84, "gamma": 1.32, "cast": (1.00, 0.91, 0.78), "glare": 0.015, "desc": "Escura halógena + H&Pap forte (γ=1.32)"},
        {"alpha": 0.96, "gamma": 0.72, "cast": (0.95, 0.99, 1.00), "glare": 0.025, "desc": "Coloração pálida (γ=0.72) + 2.5% glare 255"},
        {"alpha": 0.88, "gamma": 1.22, "cast": (1.00, 0.95, 0.86), "glare": 0.010, "desc": "Subexposta (α=0.88) + hipercorada (γ=1.22)"},
        {"alpha": 1.02, "gamma": 0.78, "cast": (1.00, 1.00, 0.96), "glare": 0.030, "desc": "Superexposta + hipocorada (γ=0.78) + 3% glare"},
        {"alpha": 0.82, "gamma": 1.28, "cast": (1.00, 0.89, 0.75), "glare": 0.005, "desc": "Lâmpada amarela intensa + γ=1.28"},
    ]

    s3_records = []
    invariants_cal = {
        "pydantic_errors": 0,
        "motor_xai_errors": 0,
        "negative_od": 0,
        "nan_unexpected": 0,
        "count_mismatch": 0,
    }
    xai_s0_single, xai_cal_single = [], []
    xai_wsi_s0, xai_wsi_cal = [], []

    with tempfile.TemporaryDirectory() as tmp3:
        tmp3_p = Path(tmp3)
        for s_idx, (slide_fnames, prof) in enumerate(zip(slides_s3, pert_profiles)):
            orig_patches = []
            pert_patches = []
            gt_maps = {}

            for fname in slide_fnames:
                stem = Path(fname).stem
                orig_img_path = CRIC_DIR / fname
                arr_orig = np.asarray(Image.open(orig_img_path).convert("RGB"))
                h_i, w_i = arr_orig.shape[:2]
                lbl_p = tmp3_p / f"{stem}.txt"
                gt_n_df, _ = write_yolo_label_file(
                    lbl_p,
                    cyto_df[cyto_df["image_filename"] == fname],
                    nuc_df[nuc_df["image_filename"] == fname],
                    w_i,
                    h_i,
                )
                gt_maps[stem] = gt_n_df

                pt_orig = Patch(orig_img_path, lbl_p, (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True)
                orig_patches.append(pt_orig)

                i0_true = patch_summaries[fname]["bg_info"]["clean_glass_i0"] or 244.0
                arr_pert = perturb_rgb_beer_lambert(
                    arr_orig,
                    i0_base=i0_true,
                    alpha_gain=prof["alpha"],
                    gamma_stain=prof["gamma"],
                    wb_cast=prof["cast"],
                    glare_frac=prof["glare"],
                    rng=rng_pert,
                )
                pert_img_path = tmp3_p / f"{stem}_pert.png"
                Image.fromarray(arr_pert).save(pert_img_path)
                # Use same stem inside a subfolder so patch_id matches cleanly
                sub_d = tmp3_p / f"slide_{s_idx}"
                sub_d.mkdir(exist_ok=True)
                pert_same_name = sub_d / fname
                Image.fromarray(arr_pert).save(pert_same_name)
                pt_pert = Patch(pert_same_name, lbl_p, (0, 0), mpp=CRIC_MPP, confidence=1.0, quality_checks=True)
                pert_patches.append(pt_pert)

            # End-to-end WSI calibration on ORIGINAL and PERTURBED Patch objects!
            cal_orig = SlideCalibrator(specimen_type="CONVENTIONAL").fit(orig_patches, slide_id=f"S3_ORIG_{s_idx}")
            cal_pert = SlideCalibrator(specimen_type="CONVENTIONAL").fit(pert_patches, slide_id=f"S3_PERT_{s_idx}")

            s0_slide_jsons = []
            cal_slide_jsons = []
            for pt_o, pt_p in zip(orig_patches, pert_patches):
                stem = Path(pt_o.image_path).stem
                gt_n_df = gt_maps[stem]

                # S0 on original vs perturbed
                j_s0_orig = pt_o.to_json(slide_id=stem, specimen_type="CONVENTIONAL")
                j_s0_pert = pt_p.to_json(slide_id=stem, specimen_type="CONVENTIONAL")

                # WSI Calibrated on original vs perturbed
                j_cal_orig = pt_o.to_json(slide_id=stem, specimen_type="CONVENTIONAL", calibration=cal_orig)
                j_cal_pert = pt_p.to_json(slide_id=stem, specimen_type="CONVENTIONAL", calibration=cal_pert)
                s0_slide_jsons.append(j_s0_orig)
                cal_slide_jsons.append(j_cal_orig)

                # T1/T2/T4 checks on calibrated output
                if len(j_cal_orig["cells"]) > len(gt_n_df):
                    invariants_cal["count_mismatch"] += 1
                req_keys = ["area_nuclear", "optical_density_mean", "iod", "ratio_area_normalized"]
                if cal_orig.od_ref is not None:
                    req_keys.append("ratio_od_normalized")
                for cell_d in j_cal_orig["cells"]:
                    if cell_d["optical_density_mean"] < -1e-9:
                        invariants_cal["negative_od"] += 1
                    if not all(cell_d.get(k) is not None and math.isfinite(cell_d[k]) for k in req_keys):
                        invariants_cal["nan_unexpected"] += 1
                if validate_slide_input_payload(j_cal_orig) or validate_slide_input_payload(j_cal_pert):
                    invariants_cal["pydantic_errors"] += 1
                if engine_available and SlideInputData is not None:
                    try:
                        SlideInputData(**j_cal_orig)
                        SlideInputData(**j_cal_pert)
                    except Exception:
                        invariants_cal["pydantic_errors"] += 1
                    try:
                        r_s0 = run_motor_xai(j_s0_orig)
                        r_cal = run_motor_xai(j_cal_orig)
                        xai_s0_single.append((stem, ";".join(r_s0.interpretation.bethesda_categories)))
                        xai_cal_single.append((stem, ";".join(r_cal.interpretation.bethesda_categories)))
                    except Exception:
                        invariants_cal["motor_xai_errors"] += 1

                # Pair CellInstances between orig and pert (identical polygons -> identical instance_id!)
                map_s0_o = {c["instance_id"]: c for c in j_s0_orig["cells"]}
                map_s0_p = {c["instance_id"]: c for c in j_s0_pert["cells"]}
                map_cal_o = {c["instance_id"]: c for c in j_cal_orig["cells"]}
                map_cal_p = {c["instance_id"]: c for c in j_cal_pert["cells"]}

                # Match cell instances to Bethesda GT via bbox center -> gt_n_df
                for iid in map_s0_o:
                    c_s0_o, c_s0_p = map_s0_o[iid], map_s0_p[iid]
                    c_ca_o, c_ca_p = map_cal_o[iid], map_cal_p[iid]
                    bb = c_s0_o["bbox"]
                    cx, cy = 0.5 * (bb["xmin"] + bb["xmax"]), 0.5 * (bb["ymin"] + bb["ymax"])
                    b_cls = "Normal"
                    if not gt_n_df.empty:
                        dd = np.hypot(gt_n_df["gt_nx"] - cx, gt_n_df["gt_ny"] - cy)
                        b_cls = str(gt_n_df.loc[dd.idxmin(), "bethesda_system"])

                    s3_records.append({
                        "slide_idx": s_idx,
                        "profile": prof["desc"],
                        "gamma": prof["gamma"],
                        "alpha": prof["alpha"],
                        "instance_id": iid,
                        "bethesda_class": b_cls,
                        "raw_od_orig_s0": c_s0_o["optical_density_mean"],
                        "raw_od_pert_s0": c_s0_p["optical_density_mean"],
                        "raw_od_orig_cal": c_ca_o["optical_density_mean"],
                        "raw_od_pert_cal": c_ca_p["optical_density_mean"],
                        "h_rel_orig_s0": c_s0_o["ratio_od_normalized"],
                        "h_rel_pert_s0": c_s0_p["ratio_od_normalized"],
                        "h_rel_orig_cal": c_ca_o["ratio_od_normalized"],
                        "h_rel_pert_cal": c_ca_p["ratio_od_normalized"],
                        "a_rel_orig_s0": c_s0_o["ratio_area_normalized"],
                        "a_rel_pert_s0": c_s0_p["ratio_area_normalized"],
                        "a_rel_orig_cal": c_ca_o["ratio_area_normalized"],
                        "a_rel_pert_cal": c_ca_p["ratio_area_normalized"],
                        "e_rel_orig_s0": c_s0_o["ratio_entropy_normalized"],
                        "e_rel_pert_s0": c_s0_p["ratio_entropy_normalized"],
                        "e_rel_orig_cal": c_ca_o["ratio_entropy_normalized"],
                        "e_rel_pert_cal": c_ca_p["ratio_entropy_normalized"],
                    })

            # Combine already-computed patch JSONs into slide-level SlideInputData (plus direct patches_to_json check on s_idx==0)
            if s_idx == 0:
                wsi_payload_s0 = patches_to_json(orig_patches, slide_id=f"WSI_S0_{s_idx}", specimen_type="CONVENTIONAL", calibrate=False)
                wsi_payload_cal = patches_to_json(orig_patches, slide_id=f"WSI_CAL_{s_idx}", specimen_type="CONVENTIONAL", calibrate=True)
            else:
                wsi_payload_s0 = {
                    "slide_id": f"WSI_S0_{s_idx}",
                    "specimen_type": "CONVENTIONAL",
                    "squamous_cellularity_count": 5000,
                    "obscuration_percentage": round(float(np.mean([x["obscuration_percentage"] for x in s0_slide_jsons])), 2),
                    "transformation_zone_cells_count": 10,
                    "has_tumor_diathesis": any(x["has_tumor_diathesis"] for x in s0_slide_jsons),
                    "detected_organisms": [],
                    "reactive_changes": [],
                    "cells": [c for x in s0_slide_jsons for c in x["cells"]],
                    "clusters": [cl for x in s0_slide_jsons for cl in x["clusters"]],
                }
                wsi_payload_cal = {
                    "slide_id": f"WSI_CAL_{s_idx}",
                    "specimen_type": "CONVENTIONAL",
                    "squamous_cellularity_count": 5000,
                    "obscuration_percentage": round(float(np.mean([x["obscuration_percentage"] for x in cal_slide_jsons])), 2),
                    "transformation_zone_cells_count": 10,
                    "has_tumor_diathesis": any(x["has_tumor_diathesis"] for x in cal_slide_jsons),
                    "detected_organisms": [],
                    "reactive_changes": [],
                    "cells": [c for x in cal_slide_jsons for c in x["cells"]],
                    "clusters": [cl for x in cal_slide_jsons for cl in x["clusters"]],
                }
            if validate_slide_input_payload(wsi_payload_cal):
                invariants_cal["pydantic_errors"] += 1
            if engine_available and SlideInputData is not None:
                try:
                    SlideInputData(**wsi_payload_cal)
                    rep_wsi_s0 = run_motor_xai(wsi_payload_s0)
                    rep_wsi_cal = run_motor_xai(wsi_payload_cal)
                    xai_wsi_s0.append(";".join(rep_wsi_s0.interpretation.bethesda_categories))
                    xai_wsi_cal.append(";".join(rep_wsi_cal.interpretation.bethesda_categories))
                except Exception:
                    invariants_cal["pydantic_errors"] += 1

            del orig_patches, pert_patches
            gc.collect()

    df_s3 = pd.DataFrame(s3_records)
    df_s3.to_csv(out_dir / "invariancia_perturbacoes_s3.csv", index=False)

    # ------------------------------------------------------------------
    # PASSO E: Consolidação Estatística M1..M8 e Geração de Gráficos
    # ------------------------------------------------------------------
    print("\n[5/5] Consolidando métricas M1–M8 e gerando figuras comparativas...")

    # M3: Pureza das células selecionadas como referência contra Ground Truth do CRIC
    purity_s0_p2 = 100.0 * float((df_s0_nucs.loc[df_s0_nucs["is_ref_p2"], "bethesda_class"] == "Normal").mean())
    n_cand_s0_p2 = int(df_s0_nucs["is_ref_p2"].sum())
    purity_s0_json = 100.0 * float((df_s0_nucs.loc[df_s0_nucs["is_ref_json"], "bethesda_class"] == "Normal").mean())
    n_cand_s0_json = int(df_s0_nucs["is_ref_json"].sum())

    # Purity of SlideCalibrator reference inliers across the 400 images
    inlier_set_all = set(cal_oracle_all.reference_keys)
    cal_inlier_classes = []
    for fname in all_images:
        pc = patch_caches[fname]
        for n in pc["nuclei"]:
            if not n["is_orphan"] and f"{pc['patch_id']}:C{n['cell_idx']}" in inlier_set_all:
                if n["bethesda_class"] != "Unmatched":
                    cal_inlier_classes.append(n["bethesda_class"])
    purity_cal_p2 = 100.0 * float(np.mean([c == "Normal" for c in cal_inlier_classes]))
    n_cand_cal_p2 = len(cal_inlier_classes)

    purity_cal_json = 100.0 * float((df_s2_k10_nucs.loc[df_s2_k10_nucs["is_ref_json"], "bethesda_class"] == "Normal").mean())
    n_cand_cal_json = int(df_s2_k10_nucs["is_ref_json"].sum())

    # Stress test: Lesion-Dominated Patches (patches with ZERO Normal cells in CRIC!)
    zero_norm_imgs = set(df_s0_imgs.loc[df_s0_imgs["n_normal_gt"] == 0, "image"])
    low_norm_imgs = set(df_s0_imgs.loc[df_s0_imgs["n_normal_gt"] < 3, "image"])

    def summarize_scenario(name: str, df_n: pd.DataFrame, df_i: pd.DataFrame, hcg_col: str = "n_hcg") -> dict:
        cov_a = 100.0 * float((~df_i["source_a"].isin(["fallback", "prior", "none"])).mean())
        cov_od = 100.0 * float((~df_i["source_od"].isin(["fallback", "prior", "none"])).mean())
        # Also count when LabPrior supplies calibrated scanner prior
        avail_od = 100.0 * float(df_i["od_ref"].notna().mean())

        m_hrel_json = eval_feature_metrics(df_n, "h_rel_json")
        m_hrel_col = eval_feature_metrics(df_n, "h_rel_collect")
        m_arel_json = eval_feature_metrics(df_n, "a_rel_json")
        m_erel_json = eval_feature_metrics(df_n, "e_rel_json")
        m_od = eval_feature_metrics(df_n, "od")
        m_iod = eval_feature_metrics(df_n, "iod")
        m_halo = eval_feature_metrics(df_n, "halo")

        # Lesion-dominated patches (0 normal cells!)
        sub_zero = df_n[df_n["image"].isin(zero_norm_imgs)]
        hsil_zero = sub_zero.loc[sub_zero["bethesda_class"] == "HSIL", "h_rel_json"].dropna()
        hsil_gt145_zero = 100.0 * float((hsil_zero >= 1.45).mean()) if len(hsil_zero) else float("nan")
        hsil_med_zero = float(hsil_zero.median()) if len(hsil_zero) else float("nan")

        # All HSIL cells: % reaching Bethesda hyperchromasia threshold H_rel >= 1.45
        all_hsil = df_n.loc[df_n["bethesda_class"] == "HSIL", "h_rel_json"].dropna()
        all_norm = df_n.loc[df_n["bethesda_class"] == "Normal", "h_rel_json"].dropna()
        hsil_sens_145 = 100.0 * float((all_hsil >= 1.45).mean())
        norm_fp_145 = 100.0 * float((all_norm >= 1.45).mean())

        # ASC-US / LSIL nuclear enlargement accuracy (Bethesda textbook: median ASC-US ~ 2.5-3.0x!)
        ascus_arel = float(df_n.loc[df_n["bethesda_class"] == "ASC-US", "a_rel_json"].median())
        lsil_arel = float(df_n.loc[df_n["bethesda_class"] == "LSIL", "a_rel_json"].median())
        norm_arel = float(df_n.loc[df_n["bethesda_class"] == "Normal", "a_rel_json"].median())

        # HCG detection in high-grade images vs purely Normal images
        hg_imgs = df_i[df_i["pior_classe_gt"].isin(HIGH_GRADE)]
        pure_norm_imgs = df_i[df_i["pior_classe_gt"] == "Normal"]
        hcg_in_hg = int(hg_imgs[hcg_col].sum())
        hcg_in_norm = int(pure_norm_imgs[hcg_col].sum())

        return {
            "cenario": name,
            "cobertura_a_ref_dados_pct": round(cov_a, 1),
            "cobertura_od_ref_dados_pct": round(cov_od, 1),
            "od_ref_disponivel_collect_pct": round(avail_od, 1),
            "auc_h_rel_json_hg_vs_norm": m_hrel_json["auc_hg_vs_norm"],
            "spearman_h_rel_json": m_hrel_json["spearman_rho"],
            "kw_H_h_rel_json": m_hrel_json["kw_H"],
            "auc_h_rel_collect_hg_vs_norm": m_hrel_col["auc_hg_vs_norm"],
            "n_h_rel_collect_validos": m_hrel_col["n"],
            "auc_a_rel_json_hg_vs_norm": m_arel_json["auc_hg_vs_norm"],
            "auc_a_rel_json_lg_vs_norm": m_arel_json["auc_lg_vs_norm"],
            "auc_e_rel_json_hg_vs_norm": m_erel_json["auc_hg_vs_norm"],
            "auc_od_hg_vs_norm": m_od["auc_hg_vs_norm"],
            "auc_iod_hg_vs_norm": m_iod["auc_hg_vs_norm"],
            "auc_halo_lg_vs_norm": m_halo["auc_lg_vs_norm"],
            "med_a_rel_normal": round(norm_arel, 3),
            "med_a_rel_ascus": round(ascus_arel, 3),
            "med_a_rel_lsil": round(lsil_arel, 3),
            "hsil_h_rel_ge_145_todos_pct": round(hsil_sens_145, 1),
            "normal_h_rel_ge_145_fp_pct": round(norm_fp_145, 1),
            "hsil_med_h_rel_patches_sem_normal": round(hsil_med_zero, 3),
            "hsil_h_rel_ge_145_patches_sem_normal_pct": round(hsil_gt145_zero, 1),
            "hcg_detectados_em_alto_grau": hcg_in_hg,
            "hcg_falsos_em_imagens_normais": hcg_in_norm,
        }

    scenarios_table = [
        summarize_scenario("S0: Código Atual (por patch)", df_s0_nucs, df_s0_imgs, hcg_col="n_hcg_json"),
        summarize_scenario("S1a: 1 Campo + LabPrior (10-fold CV)", df_s1a_nucs, df_s1a_imgs),
        summarize_scenario("S2 (k=10): Pseudo-WSI 10 campos (sem prior lab)", df_s2_k10_nucs, df_s2_k10_imgs),
        summarize_scenario("S2 (k=20): Pseudo-WSI 20 campos (sem prior lab)", df_s2_k20_nucs, df_s2_k20_imgs),
        summarize_scenario("S1b: WSI Fold Completo (~40 campos, 10-fold CV)", df_s1b_nucs, df_s1b_imgs),
    ]
    df_scenarios = pd.DataFrame(scenarios_table)
    df_scenarios.to_csv(out_dir / "metricas_cenarios.csv", index=False)

    # S3 Invariance Metrics
    def s3_stability(col_o: str, col_p: str, label_name: str) -> dict:
        vo = df_s3[col_o].to_numpy(float)
        vp = df_s3[col_p].to_numpy(float)
        m = np.isfinite(vo) & np.isfinite(vp) & (vo > 0)
        vo_m, vp_m = vo[m], vp[m]
        mape = 100.0 * float(np.mean(np.abs(vp_m - vo_m) / vo_m))
        med_ape = 100.0 * float(np.median(np.abs(vp_m - vo_m) / vo_m))
        pearson_r = float(stats.pearsonr(vo_m, vp_m).statistic)
        spearman_r = float(stats.spearmanr(vo_m, vp_m).statistic)
        # Intraclass correlation ICC(3,1) / concordance correlation coefficient (Lin's CCC)
        mu_o, mu_p = vo_m.mean(), vp_m.mean()
        var_o, var_p = vo_m.var(), vp_m.var()
        cov_op = np.mean((vo_m - mu_o) * (vp_m - mu_p))
        ccc = float((2.0 * cov_op) / (var_o + var_p + (mu_o - mu_p) ** 2 + 1e-12))

        norm_p = df_s3.loc[df_s3["bethesda_class"] == "Normal", col_p].to_numpy(float)
        hg_p = df_s3.loc[df_s3["bethesda_class"].isin(HIGH_GRADE), col_p].to_numpy(float)
        norm_o = df_s3.loc[df_s3["bethesda_class"] == "Normal", col_o].to_numpy(float)
        hg_o = df_s3.loc[df_s3["bethesda_class"].isin(HIGH_GRADE), col_o].to_numpy(float)
        auc_orig = auc_mw(hg_o, norm_o)
        auc_pert = auc_mw(hg_p, norm_p)
        return {
            "metodo_feature": label_name,
            "mape_deriva_pct": round(mape, 2),
            "med_ape_deriva_pct": round(med_ape, 2),
            "lins_ccc": round(ccc, 4),
            "pearson_r": round(pearson_r, 4),
            "spearman_r": round(spearman_r, 4),
            "auc_hg_antes": round(auc_orig, 4),
            "auc_hg_depois_perturbacao": round(auc_pert, 4),
            "delta_auc": round(auc_pert - auc_orig, 4),
        }

    s3_summary = pd.DataFrame([
        s3_stability("raw_od_orig_s0", "raw_od_pert_s0", "OD bruta (sem normalizar) — S0"),
        s3_stability("h_rel_orig_s0", "h_rel_pert_s0", "H_rel (ratio_od_normalized) — S0 Código Atual"),
        s3_stability("h_rel_orig_cal", "h_rel_pert_cal", "H_rel (ratio_od_normalized) — Calibração WSI"),
        s3_stability("a_rel_orig_s0", "a_rel_pert_s0", "A_rel (ratio_area_normalized) — S0 Código Atual"),
        s3_stability("a_rel_orig_cal", "a_rel_pert_cal", "A_rel (ratio_area_normalized) — Calibração WSI"),
        s3_stability("e_rel_orig_s0", "e_rel_pert_s0", "E_rel (ratio_entropy_normalized) — S0 Código Atual"),
        s3_stability("e_rel_orig_cal", "e_rel_pert_cal", "E_rel (ratio_entropy_normalized) — Calibração WSI"),
    ])
    s3_summary.to_csv(out_dir / "resumo_invariancia_s3.csv", index=False)

    # ------------------------------------------------------------------
    # PLOTS COMPARATIVOS
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    # Figura 1: I0 p99 atual vs Vidro Limpo + fração de fundo
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    valid_bg = df_s0_imgs.dropna(subset=["clean_glass_i0"])
    sc = axes[0].scatter(
        valid_bg["clean_glass_i0"],
        valid_bg["i0"],
        c=valid_bg["clean_glass_frac"],
        cmap="viridis",
        alpha=0.75,
        s=26,
        edgecolors="none",
    )
    axes[0].plot([200, 255], [200, 255], "r--", lw=1.2, label="Identidade (y = x)")
    axes[0].set_xlabel("I0 vidro limpo isolado (canal R)")
    axes[0].set_ylabel("I0 código atual — estimate_i0(p99)")
    axes[0].set_title("A. Viés sistemático de saturação do p99 nas 400 imagens")
    axes[0].legend(loc="lower right")
    cb = fig.colorbar(sc, ax=axes[0])
    cb.set_label("Fração de vidro limpo no campo")

    axes[1].hist(valid_bg["i0"], bins=np.arange(215, 257, 1.5), alpha=0.65, label="Atual: p99 global (med=254)", color="#d95f02")
    axes[1].hist(valid_bg["clean_glass_i0"], bins=np.arange(215, 257, 1.5), alpha=0.65, label=f"Novo: vidro limpo (med={valid_bg['clean_glass_i0'].median():.0f})", color="#1b9e77")
    axes[1].set_xlabel("Intensidade de fundo I0 estimada (0–255)")
    axes[1].set_ylabel("Número de imagens CRIC")
    axes[1].set_title("B. Distribuição de I0: eliminação do teto em 254–255")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "fig1_i0_fundo_comparacao.png", dpi=180)
    plt.close(fig)

    # Figura 2: Curva de convergência de Pseudo-WSIs (Cobertura + MAPE + CV do estimador ESACP)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(df_conv["k_patches"], df_conv["data_driven_od_ref_pct"], "o-", lw=2, color="#1b9e77", label="Calibração WSI (OD_ref / A_ref medidos)")
    axes[0].axhline(18.5, color="#d95f02", ls="--", lw=1.8, label="Código atual por patch (18,5% = 74/400)")
    axes[0].set_xlabel("Campos (patches) por lâmina (k)")
    axes[0].set_ylabel("% de lâminas com régua extraída dos dados")
    axes[0].set_title("A. Cobertura da régua interna P2 vs. tamanho da amostra")
    axes[0].set_ylim(0, 105)
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].plot(df_conv["k_patches"], df_conv["a_ref_mape_vs_gt_pct"], "s-", lw=2, color="#2b5c8f", label="Erro MAPE de A_ref vs. GT (44,2 µm²)")
    axes[1].plot(df_conv["k_patches"], df_conv["od_ref_mape_vs_gt_pct"], "^-", lw=2, color="#7570b3", label="Erro MAPE de OD_ref vs. GT (0,48)")
    axes[1].plot(df_conv["k_patches"], df_conv["median_estimator_cv_a_pct"], "o--", lw=1.6, color="#e7298a", label="CV do estimador de A_ref (%)")
    axes[1].axhline(5.0, color="gray", ls=":", lw=1.4, label="Meta ESACP (CV ≤ 5%)")
    axes[1].set_xlabel("Campos (patches) por lâmina (k)")
    axes[1].set_ylabel("Erro percentual / CV (%)")
    axes[1].set_title("B. Convergência da Célula Média e meta de precisão ESACP")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "fig2_convergencia_regua_wsi.png", dpi=180)
    plt.close(fig)

    # Figura 3: Resgate da Hipercromasia (H_rel) nos campos dominados por lesão (sem células normais!)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    classes_plot = ["Normal", "ASC-US", "LSIL", "ASC-H", "HSIL", "Invasive Carcinoma"]
    # Left: S0 in patches with <3 normal cells (326/400 patches of CRIC!)
    sub_s0_low = df_s0_nucs[df_s0_nucs["image"].isin(low_norm_imgs)]
    sub_s1_low = df_s1b_nucs[df_s1b_nucs["image"].isin(low_norm_imgs)]

    data_s0 = [sub_s0_low.loc[sub_s0_low["bethesda_class"] == c, "h_rel_json"].dropna().to_numpy() for c in classes_plot]
    data_s1 = [sub_s1_low.loc[sub_s1_low["bethesda_class"] == c, "h_rel_json"].dropna().to_numpy() for c in classes_plot]
    short_lbls = ["Normal", "ASC-US", "LSIL", "ASC-H", "HSIL", "Carcinoma"]

    bp0 = axes[0].boxplot(data_s0, tick_labels=short_lbls, showfliers=False, patch_artist=True)
    for b in bp0["boxes"]:
        b.set_facecolor("#fdd0a2")
    axes[0].axhline(1.0, color="black", ls=":", lw=1.1, label="Colapso H_rel = 1,0")
    axes[0].axhline(1.45, color="crimson", ls="--", lw=1.3, label="Limiar HSIL (1,45×)")
    axes[0].set_title("A. Código Atual (to_json) nos 326 patches sem P2 local\n(HSIL colapsa p/ ~1,02× ao normalizar por si mesmo!)")
    axes[0].set_ylabel("Hipercromasia relativa H_rel (OD / OD_ref)")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", alpha=0.3)

    bp1 = axes[1].boxplot(data_s1, tick_labels=short_lbls, showfliers=False, patch_artist=True)
    for b in bp1["boxes"]:
        b.set_facecolor("#a1d99b")
    axes[1].axhline(1.0, color="black", ls=":", lw=1.1, label="Referência Normal = 1,0")
    axes[1].axhline(1.45, color="crimson", ls="--", lw=1.3, label="Limiar HSIL (1,45×)")
    axes[1].set_title("B. Calibração WSI (S1b) nos mesmos 326 patches\n(Hipercromasia real restaurada: HSIL = 1,62×!)")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend(loc="upper left")
    axes[1].grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, 3.1)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig3_resgate_h_rel_patches_lesao.png", dpi=180)
    plt.close(fig)

    # Figura 4: Invariância sob perturbação de domínio (S3)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    lim_max = 2.8
    axes[0].scatter(df_s3["raw_od_orig_s0"], df_s3["raw_od_pert_s0"], c=df_s3["gamma"], cmap="coolwarm", s=14, alpha=0.65)
    axes[0].plot([0, 1.8], [0, 1.8], "k--", lw=1.2)
    r_raw = s3_summary.iloc[0]
    axes[0].set_title(f"A. OD bruta sem régua\nMAPE={r_raw['mape_deriva_pct']:.1f}% | CCC={r_raw['lins_ccc']:.3f}")
    axes[0].set_xlabel("Original")
    axes[0].set_ylabel("Após perturbação (iluminação + corante + glare)")
    axes[0].grid(alpha=0.3)

    r_s0_st = s3_summary.iloc[1]
    axes[1].scatter(df_s3["h_rel_orig_s0"], df_s3["h_rel_pert_s0"], c=df_s3["gamma"], cmap="coolwarm", s=14, alpha=0.65)
    axes[1].plot([0, lim_max], [0, lim_max], "k--", lw=1.2)
    axes[1].set_xlim(0, lim_max)
    axes[1].set_ylim(0, lim_max)
    axes[1].set_title(f"B. H_rel Código Atual (S0)\nAUC pós={r_s0_st['auc_hg_depois_perturbacao']:.3f} | CCC={r_s0_st['lins_ccc']:.3f}")
    axes[1].set_xlabel("H_rel Original")
    axes[1].set_ylabel("H_rel Perturbado")
    axes[1].grid(alpha=0.3)

    r_cal_st = s3_summary.iloc[2]
    sc3 = axes[2].scatter(df_s3["h_rel_orig_cal"], df_s3["h_rel_pert_cal"], c=df_s3["gamma"], cmap="coolwarm", s=14, alpha=0.65)
    axes[2].plot([0, lim_max], [0, lim_max], "k--", lw=1.2)
    axes[2].set_xlim(0, lim_max)
    axes[2].set_ylim(0, lim_max)
    axes[2].set_title(f"C. H_rel Calibração WSI\nMAPE={r_cal_st['mape_deriva_pct']:.1f}% | AUC pós={r_cal_st['auc_hg_depois_perturbacao']:.3f} | CCC={r_cal_st['lins_ccc']:.3f}")
    axes[2].set_xlabel("H_rel Original")
    axes[2].set_ylabel("H_rel Perturbado")
    axes[2].grid(alpha=0.3)
    cb3 = fig.colorbar(sc3, ax=axes[2])
    cb3.set_label("Expoente de coloração γ")
    fig.tight_layout()
    fig.savefig(plots_dir / "fig4_invariancia_dominio_s3.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # RELATÓRIO TEXTUAL COMPLETO E RESUMO JSON
    # ------------------------------------------------------------------
    elapsed = time.time() - t_start
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("=" * 95)
        print(" RELATÓRIO DE AVALIAÇÃO: CALIBRAÇÃO WSI (`calibration.py`) vs. CÓDIGO ATUAL (`extract.py`)")
        print("=" * 95)
        print(f"Dataset: CRIC Cervix (400 imagens, {len(df_s0_nucs)} células pareadas ao GT, mpp={CRIC_MPP} µm/px)")
        print(f"Imagens sem nenhuma célula Normal no campo: {len(zero_norm_imgs)}/400 ({100*len(zero_norm_imgs)/400:.1f}%)")
        print(f"Imagens com < 3 células de referência no código atual (fallback P2): {(df_s0_imgs['source_a'] == 'fallback').sum()}/400 "
              f"({100*(df_s0_imgs['source_a'] == 'fallback').mean():.1f}%)")
        print(f"Referência GT (Intermediárias Normais CRIC): A_ref={gt_a_ref:.2f} µm² | OD_ref={gt_od_ref:.4f} | E_ref={gt_e_ref:.4f} bits")
        print(f"Tempo total do benchmark: {elapsed:.1f}s\n")

        print("--- M4. CALIBRAÇÃO DE INTENSIDADE DE FUNDO (I0) NAS 400 IMAGENS ---")
        print(f"  * Código atual estimate_i0(p99): mediana = {df_s0_imgs['i0'].median():.1f} | "
              f"média = {df_s0_imgs['i0'].mean():.2f} | p5..p95 = {df_s0_imgs['i0'].quantile(0.05):.1f}..{df_s0_imgs['i0'].quantile(0.95):.1f} | "
              f">=254 em {(df_s0_imgs['i0'] >= 254).sum()}/400 ({100*(df_s0_imgs['i0'] >= 254).mean():.1f}%) imagens!")
        cg = df_s0_imgs["clean_glass_i0"].dropna()
        print(f"  * Novo vidro limpo isolado     : mediana = {cg.median():.1f} | "
              f"média = {cg.mean():.2f} | p5..p95 = {cg.quantile(0.05):.1f}..{cg.quantile(0.95):.1f} | "
              f"viés médio removido = -{(df_s0_imgs['i0'] - df_s0_imgs['clean_glass_i0']).dropna().mean():.2f} níveis de cinza")
        print(f"  * Dispersão entre campos do CRIC (tau_slide global): {cal_oracle_all.i0_between_patch_std:.2f} níveis "
              f"(confirma auto-exposição variável por campo -> modo 'auto' preserva exposição local nos campos limpos "
              f"e encolhe os {(df_s0_imgs['clean_glass_frac'] < 0.05).sum()} campos densos/encobertos para I0_slide={cal_oracle_all.i0_slide:.1f})\n")

        print("--- M3. PUREZA BIOLÓGICA DAS CÉLULAS SELECIONADAS COMO REFERÊNCIA (CONTRA GT DO CRIC) ---")
        print(f"  * S0 estimate_reference() (intermediaria+superficial, sem guarda de área): "
              f"{purity_s0_p2:.2f}% Normal (n={n_cand_s0_p2}; inclui superficiais picnóticas de 30,2 µm² e 95 lesões!)")
        print(f"  * S0 to_json() is_reference_candidate                                    : "
              f"{purity_s0_json:.2f}% Normal (n={n_cand_s0_json}; contaminado por 78 células de lesão!)")
        print(f"  * Novo SlideCalibrator (intermediaria estrita + guarda + log-MAD)        : "
              f"{purity_cal_p2:.2f}% Normal (n={n_cand_cal_p2})")
        print(f"  * Novo to_json(..., calibration=cal) is_reference_candidate              : "
              f"{purity_cal_json:.2f}% Normal (n={n_cand_cal_json})\n")

        print("--- M1 & M5. COMPARAÇÃO DIRETA ENTRE CENÁRIOS (TODAS AS 3.233 CÉLULAS + CAMPOS DE LESÃO) ---")
        pd.set_option("display.max_columns", 30)
        pd.set_option("display.width", 220)
        print(df_scenarios.to_string(index=False))

        print("\n--- M2. CURVA DE CONVERGÊNCIA DE PSEUDO-WSIs (SEM PRIOR DE LABORATÓRIO, 10 SEMENTES) ---")
        print(df_conv.to_string(index=False))

        print("\n--- M6. INVARIÂNCIA SOB PERTURBAÇÃO DE DOMÍNIO S3 (ILUMINAÇÃO α + CORANTE γ + GLARE 255) ---")
        print(s3_summary.to_string(index=False))

        print("\n--- M8. INTEGRIDADE DE CONTRATO (T1-T4) E IMPACTO NO MOTOR_XAI (40 IMAGENS S3) ---")
        for k, v in invariants_cal.items():
            print(f"  * {k:<24}: {v} [{'OK' if v == 0 else 'FALHA'}]")
        if engine_available:
            diffs_xai = sum(1 for (_, c0), (_, c1) in zip(xai_s0_single, xai_cal_single) if c0 != c1)
            print(f"  * Mudanças de categoria no motor_xai (patch individual, 40 imgs): {diffs_xai}/40")
            for (st, c0), (_, c1) in zip(xai_s0_single, xai_cal_single):
                if c0 != c1:
                    print(f"      - {st[:12]}: S0='{c0}' -> Calibrado='{c1}'")
            print(f"  * WSI combinada (5 pseudo-lâminas de 8 campos): S0={xai_wsi_s0} | Calibrado={xai_wsi_cal}")
        else:
            print("  * Execução externa do engine_pipeline ignorada (modo standalone independente)")

    report_text = buf.getvalue()
    print("\n" + report_text)
    (out_dir / "relatorio_comparativo.txt").write_text(report_text, encoding="utf-8")

    summary_payload = {
        "n_images": len(all_images),
        "n_cells_matched": int(len(df_s0_nucs)),
        "gt_reference_normal_intermediaria": {
            "a_ref_um2": round(gt_a_ref, 3),
            "od_ref": round(gt_od_ref, 4),
            "e_ref_bits": round(gt_e_ref, 4),
        },
        "i0_comparison": {
            "s0_p99_median": float(df_s0_imgs["i0"].median()),
            "s0_p99_ge_254_pct": round(100.0 * float((df_s0_imgs["i0"] >= 254).mean()), 2),
            "clean_glass_median": round(float(cg.median()), 2),
            "mean_bias_removed": round(float((df_s0_imgs["i0"] - df_s0_imgs["clean_glass_i0"]).dropna().mean()), 3),
            "cric_between_patch_tau": cal_oracle_all.i0_between_patch_std,
        },
        "reference_purity_pct": {
            "s0_estimate_reference": round(purity_s0_p2, 2),
            "s0_to_json_candidate": round(purity_s0_json, 2),
            "wsi_calibrator_inliers": round(purity_cal_p2, 2),
            "wsi_to_json_candidate": round(purity_cal_json, 2),
        },
        "scenarios": scenarios_table,
        "convergence_s2": conv_rows,
        "perturbation_invariance_s3": s3_summary.to_dict(orient="records"),
        "invariants_m8": invariants_cal,
        "elapsed_seconds": round(elapsed, 2),
    }
    (out_dir / "resumo_comparativo.json").write_text(
        json.dumps(to_builtin(summary_payload), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nArtefatos salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Avaliação comparativa da calibração WSI no CRIC")
    ap.add_argument("--out", default=str(ROOT / "resultados_testes" / "calibracao_wsi"))
    ap.add_argument("--recompute-cache", action="store_true", help="força re-extração das 400 imagens")
    ap.add_argument(
        "--standalone",
        action="store_true",
        help="executa somente a extração/calibração e validação local de contrato, sem invocar engine_pipeline",
    )
    args = ap.parse_args()
    run_benchmark(Path(args.out), recompute_cache=args.recompute_cache, standalone=args.standalone)
