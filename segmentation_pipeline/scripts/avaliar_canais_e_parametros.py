"""
Avalia empiricamente no subconjunto estratificado do CRIC (40 imagens, 1.136 células):
  1. Canal de intensidade para OD, IOD, CV_OD, Entropia e Halo:
     "red" (canal 0, padrão atual) vs "green" (canal 1) vs "blue" (canal 2) vs "gray" (luminância BT.601).
  2. Método de entropia da cromatina (M4): "histogram" vs "glcm".
  3. Raio de dilatação do halo perinuclear (D7): 1 a 5 µm.

Uso:
    python scripts/avaliar_canais_e_parametros.py [--mpp 0.228] [--out arquivo.txt]
"""
from contextlib import redirect_stdout
from pathlib import Path
import argparse
import io
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extract import Patch
from scripts.cric_io import (
    CLASS_ORDER,
    CRIC_DIR,
    CRIC_MPP,
    HIGH_GRADE,
    SEVERITY,
    load_cric_polygons,
    select_stratified_images,
    write_yolo_label_file,
)


def compute_metrics(df: pd.DataFrame, col: str):
    sub = df[[col, "bethesda_class"]].dropna()
    groups = [g[col].values for _, g in sub.groupby("bethesda_class") if len(g) > 0]
    kw_h, kw_p = stats.kruskal(*groups)
    sev = sub["bethesda_class"].map(SEVERITY).values
    rho, _ = stats.spearmanr(sev, sub[col].values)

    norm = sub[sub["bethesda_class"] == "Normal"][col].values
    hg = sub[sub["bethesda_class"].isin(HIGH_GRADE)][col].values
    u_stat, _ = stats.mannwhitneyu(hg, norm, alternative="two-sided")
    auc_hg = u_stat / (len(hg) * len(norm))

    lsil = sub[sub["bethesda_class"] == "LSIL"][col].values
    u_lsil, _ = stats.mannwhitneyu(lsil, norm, alternative="two-sided")
    auc_lsil = u_lsil / (len(lsil) * len(norm))

    meds = sub.groupby("bethesda_class")[col].median().reindex(CLASS_ORDER)
    return {
        "kw_H": round(float(kw_h), 1),
        "spearman_rho": round(float(rho), 3),
        "auc_HG_vs_Normal": round(float(auc_hg), 3),
        "auc_LSIL_vs_Normal": round(float(auc_lsil), 3),
        "med_Normal": round(float(meds["Normal"]), 4),
        "med_LSIL": round(float(meds["LSIL"]), 4),
        "med_HSIL": round(float(meds["HSIL"]), 4),
    }


def run_evaluation(mpp=CRIC_MPP):
    cyto_df, nuc_df = load_cric_polygons()
    selected = select_stratified_images(cyto_df, target_total=40)
    cyto_sub = cyto_df[cyto_df["image_filename"].isin(selected)]
    nuc_sub = nuc_df[nuc_df["image_filename"].isin(selected)]

    channels = ["red", "green", "blue", "gray"]
    radii_um = [1, 2, 3, 4, 5]
    radii = {u: max(1, int(round(u / mpp))) for u in radii_um}  # µm -> px
    print(f"mpp={mpp} µm/px; raios do halo (µm -> px): {radii}")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, fname in enumerate(selected, 1):
            stem = Path(fname).stem
            img_path = CRIC_DIR / fname
            lbl_path = tmp_dir / f"{stem}.txt"
            with Image.open(img_path) as im:
                w, h = im.size
            gt_nuc, _ = write_yolo_label_file(
                lbl_path,
                cyto_sub[cyto_sub["image_filename"] == fname],
                nuc_sub[nuc_sub["image_filename"] == fname],
                w,
                h,
            )

            # Carrega um Patch por canal
            patches = {
                ch: Patch(
                    img_path,
                    lbl_path,
                    (0, 0),
                    mpp=mpp,
                    confidence=1.0,
                    quality_checks=False,
                    intensity_channel=ch,
                    warn_no_mpp=False,
                )
                for ch in channels
            }
            i0_map = {ch: patches[ch].estimate_i0() for ch in channels}
            built = {ch: patches[ch].build_cells() for ch in channels}

            # Usa a estrutura de células do canal "red" para casar com o GT
            all_cels = {
                ch: list(built[ch][0]) + ([built[ch][1]] if built[ch][1] else [])
                for ch in channels
            }

            for cel_idx, cel_r in enumerate(all_cels["red"]):
                for n_idx, poly in enumerate(cel_r.nuc_polygons):
                    cx, cy = poly.mean(axis=0)
                    dists = np.hypot(gt_nuc["gt_nx"] - cx, gt_nuc["gt_ny"] - cy)
                    best = dists.idxmin()
                    if dists.loc[best] > 5.0:
                        continue
                    b_cls = gt_nuc.loc[best, "bethesda_system"]
                    rec = {"image": fname, "bethesda_class": b_cls}

                    for ch in channels:
                        cel_ch = all_cels[ch][cel_idx]
                        i0 = i0_map[ch]
                        rec[f"od_{ch}"] = cel_ch.optical_density(i0, n_idx)
                        rec[f"iod_{ch}"] = cel_ch.optical_mass_proxy(i0, n_idx)
                        rec[f"cv_od_{ch}"] = cel_ch.cv_od(i0, n_idx)
                        rec[f"ent_hist_{ch}"] = cel_ch.chromatin_entropy(n_idx, method="histogram")
                        if ch in ("red", "gray"):
                            rec[f"ent_glcm_{ch}"] = cel_ch.chromatin_entropy(n_idx, method="glcm")
                        if ch == "red":
                            for u, r_px in radii.items():
                                rec[f"halo_r{u}um"] = cel_ch.perinuclear_halo(i0, n_idx, radius_px=r_px)
                        elif ch == "gray":
                            rec["halo_gray_r1um"] = cel_ch.perinuclear_halo(i0, n_idx, radius_px=radii[1])
                            rec["halo_gray_r3um"] = cel_ch.perinuclear_halo(i0, n_idx, radius_px=radii[3])
                    rows.append(rec)

    df = pd.DataFrame(rows)
    print(f"\nTotal de núcleos avaliados: {len(df)}\n")

    print("=== 1. COMPARAÇÃO DE CANAIS: Densidade Óptica (OD) ===")
    od_tbl = pd.DataFrame({ch: compute_metrics(df, f"od_{ch}") for ch in channels}).T
    print(od_tbl.to_string())

    print("\n=== 2. COMPARAÇÃO DE CANAIS: Massa Óptica Integrada (IOD) ===")
    iod_tbl = pd.DataFrame({ch: compute_metrics(df, f"iod_{ch}") for ch in channels}).T
    print(iod_tbl.to_string())

    print("\n=== 3. COMPARAÇÃO DE CANAIS E MÉTODOS: Entropia da Cromatina (M4) ===")
    ent_cols = [f"ent_hist_{ch}" for ch in channels] + ["ent_glcm_red", "ent_glcm_gray"]
    ent_tbl = pd.DataFrame({c: compute_metrics(df, c) for c in ent_cols}).T
    print(ent_tbl.to_string())

    print("\n=== 4. RAIO DO HALO PERINUCLEAR (D7): 1..5 µm (canal red e gray) ===")
    halo_cols = [f"halo_r{u}um" for u in radii_um] + ["halo_gray_r1um", "halo_gray_r3um"]
    halo_tbl = pd.DataFrame({c: compute_metrics(df, c) for c in halo_cols}).T
    print(halo_tbl.to_string())

    # Proporção de células com halo < 0.90 por classe e raio
    print("\n=== 5. % DE CÉLULAS COM HALO < 0.90 (limiar de coilocitose) POR RAIO ===")
    pct_rows = {}
    for c in CLASS_ORDER:
        g = df[df["bethesda_class"] == c]
        pct_rows[c] = {col: round(100.0 * (g[col] < 0.90).mean(), 1) for col in halo_cols}
    print(pd.DataFrame(pct_rows).T.to_string())


def main(mpp=CRIC_MPP, out_path=None):
    if out_path is None:
        run_evaluation(mpp)
        return
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_evaluation(mpp)
    text = buf.getvalue()
    print(text, end="")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"\nResultado salvo em UTF-8: {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mpp", type=float, default=CRIC_MPP, help="µm/pixel (padrão CRIC UFOP: 0.228)")
    ap.add_argument("--out", default=None, help="opcional: salvar saída em arquivo UTF-8")
    args = ap.parse_args()
    main(args.mpp, args.out)
