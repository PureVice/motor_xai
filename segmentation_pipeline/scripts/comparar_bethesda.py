"""
Compara as medianas/médias por classe (`nucleos.csv` do teste completo no CRIC) com as referências
do Sistema Bethesda documentadas em `docs/arquitetura-e-funcionamento.md`.

Uso:
    python scripts/comparar_bethesda.py [--run resultados_testes/completo_mpp0228] [--out arquivo.txt]
    python scripts/comparar_bethesda.py --run resultados_testes/completo
"""
from contextlib import redirect_stdout
from pathlib import Path
import argparse
import io
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = ROOT / "resultados_testes" / "completo_mpp0228"
ORDER = ["Normal", "ASC-US", "LSIL", "ASC-H", "HSIL", "Invasive Carcinoma"]


def pct(mask):
    return 100 * mask.mean()


def run_report(run):
    run_path = Path(run)
    d = pd.read_csv(run_path / "nucleos.csv")
    d["flags"] = d["flags"].fillna("")

    resumo_path = run_path / "resumo.json"
    mpp_run = 0.0
    if resumo_path.exists():
        resumo = json.loads(resumo_path.read_text(encoding="utf-8"))
        mpp_run = float(resumo.get("mpp", 0.0) or 0.0)

    normal = d[d.bethesda_class == "Normal"]
    ref_df = normal[normal.maturity == "intermediaria"]
    a_ref, od_ref, e_ref = ref_df.nuc_area.median(), ref_df.od.median(), ref_df.entropy.median()
    a_ref_all = normal.nuc_area.median()

    if mpp_run > 0:
        # nuc_area e cel_area já estão em µm²
        mpp = mpp_run
        a_ref_px = a_ref / (mpp ** 2)
        a_ref_all_px = a_ref_all / (mpp ** 2)
        mpp_imp = np.sqrt(35.0 / a_ref_px)
        print(f"Calibração explícita do run: mpp={mpp:.4f} µm/px (mpp²={mpp**2:.6f} µm²/px²)")
        print(
            f"REF intermediárias normais (n={len(ref_df)}): A_ref={a_ref:.2f} µm² ({a_ref_px:.1f} px²)  "
            f"OD_ref={od_ref:.3f}  E_ref={e_ref:.3f}"
        )
        print(
            f"A_ref (todas as Normal)={a_ref_all:.2f} µm² ({a_ref_all_px:.1f} px²) | "
            f"Fallback Bethesda=35.00 µm² | mpp implícito p/ 35 µm²={mpp_imp:.4f} µm/px\n"
        )
        d["cel_um2"] = d.cel_area
        d["nuc_um2"] = d.nuc_area
    else:
        mpp = np.sqrt(35.0 / a_ref)
        print(
            f"REF intermediárias normais (n={len(ref_df)}): A_ref={a_ref:.1f} px²  OD_ref={od_ref:.3f}  E_ref={e_ref:.3f}"
        )
        print(f"A_ref (todas as Normal)={a_ref_all:.1f} px² | mpp implícito (35 µm²/A_ref)={mpp:.4f} µm/px\n")
        d["cel_um2"] = d.cel_area * mpp ** 2
        d["nuc_um2"] = d.nuc_area * mpp ** 2

    d["a_rel"] = d.nuc_area / a_ref
    d["a_rel_all"] = d.nuc_area / a_ref_all
    d["a_rel_35"] = d["nuc_um2"] / 35.0
    d["od_rel"] = d.od / od_ref
    d["e_rel"] = d.entropy / e_ref

    cols = [
        "nc_ratio",
        "a_rel",
        "a_rel_all",
        "a_rel_35",
        "od_rel",
        "e_rel",
        "nuc_solidity",
        "nuc_irregularity",
        "nuc_circularity",
        "nuc_um2",
        "cel_um2",
    ]
    print("== MEDIANA por classe ==")
    print(d.groupby("bethesda_class")[cols].median().reindex(ORDER).round(3).to_string())
    print("\n== MÉDIA por classe ==")
    print(d.groupby("bethesda_class")[cols].mean().reindex(ORDER).round(3).to_string())

    print("\n== Normal: N/C mediana por maturidade (ref.: sup 0.02-0.03; int 0.03-0.05; parab ~0.20) ==")
    print(
        normal.groupby("maturity")[["nc_ratio", "nuc_area", "cel_area"]]
        .agg(["median", "mean", "count"])
        .round(4)
        .to_string()
    )
    n2 = d[d.bethesda_class == "Normal"].copy()
    label_mpp = f"mpp={mpp:.3f}" if mpp_run > 0 else f"mpp implícito={mpp:.3f}"
    print(f"\nÁrea celular e nuclear (µm², {label_mpp}) por maturidade nas Normal:")
    print(n2.groupby("maturity")[["nuc_um2", "cel_um2"]].median().round(1).to_string())

    print("\n== % de células que atendem a cada limiar de referência (por classe) ==")
    rows = {}
    for c in ORDER:
        g = d[d.bethesda_class == c]
        rows[c] = {
            "n": len(g),
            "nc 0.15-0.40 (ASC-US)": pct(g.nc_ratio.between(0.15, 0.40)),
            "nc>=0.50 (HG min)": pct(g.nc_ratio >= 0.50),
            "nc>=0.65 (HG marcada)": pct(g.nc_ratio >= 0.65),
            "a_rel 2.5-3.0 (int)": pct(g.a_rel.between(2.5, 3.0)),
            "a_rel>3.0 (int)": pct(g.a_rel > 3.0),
            "a_rel_35 2.5-3.0": pct(g.a_rel_35.between(2.5, 3.0)),
            "a_rel_35>3.0": pct(g.a_rel_35 > 3.0),
            "od_rel>=1.15": pct(g.od_rel >= 1.15),
            "od_rel>=1.30": pct(g.od_rel >= 1.30),
            "od_rel>=1.45": pct(g.od_rel >= 1.45),
            "e_rel>=1.15": pct(g.e_rel >= 1.15),
            "solidez<=0.88": pct(g.nuc_solidity <= 0.88),
            "irreg>=0.12": pct(g.nuc_irregularity >= 0.12),
            "circ<=0.82": pct(g.nuc_circularity <= 0.82),
        }
    print(pd.DataFrame(rows).T.round(1).to_string())

    print("\n== Regra 'HG isolada': nc>=0.50 & (irreg>=0.12 ou solidez<=0.88) ==")
    hg_rule = (d.nc_ratio >= 0.50) & ((d.nuc_irregularity >= 0.12) | (d.nuc_solidity <= 0.88))
    print(d.assign(r=hg_rule).groupby("bethesda_class")["r"].mean().reindex(ORDER).mul(100).round(1).to_string())

    hg = d.bethesda_class.isin(["ASC-H", "HSIL", "Invasive Carcinoma"])
    for thr in (0.50, 0.65):
        pred = d.nc_ratio >= thr
        valid = d.nc_ratio.notna()
        sens = pred[hg & valid].mean() * 100
        spec = (~pred)[(d.bethesda_class == "Normal") & valid].mean() * 100
        print(f"nc>={thr}: sensibilidade (ASC-H/HSIL/Ca)={sens:.1f}%  especificidade (Normal)={spec:.1f}%")


def main(run, out_path=None):
    if out_path is None:
        run_report(run)
        return
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_report(run)
    text = buf.getvalue()
    print(text, end="")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"\nRelatório salvo em UTF-8: {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--out", default=None, help="opcional: salvar saída em arquivo UTF-8")
    args = ap.parse_args()
    main(args.run, args.out)
