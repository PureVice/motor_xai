"""
Gera boxplots por classe Bethesda (um gráfico por feature) a partir do `nucleos.csv` do teste.

Uso:
    python scripts/generate_boxplots.py                                           # teste completo calibrado
    python scripts/generate_boxplots.py --run resultados_testes/sanidade_40_mpp0228
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = ROOT / "resultados_testes" / "completo_mpp0228"
CLASS_ORDER = ["Normal", "ASC-US", "LSIL", "ASC-H", "HSIL", "Invasive Carcinoma"]
COLORS = ["#4daf4a", "#a6d96a", "#fdae61", "#f46d43", "#d73027", "#7f0000"]


def get_features(area_unit="px²"):
    # (coluna, título, unidade/rótulo, escala log?)
    return [
        ("nc_ratio", "Razão N/C (D2)", "razão", False),
        ("nuc_area", f"Área nuclear ({area_unit})", area_unit, False),
        ("cel_area", f"Área celular / citoplasma ({area_unit})", area_unit, True),
        ("od", "Densidade óptica média (hipercromasia)", "OD", False),
        ("iod", "Massa óptica integrada (IOD)", f"OD·{area_unit}", False),
        ("cv_od", "CV da densidade óptica", "CV", False),
        ("entropy", "Entropia da cromatina (M4)", "bits", False),
        ("nuc_irregularity", "Irregularidade nuclear (D4)", "índice", False),
        ("nuc_circularity", "Circularidade nuclear", "índice", False),
        ("halo", "Halo perinuclear (D7)", "razão", False),
    ]


def boxplot(ax, df, col, title, unit, log):
    data = [df.loc[df["bethesda_class"] == c, col].dropna() for c in CLASS_ORDER]
    bp = ax.boxplot(data, patch_artist=True, showfliers=True, widths=0.6,
                    medianprops=dict(color="black", linewidth=1.8),
                    flierprops=dict(marker="o", markersize=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax.set_xticks(range(1, len(CLASS_ORDER) + 1))
    ax.set_xticklabels([f"{c}\n(n={len(d)})" for c, d in zip(CLASS_ORDER, data)], fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(unit + (" (escala log)" if log else ""))
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)


def main(run_dir):
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "nucleos.csv")
    area_unit = "px²"
    resumo_path = run_dir / "resumo.json"
    if resumo_path.exists():
        resumo = json.loads(resumo_path.read_text(encoding="utf-8"))
        if resumo.get("mpp", 0):
            area_unit = "µm²"
    features = get_features(area_unit)
    out = run_dir / "plots"
    out.mkdir(exist_ok=True)

    for col, title, unit, log in features:
        fig, ax = plt.subplots(figsize=(8, 5))
        boxplot(ax, df, col, title, unit, log)
        fig.tight_layout()
        fig.savefig(out / f"boxplot_{col}.png", dpi=150)
        plt.close(fig)

    # painel com todas as features
    fig, axes = plt.subplots(2, 5, figsize=(26, 10))
    for ax, (col, title, unit, log) in zip(axes.ravel(), features):
        boxplot(ax, df, col, title, unit, log)
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(out / "boxplots_painel.png", dpi=130)
    plt.close(fig)
    print(f"Boxplots salvos em: {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(DEFAULT_RUN_DIR))
    main(ap.parse_args().run)

