"""Gera relatório em PDF com gráficos intuitivos da comparação A/B de calibração."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "engine_pipeline" / "experiments" / "calibration_ab_results.csv"
OUT_DIR = ROOT / "relatorios" / "2026-12-04_comparacao-calibracao-motor-regras"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_PATH = OUT_DIR / "relatorio_calibracao.pdf"


def main():
    df = pd.read_csv(CSV_PATH)

    scenarios = ["CRIC 1.0x\n(Original)", "Cross-Lab 0.55x\n(Menor / Mais Clara)", "Cross-Lab 1.80x\n(Maior / Mais Escura)"]
    modes = ["no_cal", "internal_cal", "wsi_cal"]
    mode_labels = {
        "no_cal": "Sem Calibração (Ref. Fixa)",
        "internal_cal": "Calibração Interna (Estágio 1)",
        "wsi_cal": "Calibração WSI (external_wsi)",
    }
    colors = {"no_cal": "#d9534f", "internal_cal": "#f0ad4e", "wsi_cal": "#2e7d32"}

    def get_vals(col):
        # Ordem no CSV: 3 linhas CRIC 1.0x, 3 linhas 0.55x, 3 linhas 1.80x
        out = {m: [] for m in modes}
        for idx, m in enumerate(modes):
            out[m] = [
                df.iloc[idx][col],
                df.iloc[3 + idx][col],
                df.iloc[6 + idx][col],
            ]
        return out

    with PdfPages(PDF_PATH) as pdf:
        # --- PÁGINA 1: RESUMO EXECUTIVO E TABELA ---
        fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.05, 0.05, 0.90, 0.90])
        ax.axis("off")

        ax.text(0.0, 0.95, "Relatório Comparativo A/B: Motor de Regras com vs. sem Calibração",
                fontsize=18, fontweight="bold", color="#1a237e")
        ax.text(0.0, 0.90, "Projeto motor_xai | Coorte CRIC (400 lâminas, 3.224 células) + Simulação Cross-Lab | Data: 2026-12-04",
                fontsize=10, color="#555555")

        resumo = (
            "RESUMO EXECUTIVO — O MÓDULO DE CALIBRAÇÃO MELHORA OU PIORA OS RESULTADOS?\n\n"
            "• Na coorte original (CRIC 1.0x): A Calibração Interna (Estágio 1) melhora levemente os resultados\n"
            "  (Acurácia: 68,75% -> 69,25% [+0,50 pp]; QWK: 0,7945 -> 0,7988 [+0,0043]), sem perdas.\n"
            "• Em cenários Cross-Lab (mudança de escala/coloração 0.55x e 1.80x): Sem calibração WSI, o motor\n"
            "  sofre queda severa (Acurácia cai para 62,25%–66,00%; QWK cai até 0,7455). Com a Calibração WSI\n"
            "  (external_wsi), o motor mantém invariância exata (69,25% de Acurácia e QWK 0,8234 em ambos os casos)."
        )
        ax.text(0.0, 0.83, resumo, fontsize=10.5, va="top", linespacing=1.45,
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#e8eaf6", edgecolor="#3f51b5", linewidth=1.2))

        # Tabela
        cols = ["Cenário", "Modo de Calibração", "Acurácia", "Bal. Acc", "Macro-F1", "QWK", "Sens >=ASC-H (FN)"]
        table_data = []
        for _, r in df.iterrows():
            scen_short = r["scenario"].split("|")[0].strip()
            mode_short = mode_labels[r["mode"]]
            table_data.append([
                scen_short,
                mode_short,
                f"{r['acc']:.2f}%",
                f"{r['bacc']:.2f}%",
                f"{r['macro_f1']:.2f}%",
                f"{r['qwk']:.4f}",
                f"{r['sens_high']:.2f}% ({int(r['fn_high'])})",
            ])

        tbl = ax.table(cellText=table_data, colLabels=cols, loc="center", cellLoc="center",
                       bbox=[0.0, 0.08, 1.0, 0.48])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        for (row, col), cell in tbl.get_celld().items():
            if row == 0:
                cell.set_facecolor("#1a237e")
                cell.set_text_props(color="white", fontweight="bold")
            elif row % 3 == 0:
                cell.set_facecolor("#e8f5e9")  # destaca wsi_cal
            else:
                cell.set_facecolor("#fafafa" if row % 2 == 1 else "#ffffff")
            cell.set_edgecolor("#cccccc")

        ax.text(0.0, 0.02, "Veredito Científico (Revisor de Pesquisa): APROVADO | Fonte: engine_pipeline/experiments/calibration_ab_results.csv",
                fontsize=8.5, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)

        # --- PÁGINA 2: GRÁFICOS DE ACURÁCIA E QWK ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.69, 6.5))
        fig.patch.set_facecolor("white")
        fig.suptitle("Impacto da Calibração na Acurácia e Concordância Ordinal (QWK)",
                     fontsize=15, fontweight="bold", color="#1a237e", y=0.97)

        x = np.arange(len(scenarios))
        width = 0.25

        acc_vals = get_vals("acc")
        qwk_vals = get_vals("qwk")

        for i, m in enumerate(modes):
            b1 = ax1.bar(x + (i - 1) * width, acc_vals[m], width, label=mode_labels[m], color=colors[m], alpha=0.9)
            for bar in b1:
                h = bar.get_height()
                ax1.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

            b2 = ax2.bar(x + (i - 1) * width, qwk_vals[m], width, label=mode_labels[m], color=colors[m], alpha=0.9)
            for bar in b2:
                h = bar.get_height()
                ax2.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax1.set_title("Acurácia Global por Lâmina (%)", fontsize=12, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(scenarios, fontsize=9.5)
        ax1.set_ylim(50, 76)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.set_ylabel("Acurácia (%)")

        ax2.set_title("Kappa Quadrático Ponderado (QWK)", fontsize=12, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(scenarios, fontsize=9.5)
        ax2.set_ylim(0.68, 0.88)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.set_ylabel("QWK")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.02))
        plt.tight_layout(rect=[0.02, 0.08, 0.98, 0.92])
        pdf.savefig(fig)
        plt.close(fig)

        # --- PÁGINA 3: MACRO-F1, SENSIBILIDADE ALTO GRAU E INTERPRETAÇÃO ---
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.8], hspace=0.35, wspace=0.22,
                              left=0.07, right=0.95, top=0.90, bottom=0.06)
        fig.suptitle("Equilíbrio entre Classes (Macro-F1), Sensibilidade Alto Grau e Interpretação",
                     fontsize=15, fontweight="bold", color="#1a237e", y=0.96)

        ax3 = fig.add_subplot(gs[0, 0])
        ax4 = fig.add_subplot(gs[0, 1])
        ax_txt = fig.add_subplot(gs[1, :])
        ax_txt.axis("off")

        mf1_vals = get_vals("macro_f1")
        sens_vals = get_vals("sens_high")

        for i, m in enumerate(modes):
            b3 = ax3.bar(x + (i - 1) * width, mf1_vals[m], width, label=mode_labels[m], color=colors[m], alpha=0.9)
            for bar in b3:
                h = bar.get_height()
                ax3.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

            b4 = ax4.bar(x + (i - 1) * width, sens_vals[m], width, label=mode_labels[m], color=colors[m], alpha=0.9)
            for bar in b4:
                h = bar.get_height()
                ax4.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax3.set_title("Macro-F1 (%)", fontsize=12, fontweight="bold")
        ax3.set_xticks(x)
        ax3.set_xticklabels(scenarios, fontsize=9)
        ax3.set_ylim(42, 63)
        ax3.grid(axis="y", linestyle="--", alpha=0.4)

        ax4.set_title("Sensibilidade Alto Grau (>= ASC-H) (%)", fontsize=12, fontweight="bold")
        ax4.set_xticks(x)
        ax4.set_xticklabels(scenarios, fontsize=9)
        ax4.set_ylim(85, 98)
        ax4.grid(axis="y", linestyle="--", alpha=0.4)

        interp = (
            "INTERPRETAÇÃO E RESSALVAS METODOLÓGICAS:\n"
            "1. Ganho na mesma coorte (CRIC 1.0x): A calibração interna automática (Estágio 1) eleva ligeiramente a acurácia (+0,50 pp) e o QWK (+0,0043).\n"
            "2. Proteção Cross-Lab: Quando há mudança de escala/coloração (0.55x ou 1.80x), o motor sem calibração WSI degrada até -6,50 pp em acurácia.\n"
            "   A calibração WSI (external_wsi) mantém invariância exata (69,25% Acc, QWK 0,8234) independentemente do fator de escala.\n"
            "3. Ressalvas: (a) Os cenários 0.55x e 1.80x são simulações multiplicativas sobre o CRIC; (b) Os inputs foram reconstruídos do CSV;\n"
            "   (c) Em cross-lab, Sens>=ASC-H ficou em 90,67% (FN=7) vs 94,67% (FN=4) no CRIC 1.0x."
        )
        ax_txt.text(0.0, 0.95, interp, fontsize=9.8, va="top", linespacing=1.45,
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="#fffde7", edgecolor="#fbc02d", linewidth=1.2))

        pdf.savefig(fig)
        plt.close(fig)

    print(f"PDF gerado com sucesso: {PDF_PATH}")


if __name__ == "__main__":
    main()
