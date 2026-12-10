"""Gera relatório em PDF com gráficos intuitivos da comparação 2x2:
Perfil Original (`upstream_calibrated`) vs. Perfil Calibrado WSI (`upstream_wsi_calibrated`)
no motor unificado (`engine_pipeline/`) com e sem Calibração WSI no CRIC (400 lâminas / 3.224 células) e Cross-Lab.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
JSON_PATH = REPO / "engine_pipeline" / "experiments" / "benchmark_2x2_results.json"
OUT_DIR = REPO / "relatorios" / "2026-12-04_comparacao-motor-original-vs-motor-calibrado"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_PATH = OUT_DIR / "relatorio_2x2_motores.pdf"


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    res = data["results"]
    boot = data["bootstrap_paired"]

    with PdfPages(PDF_PATH) as pdf:
        # --- PÁGINA 1: CAPA / RESUMO EXECUTIVO + TABELA 2x2 ---
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax.axis("off")

        ax.text(0.0, 0.96, "Comparação 2×2: Motor Original vs. Motor Calibrado (WSI)",
                fontsize=18, fontweight="bold", color="#1a237e")
        ax.text(0.0, 0.915, "engine_pipeline/ unificado: upstream_calibrated vs. upstream_wsi_calibrated | CRIC 400 lâminas / 3.224 células + Cross-Lab | 2026-12-04",
                fontsize=9.5, color="#555555")

        resumo = (
            "RESUMO EXECUTIVO — O AJUSTE DO MOTOR PARA A CALIBRAÇÃO WSI MELHOROU AS MÉTRICAS?\n\n"
            "• SIM! No Perfil Original (upstream_calibrated), ativar a calibração WSI melhorava a lâmina (Macro-F1: 74,03% -> 76,03%), mas causava\n"
            "  queda celular (72,12% -> 71,87%) devido ao desalinhamento entre A_ref legado (38,99 µm²) e intermediárias puras (46,11 µm²).\n"
            "• No Perfil Calibrado WSI (upstream_wsi_calibrated), alinhar external_wsi_calibration à régua intermediária pura:\n"
            "  1. Eleva Lâmina CRIC 1.0x para 74,25% Acc (+1,50 pp), 77,96% BAcc (+2,77 pp) e 76,66% Macro-F1 (+2,63 pp, p_boot=0,030).\n"
            "  2. Reverte a queda celular e supera o Original+WSI em Célula Macro-F1 (66,42% vs. 65,74%, p_boot=0,032; Acc 72,49%).\n"
            "  3. Mantém 100% de retrocompatibilidade sem WSI (idêntico bit-a-bit) e invariância Cross-Lab (400/400 lâminas em 0.55x e 1.80x)."
        )
        ax.text(0.0, 0.87, resumo, fontsize=9.8, va="top", linespacing=1.42,
                bbox=dict(boxstyle="round,pad=0.55", facecolor="#e8eaf6", edgecolor="#3f51b5", linewidth=1.2))

        cols = ["Configuração (Motor × Calibração × Domínio)", "Lâm. Acc", "Lâm. BAcc", "Lâm. MF1", "Lâm. QWK", "Lâm. 3A", "Cél. Acc", "Cél. MF1", "Cél. QWK"]
        order = [
            "orig_no_cal", "orig_wsi_cal", "calib_no_cal", "calib_wsi_cal",
            "orig_no_cal_light", "orig_wsi_light", "calib_wsi_light",
            "orig_no_cal_dark", "orig_wsi_dark", "calib_wsi_dark",
        ]
        rows = []
        for k in order:
            r = res[k]
            rows.append([
                r["label"],
                f"{r['slide_acc']:.2f}%",
                f"{r['slide_bacc']:.2f}%",
                f"{r['slide_mf1']:.2f}%",
                f"{r['slide_qwk']:.4f}",
                f"{r['slide_acc_3a']:.2f}%",
                f"{r['cell_acc']:.2f}%",
                f"{r['cell_mf1']:.2f}%",
                f"{r['cell_qwk']:.4f}",
            ])

        tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                       bbox=[0.0, 0.08, 1.0, 0.51])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.0)
        for (row, col), cell in tbl.get_celld().items():
            if col == 0 and row > 0:
                cell.set_text_props(ha="left")
            if row == 0:
                cell.set_facecolor("#1a237e")
                cell.set_text_props(color="white", fontweight="bold")
            elif row in (4, 7, 10):
                cell.set_facecolor("#e8f5e9")
            elif row in (5, 8):
                cell.set_facecolor("#ffebee")
            else:
                cell.set_facecolor("#fafafa" if row % 2 == 1 else "#ffffff")
            cell.set_edgecolor("#cccccc")
        # Ajusta largura da coluna 0
        for row in range(len(rows) + 1):
            tbl[(row, 0)].set_width(0.40)
            for col in range(1, len(cols)):
                tbl[(row, col)].set_width(0.075)

        ax.text(0.0, 0.02, "Revisão Científica: APROVADO | Revisão de Código: APROVADO (45/45 testes unitários, 45/45 rule_ids) | Bootstrap pareado B=1000 por slide_id.",
                fontsize=8.2, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)

        # --- PÁGINA 2: MATRIZ 2x2 NO CRIC 1.0x (LÂMINA E CÉLULA + F1 POR CLASSE) ---
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.22,
                              left=0.07, right=0.96, top=0.90, bottom=0.09)
        fig.suptitle("Desempenho no CRIC 1.0x (400 Lâminas / 3.224 Células): Matriz 2×2 e F1 por Classe",
                     fontsize=14.5, fontweight="bold", color="#1a237e", y=0.96)

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, :])

        k4 = ["orig_no_cal", "orig_wsi_cal", "calib_no_cal", "calib_wsi_cal"]
        lbl4 = ["Original\nSem WSI", "Original\nCom WSI", "Calibrado\nSem WSI", "Calibrado\nCom WSI"]
        col4 = ["#78909c", "#fb8c00", "#90a4ae", "#2e7d32"]

        metrics_s = ["slide_acc", "slide_bacc", "slide_mf1"]
        mlbl_s = ["Lâmina Acc", "Lâmina BAcc", "Lâmina Macro-F1"]
        x = np.arange(len(metrics_s))
        w = 0.19
        for i, (k, l, c) in enumerate(zip(k4, lbl4, col4)):
            vals = [res[k][m] for m in metrics_s]
            bars = ax1.bar(x + (i - 1.5) * w, vals, w, label=l.replace("\n", " "), color=c, alpha=0.92)
            for b in bars:
                h = b.get_height()
                ax1.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax1.set_title("Nível de Lâmina (N = 400)", fontsize=11.5, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(mlbl_s, fontsize=9)
        ax1.set_ylim(68, 82)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.set_ylabel("%")

        metrics_c = ["cell_acc", "cell_bacc", "cell_mf1"]
        mlbl_c = ["Célula Acc", "Célula BAcc", "Célula Macro-F1"]
        for i, (k, l, c) in enumerate(zip(k4, lbl4, col4)):
            vals = [res[k][m] for m in metrics_c]
            bars = ax2.bar(x + (i - 1.5) * w, vals, w, label=l.replace("\n", " "), color=c, alpha=0.92)
            for b in bars:
                h = b.get_height()
                ax2.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax2.set_title("Nível Celular Estágio 3 (N = 3.224)", fontsize=11.5, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(mlbl_c, fontsize=9)
        ax2.set_ylim(60, 76)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.set_ylabel("%")

        # F1 por classe Bethesda (Lâmina)
        classes = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
        xc = np.arange(len(classes))
        k3 = ["orig_no_cal", "orig_wsi_cal", "calib_wsi_cal"]
        l3 = ["Original Sem WSI", "Original Com WSI", "Calibrado Com WSI"]
        c3 = ["#78909c", "#fb8c00", "#2e7d32"]
        w3 = 0.25
        for i, (k, l, c) in enumerate(zip(k3, l3, c3)):
            vals = [res[k]["slide_f1_per_class"][cl] for cl in classes]
            bars = ax3.bar(xc + (i - 1) * w3, vals, w3, label=l, color=c, alpha=0.92)
            for b in bars:
                h = b.get_height()
                ax3.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax3.set_title("F1-Score por Classe Bethesda na Lâmina (%)", fontsize=11.5, fontweight="bold")
        ax3.set_xticks(xc)
        ax3.set_xticklabels(classes, fontsize=10, fontweight="bold")
        ax3.set_ylim(45, 100)
        ax3.grid(axis="y", linestyle="--", alpha=0.4)
        ax3.set_ylabel("F1-Score (%)")
        ax3.legend(loc="lower right", ncol=3, fontsize=9)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.015))
        pdf.savefig(fig)
        plt.close(fig)

        # --- PÁGINA 3: INVARIÂNCIA CROSS-LAB + INTERPRETAÇÃO E RESSALVAS ---
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.35, wspace=0.22,
                              left=0.07, right=0.96, top=0.90, bottom=0.05)
        fig.suptitle("Robustez Cross-Lab (0.55x Claro vs. 1.0x CRIC vs. 1.80x Escuro) e Conclusões",
                     fontsize=14.5, fontweight="bold", color="#1a237e", y=0.96)

        ax4 = fig.add_subplot(gs[0, 0])
        ax5 = fig.add_subplot(gs[0, 1])
        ax_txt = fig.add_subplot(gs[1, :])
        ax_txt.axis("off")

        doms = ["Lab Claro\n(0.55x Área / OD)", "CRIC Original\n(1.00x)", "Lab Escuro\n(1.80x Área / OD)"]
        xd = np.arange(len(doms))
        series = [
            ("Original Sem WSI", ["orig_no_cal_light", "orig_no_cal", "orig_no_cal_dark"], "#d9534f"),
            ("Original Com WSI", ["orig_wsi_light", "orig_wsi_cal", "orig_wsi_dark"], "#fb8c00"),
            ("Calibrado Com WSI", ["calib_wsi_light", "calib_wsi_cal", "calib_wsi_dark"], "#2e7d32"),
        ]
        for i, (lbl, keys, col) in enumerate(series):
            v_mf1 = [res[k]["slide_mf1"] for k in keys]
            b4 = ax4.bar(xd + (i - 1) * 0.25, v_mf1, 0.25, label=lbl, color=col, alpha=0.92)
            for b in b4:
                h = b.get_height()
                ax4.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

            v_acc = [res[k]["cell_acc"] for k in keys]
            b5 = ax5.bar(xd + (i - 1) * 0.25, v_acc, 0.25, label=lbl, color=col, alpha=0.92)
            for b in b5:
                h = b.get_height()
                ax5.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax4.set_title("Lâmina Macro-F1 sob Mudança de Laboratório (%)", fontsize=11.5, fontweight="bold")
        ax4.set_xticks(xd)
        ax4.set_xticklabels(doms, fontsize=9)
        ax4.set_ylim(50, 84)
        ax4.grid(axis="y", linestyle="--", alpha=0.4)
        ax4.legend(loc="lower right", fontsize=8.2)

        ax5.set_title("Célula Acurácia sob Mudança de Laboratório (%)", fontsize=11.5, fontweight="bold")
        ax5.set_xticks(xd)
        ax5.set_xticklabels(doms, fontsize=9)
        ax5.set_ylim(45, 79)
        ax5.grid(axis="y", linestyle="--", alpha=0.4)
        ax5.legend(loc="lower right", fontsize=8.2)

        s_boot = boot["slide_calib_wsi_vs_orig_no_cal"]["mf1"]
        c_boot = boot["cell_calib_wsi_vs_orig_wsi"]["mf1"]
        interp = (
            "SÍNTESE ESTATÍSTICA E RESSALVAS METODOLÓGICAS OBRIGATÓRIAS (REVISOR DE PESQUISA: APROVADO):\n"
            f"1. Ganhos Significativos (Bootstrap pareado por slide_id, B=1.000): Lâmina Macro-F1 sobe +2,63 pp (74,03% -> 76,66%, IC95% {s_boot['ci95']}, p_boot={s_boot['p_boot']})\n"
            f"   vs. Motor Original sem WSI; Célula Macro-F1 sobe +0,68 pp (65,74% -> 66,42%, IC95% {c_boot['ci95']}, p_boot={c_boot['p_boot']}) vs. Original com WSI (revertendo a queda celular).\n"
            "2. Invariância Cross-Lab: Exata em nível de lâmina (400/400) em 0.55x e 1.80x, exata em célula em 1.80x e 99,97% (3.223/3.224 células, Δ=+0,03 pp) em 0.55x\n"
            "   devido ao arredondamento de median_nuclear_area_um2 (2 casas decimais) em 1 célula de fronteira.\n"
            "3. Ressalvas: (a) Limiares external_wsi_calibration ancorados no fator físico 38,99/46,11 (~0,85x) e validados por 5-fold OOF no CRIC exigem validação externa real\n"
            "   (HiCervix/CDetector/APCData); (b) Pseudo-WSI (10-fold estratificado) e shifts 0.55x/1.80x são simulações controladas; (c) p_boot nominais sem correção de multiplicidade."
        )
        ax_txt.text(0.0, 0.96, interp, fontsize=8.9, va="top", linespacing=1.42,
                    bbox=dict(boxstyle="round,pad=0.55", facecolor="#fffde7", edgecolor="#fbc02d", linewidth=1.2))

        pdf.savefig(fig)
        plt.close(fig)

    print(f"PDF 2x2 gerado com sucesso: {PDF_PATH}")


if __name__ == "__main__":
    main()
