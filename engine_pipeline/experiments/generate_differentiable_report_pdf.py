"""
Gera relatório executivo em PDF com os resultados dos experimentos do
Motor de Regras Diferenciável Bethesda (PyTorch nn.Module).

Lê as figuras de alta resolução já executadas em
`engine_pipeline/experiments/differentiable_rules_visual_results.ipynb`
e consolida o relatório completo em:
`relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf`

Execução:
    cd engine_pipeline && PYTHONIOENCODING=utf-8 ./.venv/bin/python3 experiments/generate_differentiable_report_pdf.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

REPO = Path(__file__).resolve().parent.parent.parent
NB_PATH = REPO / "engine_pipeline" / "experiments" / "differentiable_rules_visual_results.ipynb"
OUT_DIR = REPO / "relatorios" / "2026-12-11_motor-regras-diferenciavel-pytorch"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_PATH = OUT_DIR / "relatorio_motor_diferenciavel.pdf"


def _extract_notebook_pngs(nb_path: Path) -> list:
    """Extrai em ordem todas as imagens PNG embutidas nas saídas do notebook executado."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    images = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            b64 = out.get("data", {}).get("image/png")
            if b64:
                raw = base64.b64decode(b64)
                images.append(mpimg.imread(io.BytesIO(raw), format="png"))
    return images


def _add_header_footer(fig: plt.Figure, title: str, subtitle: str, page_num: int, total_pages: int) -> None:
    ax_hf = fig.add_axes([0.04, 0.02, 0.92, 0.96])
    ax_hf.axis("off")
    ax_hf.text(0.0, 0.985, title, fontsize=15.5, fontweight="bold", color="#1a237e", va="top")
    ax_hf.text(0.0, 0.945, subtitle, fontsize=9.0, color="#555555", va="top")
    ax_hf.plot([0.0, 1.0], [0.915, 0.915], color="#c5cae9", lw=1.0, transform=ax_hf.transAxes)
    ax_hf.text(
        0.0, 0.005,
        "motor_xai — Motor de Regras Diferenciável Bethesda (PyTorch nn.Module) | Protocolo Nested 5-Fold OOF sem Data Leakage",
        fontsize=8.0, color="#666666",
    )
    ax_hf.text(
        1.0, 0.005,
        f"Página {page_num}/{total_pages}",
        fontsize=8.0, color="#666666", ha="right",
    )


def main() -> None:
    if not NB_PATH.exists():
        raise FileNotFoundError(
            f"Notebook executado não encontrado em {NB_PATH}. "
            "Execute antes experiments/generate_and_run_differentiable_notebook.py."
        )

    imgs = _extract_notebook_pngs(NB_PATH)
    if len(imgs) < 6:
        raise RuntimeError(f"Esperadas 6 figuras PNG no notebook, encontradas {len(imgs)}.")

    total_pages = 5

    with PdfPages(PDF_PATH) as pdf:
        # ======================================================================
        # PÁGINA 1 — CAPA, MOTIVAÇÃO, PROTOCOLO ANTI-LEAKAGE E TABELA EXECUTIVA
        # ======================================================================
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _add_header_footer(
            fig,
            "Relatório Experimental: Motor de Regras Diferenciável Bethesda (PyTorch)",
            "Módulo paralelo nn.Module (regras fuzzy contínuas treináveis) | Validação Nested 5-Fold OOF no CRIC (N = 3.224 células / 400 lâminas) | 2026-12-11",
            1, total_pages,
        )

        ax = fig.add_axes([0.04, 0.06, 0.92, 0.82])
        ax.axis("off")

        resumo = (
            "1. IDEIA E MOTIVAÇÃO\n"
            "• Substituir os if/else discretos do motor Bethesda por um módulo PyTorch paralelo (BethesdaDifferentiableRuleEngine) usando\n"
            "  predicados contínuos sigmoid((a - t)/T) e operadores fuzzy algébricos (A*B, A+B-A*B, 1-A) com pesos de potência w = 2·sigmoid(θ) ∈ (0, 2).\n"
            "• Permite otimizar limiares (t), temperaturas (T) e pesos dos atributos (w) via loss.backward() + Adam/SGD, mantendo explicabilidade clínica\n"
            "  completa (24 predicados nomeados) e preservando 100% intacto o motor determinístico original e seus testes.\n\n"
            "2. PROTOCOLO HONESTO (ZERO DATA LEAKAGE)\n"
            "• Validação Cruzada Aninhada (Nested 5-Fold OOF) agrupada por slide_id: 3 folds Treino (~240 lâminas) | 1 fold Dev Interno (~80 lâminas,\n"
            "  usado exclusivamente para Early Stopping) | 1 fold Teste Trancado (~80 lâminas). Inicialização standard_bethesda (referenciais TBS 2014\n"
            "  + priores heurísticos operacionais sem treino nos folds) e âncoras (A_ref, OD_ref, E_ref) estimadas só nos 3 folds de treino."
        )
        ax.text(
            0.0, 0.99, resumo, fontsize=9.0, va="top", linespacing=1.40,
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#e8eaf6", edgecolor="#3f51b5", linewidth=1.1),
        )

        ax.text(0.0, 0.57, "3. TABELA COMPARATIVA CONSOLIDADA — BASE REAL CRIC (5-FOLD OUT-OF-FOLD, SEM LEAKAGE)",
                fontsize=10.5, fontweight="bold", color="#1a237e")

        cols = ["Sistema / Regime Avaliado", "Nível", "N", "Acurácia", "Macro-F1", "QWK Ordinal", "Observação"]
        rows = [
            ["Inicialização standard_bethesda (Época 0)", "Célula Pós-R5", "3.224", "58,22%", "42,56%", "0,6942", "Priores TBS + heurísticos (sem treino)"],
            ["Motor Diferenciável PyTorch (Nested OOF)", "Célula Pós-R5", "3.224", "70,81%", "62,82%", "0,8718", "24 predicados XAI (+20,26 pp MF1)"],
            ["Motor Determinístico Calibrado (OOF)", "Célula Pós-R5", "3.224", "70,56%", "—", "0,8723", "11 limiares (busca coordenada)"],
            ["XGBoost (ML Caixa-Preta, Tarefa 5 OOF)", "Célula", "3.224", "72,27%", "60,90%", "0,8783", "120 árvores (~17k nós)"],
            ["RandomForest Balanced (Tarefa 5 OOF)", "Célula", "3.224", "71,15%", "61,53%", "0,8772", "200 árvores (~169k nós)"],
            ["Inicialização standard_bethesda (Época 0)", "Lâmina Inteira", "400", "53,25%", "55,62%", "0,7272", "Priores TBS + heurísticos (sem treino)"],
            ["Motor Diferenciável PyTorch (Nested OOF)", "Lâmina Inteira", "400", "68,25%", "63,85%", "0,8213", "Agregação contínua R1–R5"],
            ["Motor Determinístico Calibrado (OOF)", "Lâmina Inteira", "400", "70,00%", "—", "0,8743", "18 categorias + INCA + adequab."],
        ]

        tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", bbox=[0.0, 0.14, 1.0, 0.41])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.3)
        col_widths = [0.30, 0.12, 0.06, 0.08, 0.09, 0.10, 0.25]
        for (r, c), cell in tbl.get_celld().items():
            cell.set_width(col_widths[c])
            if c in (0, 6) and r > 0:
                cell.set_text_props(ha="left")
            if r == 0:
                cell.set_facecolor("#1a237e")
                cell.set_text_props(color="white", fontweight="bold")
            elif r in (2, 7):
                cell.set_facecolor("#e8f5e9")
                if c in (0, 3, 4, 5):
                    cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("#fafafa" if r % 2 == 1 else "#ffffff")
            cell.set_edgecolor("#cccccc")

        rodape_val = (
            "VERIFICAÇÃO DE INTEGRIDADE: 10/10 testes diferenciáveis (incl. bloqueio pré-analítico/vazio e cegueira a rótulos nas âncoras) | "
            "50/50 testes determinísticos | 11/11 Camada E | 35/35 verificação sintética (não-regressão; 100% celular Holdout; 95,83% exact match multirrótulo)."
        )
        ax.text(
            0.0, 0.05, rodape_val, fontsize=8.4, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f8e9", edgecolor="#558b2f", linewidth=0.9),
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ======================================================================
        # PÁGINA 2 — OPERADORES FUZZY CONTÍNUOS E MAPAS DE CALOR DAS 6 CLASSES
        # ======================================================================
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _add_header_footer(
            fig,
            "Operadores Fuzzy Contínuos e Ativação das 6 Classes Bethesda",
            "Substituição de if/else discretos por sigmoid((a - t)/T), A*B, A+B-A*B e 1-A, e resposta Zero-Shot nos 6 protótipos clínicos",
            2, total_pages,
        )

        ax1 = fig.add_axes([0.04, 0.49, 0.92, 0.37])
        ax1.imshow(imgs[0])
        ax1.axis("off")

        ax2 = fig.add_axes([0.04, 0.07, 0.92, 0.39])
        ax2.imshow(imgs[1])
        ax2.axis("off")

        pdf.savefig(fig)
        plt.close(fig)

        # ======================================================================
        # PÁGINA 3 — DINÂMICA DE TREINAMENTO (ADAM vs SGD, CE vs BCE) E REGRA R3
        # ======================================================================
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _add_header_footer(
            fig,
            "Dinâmica do Loop de Treino e Preservação da Regra R3 (LSIL + ASC-H)",
            "Convergência com CrossEntropyLoss (Adam vs. SGD), BCEWithLogitsLoss multirrótulo por lâmina e coexistência R3 em MOCK_SLIDE_15",
            3, total_pages,
        )

        ax1 = fig.add_axes([0.03, 0.32, 0.94, 0.54])
        ax1.imshow(imgs[2])
        ax1.axis("off")

        ax_txt = fig.add_axes([0.04, 0.07, 0.92, 0.22])
        ax_txt.axis("off")
        nota_p3 = (
            "INTERPRETAÇÃO DOS EXPERIMENTOS DE TREINAMENTO (BENCHMARK ESTRATIFICADO):\n"
            "• Painel Esquerdo (Celular — CrossEntropyLoss): Tanto Adam quanto SGD (momentum=0.9) reduzem suavemente a loss no treino (DEV) e na\n"
            "  validação (HOLDOUT), elevando a confiança das fronteiras (loss HOLDOUT cai de 0,0468 para 0,0039 mantendo 100,00% de acurácia e QWK=1,0000).\n"
            "• Painel Central (Lâmina Multirrótulo — BCEWithLogitsLoss + R1–R5): A loss cai de 0,2573 para 0,0604 e o exact subset match sobe de 75,00% para 95,83%.\n"
            "• Painel Direito (Exceção Legítima R3 — MOCK_SLIDE_15): O motor ativa simultaneamente LSIL (0,93) e ASC-H (0,82) acima do corte 0,50,\n"
            "  mantendo NILM, ASC-US, HSIL e CEC suprimidos — reproduzindo a norma TBS 2014 de forma totalmente diferenciável."
        )
        ax_txt.text(
            0.0, 0.95, nota_p3, fontsize=8.8, va="top", linespacing=1.42,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fafafa", edgecolor="#90a4ae", linewidth=1.0),
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ======================================================================
        # PÁGINA 4 — VALIDAÇÃO 5-FOLD ANINHADA NO CRIC (CURVAS + MATRIZES 6x6)
        # ======================================================================
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _add_header_footer(
            fig,
            "Validação Empírica na Base Real CRIC (Nested 5-Fold Out-of-Fold)",
            "Curvas de aprendizado (3 Treino / 1 Dev Interno), ganhos sobre Zero-Shot TBS 2014 e matrizes de confusão 6×6 no Teste Trancado",
            4, total_pages,
        )

        ax1 = fig.add_axes([0.04, 0.50, 0.92, 0.37])
        ax1.imshow(imgs[3])
        ax1.axis("off")

        ax2 = fig.add_axes([0.04, 0.06, 0.92, 0.42])
        ax2.imshow(imgs[4])
        ax2.axis("off")

        pdf.savefig(fig)
        plt.close(fig)

        # ======================================================================
        # PÁGINA 5 — INTERPRETABILIDADE XAI (PESOS w, CURVAS SIGMOIDAIS) & CONCLUSÕES
        # ======================================================================
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _add_header_footer(
            fig,
            "Interpretabilidade Clínica (XAI): Parâmetros Aprendidos e Conclusões",
            "Auditoria dos pesos w = 2·sigmoid(θ), adaptação das curvas sigmoidais N/C e papel complementar frente ao motor determinístico",
            5, total_pages,
        )

        ax1 = fig.add_axes([0.04, 0.36, 0.92, 0.51])
        ax1.imshow(imgs[5])
        ax1.axis("off")

        ax_c = fig.add_axes([0.04, 0.07, 0.92, 0.26])
        ax_c.axis("off")
        conclusoes = (
            "CONCLUSÕES PRINCIPAIS E POSICIONAMENTO ARQUITETURAL:\n"
            "1. O que os parâmetros revelam clinicamente: partindo do Zero-Shot TBS 2014, o otimizador adaptou os limiares à escala real do CRIC\n"
            "   (area_ascus 2,50 -> 1,87; area_lsil 3,00 -> 2,55), reforçou a razão N/C como âncora crítica (nc_high w = 1,13) e elevou o corte de\n"
            "   irregularidade nuclear (irreg_hsil 0,12 -> 0,28) para filtrar ruídos de segmentação.\n"
            "2. Comparação justa com o motor determinístico original: no nível celular OOF há empate técnico (70,81% / QWK 0,8718 vs. 70,56% / QWK 0,8723),\n"
            "   enquanto o motor determinístico mantém leve vantagem no nível de lâmina (70,00% vs. 68,25%) e cobertura clínica completa (18 categorias + INCA).\n"
            "3. Uso complementar recomendado: usar o motor determinístico para emissão do laudo clínico completo e o motor diferenciável para calibração\n"
            "   automática em novos domínios/laboratórios e futura integração end-to-end com modelos de visão computacional (YOLO/Cellpose)."
        )
        ax_c.text(
            0.0, 0.95, conclusoes, fontsize=8.8, va="top", linespacing=1.42,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f5e9", edgecolor="#2e7d32", linewidth=1.0),
        )

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Relatório PDF gerado com sucesso em: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
