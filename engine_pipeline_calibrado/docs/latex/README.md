# Documentação Científica do Motor de Regras Determinístico Bethesda (LaTeX)

Este diretório contém o artigo científico completo em LaTeX documentando todos os fundamentos teóricos, ontológicos, citopatológicos, matemáticos e morfométricos por trás do **Motor de Regras Determinístico Bethesda (Grupo 1 — Projeto XAI Citopatologia Cervical)**.

---

## 📄 Estrutura dos Arquivos

- **`main.tex`**: Código-fonte LaTeX completo do artigo (formato IEEE/two-column, pronto para compilação ou submissão), contendo:
  - Resumo e contextualização clínica/computacional.
  - Fundamentação Citopatológica e Ontológica (TBS 2014 e INCA).
  - As 5 Camadas Ontológicas (Camadas A a E) e a Precedência Crítica de Adequabilidade Revogável.
  - O Subconjunto Mínimo de Morfometria Computacional ($M_1$ a $M_8$, $D_1$ a $D_{10}$ e $P_1$ a $P_{10}$).
  - Os 6 Estágios Sequenciais do Motor Determinístico.
  - Formalismo Matemático, Invariância Intra-Lâmina e Rastro Formal de Auditoria XAI ($\mathcal{T}_{\text{XAI}}$).
  - Provas de Determinismo e Idempotência ($\forall \mathcal{S}, \mathcal{R}(\mathcal{R}(\mathcal{S})) = \mathcal{R}(\mathcal{S})$).
  - **Três Diagramas Vetoriais Nativos em TikZ**:
    1. *Figura 1:* Arquitetura Multiagente Global (Grupo 1 + Grupo 2).
    2. *Figura 2:* Fluxograma dos 6 Estágios Sequenciais e Alça de Revogação de Adequabilidade.
    3. *Figura 3:* Espaço de Fases Morfométrico Discriminante (Eixo Epidérmico vs. Eixo Basal/Metaplásico).
  - Resultados Experimentais de Verificação (38/38 testes unitários e casos clínicos).
  - Tabela de Mapeamento Oficial Bethesda $\to$ Nomenclatura Brasileira do INCA.
- **`referencias.bib`**: Base de dados BibTeX com todas as referências externas efetivamente utilizadas e citadas no código e no projeto (Nayar \& Wilbur, INCA, Schmidt et al., Chen et al. TDCC-Net, Lin et al. DP-Net, Vaickus et al., Levy et al. AutoParis-X, Zhu et al. AIATBS, Tutac et al., Stringer et al. Cellpose, Zadeh).

---

## ⚙️ Como Compilar o Artigo

### Opção 1: Compilação via Linha de Comando (Linux / macOS / Windows)

Certifique-se de ter uma distribuição TeX instalada (`texlive-full`, `mactex` ou `miktex`):

```bash
cd docs/latex

# 1ª passagem do pdflatex
pdflatex -interaction=nonstopmode main.tex

# Processa a bibliografia BibTeX
bibtex main

# 2ª e 3ª passagens para resolver referências cruzadas e citações
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Ou usando `latexmk`:
```bash
latexmk -pdf main.tex
```

### Opção 2: Compilação no Overleaf

1. Compacte os arquivos `main.tex` e `referencias.bib` em um arquivo `.zip` ou faça o upload direto de ambos na pasta do seu projeto no [Overleaf](https://www.overleaf.com/).
2. Defina o compilador como **pdfLaTeX** (ou XeLaTeX).
3. Clique em **Recompile**. O documento será compilado perfeitamente com todas as figuras vetoriais TikZ, fórmulas matemáticas e citações bibliográficas formatadas.
