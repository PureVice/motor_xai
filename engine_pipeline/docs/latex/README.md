# Documentação Científica do Motor de Regras Determinístico Bethesda (LaTeX)

Este diretório contém o artigo científico completo em LaTeX documentando os fundamentos teóricos, ontológicos, citopatológicos, matemáticos e morfométricos por trás do **Motor de Regras Determinístico Bethesda v2.2.0 (Grupo 1 — Projeto XAI Citopatologia Cervical)**.

---

## 📄 Estrutura dos Arquivos

- **`main.tex`**: Código-fonte LaTeX completo do artigo (formato IEEE/two-column, pronto para compilação ou submissão), contendo:
  - Resumo e contextualização clínica/computacional.
  - Fundamentação Citopatológica e Ontológica (TBS 2014 e INCA).
  - As 5 Camadas Ontológicas (Camadas A a E, com a Camada E estritamente desacoplada cobrindo os 3 estados de adequabilidade e as 18 categorias Bethesda canônicas) e a Precedência Crítica de Adequabilidade Revogável.
  - O Subconjunto Mínimo de Morfometria Computacional ($M_1$ a $M_8$, $D_1$ a $D_{10}$ e $P_1$ a $P_{10}$).
  - Os **7 Estágios Sequenciais (Estágios 0 a 6)** do Motor Determinístico, incluindo o *handshake* oficial de calibração WSI externa (`external_wsi`, invariância Cross-Lab `0.55x`/`1.0x`/`1.80x`), a distinção HCG escamoso vs. glandular no Ramo 2B e a Regra R5 alinhada ao código real.
  - Formalismo Matemático, Invariância Intra-Lâmina e Rastro Formal de Auditoria XAI ($\mathcal{T}_{\text{XAI}}$).
  - Prova de Determinismo Funcional, Imutabilidade de Entrada e *Thread-Safety* ($\forall \mathcal{S}_1, \mathcal{S}_2 \in \mathcal{I},\ \mathcal{S}_1 = \mathcal{S}_2 \implies \pi_{\text{diag}}(\mathcal{R}(\mathcal{S}_1)) = \pi_{\text{diag}}(\mathcal{R}(\mathcal{S}_2))$ e $\mathcal{S}_{\text{pós}} = \mathcal{S}_{\text{pré}}$).
  - **Três Diagramas Vetoriais Nativos em TikZ**:
    1. *Figura 1:* Arquitetura Multiagente Global (Grupo 1 + Grupo 2).
    2. *Figura 2:* Fluxograma dos 7 Estágios Sequenciais (Estágios 0 a 6) e Alça de Revogação de Adequabilidade (limiares `< 8.000` CPS / `< 5.000` CML).
    3. *Figura 3:* Espaço de Fases Morfométrico Discriminante (Eixo Epidérmico vs. Eixo Basal/Metaplásico).
  - Resultados Experimentais de Verificação e Validação: `50/50` testes unitários do motor determinístico + `11/11` testes da Camada E + `10/10` testes do motor diferenciável PyTorch + `35/35` lâminas de verificação sintética de conformidade/não-regressão (`287/287` células, `13/13` clusters, `18/18` categorias, `45/45` `rule_id`s, `QWK = 1.0000`) + validação empírica CRIC (`400` lâminas / `3.224` células): 5-Fold OOF sem *data leakage* (`70,00%` lâmina / `QWK = 0,8743`, *zero-shot* `46,25%`), ressubstituição *in-sample* (`72,75%` lâmina, `QWK = 0,8920`, Corte 3 `>= ASC-H` Sens `98,67%` / Spec `98,15%` / VPN `99,69%`) e extensão diferenciável contínua (`BethesdaDifferentiableRuleEngine`, Nested 5-Fold OOF `70,81%` celular / `QWK = 0,8718`), além dos 3 casos clínicos de verificação e seção explícita de limitações metodológicas.
  - Tabela de Mapeamento Oficial Bethesda $\to$ Nomenclatura Brasileira do INCA e Tabela-síntese de Validação.
- **`referencias.bib`**: Base de dados BibTeX com 13 referências externas verificadas diretamente nos PDFs locais em `engine_pipeline/docs/` (Nayar \& Wilbur, INCA 2012/2016, Schmidt et al., Chen et al. TDCC-Net, Lin et al. DP-Net, Vaickus et al., Levy et al. AutoParis-X, Zhu et al. AIATBS, Tutac et al., Jiang et al., Stringer et al. Cellpose e Zadeh).

---

## ⚙️ Como Compilar o Artigo

### Opção 1: Compilação via Linha de Comando (Linux / macOS / Windows)

Certifique-se de ter uma distribuição TeX instalada (`texlive-full`, `mactex` ou `miktex`):

```bash
cd engine_pipeline/docs/latex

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
3. Clique em **Recompile**. O documento será compilado com todas as figuras vetoriais TikZ, fórmulas matemáticas e citações bibliográficas formatadas.
