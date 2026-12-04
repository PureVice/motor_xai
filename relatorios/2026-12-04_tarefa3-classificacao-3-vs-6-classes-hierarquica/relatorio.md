# Relatório da Tarefa 3 — Classificação em 3 Macro-Classes vs. 6 Classes Bethesda e Arquitetura Hierárquica (3A → 6 Classes)

- **Data:** 2026-12-04
- **Equipe:** `motor-xai-squad`
- **Responsável Experimental:** Testador (`squad-testador`, sessão `0ac38ff7`)
- **Auditoria Científica:** Revisor de Pesquisa (`64fa8fd7`)
- **Compilação:** Redator (`squad-redator`)

---

## 1. Resumo Executivo

- **Status Final:** **Concluída** (aprovada no Ciclo 1 pelo Revisor de Pesquisa `64fa8fd7`, com 5 ressalvas metodológicas documentadas na Seção 7).
- **Objetivo:** Investigar experimentalmente se o motor de regras determinístico do `motor_xai` (e modelos tabulares de aprendizado de máquina sob avaliação estritamente *out-of-fold* sem *data leakage*) tem ganho real de desempenho ao operar em **3 macro-classes clínicas** em comparação às **6 classes canônicas de Bethesda** (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`), bem como avaliar se uma **arquitetura hierárquica em 2 estágios (`3A → 6`)** supera o motor plano ou classificadores tabulares planos (`Flat6`) em nível celular e de lâmina.

### Resposta Direta às Perguntas da Tarefa

1. **3 Classes vs. 6 Classes:**
   - **Sim, sob o Esquema 3A (`Baixa = {NILM}`, `Media = {ASC-US, LSIL}`, `Alta = {ASC-H, HSIL, CEC}`), há um salto expressivo de desempenho.** O motor de regras atual (Regime R1 → R2a) sobe de **73,00% de acurácia em 6 classes** (`QWK6 = 0,8934`, `Macro-F1 = 74,26%`) para **95,00% de acurácia em 3 macro-classes** (`BalAcc = 95,88%`, `Macro-F1 = 93,83%`, `QWK3 = 0,9288`, `MCC = 0,9050`, `FN_Alta = 1/75 = 1,33%`) no nível de lâmina (`N=400`), com **zero erros catastróficos `Alta → Baixa` ou `Baixa → Alta`**. No nível celular (`N=3.224`, Stage 3), a acurácia sobe de **72,15%** (`QWK6 = 0,8750`) para **91,16%** (`BalAcc = 90,42%`, `Macro-F1 = 90,22%`, `QWK3 = 0,8927`, `MCC = 0,8635`).
   - A explicação estrutural para esse ganho é que **81,48% dos erros do motor em lâmina (`88/108`)** e **68,26% dos erros em célula Stage 3 (`613/898`)** são **estritamente intra-grupo** (por exemplo, `ASC-US ↔ LSIL` ou `ASC-H ↔ HSIL ↔ CEC`), isto é, ocorrem dentro da mesma faixa de risco clínico.
   - Em contrapartida, o **Esquema 3B** (`Baixa = {NILM, ASC-US}`, `Media = {LSIL, ASC-H}`, `Alta = {HSIL, CEC}`) **degrada** severamente o desempenho (**76,25%** em lâmina, `QWK3 = 0,7247`, com **87,96%** dos erros tornando-se inter-grupo), sendo inadequado.
2. **Abordagem Hierárquica (`3A → 6`):**
   - **No nível celular (OOF, `N=3.224`):** os modelos hierárquicos reduzem consistentemente os falsos negativos de alto grau (`FN_Alta` cai de `5,51%` no motor para `2,3%–2,9%` em `H2a`/`H3`). Os melhores resultados celulares ocorrem com `F_enr` (21 *features*): `H3-RF (soft)` alcança `Acc6 = 74,60%` (`QWK6 = 0,8874`), `H3-RF (hard)` atinge `Acc6 = 74,44%` e `QWK6 = 0,8884` (`FN_Alta = 34/1470 = 2,3%`), e `H2a-HGB (S1 HGB + Motor R5)` obtém o maior `Macro-F1` celular entre os modelos com Estágio 1 ML (`66,28%`, `Acc6 = 73,11%`, `QWK6 = 0,8876`, `FN_Alta = 35/1470 = 2,4%`). Contudo, nos ensembles (`RF`/`HGB`), as diferenças entre `Flat6` e `H3` (~0,2–0,7 pp em `Acc6` e ~0,002–0,01 em `QWK6`) representam **equivalência prática** na ausência de intervalos de confiança e testes pareados, enquanto em árvores rasas (`DT4`) o ganho hierárquico é nítido (`H1-DT4 soft` `69,91%` vs `Flat6-DT4` `67,83%` em `F9`).
   - **No nível de lâmina (`N=400`):** o **Motor Atual R5** permanece à frente em todas as métricas globais de 6 classes (`Acc6 = 73,00%`, `BAcc6 = 75,29%`, `Macro-F1 = 74,26%`, `QWK6 = 0,8934`, `CEC F1 = 92,31%`, `FN_Alta = 1/75 = 1,33%`). O melhor híbrido OOF em lâmina é o `H2b-RF [R5 OOF] (F_enr)` (`Acc6 = 72,50%`, `BAcc6 = 73,88%`, `Macro-F1 = 72,89%`, `QWK6 = 0,8796`, `FN_Alta = 1/75`).
3. **Recomendação Arquitetural:** Manter a saída canônica de **6 classes Bethesda** no motor de regras (`BethesdaDiagnosticReport`) e expor a **macro-estratificação 3A (`Baixa / Média / Alta`) como camada de triagem/resumo derivada**, onde o motor atual já entrega **95,00% de acurácia**, **QWK 0,9288** e **98,67% de sensibilidade para `>=ASC-H`** (`1/75` falso negativo).

---

## 2. Plano e Subtarefas

O experimento foi estruturado no script `engine_pipeline/tests/eval_3_vs_6_classes.py` em seis blocos analíticos integrados:

### 2.1 Esquemas de Macro-Classes Avaliados
- **Esquema 3A (Primário — Risco Clínico INCA/ASCCP):**
  - `Baixa`: `{NILM}`
  - `Media`: `{ASC-US, LSIL}`
  - `Alta`: `{ASC-H, HSIL, CEC}`
- **Esquema 3B (Alternativo — Sensibilidade):**
  - `Baixa`: `{NILM, ASC-US}`
  - `Media`: `{LSIL, ASC-H}`
  - `Alta`: `{HSIL, CEC}`

### 2.2 Regimes Experimentais
- **Regime R1 (Motor Atual Plano — 6 classes):** avaliação direta das predições canônicas do motor de regras em nível celular (`Stage 2` e `Stage 3`) e lâmina (`Stage 2 R1` por máximo de gravidade e `R5 Atual`).
- **Regime R2a (Motor Colapsado — 3 classes):** projeção das predições do motor em 6 classes para os esquemas `3A` e `3B`, com decomposição completa dos erros em **intra-grupo** (erros dentro da mesma macro-classe) vs. **inter-grupo** (mudança de faixa de risco clínico).
- **Regime R2b (Classificadores Nativos 3-Classes OOF):** treinamento direto de `DecisionTree` (`DT3`, `DT4`), `RandomForest` (`RF`) e `HistGradientBoosting` (`HGB`) — versões padrão e balanceadas (`-bal`) — diretamente no alvo `3A` e `3B`, em 5-fold `StratifiedGroupKFold` por `slide_id`, com agregação para lâmina via `R1 max` e `R5 OOF` (ajuste de limiares via CV interno 3-fold).
- **Regime R3 (Arquitetura Hierárquica 2-Estágios `3A → 6` vs. `Flat6`):**
  - **`H1` (Árvores Rasas Interpretáveis `3A → 6`):** Estágio 1 (`DT3`/`DT4`) decide `Baixa / Media / Alta`; Estágio 2 usa árvores rasas especializadas para o ramo `Media` (`ASC-US vs LSIL`) e o ramo `Alta` (`ASC-H / HSIL / CEC`), nos modos `hard` e `soft`.
  - **`H2a` (Híbrido Estágio 1 ML OOF + Estágio 2 Motor):** Estágio 1 OOF (`DT4`, `RF`, `HGB`) faz o roteamento `3A`; os ramos `Media` e `Alta` aplicam os critérios determinísticos de refinamento do motor (com Regra R5 determinística em lâmina).
  - **`H2b` (Híbrido Estágio 1 Motor + Estágio 2 ML OOF):** Estágio 1 usa as macro-fronteiras do motor (`Stage 2` colapsado em `3A`) e o Estágio 2 usa classificadores OOF especializados (`DT3`, `RF`, `HGB`) para resolver intra-`Media` e intra-`Alta`.
  - **`H3` (Ensembles Hierárquicos Completos `3A → 6` vs. `Flat6`):** `RF` e `HGB` (padrão e `-bal`, modos `hard` e `soft`) comparados diretamente aos modelos planos `Flat6-RF` e `Flat6-HGB`.

### 2.3 Conjuntos de *Features* e Conjuntos de Dados
- **`F9` (9 *features* nativas do CSV do motor):** `area_nuclear`, `area_cell`, `ratio_area_normalized`, `nc_ratio`, `ratio_od_normalized`, `solidity`, `irregularity_contour`, `has_perinuclear_halo`, `num_nuclei`.
- **`F_enr` (21 *features* enriquecidas = `F9` + 12 extras de `nucleos.csv`):** adiciona `nuc_perim`, `nuc_circularity`, `axis_ratio`, `od`, `cv_od`, `iod`, `entropy`, `halo`, `cel_solidity`, `cel_irregularity`, `maturity_ord`, `is_orphan_num`.
- **Níveis e Escopos de Dados:**
  - **Células CRIC filtradas (`cric_filtered_morphometry_cells.csv`):** `N = 3.224` células em `400` lâminas únicas.
  - **Lâminas CRIC (`cric_400_slides_summary.csv`):** `N = 400` lâminas únicas.
  - **Verificação complementar direta (`segmentation_pipeline/resultados_testes/completo_mpp0228/nucleos.csv`):** `N = 3.233` núcleos brutos em `400` imagens usando as 17 *features* de `NUC_RAW_FEATURE_COLS`.

---

## 3. Frente Científica

### 3.1 Metodologia Anti-*Leakage* e Auditoria dos Dados
- Todos os modelos tabulares (`R2b`, `Flat6`, `H1`, `H2a`, `H2b`, `H3`) e todas as calibrações de limiares `R5` de lâmina foram avaliados por **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` agrupado por `slide_id`** (ou `image` em `nucleos.csv`), garantindo que nenhuma célula/núcleo de uma mesma lâmina apareça simultaneamente em treino e teste.
- Os parâmetros `R5` de agregação por lâmina foram ajustados via *nested-CV* (3-fold `StratifiedGroupKFold`) exclusivamente dentro do conjunto de treino de cada fold externo.
- O QWK foi computado de forma canônica sempre fixando `labels=CANONICAL_6` ou `labels=MACRO_3` em `cohen_kappa_score(..., weights="quadratic")`.
- A distribuição de classes do conjunto CRIC evidencia o desbalanceamento específico dessa base experimental:
  - **Células (`N=3.224`):** `NILM 873 (27,1%)`, `ASC-US 287 (8,9%)`, `LSIL 594 (18,4%)`, `ASC-H 532 (16,5%)`, `HSIL 865 (26,8%)`, `CEC 73 (2,3%)`.
  - **Lâminas (`N=400`):** `NILM 60 (15,0%)`, `ASC-US 101 (25,2%)`, `LSIL 164 (41,0%)`, `ASC-H 30 (7,5%)`, `HSIL 24 (6,0%)`, `CEC 21 (5,2%)`.
  - **Esquema 3A:** Células `Baixa=873 (27,1%)`, `Media=881 (27,3%)`, `Alta=1.470 (45,6%)`; Lâminas `Baixa=60 (15,0%)`, `Media=265 (66,2%)`, `Alta=75 (18,8%)`.
  - **Esquema 3B:** Células `Baixa=1.160 (36,0%)`, `Media=1.126 (34,9%)`, `Alta=938 (29,1%)`; Lâminas `Baixa=161 (40,2%)`, `Media=194 (48,5%)`, `Alta=45 (11,2%)`.

### 3.2 Regime R1 (Motor Plano 6 Classes) vs. Regime R2a (Motor Colapsado 3A e 3B)

| Modelo / Regime | Acc6 | BAcc6 | MF1_6 | QWK6 | Acc3A | BalAcc3A | MF1_3A | QWK3A | MCC_3A | FN_Alta (3A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Motor Célula Stage 2 (`N=3.224`)** | 71,81% | 63,94% | 65,77% | 0,8749 | 91,16% | 90,42% | 90,22% | 0,8927 | 0,8635 | 81/1470 (5,51%) |
| **Motor Célula Stage 3 (`N=3.224`)** | 72,15% | 64,43% | 66,14% | 0,8750 | 91,16% | 90,42% | 90,22% | 0,8927 | 0,8635 | 81/1470 (5,51%) |
| **Motor Lâmina Stage 2 R1 (`N=400`)** | 71,75% | 72,93% | 70,84% | 0,8926 | 95,00% | 95,88% | 93,83% | 0,9288 | 0,9050 | 1/75 (1,33%) |
| **Motor Lâmina R5 Atual (`N=400`)** | **73,00%** | **75,29%** | **74,26%** | **0,8934** | **95,00%** | **95,88%** | **93,83%** | **0,9288** | **0,9050** | **1/75 (1,33%)** |

Desempenho por classe no **R1 Lâmina R5 Atual (`N=400`)**:
- `NILM`: Sens `95,00%` | Espec `97,35%` | VPP `86,36%` | **F1 `90,48%`**
- `ASC-US`: Sens `50,50%` | Espec `91,30%` | VPP `66,23%` | **F1 `57,30%`**
- `LSIL`: Sens `78,05%` | Espec `79,66%` | VPP `72,73%` | **F1 `75,29%`**
- `ASC-H`: Sens `63,33%` | Espec `96,76%` | VPP `61,29%` | **F1 `62,30%`**
- `HSIL`: Sens `79,17%` | Espec `96,54%` | VPP `59,38%` | **F1 `67,86%`**
- `CEC`: Sens `85,71%` | Espec `100,00%` | VPP `100,00%` | **F1 `92,31%`**

Comparação **Esquema 3A vs. Esquema 3B (R2a Motor Colapsado)**:

| Nível / Esquema | Acc | BalAcc | MacF1 | QWK3 | MCC | Intra-Grupo (% dos erros) | Inter-Grupo (% dos erros) | FN_Alta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Célula S2 — 3A** | 91,16% | 90,42% | 90,22% | 0,8927 | 0,8635 | 624/909 (68,65%) | 285/909 (31,35%) | 81/1470 (5,51%) |
| **Célula S3 — 3A** | 91,16% | 90,42% | 90,22% | 0,8927 | 0,8635 | **613/898 (68,26%)** | 285/898 (31,74%) | 81/1470 (5,51%) |
| **Lâmina — 3A** | **95,00%** | **95,88%** | **93,83%** | **0,9288** | **0,9050** | **88/108 (81,48%)** | 20/108 (18,52%) | **1/75 (1,33%)** |
| **Célula S2 — 3B** | 75,53% | 75,22% | 75,45% | 0,7938 | 0,6314 | 120/909 (13,20%) | 789/909 (86,80%) | 261/938 (27,83%) |
| **Célula S3 — 3B** | 75,84% | 75,44% | 75,82% | 0,7948 | 0,6363 | 119/898 (13,25%) | **779/898 (86,75%)** | 274/938 (29,21%) |
| **Lâmina — 3B** | 76,25% | 79,11% | 78,07% | 0,7247 | 0,5998 | 13/108 (12,04%) | **95/108 (87,96%)** | 5/45 (11,11%) |

#### Decomposição Exata de Erros (6 Classes → Esquema 3A)
- **Célula Stage 3 (`N=3.224`, 2.326 acertos = `72,15%`, 898 erros = `27,85%`):**
  - **Intra-grupo:** `613/898` dos erros (`68,26%` dos erros; `19,01%` do total de células), distribuídos em: `HSIL→ASC-H: 233`, `LSIL→ASC-US: 157`, `ASC-H→HSIL: 102`, `ASC-US→LSIL: 86`, `CEC→HSIL: 19`, `CEC→ASC-H: 14`, `ASC-H→CEC: 1`, `HSIL→CEC: 1`.
  - **Inter-grupo:** `285/898` dos erros (`31,74%` dos erros; `8,84%` do total): `Media→Baixa: 114`, `Alta→Media: 53`, `Baixa→Media: 41`, `Baixa→Alta: 39`, `Alta→Baixa: 28`, `Media→Alta: 10`.
- **Lâmina (`N=400`, 292 acertos = `73,00%`, 108 erros = `27,00%`):**
  - **Intra-grupo:** `88/108` dos erros (`81,48%` dos erros; `22,00%` do total de lâminas), distribuídos em: `ASC-US→LSIL: 46`, `LSIL→ASC-US: 24`, `ASC-H→HSIL: 10`, `HSIL→ASC-H: 5`, `CEC→HSIL: 3`.
  - **Inter-grupo:** `20/108` dos erros (`18,52%` dos erros; `5,00%` do total): `Media→Baixa: 9` (`LSIL→NILM: 7`, `ASC-US→NILM: 2`), `Media→Alta: 7` (`LSIL→ASC-H: 5`, `ASC-US→ASC-H: 2`), `Baixa→Media: 3` (`NILM→ASC-US: 2`, `NILM→LSIL: 1`), `Alta→Media: 1` (`ASC-H→LSIL: 1`).
  - **Erros graves extremos em lâmina:** **`Alta→Baixa = 0`**, **`Baixa→Alta = 0`**, e `FN_Alta = 1/75 (1,33%)` (`ASC-H→LSIL`).

### 3.3 Regime R2b — Modelos Nativos 3-Classes (OOF 5-Fold)

No **Esquema 3A**:
- **Nível Celular (`N=3.224`, OOF):**
  - Com **`F9`**: `RF` alcança `Acc = 93,64%`, `BalAcc = 92,83%`, `MacF1 = 93,09%`, `QWK3 = 0,9060`, `MCC = 0,9012`, `FN_Alta = 41/1470 (2,79%)`; `HGB` obtém `Acc = 93,52%`, `MacF1 = 92,92%`, `QWK3 = 0,9008`, `FN_Alta = 43/1470 (2,93%)`.
  - Com **`F_enr`**: `RF` sobe para **`Acc = 93,80%`**, `BalAcc = 92,91%`, **`MacF1 = 93,24%`**, **`QWK3 = 0,9072`**, **`MCC = 0,9037`**, e **`FN_Alta = 34/1470 (2,31%)`**; `HGB` atinge `Acc = 93,58%`, `MacF1 = 92,93%`, `QWK3 = 0,9038`, `FN_Alta = 35/1470 (2,38%)`; `DT4` alcança `92,00%` (`QWK3 = 0,8873`).
- **Nível Lâmina (`N=400`, OOF):**
  - O maior valor de acurácia global ocorre com `RF-bal [R5 OOF] (F_enr)` (`Acc = 96,00%`, `MacF1 = 94,81%`, `QWK3 = 0,9279`, `MCC = 0,9199`), porém com **`FN_Alta = 5/75 (6,67%)`**, cinco vezes superior em contagem ao `1/75 (1,33%)` do Motor R2a (`Acc = 95,00%`, `BalAcc = 95,88%`, `QWK3 = 0,9288`). Com `F9`, `RF-bal [R5 OOF]` atinge `95,25%` (`QWK3 = 0,9173`, `FN_Alta = 5/75 = 6,67%`) e `HGB [R5 OOF]` atinge `94,00%` (`QWK3 = 0,9117`, `FN_Alta = 2/75 = 2,67%`).
- No **Esquema 3B**, mesmo com `F_enr` OOF, o melhor modelo celular (`RF`) permanece em `77,17% Acc` / `QWK3 = 0,8109` / `FN_Alta = 167/938 (17,80%)` e em lâmina `HGB-bal [R5 OOF]` atinge `74,75% Acc` / `QWK3 = 0,7091` (abaixo do baseline do motor em lâmina `76,25%`).

### 3.4 Regime R3 — Arquitetura Hierárquica (`3A → 6`) vs. Plano (`Flat6`) e Motor (`R1`)

#### Principais Resultados no Nível Celular OOF (`N=3.224`)

| Modelo / Regime | Feat | Acc6 | BAcc6 | MF1_6 | QWK6 | Acc3A | QWK3A | FN_Alta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1 Motor S3` (referência *in-sample*) | — | 72,15% | 64,43% | 66,14% | 0,8750 | 91,16% | 0,8927 | 81/1470 (5,5%) |
| `Flat6-DT4` | `F9` | 67,83% | 54,41% | 55,34% | 0,8492 | 90,91% | 0,8879 | 67/1470 (4,6%) |
| `H1-DT4 (soft)` | `F9` | 69,91% | 56,03% | 57,14% | 0,8443 | 90,45% | 0,8719 | 85/1470 (5,8%) |
| `H2a-RF (S1 RF + Motor S2)` | `F9` | 72,89% | 63,82% | 65,11% | 0,8815 | 93,64% | 0,9060 | 41/1470 (2,8%) |
| `H2a-HGB (S1 HGB + Motor R5)` | `F9` | 73,01% | 63,94% | 65,17% | 0,8800 | 93,52% | 0,9008 | 43/1470 (2,9%) |
| `Flat6-RF` | `F9` | 71,90% | 59,63% | 61,40% | 0,8756 | 93,55% | 0,9051 | 45/1470 (3,1%) |
| `H3-RF (hard)` | `F9` | 72,05% | 59,67% | 61,17% | 0,8733 | 93,64% | 0,9060 | 41/1470 (2,8%) |
| `Flat6-HGB` | `F9` | 72,33% | 59,75% | 61,31% | 0,8736 | 93,42% | 0,9012 | 43/1470 (2,9%) |
| `H3-HGB (hard)` | `F9` | 72,08% | 60,19% | 61,45% | 0,8733 | 93,52% | 0,9008 | 43/1470 (2,9%) |
| `Flat6-DT4` | `F_enr` | 70,53% | 55,89% | 56,65% | 0,8475 | 91,04% | 0,8725 | 92/1470 (6,3%) |
| `H1-DT4 (soft)` | `F_enr` | 70,75% | 57,39% | 59,00% | 0,8614 | 92,18% | 0,8876 | 51/1470 (3,5%) |
| `H2a-RF (S1 RF + Motor S2)` | `F_enr` | 72,92% | 64,24% | 65,58% | 0,8869 | **93,80%** | **0,9072** | **34/1470 (2,3%)** |
| `H2a-HGB (S1 HGB + Motor R5)` | `F_enr` | 73,11% | **64,97%** | **66,28%** | 0,8876 | 93,58% | 0,9038 | 35/1470 (2,4%) |
| `H2b-HGB (Motor S1 + HGB S2)` | `F_enr` | 73,64% | 62,67% | 65,03% | 0,8814 | 91,16% | 0,8927 | 81/1470 (5,5%) |
| `Flat6-RF` | `F_enr` | 74,26% | 60,51% | 62,49% | 0,8844 | 93,42% | 0,9033 | 44/1470 (3,0%) |
| `H3-RF (hard)` | `F_enr` | 74,44% | 61,67% | 63,67% | **0,8884** | **93,80%** | **0,9072** | **34/1470 (2,3%)** |
| `H3-RF (soft)` | `F_enr` | **74,60%** | 61,19% | 63,35% | 0,8874 | 93,73% | 0,9050 | 42/1470 (2,9%) |
| `Flat6-HGB` | `F_enr` | 73,67% | 61,65% | 63,59% | 0,8849 | 93,46% | 0,9072 | 42/1470 (2,9%) |
| `H3-HGB (soft)` | `F_enr` | 74,38% | 63,12% | 64,97% | 0,8874 | 93,49% | 0,9035 | 36/1470 (2,4%) |

#### Principais Resultados no Nível Lâmina OOF (`N=400`)

| Modelo / Regime | Feat | Acc6 | BAcc6 | MF1_6 | QWK6 | Acc3A | QWK3A | FN_Alta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1 Motor Lâmina (Atual R5)` | — | **73,00%** | **75,29%** | **74,26%** | **0,8934** | 95,00% | 0,9288 | **1/75 (1,3%)** |
| `H2b-RF [R5 OOF]` | `F9` | 71,75% | 73,73% | 72,74% | 0,8838 | 95,00% | 0,9288 | 1/75 (1,3%) |
| `H2b-RF [R5 OOF]` | `F_enr` | 72,50% | 73,88% | 72,89% | 0,8796 | 95,00% | 0,9288 | **1/75 (1,3%)** |
| `H2a-HGB [R5 motor]` | `F_enr` | 71,25% | 72,49% | 71,52% | 0,8718 | 94,00% | 0,8925 | **1/75 (1,3%)** |
| `Flat6-HGB [R5 OOF]` | `F_enr` | 72,50% | 69,44% | 68,53% | 0,8803 | 96,00% | **0,9294** | 2/75 (2,7%) |
| `H3-HGB (soft) [R5 OOF]` | `F_enr` | 72,50% | 69,31% | 67,57% | 0,8567 | 95,00% | 0,9049 | 2/75 (2,7%) |
| `H3-RF (hard) [R5 OOF]` | `F_enr` | 70,00% | 66,24% | 66,18% | 0,8333 | **96,25%** | 0,9215 | 5/75 (6,7%) |
| `H3-RF (soft) [R5 OOF]` | `F_enr` | 70,00% | 66,39% | 66,69% | 0,8372 | 95,75% | 0,9244 | 5/75 (6,7%) |

### 3.5 Verificação Complementar em `nucleos.csv` (`N = 3.233` núcleos, `400` imagens)

A validação direta nos núcleos crus segmentados confirma integralmente a conclusão sobre 3A vs. 3B e a equivalência prática entre `Flat6` e `H3` nos ensembles:
- **Nativo 3A (`N=3.233`):** `RF` atinge `Acc = 94,12%`, `BalAcc = 93,36%`, `MacF1 = 93,60%`, `QWK3 = 0,9121`, `MCC = 0,9085`, `FN_Alta = 40/1487 (2,69%)`; `DT4` atinge `Acc = 92,21%`, `QWK3 = 0,8911`, `FN_Alta = 80/1487 (5,38%)`.
- **Nativo 3B (`N=3.233`):** `RF` cai para `Acc = 77,67%`, `QWK3 = 0,8170`, `FN_Alta = 171/951 (17,98%)`; `DT4` cai para `Acc = 73,06%`, `QWK3 = 0,7826`, `FN_Alta = 190/951 (19,98%)`.
- **Comparativo 6 classes (`N=3.233`):**
  - `Núcleo Flat6-RF`: `Acc6 = 74,61%`, `BAcc6 = 61,40%`, `MF1_6 = 63,59%`, `QWK6 = 0,8946`, `FN_Alta = 47/1487 (3,2%)`.
  - `Núcleo H3-RF (hard)`: `Acc6 = 74,45%`, `BAcc6 = 61,82%`, `MF1_6 = 63,60%`, `QWK6 = 0,8882`, `FN_Alta = 40/1487 (2,7%)`.
  - `Núcleo H3-RF (soft)`: `Acc6 = 74,45%`, `BAcc6 = 61,60%`, `MF1_6 = 63,79%`, `QWK6 = 0,8890`, `FN_Alta = 48/1487 (3,2%)`.
  - `Núcleo H1-DT4 (hard)`: `Acc6 = 69,84%`, `QWK6 = 0,8585`, `Acc3A = 92,21%`, `FN_Alta = 80/1487 (5,4%)`.
  - Em imagens (`N=400`, agregação `R1 max`): `Imagem H3-RF (soft)` atinge `Acc6 = 67,75%` (`Acc3A = 95,25%`, `QWK3A = 0,9097`) vs. `Imagem Flat6-RF` `Acc6 = 67,00%` (`Acc3A = 94,50%`).

### 3.6 Conclusões Técnicas e Veredito do Revisor de Pesquisa

- **Veredito do Revisor de Pesquisa (`64fa8fd7`):** **`APROVADO`** (no Ciclo 1, com 5 ressalvas metodológicas não-bloqueantes descritas na Seção 7).
- **Síntese científica:**
  1. O **Esquema 3A** (`NILM` / `ASC-US+LSIL` / `ASC-H+HSIL+CEC`) reflete diretamente o gradiente biológico e de conduta clínica, reduzindo a taxa de erro do motor em lâmina de `27,00%` (6 classes) para `5,00%` (`Acc3A = 95,00%`), com apenas `1/75` falso negativo de alto grau.
  2. O gargalo do `motor_xai` em 6 classes não reside na separação macro-clínica, mas em fronteiras finas intra-grupo (`ASC-US ↔ LSIL` e `ASC-H ↔ HSIL`).
  3. Em arquiteturas `3A → 6`, modelos hierárquicos reduzem `FN_Alta` celular e superam árvores rasas planas (`H1-DT4` vs `Flat6-DT4`), mas no nível de lâmina o Motor R5 atual preserva liderança em `Acc6`, `BAcc6`, `MF1_6`, `QWK6`, `CEC F1` e segurança clínica (`1/75 FN_Alta`), sustentado pela agregação calibrada para classes minoritárias (especialmente `CEC`) que modelos OOF puros sub-predizem.

---

## 4. Frente de Engenharia

- **Alteração em código da aplicação:** **Nenhuma.** Nenhum arquivo de produção em `engine_pipeline/` ou `segmentation_pipeline/` foi editado durante a Tarefa 3.
- **Artefato experimental criado:** `engine_pipeline/tests/eval_3_vs_6_classes.py` (1.677 linhas), script autônomo de avaliação comparativa somente leitura sobre os arquivos de resultados/segmentação do CRIC (`cric_filtered_morphometry_cells.csv`, `cric_400_slides_summary.csv`, `nucleos.csv`), sem dependência cruzada em código de produção entre `segmentation_pipeline/` e `engine_pipeline/`.

---

## 5. Validação Final

- **Comando executado (em `engine_pipeline/` com `$env:PYTHONIOENCODING="utf-8"`):**
  ```powershell
  python -u tests/eval_3_vs_6_classes.py
  ```
- **Resultado da execução:** `EXIT_CODE = 0`, duração total de **`895.94s`** (1.275 linhas de saída registradas em `C:\Users\gabri\.gemini\antigravity\brain\0ac38ff7-a8ec-46e3-a4ae-4841ee5aacbd\scratch\eval_3_vs_6_output.txt`).
- **Auditoria de Integridade (Seção 0 da saída real):**
  - Células CRIC filtradas: `N = 3.224` células | `400` lâminas únicas.
  - Resumo por lâmina CRIC: `N = 400` lâminas.
  - Núcleos segmentação raw: `N = 3.233` núcleos | `400` imagens.
  - **Join 1-para-1 exato (`cells` × `nucleos.csv`):** **`0` registros sem par**, `max |Δ area_nuclear| = 3.64e-12 px²`, `max |Δ solidity| = 5.00e-05`.
  - **Consistência Ground Truth e Predição por lâmina:** `Slide GT == max(Cell GT)` em **`400/400`** lâminas; `Slide Pred == max(Cell S3)` em **`400/400`** lâminas.
  - **Auditoria de categorias brutas do motor (`engine_predicted_raw_categories`, `N=400`):** `4/400` lâminas (`1,00%`) com menção glandular (`AIS`/`AGC`) sobre lâminas com `GT_max` escamoso (`ASC-H` ou `HSIL`), e `16/400` lâminas com coexistência R3 (`LSIL;ASC-H`, uma delas também com `AGC`).
- **Garantias metodológicas e invariantes:**
  - Zero *data leakage*: `StratifiedGroupKFold(n_splits=5)` agrupado por `slide_id` (e *inner 3-fold* para ajuste de `R5`).
  - Todos os invariantes arquiteturais do `motor_xai` preservados integralmente (nenhum código de produção alterado; desacoplamento `segmentation_pipeline/` ↔ `engine_pipeline/` e Camada E preservados).

---

## 6. Ciclos de Reprovação e Como Foram Resolvidos

- **Ciclos de reprovação:** **0 (zero reprovações).**
- A entrega experimental produzida pelo Testador (`0ac38ff7`) foi auditada pelo Revisor de Pesquisa (`64fa8fd7`) e recebeu veredito **`APROVADO` logo no Ciclo 1**, condicionada ao registro explícito e transparente de **5 ressalvas metodológicas** no relatório final (incorporadas integralmente na Seção 7 a seguir).

---

## 7. Pendências, Riscos e Próximos Passos

### 7.1 Ressalvas Metodológicas Obrigatórias (Revisor de Pesquisa `64fa8fd7`)

1. **Assimetria de calibração *in-sample* do motor vs. avaliação OOF dos modelos ML:**
   - Os limiares do motor de regras atual (`R1`/`R2a`) refletem calibração prévia realizada sobre a própria coorte CRIC (*in-sample*), enquanto todos os modelos ML (`R2b`, `Flat6`, `H1`, `H2a`, `H2b`, `H3`) foram avaliados estritamente *out-of-fold* (`OOF`). Essa assimetria favorece o motor nas comparações diretas no CRIC e **exige validação externa independente** antes de decisões definitivas de produção.
2. **Prevalência não representativa do CRIC:**
   - A coorte CRIC possui apenas **`15,0%` de lâminas `NILM` (`60/400`)**, contrastando com **>90% de casos negativos no rastreamento populacional real**. Essa prevalência artificial distorce Acurácia global, VPP e VPN; portanto, a avaliação clínica deve priorizar **Sensibilidade, Especificidade, Balanced Accuracy (`BalAcc`) e QWK**.
3. **Ausência de classes glandulares reais no CRIC:**
   - Não há casos positivos de lesões glandulares no conjunto CRIC analisado; as **`4/400` (`1,00%`)** ocorrências de `AIS`/`AGC` registradas em `engine_predicted_raw_categories` (`slide_id` `28508d4d...`, `4e36cfad...`, `6904abb8...`, `ce433f89...`) são **falsos positivos glandulares sobre lesões escamosas de alto grau (`ASC-H` ou `HSIL`)**.
4. **Fidelidade aproximada do *fallback* em `H2a` para células rerroteadas pelo Estágio 1 ML:**
   - Quando o Estágio 1 ML de `H2a` rerroteia uma célula para `Media` ou `Alta` diferindo do `engine_stage2_cell_class` pré-computado, o fallback determinístico em `eval_3_vs_6_classes.py` aplica as regras intra-grupo disponíveis no CSV, omitindo `ratio_entropy_normalized >= 1.08` (ausente do CSV de células) e 3 regras de `CEC` dependentes de `obscuration_percentage` em nível de lâmina.
5. **Equivalência prática entre `Flat6` e `H3` nos ensembles:**
   - Nos ensembles (`RF` e `HGB`), as diferenças entre `Flat6` e `H3` são marginais (~`0,2–0,7 pp` em `Acc6` e ~`0,002–0,01` em `QWK6`) e, sem intervalos de confiança ou testes estatísticos pareados, devem ser interpretadas como **equivalência prática** em desempenho preditivo — mantendo-se no hierárquico o ganho de modularidade/auditabilidade, além do ganho claro observado em árvores rasas (`H1-DT4` vs. `Flat6-DT4`).

### 7.2 Próximos Passos Recomendados

- **Produto / Motor:** Manter a saída canônica de 6 classes Bethesda no `BethesdaDiagnosticReport` e adicionar/expor uma camada derivada de triagem no Esquema **3A (`Baixa / Média / Alta`)**, preservando `95,00%` de acurácia e `98,67%` de sensibilidade `>=ASC-H` sem alterar contratos legados.
- **Refinamento intra-grupo:** Concentrar futuros esforços de pesquisa e engenharia (como os achados das Tarefas 2 e 4) nas fronteiras intra-grupo que explicam `81,48%` dos erros do motor em lâmina (`ASC-US ↔ LSIL` e `ASC-H ↔ HSIL`), além de explorar o ganho das *features* de `F_enr` (como `cv_od`, `iod`, `od`, `nuc_circularity`) na arquitetura híbrida.
- **Validação externa:** Avaliar tanto o motor quanto os modelos híbridos (`H2a`/`H2b`/`H3`) em uma coorte externa independente com prevalência próxima à de rastreamento (>90% `NILM`) e com presença confirmada de lesões glandulares.

---

## 8. Referências aos Logs e Artefatos

- **Log consolidado de orquestração:** [`.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md`](../../.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md)
- **Script experimental avaliado:** [`engine_pipeline/tests/eval_3_vs_6_classes.py`](../../engine_pipeline/tests/eval_3_vs_6_classes.py)
- **Saída integral auditada (1.275 linhas):** `C:\Users\gabri\.gemini\antigravity\brain\0ac38ff7-a8ec-46e3-a4ae-4841ee5aacbd\scratch\eval_3_vs_6_output.txt`
