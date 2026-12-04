# Relatório de Avaliação Estatística Restrita aos 400 JSONs de Morfometria vs. Classes Correspondentes no CSV Original CRIC

> **Aviso Metodológico (Data Leakage):** Este relatório histórico mede desempenho *in-sample* (ressubstituição) com os limiares de `config/thresholds.yaml` avaliados sobre as mesmas 400 imagens usadas para calibrá-los. Para a avaliação principal sem vazamento de dados (5-Fold Out-of-Fold CV + Zero-Shot + Cross-Lab), consulte [`cric_cv_evaluation_report.md`](./cric_cv_evaluation_report.md).

## 1. Seleção Estrita das Células Correspondentes nos 400 JSONs de Morfometria
- **Versão do Motor**: `2.2.0` (`config/thresholds.yaml`)
- **Arquivos Avaliados**: `400` JSONs em `data/cric_morfometry`
- **Células Selecionadas no CSV Original (`data/cric_original_files/classifications.csv`)**: Foram filtradas **somente as `3224` células que estão contidas nos 400 JSONs de morfometria** (pareamento injetivo 1-para-1 entre a `BoundingBox` de cada célula do JSON e as coordenadas `nucleus_x, nucleus_y` do CSV original).
- **Subconjunto Estrito In-BBox**: `3119/3224` células (`96.74%`) possuem o ponto nuclear `(nucleus_x, nucleus_y)` estritamente dentro da `BoundingBox` (distância mediana ao centroide = `14.08 px`).
- **CSV Filtrado Exportado**: `tests/cric_csv_evaluation/results/cric_filtered_morphometry_cells.csv`

---

## 2. Síntese das Métricas Estatísticas (Exclusivamente Células Presentes nos 400 JSONs)

| Métrica Estatística | Visão A: Por Lâmina/JSON (N=400 JSONs) | Visão B1: Por Célula — Estágio 2 (N=3.224) | Visão B2: Por Célula — Pós-Regra R5 (N=3.224) | Visão B3: Por Célula Estrita In-BBox (N=3.119) |
| :--- | :---: | :---: | :---: | :---: |
| **Acurácia Global (Exact Match 6 classes)** | **`72.75%`** (291/400) | **`71.81%`** (2315/3224) | **`72.15%`** (2326/3224) | **`71.82%`** (2240/3119) |
| **IC 95% (Wilson) da Acurácia** | `[68.19%, 76.88%]` | `[70.23%, 73.33%]` | `[70.57%, 73.67%]` | `[70.21%, 73.37%]` |
| **Acurácia Adjacente (±1 nível ordinal)** | `97.50%` | `93.80%` | `93.77%` | `94.07%` |
| **Acurácia Balanceada (Macro-Recall)** | `74.84%` | `63.87%` | `64.36%` | `63.93%` |
| **Macro F1-Score** | `74.09%` | `65.73%` | `66.11%` | `65.88%` |
| **Weighted F1-Score** | `72.30%` | `71.93%` | `72.33%` | `71.91%` |
| **Macro Precisão (VPP)** | `74.35%` | `71.77%` | `72.23%` | `72.34%` |
| **Macro Especificidade** | `93.54%` | `94.20%` | `94.29%` | `94.21%` |
| **Matthews Correlation Coefficient (MCC)** | `0.6297` | `0.6426` | `0.6482` | `0.6434` |
| **Kappa de Cohen Não-Ponderado** | `0.6277` | `0.6413` | `0.6462` | `0.6420` |
| **Kappa de Cohen Ponderado Linear** | `0.7794` | `0.7916` | `0.7929` | `0.7946` |
| **Quadratic Weighted Kappa (QWK)** | `0.8920` | `0.8748` | `0.8749` | `0.8795` |
| **Erro Médio Absoluto Ordinal (MAE)** | `0.2975` | `0.3747` | `0.3713` | `0.3684` |
| **Taxa de Subdiagnóstico (Under-calling)** | `10.50%` (42/400) | `18.73%` (604/3224) | `19.11%` (616/3224) | `18.95%` (591/3119) |
| **Taxa de Superdiagnóstico (Over-calling)** | `16.75%` (67/400) | `9.46%` (305/3224) | `8.75%` (282/3224) | `9.23%` (288/3119) |

---

## 3. Visão A — Avaliação por Lâmina/JSON Usando Exclusivamente as Células do JSON (N = 400 JSONs)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |      55 |       4 |       1 |       0 |       0 |       0 |      60
ASC-US               |       2 |      51 |      46 |       2 |       0 |       0 |     101
LSIL                 |       7 |      24 |     129 |       4 |       0 |       0 |     164
ASC-H                |       0 |       0 |       1 |      19 |      10 |       0 |      30
HSIL                 |       0 |       0 |       0 |       5 |      19 |       0 |      24
CEC                  |       0 |       0 |       0 |       0 |       3 |      18 |      21
------------------------------------------------------------------------------------------
Total Predito        |      64 |      79 |     177 |      30 |      32 |      18 |     400
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 60 | 64 | 55 | 9 | 5 | 331 | `91.67%` | `97.35%` | `85.94%` | `98.51%` | `88.71%` | `+0.8902` |
| **ASC-US** | 101 | 79 | 51 | 28 | 50 | 271 | `50.50%` | `90.64%` | `64.56%` | `84.42%` | `56.67%` | `+0.4113` |
| **LSIL** | 164 | 177 | 129 | 48 | 35 | 188 | `78.66%` | `79.66%` | `72.88%` | `84.30%` | `75.66%` | `+0.5832` |
| **ASC-H** | 30 | 30 | 19 | 11 | 11 | 359 | `63.33%` | `97.03%` | `63.33%` | `97.03%` | `63.33%` | `+0.6036` |
| **HSIL** | 24 | 32 | 19 | 13 | 5 | 363 | `79.17%` | `96.54%` | `59.38%` | `98.64%` | `67.86%` | `+0.7571` |
| **CEC** | 21 | 18 | 18 | 0 | 3 | 379 | `85.71%` | `100.00%` | `100.00%` | `99.21%` | `92.31%` | `+0.8571` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1: Triagem (>= ASC-US vs. NILM)** | 331 | 5 | 9 | 55 | `97.35%` | `91.67%` | `98.51%` | `85.94%` | `97.93%` | `94.51%` | `+0.8670` | `404.56` | `0.64` |
| **Corte 2: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 208 | 49 | 31 | 112 | `87.03%` | `69.57%` | `80.93%` | `78.32%` | `83.87%` | `78.30%` | `+0.5791` | `15.34` | `3.61` |
| **Corte 3: Alto Grau / Colposcopia (>= ASC-H vs. < ASC-H)** | 74 | 6 | 1 | 319 | `98.67%` | `98.15%` | `92.50%` | `99.69%` | `95.48%` | `98.41%` | `+0.9448` | `3934.33` | `2.29` |
| **Corte 4: Lesão Franca Alto Grau (>= HSIL vs. < HSIL)** | 40 | 10 | 5 | 345 | `88.89%` | `97.18%` | `80.00%` | `98.57%` | `84.21%` | `93.04%` | `+0.8224` | `276.0` | `1.07` |

---

## 4. Visão B1 — Avaliação por Célula Individual dos JSONs no Estágio 2 (N = 3.224 Células)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     791 |      28 |      15 |      34 |       5 |       0 |     873
ASC-US               |      43 |     152 |      88 |       4 |       0 |       0 |     287
LSIL                 |      72 |     154 |     364 |       3 |       1 |       0 |     594
ASC-H                |      18 |      10 |      26 |     352 |     125 |       1 |     532
HSIL                 |       2 |       5 |       9 |     221 |     627 |       1 |     865
CEC                  |       8 |       1 |       2 |      13 |      20 |      29 |      73
------------------------------------------------------------------------------------------
Total Predito        |     934 |     350 |     504 |     627 |     778 |      31 |    3224
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 934 | 791 | 143 | 82 | 2208 | `90.61%` | `93.92%` | `84.69%` | `96.42%` | `87.55%` | `+0.8452` |
| **ASC-US** | 287 | 350 | 152 | 198 | 135 | 2739 | `52.96%` | `93.26%` | `43.43%` | `95.30%` | `47.72%` | `+0.4622` |
| **LSIL** | 594 | 504 | 364 | 140 | 230 | 2490 | `61.28%` | `94.68%` | `72.22%` | `91.54%` | `66.30%` | `+0.5596` |
| **ASC-H** | 532 | 627 | 352 | 275 | 180 | 2417 | `66.17%` | `89.78%` | `56.14%` | `93.07%` | `60.74%` | `+0.5595` |
| **HSIL** | 865 | 778 | 627 | 151 | 238 | 2208 | `72.49%` | `93.60%` | `80.59%` | `90.27%` | `76.32%` | `+0.6608` |
| **CEC** | 73 | 31 | 29 | 2 | 44 | 3149 | `39.73%` | `99.94%` | `93.55%` | `98.62%` | `55.77%` | `+0.3966` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular: Atipia Epitelial (>= ASC-US vs. NILM)** | 2208 | 82 | 143 | 791 | `93.92%` | `90.61%` | `96.42%` | `84.69%` | `95.15%` | `92.26%` | `+0.8280` | `148.94` | `16.0` |
| **Corte 2 Celular: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 1794 | 146 | 270 | 1014 | `86.92%` | `87.41%` | `92.47%` | `78.97%` | `89.61%` | `87.17%` | `+0.7288` | `46.15` | `36.37` |
| **Corte 3 Celular: Eixo Alto Grau (>= ASC-H vs. < ASC-H)** | 1389 | 47 | 81 | 1707 | `94.49%` | `97.32%` | `96.73%` | `95.47%` | `95.60%` | `95.91%` | `+0.9200` | `622.81` | `8.51` |
| **Corte 4 Celular: Morfologia HSIL+ (>= HSIL vs. < HSIL)** | 677 | 132 | 261 | 2154 | `72.17%` | `94.23%` | `83.68%` | `89.19%` | `77.50%` | `83.20%` | `+0.6956` | `42.33` | `41.69` |

---

## 5. Visão B2 — Avaliação por Célula Individual dos JSONs Pós-Estágio 3 / Regra R5 (N = 3.224 Células)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     791 |      28 |      15 |      35 |       4 |       0 |     873
ASC-US               |      43 |     152 |      88 |       4 |       0 |       0 |     287
LSIL                 |      72 |     154 |     364 |       3 |       1 |       0 |     594
ASC-H                |      18 |      10 |      26 |     375 |     102 |       1 |     532
HSIL                 |       2 |       5 |       9 |     233 |     615 |       1 |     865
CEC                  |       8 |       1 |       2 |      14 |      19 |      29 |      73
------------------------------------------------------------------------------------------
Total Predito        |     934 |     350 |     504 |     664 |     741 |      31 |    3224
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 934 | 791 | 143 | 82 | 2208 | `90.61%` | `93.92%` | `84.69%` | `96.42%` | `87.55%` | `+0.8452` |
| **ASC-US** | 287 | 350 | 152 | 198 | 135 | 2739 | `52.96%` | `93.26%` | `43.43%` | `95.30%` | `47.72%` | `+0.4622` |
| **LSIL** | 594 | 504 | 364 | 140 | 230 | 2490 | `61.28%` | `94.68%` | `72.22%` | `91.54%` | `66.30%` | `+0.5596` |
| **ASC-H** | 532 | 664 | 375 | 289 | 157 | 2403 | `70.49%` | `89.26%` | `56.48%` | `93.87%` | `62.71%` | `+0.5975` |
| **HSIL** | 865 | 741 | 615 | 126 | 250 | 2233 | `71.10%` | `94.66%` | `83.00%` | `89.93%` | `76.59%` | `+0.6576` |
| **CEC** | 73 | 31 | 29 | 2 | 44 | 3149 | `39.73%` | `99.94%` | `93.55%` | `98.62%` | `55.77%` | `+0.3966` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular (Pós-R5): Atipia (>= ASC-US vs. NILM)** | 2208 | 82 | 143 | 791 | `93.92%` | `90.61%` | `96.42%` | `84.69%` | `95.15%` | `92.26%` | `+0.8280` | `148.94` | `16.0` |
| **Corte 2 Celular (Pós-R5): Lesão (>= LSIL vs. < LSIL)** | 1794 | 146 | 270 | 1014 | `86.92%` | `87.41%` | `92.47%` | `78.97%` | `89.61%` | `87.17%` | `+0.7288` | `46.15` | `36.37` |
| **Corte 3 Celular (Pós-R5): Alto Grau (>= ASC-H vs. < ASC-H)** | 1389 | 47 | 81 | 1707 | `94.49%` | `97.32%` | `96.73%` | `95.47%` | `95.60%` | `95.91%` | `+0.9200` | `622.81` | `8.51` |
| **Corte 4 Celular (Pós-R5): HSIL+ (>= HSIL vs. < HSIL)** | 664 | 108 | 274 | 2178 | `70.79%` | `95.28%` | `86.01%` | `88.83%` | `77.66%` | `83.03%` | `+0.7031` | `48.87` | `71.27` |

---

## 6. Diagnóstico Morfométrico das 3.224 Células dos JSONs por Classe Real do CRIC

| Classe Real CRIC | N Células no JSON | $A_{rel}$ Mediana (IIQ) | $N/C$ Mediana (IIQ) | $H_{rel}$ Mediana (IIQ) | Solidez $S_n$ Mediana (IIQ) | Irreg. $I_c$ Mediana (IIQ) | % Halo/Multinuc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | `1.041` (0.728–1.363) | `0.026` (0.015–0.043) | `0.967` (0.768–1.185) | `0.955` (0.945–0.963) | `0.045` (0.037–0.055) | `19.1%` |
| **ASC-US** | 287 | `3.205` (2.399–4.485) | `0.131` (0.091–0.186) | `0.634` (0.468–0.898) | `0.960` (0.941–0.967) | `0.040` (0.033–0.059) | `15.7%` |
| **LSIL** | 594 | `3.259` (2.463–4.696) | `0.140` (0.096–0.199) | `0.872` (0.673–1.071) | `0.949` (0.923–0.963) | `0.051` (0.037–0.077) | `26.3%` |
| **ASC-H** | 532 | `1.917` (1.278–2.674) | `0.532` (0.451–0.626) | `1.113` (0.791–1.530) | `0.950` (0.931–0.962) | `0.050` (0.038–0.069) | `7.1%` |
| **HSIL** | 865 | `1.832` (1.305–2.488) | `0.647` (0.560–0.713) | `1.538` (1.240–1.824) | `0.955` (0.938–0.964) | `0.045` (0.036–0.062) | `8.8%` |
| **CEC** | 73 | `1.220` (0.997–1.761) | `0.351` (0.178–0.539) | `1.537` (1.347–1.762) | `0.917` (0.870–0.945) | `0.083` (0.055–0.130) | `12.3%` |
