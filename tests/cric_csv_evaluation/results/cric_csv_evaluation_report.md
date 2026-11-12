# Relatório de Avaliação Estatística Restrita aos 400 JSONs de Morfometria vs. Classes Correspondentes no CSV Original CRIC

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
| **Acurácia Global (Exact Match 6 classes)** | **`20.50%`** (82/400) | **`31.39%`** (1012/3224) | **`31.42%`** (1013/3224) | **`32.03%`** (999/3119) |
| **IC 95% (Wilson) da Acurácia** | `[16.83%, 24.73%]` | `[29.81%, 33.01%]` | `[29.84%, 33.04%]` | `[30.41%, 33.69%]` |
| **Acurácia Adjacente (±1 nível ordinal)** | `54.50%` | `52.45%` | `52.45%` | `52.36%` |
| **Acurácia Balanceada (Macro-Recall)** | `27.44%` | `21.40%` | `21.44%` | `21.50%` |
| **Macro F1-Score** | `16.11%` | `13.87%` | `13.87%` | `14.08%` |
| **Weighted F1-Score** | `11.60%` | `18.85%` | `18.85%` | `19.34%` |
| **Macro Precisão (VPP)** | `21.24%` | `19.67%` | `19.08%` | `20.10%` |
| **Macro Especificidade** | `84.44%` | `84.87%` | `84.88%` | `84.90%` |
| **Matthews Correlation Coefficient (MCC)** | `0.1129` | `0.1389` | `0.1398` | `0.1443` |
| **Kappa de Cohen Não-Ponderado** | `0.0685` | `0.0930` | `0.0935` | `0.0948` |
| **Kappa de Cohen Ponderado Linear** | `0.2751` | `0.2102` | `0.2103` | `0.2073` |
| **Quadratic Weighted Kappa (QWK)** | `0.4657` | `0.2711` | `0.2710` | `0.2658` |
| **Erro Médio Absoluto Ordinal (MAE)** | `1.3300` | `1.6417` | `1.6414` | `1.6307` |
| **Taxa de Subdiagnóstico (Under-calling)** | `72.25%` (289/400) | `63.37%` (2043/3224) | `63.40%` (2044/3224) | `63.26%` (1973/3119) |
| **Taxa de Superdiagnóstico (Over-calling)** | `7.25%` (29/400) | `5.24%` (169/3224) | `5.18%` (167/3224) | `4.71%` (147/3119) |

---

## 3. Visão A — Avaliação por Lâmina/JSON Usando Exclusivamente as Células do JSON (N = 400 JSONs)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |      58 |       0 |       1 |       0 |       0 |       1 |      60
ASC-US               |      99 |       0 |       2 |       0 |       0 |       0 |     101
LSIL                 |     146 |      11 |       6 |       0 |       0 |       1 |     164
ASC-H                |       3 |       0 |       2 |      15 |       0 |      10 |      30
HSIL                 |       2 |       0 |       0 |       8 |       0 |      14 |      24
CEC                  |       7 |       0 |       0 |      11 |       0 |       3 |      21
------------------------------------------------------------------------------------------
Total Predito        |     315 |      11 |      11 |      34 |       0 |      29 |     400
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 60 | 315 | 58 | 257 | 2 | 83 | `96.67%` | `24.41%` | `18.41%` | `97.65%` | `30.93%` | `+0.2108` |
| **ASC-US** | 101 | 11 | 0 | 11 | 101 | 288 | `0.00%` | `96.32%` | `0.00%` | `74.04%` | `0.00%` | `-0.0368` |
| **LSIL** | 164 | 11 | 6 | 5 | 158 | 231 | `3.66%` | `97.88%` | `54.55%` | `59.38%` | `6.86%` | `+0.0154` |
| **ASC-H** | 30 | 34 | 15 | 19 | 15 | 351 | `50.00%` | `94.86%` | `44.12%` | `95.90%` | `46.88%` | `+0.4486` |
| **HSIL** | 24 | 0 | 0 | 0 | 24 | 376 | `0.00%` | `100.00%` | `0.00%` | `94.00%` | `0.00%` | `+0.0000` |
| **CEC** | 21 | 29 | 3 | 26 | 18 | 353 | `14.29%` | `93.14%` | `10.34%` | `95.15%` | `12.00%` | `+0.0743` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1: Triagem (>= ASC-US vs. NILM)** | 83 | 2 | 257 | 58 | `24.41%` | `96.67%` | `97.65%` | `18.41%` | `39.06%` | `60.54%` | `+0.1840` | `9.37` | `249.1` |
| **Corte 2: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 70 | 4 | 169 | 157 | `29.29%` | `97.52%` | `94.59%` | `48.16%` | `44.73%` | `63.40%` | `+0.3385` | `16.26` | `155.47` |
| **Corte 3: Alto Grau / Colposcopia (>= ASC-H vs. < ASC-H)** | 61 | 2 | 14 | 323 | `81.33%` | `99.38%` | `96.83%` | `95.85%` | `88.41%` | `90.36%` | `+0.8649` | `703.68` | `7.56` |
| **Corte 4: Lesão Franca Alto Grau (>= HSIL vs. < HSIL)** | 17 | 12 | 28 | 343 | `37.78%` | `96.62%` | `58.62%` | `92.45%` | `45.95%` | `67.20%` | `+0.4191` | `17.35` | `5.62` |

---

## 4. Visão B1 — Avaliação por Célula Individual dos JSONs no Estágio 2 (N = 3.224 Células)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     856 |       1 |       1 |      13 |       0 |       2 |     873
ASC-US               |     283 |       0 |       3 |       1 |       0 |       0 |     287
LSIL                 |     564 |      22 |       7 |       1 |       0 |       0 |     594
ASC-H                |     343 |       0 |       2 |     148 |       2 |      37 |     532
HSIL                 |     499 |       0 |       1 |     257 |       0 |     108 |     865
CEC                  |      62 |       1 |       0 |       9 |       0 |       1 |      73
------------------------------------------------------------------------------------------
Total Predito        |    2607 |      24 |      14 |     429 |       2 |     148 |    3224
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 2607 | 856 | 1751 | 17 | 600 | `98.05%` | `25.52%` | `32.83%` | `97.24%` | `49.20%` | `+0.2357` |
| **ASC-US** | 287 | 24 | 0 | 24 | 287 | 2913 | `0.00%` | `99.18%` | `0.00%` | `91.03%` | `0.00%` | `-0.0082` |
| **LSIL** | 594 | 14 | 7 | 7 | 587 | 2623 | `1.18%` | `99.73%` | `50.00%` | `81.71%` | `2.30%` | `+0.0091` |
| **ASC-H** | 532 | 429 | 148 | 281 | 384 | 2411 | `27.82%` | `89.56%` | `34.50%` | `86.26%` | `30.80%` | `+0.1738` |
| **HSIL** | 865 | 2 | 0 | 2 | 865 | 2357 | `0.00%` | `99.92%` | `0.00%` | `73.15%` | `0.00%` | `-0.0008` |
| **CEC** | 73 | 148 | 1 | 147 | 72 | 3004 | `1.37%` | `95.33%` | `0.68%` | `97.66%` | `0.90%` | `-0.0330` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular: Atipia Epitelial (>= ASC-US vs. NILM)** | 600 | 17 | 1751 | 856 | `25.52%` | `98.05%` | `97.24%` | `32.83%` | `40.43%` | `61.79%` | `+0.2663` | `17.25` | `1698.69` |
| **Corte 2 Celular: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 573 | 20 | 1491 | 1140 | `27.76%` | `98.28%` | `96.63%` | `43.33%` | `43.13%` | `63.02%` | `+0.3225` | `21.91` | `1430.11` |
| **Corte 3 Celular: Eixo Alto Grau (>= ASC-H vs. < ASC-H)** | 562 | 17 | 908 | 1737 | `38.23%` | `99.03%` | `97.06%` | `65.67%` | `54.86%` | `68.63%` | `+0.4835` | `63.24` | `856.32` |
| **Corte 4 Celular: Morfologia HSIL+ (>= HSIL vs. < HSIL)** | 109 | 41 | 829 | 2245 | `11.62%` | `98.21%` | `72.67%` | `73.03%` | `20.04%` | `54.91%` | `+0.2119` | `7.2` | `711.92` |

---

## 5. Visão B2 — Avaliação por Célula Individual dos JSONs Pós-Estágio 3 / Regra R5 (N = 3.224 Células)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     856 |       1 |       1 |      13 |       0 |       2 |     873
ASC-US               |     283 |       0 |       3 |       1 |       0 |       0 |     287
LSIL                 |     564 |      23 |       6 |       1 |       0 |       0 |     594
ASC-H                |     343 |       0 |       2 |     150 |       0 |      37 |     532
HSIL                 |     499 |       0 |       1 |     257 |       0 |     108 |     865
CEC                  |      62 |       1 |       0 |       9 |       0 |       1 |      73
------------------------------------------------------------------------------------------
Total Predito        |    2607 |      25 |      13 |     431 |       0 |     148 |    3224
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 2607 | 856 | 1751 | 17 | 600 | `98.05%` | `25.52%` | `32.83%` | `97.24%` | `49.20%` | `+0.2357` |
| **ASC-US** | 287 | 25 | 0 | 25 | 287 | 2912 | `0.00%` | `99.15%` | `0.00%` | `91.03%` | `0.00%` | `-0.0085` |
| **LSIL** | 594 | 13 | 6 | 7 | 588 | 2623 | `1.01%` | `99.73%` | `46.15%` | `81.69%` | `1.98%` | `+0.0074` |
| **ASC-H** | 532 | 431 | 150 | 281 | 382 | 2411 | `28.20%` | `89.56%` | `34.80%` | `86.32%` | `31.15%` | `+0.1776` |
| **HSIL** | 865 | 0 | 0 | 0 | 865 | 2359 | `0.00%` | `100.00%` | `0.00%` | `73.17%` | `0.00%` | `+0.0000` |
| **CEC** | 73 | 148 | 1 | 147 | 72 | 3004 | `1.37%` | `95.33%` | `0.68%` | `97.66%` | `0.90%` | `-0.0330` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular (Pós-R5): Atipia (>= ASC-US vs. NILM)** | 600 | 17 | 1751 | 856 | `25.52%` | `98.05%` | `97.24%` | `32.83%` | `40.43%` | `61.79%` | `+0.2663` | `17.25` | `1698.69` |
| **Corte 2 Celular (Pós-R5): Lesão (>= LSIL vs. < LSIL)** | 572 | 20 | 1492 | 1140 | `27.71%` | `98.28%` | `96.62%` | `43.31%` | `43.07%` | `62.99%` | `+0.3222` | `21.85` | `1431.11` |
| **Corte 3 Celular (Pós-R5): Alto Grau (>= ASC-H vs. < ASC-H)** | 562 | 17 | 908 | 1737 | `38.23%` | `99.03%` | `97.06%` | `65.67%` | `54.86%` | `68.63%` | `+0.4835` | `63.24` | `856.32` |
| **Corte 4 Celular (Pós-R5): HSIL+ (>= HSIL vs. < HSIL)** | 109 | 39 | 829 | 2247 | `11.62%` | `98.29%` | `73.65%` | `73.05%` | `20.07%` | `54.96%` | `+0.2152` | `7.58` | `717.19` |

---

## 6. Diagnóstico Morfométrico das 3.224 Células dos JSONs por Classe Real do CRIC

| Classe Real CRIC | N Células no JSON | $A_{rel}$ Mediana (IIQ) | $N/C$ Mediana (IIQ) | $H_{rel}$ Mediana (IIQ) | Solidez $S_n$ Mediana (IIQ) | Irreg. $I_c$ Mediana (IIQ) | % Halo/Multinuc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | `0.782` (0.464–1.091) | `0.026` (0.015–0.043) | `1.000` (0.831–1.180) | `0.955` (0.945–0.963) | `0.045` (0.037–0.055) | `19.1%` |
| **ASC-US** | 287 | `1.221` (1.000–1.659) | `0.131` (0.091–0.186) | `0.980` (0.816–1.042) | `0.960` (0.941–0.967) | `0.040` (0.033–0.059) | `15.7%` |
| **LSIL** | 594 | `1.237` (1.000–1.988) | `0.140` (0.096–0.199) | `1.000` (0.847–1.096) | `0.949` (0.923–0.963) | `0.051` (0.037–0.077) | `26.3%` |
| **ASC-H** | 532 | `1.008` (0.855–1.244) | `0.532` (0.451–0.626) | `1.000` (0.881–1.131) | `0.950` (0.931–0.962) | `0.050` (0.038–0.069) | `7.1%` |
| **HSIL** | 865 | `1.000` (0.826–1.207) | `0.647` (0.560–0.713) | `1.000` (0.866–1.132) | `0.955` (0.938–0.964) | `0.045` (0.036–0.062) | `8.8%` |
| **CEC** | 73 | `1.018` (0.816–1.247) | `0.351` (0.178–0.539) | `0.998` (0.889–1.077) | `0.917` (0.870–0.945) | `0.083` (0.055–0.130) | `12.3%` |
