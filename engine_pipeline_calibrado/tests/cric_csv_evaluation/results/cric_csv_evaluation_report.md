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
| **Acurácia Global (Exact Match 6 classes)** | **`73.00%`** (292/400) | **`71.81%`** (2315/3224) | **`72.15%`** (2326/3224) | **`71.82%`** (2240/3119) |
| **IC 95% (Wilson) da Acurácia** | `[68.45%, 77.12%]` | `[70.23%, 73.33%]` | `[70.57%, 73.67%]` | `[70.21%, 73.37%]` |
| **Acurácia Adjacente (±1 nível ordinal)** | `97.50%` | `93.80%` | `93.77%` | `94.07%` |
| **Acurácia Balanceada (Macro-Recall)** | `75.29%` | `63.94%` | `64.43%` | `64.00%` |
| **Macro F1-Score** | `74.26%` | `65.77%` | `66.14%` | `65.91%` |
| **Weighted F1-Score** | `72.50%` | `71.94%` | `72.33%` | `71.91%` |
| **Macro Precisão (VPP)** | `74.33%` | `71.83%` | `72.29%` | `72.40%` |
| **Macro Especificidade** | `93.60%` | `94.20%` | `94.29%` | `94.21%` |
| **Matthews Correlation Coefficient (MCC)** | `0.6340` | `0.6428` | `0.6484` | `0.6436` |
| **Kappa de Cohen Não-Ponderado** | `0.6318` | `0.6414` | `0.6463` | `0.6421` |
| **Kappa de Cohen Ponderado Linear** | `0.7821` | `0.7917` | `0.7930` | `0.7947` |
| **Quadratic Weighted Kappa (QWK)** | `0.8934` | `0.8749` | `0.8750` | `0.8796` |
| **Erro Médio Absoluto Ordinal (MAE)** | `0.2950` | `0.3747` | `0.3713` | `0.3684` |
| **Taxa de Subdiagnóstico (Under-calling)** | `10.50%` (42/400) | `18.80%` (606/3224) | `19.17%` (618/3224) | `19.01%` (593/3119) |
| **Taxa de Superdiagnóstico (Over-calling)** | `16.50%` (66/400) | `9.40%` (303/3224) | `8.68%` (280/3224) | `9.17%` (286/3119) |

---

## 3. Visão A — Avaliação por Lâmina/JSON Usando Exclusivamente as Células do JSON (N = 400 JSONs)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |      57 |       2 |       1 |       0 |       0 |       0 |      60
ASC-US               |       2 |      51 |      46 |       2 |       0 |       0 |     101
LSIL                 |       7 |      24 |     128 |       5 |       0 |       0 |     164
ASC-H                |       0 |       0 |       1 |      19 |      10 |       0 |      30
HSIL                 |       0 |       0 |       0 |       5 |      19 |       0 |      24
CEC                  |       0 |       0 |       0 |       0 |       3 |      18 |      21
------------------------------------------------------------------------------------------
Total Predito        |      66 |      77 |     176 |      31 |      32 |      18 |     400
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 60 | 66 | 57 | 9 | 3 | 331 | `95.00%` | `97.35%` | `86.36%` | `99.10%` | `90.48%` | `+0.9235` |
| **ASC-US** | 101 | 77 | 51 | 26 | 50 | 273 | `50.50%` | `91.30%` | `66.23%` | `84.52%` | `57.30%` | `+0.4180` |
| **LSIL** | 164 | 176 | 128 | 48 | 36 | 188 | `78.05%` | `79.66%` | `72.73%` | `83.93%` | `75.29%` | `+0.5771` |
| **ASC-H** | 30 | 31 | 19 | 12 | 11 | 358 | `63.33%` | `96.76%` | `61.29%` | `97.02%` | `62.30%` | `+0.6009` |
| **HSIL** | 24 | 32 | 19 | 13 | 5 | 363 | `79.17%` | `96.54%` | `59.38%` | `98.64%` | `67.86%` | `+0.7571` |
| **CEC** | 21 | 18 | 18 | 0 | 3 | 379 | `85.71%` | `100.00%` | `100.00%` | `99.21%` | `92.31%` | `+0.8571` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1: Triagem (>= ASC-US vs. NILM)** | 331 | 3 | 9 | 57 | `97.35%` | `95.00%` | `99.10%` | `86.36%` | `98.22%` | `96.18%` | `+0.8884` | `698.78` | `2.08` |
| **Corte 2: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 208 | 49 | 31 | 112 | `87.03%` | `69.57%` | `80.93%` | `78.32%` | `83.87%` | `78.30%` | `+0.5791` | `15.34` | `3.61` |
| **Corte 3: Alto Grau / Colposcopia (>= ASC-H vs. < ASC-H)** | 74 | 7 | 1 | 318 | `98.67%` | `97.85%` | `91.36%` | `99.69%` | `94.87%` | `98.26%` | `+0.9374` | `3361.71` | `3.12` |
| **Corte 4: Lesão Franca Alto Grau (>= HSIL vs. < HSIL)** | 40 | 10 | 5 | 345 | `88.89%` | `97.18%` | `80.00%` | `98.57%` | `84.21%` | `93.04%` | `+0.8224` | `276.0` | `1.07` |

---

## 4. Visão B1 — Avaliação por Célula Individual dos JSONs no Estágio 2 (N = 3.224 Células)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     793 |      27 |      14 |      34 |       5 |       0 |     873
ASC-US               |      42 |     155 |      86 |       4 |       0 |       0 |     287
LSIL                 |      72 |     157 |     359 |       5 |       1 |       0 |     594
ASC-H                |      18 |      11 |      25 |     352 |     125 |       1 |     532
HSIL                 |       2 |       5 |       9 |     221 |     627 |       1 |     865
CEC                  |       8 |       1 |       2 |      13 |      20 |      29 |      73
------------------------------------------------------------------------------------------
Total Predito        |     935 |     356 |     495 |     629 |     778 |      31 |    3224
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 935 | 793 | 142 | 80 | 2209 | `90.84%` | `93.96%` | `84.81%` | `96.51%` | `87.72%` | `+0.8480` |
| **ASC-US** | 287 | 356 | 155 | 201 | 132 | 2736 | `54.01%` | `93.16%` | `43.54%` | `95.40%` | `48.21%` | `+0.4716` |
| **LSIL** | 594 | 495 | 359 | 136 | 235 | 2494 | `60.44%` | `94.83%` | `72.53%` | `91.39%` | `65.93%` | `+0.5527` |
| **ASC-H** | 532 | 629 | 352 | 277 | 180 | 2415 | `66.17%` | `89.71%` | `55.96%` | `93.06%` | `60.64%` | `+0.5588` |
| **HSIL** | 865 | 778 | 627 | 151 | 238 | 2208 | `72.49%` | `93.60%` | `80.59%` | `90.27%` | `76.32%` | `+0.6608` |
| **CEC** | 73 | 31 | 29 | 2 | 44 | 3149 | `39.73%` | `99.94%` | `93.55%` | `98.62%` | `55.77%` | `+0.3966` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular: Atipia Epitelial (>= ASC-US vs. NILM)** | 2209 | 80 | 142 | 793 | `93.96%` | `90.84%` | `96.51%` | `84.81%` | `95.22%` | `92.40%` | `+0.8304` | `154.2` | `16.76` |
| **Corte 2 Celular: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 1790 | 143 | 274 | 1017 | `86.72%` | `87.67%` | `92.60%` | `78.78%` | `89.57%` | `87.20%` | `+0.7287` | `46.46` | `40.53` |
| **Corte 3 Celular: Eixo Alto Grau (>= ASC-H vs. < ASC-H)** | 1389 | 49 | 81 | 1705 | `94.49%` | `97.21%` | `96.59%` | `95.46%` | `95.53%` | `95.85%` | `+0.9188` | `596.69` | `7.39` |
| **Corte 4 Celular: Morfologia HSIL+ (>= HSIL vs. < HSIL)** | 677 | 132 | 261 | 2154 | `72.17%` | `94.23%` | `83.68%` | `89.19%` | `77.50%` | `83.20%` | `+0.6956` | `42.33` | `41.69` |

---

## 5. Visão B2 — Avaliação por Célula Individual dos JSONs Pós-Estágio 3 / Regra R5 (N = 3.224 Células)

### Matriz de Confusão 6x6 (Linhas: Classe Real no CSV Filtrado | Colunas: Predição do Motor)
```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     793 |      27 |      14 |      35 |       4 |       0 |     873
ASC-US               |      42 |     155 |      86 |       4 |       0 |       0 |     287
LSIL                 |      72 |     157 |     359 |       5 |       1 |       0 |     594
ASC-H                |      18 |      11 |      25 |     375 |     102 |       1 |     532
HSIL                 |       2 |       5 |       9 |     233 |     615 |       1 |     865
CEC                  |       8 |       1 |       2 |      14 |      19 |      29 |      73
------------------------------------------------------------------------------------------
Total Predito        |     935 |     356 |     495 |     666 |     741 |      31 |    3224
------------------------------------------------------------------------------------------
```

### Métricas por Classe Bethesda

| Classe | N Real | N Predito | TP | FP | FN | TN | Sensibilidade (Recall) | Especificidade | Precisão (VPP) | VPN | F1-Score | Youden J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 935 | 793 | 142 | 80 | 2209 | `90.84%` | `93.96%` | `84.81%` | `96.51%` | `87.72%` | `+0.8480` |
| **ASC-US** | 287 | 356 | 155 | 201 | 132 | 2736 | `54.01%` | `93.16%` | `43.54%` | `95.40%` | `48.21%` | `+0.4716` |
| **LSIL** | 594 | 495 | 359 | 136 | 235 | 2494 | `60.44%` | `94.83%` | `72.53%` | `91.39%` | `65.93%` | `+0.5527` |
| **ASC-H** | 532 | 666 | 375 | 291 | 157 | 2401 | `70.49%` | `89.19%` | `56.31%` | `93.86%` | `62.60%` | `+0.5968` |
| **HSIL** | 865 | 741 | 615 | 126 | 250 | 2233 | `71.10%` | `94.66%` | `83.00%` | `89.93%` | `76.59%` | `+0.6576` |
| **CEC** | 73 | 31 | 29 | 2 | 44 | 3149 | `39.73%` | `99.94%` | `93.55%` | `98.62%` | `55.77%` | `+0.3966` |

### Cortes Clínicos Binários (Bethesda TBS 2014)

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | VPN | F1-Score | Bal. Acc | MCC | DOR | McNemar $\chi^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular (Pós-R5): Atipia (>= ASC-US vs. NILM)** | 2209 | 80 | 142 | 793 | `93.96%` | `90.84%` | `96.51%` | `84.81%` | `95.22%` | `92.40%` | `+0.8304` | `154.2` | `16.76` |
| **Corte 2 Celular (Pós-R5): Lesão (>= LSIL vs. < LSIL)** | 1790 | 143 | 274 | 1017 | `86.72%` | `87.67%` | `92.60%` | `78.78%` | `89.57%` | `87.20%` | `+0.7287` | `46.46` | `40.53` |
| **Corte 3 Celular (Pós-R5): Alto Grau (>= ASC-H vs. < ASC-H)** | 1389 | 49 | 81 | 1705 | `94.49%` | `97.21%` | `96.59%` | `95.46%` | `95.53%` | `95.85%` | `+0.9188` | `596.69` | `7.39` |
| **Corte 4 Celular (Pós-R5): HSIL+ (>= HSIL vs. < HSIL)** | 664 | 108 | 274 | 2178 | `70.79%` | `95.28%` | `86.01%` | `88.83%` | `77.66%` | `83.03%` | `+0.7031` | `48.87` | `71.27` |

---

## 6. Diagnóstico Morfométrico das 3.224 Células dos JSONs por Classe Real do CRIC

| Classe Real CRIC | N Células no JSON | $A_{rel}$ Mediana (IIQ) | $N/C$ Mediana (IIQ) | $H_{rel}$ Mediana (IIQ) | Solidez $S_n$ Mediana (IIQ) | Irreg. $I_c$ Mediana (IIQ) | % Halo/Multinuc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | `1.026` (0.686–1.320) | `0.026` (0.015–0.043) | `0.971` (0.771–1.197) | `0.955` (0.945–0.963) | `0.045` (0.037–0.055) | `19.1%` |
| **ASC-US** | 287 | `3.191` (2.392–4.485) | `0.131` (0.091–0.186) | `0.634` (0.468–0.894) | `0.960` (0.941–0.967) | `0.040` (0.033–0.059) | `15.7%` |
| **LSIL** | 594 | `3.213` (2.412–4.618) | `0.140` (0.096–0.199) | `0.871` (0.674–1.073) | `0.949` (0.923–0.963) | `0.051` (0.037–0.077) | `26.3%` |
| **ASC-H** | 532 | `1.917` (1.278–2.674) | `0.532` (0.451–0.626) | `1.113` (0.788–1.530) | `0.950` (0.931–0.962) | `0.050` (0.038–0.069) | `7.1%` |
| **HSIL** | 865 | `1.832` (1.305–2.488) | `0.647` (0.560–0.713) | `1.538` (1.240–1.824) | `0.955` (0.938–0.964) | `0.045` (0.036–0.062) | `8.8%` |
| **CEC** | 73 | `1.220` (0.997–1.761) | `0.351` (0.178–0.539) | `1.537` (1.347–1.762) | `0.917` (0.870–0.945) | `0.083` (0.055–0.130) | `12.3%` |
