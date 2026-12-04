# Relatório Científico de Validação Cruzada sem Data Leakage (Base CRIC — 400 Lâminas / 3.224 Células)

## 1. Protocolo Metodológico (Zero Vazamento de Dados)
- **Versão do Motor:** `2.2.0` (`config/thresholds.yaml`)
- **Unidade de Particionamento:** `slide_id` (`400` imagens independentes, `3224` células pareadas 1-para-1 ao CSV original do CRIC).
- **Validação Cruzada:** **5-Fold Estratificada por Classe Máxima Bethesda da Lâmina** (`seed=42`), garantindo que todas as células de uma mesma imagem permaneçam juntas no mesmo fold.
- **Calibração Estrita Intra-Fold:** Em cada fold $k$, as âncoras de coorte (`A_ref`, `OD_ref`, `E_ref`) são estimadas de forma **não-supervisionada** apenas nos folds de treino ($\neq k$), e um conjunto **parcimonioso de 11 limiares monotônicos** é ajustado exclusivamente no treino antes da avaliação *out-of-fold* no fold de teste $k$.
- **Limitação conhecida da base CRIC:** O CSV oficial do CRIC identifica imagens (`image_id`), mas não informa `patient_id`; além disso, todas as 400 imagens provêm do mesmo protocolo/microscópio. O Regime 3 testa explicitamente o deslocamento óptico simulado *cross-lab*.

---

## 2. Comparação Executiva dos Regimes de Avaliação

| Regime | Vazamento? | Params Ajustados | Slide Acc | Slide QWK | Slide Macro-F1 | Cell S3 Acc | Cell S3 QWK | Cell S3 Macro-F1 | HSIL Sens (`>=HSIL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Zero-Shot Normativo Bethesda (5-Fold OOF)** | Não | `0` | `46.25%` | `0.6250` | `40.01%` | `47.15%` | `0.6074` | `32.56%` | `22.39%` |
| **2. Parcimonioso 5-Fold Out-of-Fold CV (Principal)** | **Não** | `11` | **`70.00%`** | **`0.8743`** | **`70.66%`** | **`70.56%`** | **`0.8723`** | **`63.89%`** | **`65.46%`** |
| **4. Histórico Estático `thresholds.yaml` (Ressubstituição)** | *Sim (In-Sample)* | `~40+` | `72.75%` | `0.8920` | `74.09%` | `72.15%` | `0.8749` | `66.11%` | `70.79%` |

> **Gap de Generalização (Treino vs. Out-of-Fold no Regime 2):** Slide Acc = `74.19% ± 1.08%` (Treino) vs. `70.07% ± 5.09%` (Teste) — diferença de **`+4.12 pp`**. Cell S3 Macro-F1 = `65.60% ± 1.41%` (Treino) vs. `62.99% ± 6.36%` (Teste) — diferença de **`+2.61 pp`**.

---

## 3. Estabilidade por Fold (Treino vs. Teste Held-Out)

| Fold | Treino / Teste (Lâminas) | Âncoras Não-Sup. (`A_ref`, `OD_ref`, `E_ref`) | Slide Acc (Treino vs. Teste) | Slide QWK (Treino vs. Teste) | Cell S3 Macro-F1 (Treino vs. Teste) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `318` / `82` | `743.5 px²` / `0.497` / `3.380` | `76.1%` vs. **`63.4%`** | `0.901` vs. **`0.855`** | `67.2%` vs. **`59.6%`** |
| 1 | `320` / `80` | `744.5 px²` / `0.500` / `3.361` | `73.8%` vs. **`70.0%`** | `0.892` vs. **`0.864`** | `65.7%` vs. **`64.4%`** |
| 2 | `320` / `80` | `745.0 px²` / `0.512` / `3.303` | `73.4%` vs. **`72.5%`** | `0.891` vs. **`0.869`** | `63.3%` vs. **`73.2%`** |
| 3 | `320` / `80` | `737.0 px²` / `0.501` / `3.331` | `73.8%` vs. **`67.5%`** | `0.894` vs. **`0.859`** | `66.1%` vs. **`61.1%`** |
| 4 | `322` / `78` | `728.0 px²` / `0.502` / `3.322` | `73.9%` vs. **`76.9%`** | `0.884` vs. **`0.928`** | `65.7%` vs. **`56.6%`** |

### Estabilidade dos 11 Limiares Aprendidos entre Folds

| Parâmetro | Média ± Desvio | Min – Max | Valores por Fold |
| :--- | :---: | :---: | :--- |
| `lg_arel_ascus` | `1.6400 ± 0.2191` | `1.4 – 1.8` | `[1.4, 1.8, 1.8, 1.4, 1.8]` |
| `lg_nc_ascus` | `0.0520 ± 0.0110` | `0.04 – 0.06` | `[0.06, 0.04, 0.04, 0.06, 0.06]` |
| `lg_arel_lsil` | `2.0400 ± 0.0894` | `2.0 – 2.2` | `[2.0, 2.0, 2.0, 2.0, 2.2]` |
| `lg_lsil_od` | `0.6900 ± 0.0548` | `0.65 – 0.75` | `[0.65, 0.75, 0.65, 0.75, 0.65]` |
| `hg_nc_direct` | `0.4440 ± 0.0329` | `0.42 – 0.48` | `[0.48, 0.42, 0.42, 0.42, 0.48]` |
| `hg_nc_small` | `0.2800 ± 0.0000` | `0.28 – 0.28` | `[0.28, 0.28, 0.28, 0.28, 0.28]` |
| `hsil_nc` | `0.5480 ± 0.0335` | `0.5 – 0.58` | `[0.5, 0.54, 0.58, 0.54, 0.58]` |
| `hsil_od` | `1.0400 ± 0.0548` | `1.0 – 1.1` | `[1.1, 1.1, 1.0, 1.0, 1.0]` |
| `cec_obsc_min` | `30.0000 ± 0.0000` | `30.0 – 30.0` | `[30.0, 30.0, 30.0, 30.0, 30.0]` |
| `cec_ic_cell_min` | `0.2000 ± 0.0000` | `0.2 – 0.2` | `[0.2, 0.2, 0.2, 0.2, 0.2]` |
| `cec_od_min` | `0.9700 ± 0.0447` | `0.95 – 1.05` | `[1.05, 0.95, 0.95, 0.95, 0.95]` |

---

## 4. Resultados Agregados Out-of-Fold — Nível de Lâmina (N = 400 Lâminas)

- **Acurácia Global (Exact Match):** `70.00%` (280/400) — IC 95% Wilson: `[65.34%, 74.28%]`
- **QWK / MCC / Macro-F1:** `0.8743` / `0.5929` / `70.66%`

```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |      52 |       5 |       3 |       0 |       0 |       0 |      60
ASC-US               |       2 |      42 |      53 |       4 |       0 |       0 |     101
LSIL                 |       7 |      20 |     132 |       5 |       0 |       0 |     164
ASC-H                |       0 |       0 |       1 |      16 |      13 |       0 |      30
HSIL                 |       0 |       0 |       0 |       4 |      20 |       0 |      24
CEC                  |       0 |       0 |       0 |       0 |       3 |      18 |      21
------------------------------------------------------------------------------------------
Total Predito        |      61 |      67 |     189 |      29 |      36 |      18 |     400
------------------------------------------------------------------------------------------
```

| Classe | N Real | N Pred | Sensibilidade | Especificidade | VPP (Prec) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 60 | 61 | `86.67%` | `97.35%` | `85.25%` | `85.95%` |
| **ASC-US** | 101 | 67 | `41.58%` | `91.64%` | `62.69%` | `50.00%` |
| **LSIL** | 164 | 189 | `80.49%` | `75.85%` | `69.84%` | `74.79%` |
| **ASC-H** | 30 | 29 | `53.33%` | `96.49%` | `55.17%` | `54.24%` |
| **HSIL** | 24 | 36 | `83.33%` | `95.74%` | `55.56%` | `66.67%` |
| **CEC** | 21 | 18 | `85.71%` | `100.00%` | `100.00%` | `92.31%` |

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | F1-Score | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1: Triagem (>= ASC-US vs. NILM)** | 331 | 8 | 9 | 52 | `97.35%` | `86.67%` | `97.64%` | `97.50%` | `+0.8345` |
| **Corte 2: Lesão Intraepitelial (>= LSIL vs. < LSIL)** | 212 | 60 | 27 | 101 | `88.70%` | `62.73%` | `77.94%` | `82.97%` | `+0.5407` |
| **Corte 3: Alto Grau / Colposcopia (>= ASC-H vs. < ASC-H)** | 74 | 9 | 1 | 316 | `98.67%` | `97.23%` | `89.16%` | `93.67%` | `+0.9230` |
| **Corte 4: Lesão Franca Alto Grau (>= HSIL vs. < HSIL)** | 41 | 13 | 4 | 342 | `91.11%` | `96.34%` | `75.93%` | `82.83%` | `+0.8086` |

---

## 5. Resultados Agregados Out-of-Fold — Nível Celular Pós-Regra R5 (N = 3.224 Células)

- **Acurácia Global (Exact Match):** `70.56%` (2275/3224) — IC 95% Wilson: `[68.97%, 72.11%]`
- **QWK / MCC / Macro-F1:** `0.8723` / `0.6293` / `63.89%`

```text
------------------------------------------------------------------------------------------
GT (JSON/CSV) \ Pred |    NILM |  ASC-US |    LSIL |   ASC-H |    HSIL |     CEC |   Total
------------------------------------------------------------------------------------------
NILM                 |     771 |      35 |      20 |      44 |       3 |       0 |     873
ASC-US               |      41 |     133 |     108 |       5 |       0 |       0 |     287
LSIL                 |      69 |     130 |     389 |       5 |       1 |       0 |     594
ASC-H                |       4 |       4 |      29 |     384 |     110 |       1 |     532
HSIL                 |       0 |       3 |      12 |     276 |     573 |       1 |     865
CEC                  |      10 |       0 |       1 |      22 |      15 |      25 |      73
------------------------------------------------------------------------------------------
Total Predito        |     895 |     305 |     559 |     736 |     702 |      27 |    3224
------------------------------------------------------------------------------------------
```

| Classe | N Real | N Pred | Sensibilidade | Especificidade | VPP (Prec) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 873 | 895 | `88.32%` | `94.73%` | `86.15%` | `87.22%` |
| **ASC-US** | 287 | 305 | `46.34%` | `94.14%` | `43.61%` | `44.93%` |
| **LSIL** | 594 | 559 | `65.49%` | `93.54%` | `69.59%` | `67.48%` |
| **ASC-H** | 532 | 736 | `72.18%` | `86.92%` | `52.17%` | `60.57%` |
| **HSIL** | 865 | 702 | `66.24%` | `94.53%` | `81.62%` | `73.13%` |
| **CEC** | 73 | 27 | `34.25%` | `99.94%` | `92.59%` | `50.00%` |

| Corte Clínico | TP | FP | FN | TN | Sensibilidade | Especificidade | VPP | F1-Score | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte 1 Celular (Pós-R5): Atipia (>= ASC-US vs. NILM)** | 2227 | 102 | 124 | 771 | `94.73%` | `88.32%` | `95.62%` | `95.17%` | `+0.8240` |
| **Corte 2 Celular (Pós-R5): Lesão (>= LSIL vs. < LSIL)** | 1844 | 180 | 220 | 980 | `89.34%` | `84.48%` | `91.11%` | `90.22%` | `+0.7330` |
| **Corte 3 Celular (Pós-R5): Alto Grau (>= ASC-H vs. < ASC-H)** | 1407 | 58 | 63 | 1696 | `95.71%` | `96.69%` | `96.04%` | `95.88%` | `+0.9243` |
| **Corte 4 Celular (Pós-R5): HSIL+ (>= HSIL vs. < HSIL)** | 614 | 115 | 324 | 2171 | `65.46%` | `94.97%` | `84.22%` | `73.67%` | `+0.6561` |

---

## 6. Teste Cross-Lab Out-of-Fold (Deslocamento Óptico de Laboratório / Corante)

| Cenário Óptico | Sem `external_wsi` (Slide Acc / Cell QWK / HSIL Sens) | Com `external_wsi` Preservado (Slide Acc / Cell QWK / HSIL Sens) |
| :--- | :---: | :---: |
| **Lab Claro (OD x0.55 | OD_ref~0.27)** | `61.00%` / `0.7909` / **`14.39%`** | `69.75%` / `0.8727` / **`65.46%`** |
| **Lab CRIC (OD x1.00 | OD_ref~0.50)** | `70.00%` / `0.8723` / **`65.46%`** | `69.75%` / `0.8727` / **`65.46%`** |
| **Lab Escuro (OD x1.75 | OD_ref~0.87)** | `66.00%` / `0.8797` / **`76.76%`** | `69.75%` / `0.8727` / **`65.46%`** |
