# Relatório Consolidado de Benchmarks Externos: `apcdata_benchmark` e `cric_pred_benchmark`

> **Data:** `2026-12-18` | **Versão do Motor:** `v2.2.0` (pós-correções de auditoria) | **Integração:** 100% desacoplada via contrato JSON `SlideInputData`
> **Protocolo:** Fatorial `2×2` WSI + Perfis, `3 vs 6` classes, Motor Diferenciável PyTorch (`slide_aggregation="max"`) vs. Determinístico vs. Baselines ML Tabulares em **Nested 5-Fold Group OOF sem data leakage**, IC 95% via Cluster Bootstrap (`B=2.000`), testes pareados de McNemar, Transferência Cross-Dataset sem sobreposição de imagens e Estudo de Ablação nos 3 datasets.

> **Nota de Escopo Amostral (`[E4]`):** A validação empírica nos 3 datasets reais (`CRIC GT`, `cric_pred_benchmark` e `apcdata_benchmark`) cobre **exclusivamente a linhagem escamosa** (`n = 0` casos glandulares reais `AGC/AIS/Adenocarcinoma`; a verificação glandular permanece restrita ao conjunto sintético de conformidade de `35` lâminas). No `apcdata_benchmark`, existem apenas **`n = 5` células `CEC`** (`2` casos), motivo pelo qual reportamos obrigatoriamente o suporte `n` por classe, **Macro-F1 de 5 classes (sem CEC)** e o esquema clínico **3G** (`NILM / Baixo / Alto Grau`).

---

## 1. Visão Geral dos Datasets Avaliados

| Dataset | Preparo / Escala | Unidades Avaliáveis | Células TP c/ Núcleo | Suporte Escamoso (`NILM / ASC-US / LSIL / ASC-H / HSIL / CEC`) | Origem das Máscaras |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CRIC GT** *(referência histórica)* | `CONVENTIONAL` (`0,228 µm/px`) | `400` imagens | `3.224` | `873 / 287 / 594 / 532 / 865 / 73` | Máscaras Ground Truth CRIC |
| **`cric_pred_benchmark`** | `CONVENTIONAL` (`0,228 µm/px`) | `397/400` imagens (`3` vazias) | `1.659` | `647 / 138 / 252 / 245 / 348 / 29` | **CellposeSAM FineTunado Cx22** (cross-dataset) |
| **`apcdata_benchmark`** *(novo dataset)* | `LIQUID_BASED` (`mpp = 0`, `px²`) | `398/425` imagens / `87/90` casos | `1.242` | `781 / 96 / 237 / 47 / 76 / 5` | Máscaras preditas APCDATA |

---

## 2. Experimento 1 — Avaliação Fatorial 2×2 × Perfis do Motor Determinístico (`v2.2.0`)

Comparamos os 4 braços (`A1`: só TP sem calib.; `A2`: só TP calibrado LOCO/LOIO; `B1`: todas as máscaras sem calib.; `B2`: todas as máscaras calibradas) e 3 perfis de regras (`upstream_calibrated`, opt-in `upstream_wsi_calibrated` e `standard_bethesda`).

### 2.1 APCDATA (`by_image`, N=398 imagens / 1.242 células TP)

| Braço | Perfil de Regras | Cell S3 Acc (6c) | Cell MF1 (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) | Img Acc (6c) | Img Acc (3G) | Img QWK (3G) | Gland FPs |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1` | `upstream_calibrated` | `66.67%` | `32.16%` | `38.59%` | `0.5543` | `30.90%` | `50.00%` | `0.1320` | `0` |
| `A2` | `upstream_calibrated` | `71.90%` | `32.10%` | `38.53%` | `0.5268` | `26.88%` | `38.44%` | `0.1507` | `0` |
| `A2` | `upstream_wsi_calibrated` | `72.06%` | `32.22%` | `38.67%` | `0.5420` | `27.14%` | `39.70%` | `0.1447` | `0` |
| `A2` | `standard_bethesda` | `69.08%` | `22.53%` | `27.04%` | `0.2315` | `20.10%` | `25.13%` | `0.0995` | `0` |
| `B1` | `upstream_calibrated` | `66.34%` | `32.23%` | `38.67%` | `0.5593` | `12.31%` | `39.45%` | `-0.0004` | `0` |
| `B2` | `upstream_calibrated` | `72.71%` | `34.33%` | `41.20%` | `0.5974` | `13.82%` | `38.94%` | `-0.0019` | `0` |
| `B2` | `upstream_wsi_calibrated` | `72.79%` | `34.74%` | `41.69%` | `0.5954` | `13.82%` | `38.94%` | `-0.0019` | `0` |
| `B2` | `standard_bethesda` | `69.24%` | `22.94%` | `27.53%` | `0.2641` | `13.07%` | `38.19%` | `0.0011` | `0` |

### 2.2 CRIC Predito Cx22 (`by_image`, N=397 imagens / 1.659 células TP)

| Braço | Perfil de Regras | Cell S3 Acc (6c) | Cell MF1 (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) | Img Acc (6c) | Img Acc (3G) | Img QWK (3G) | Gland FPs |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1` | `upstream_calibrated` | `56.48%` | `38.75%` | `46.50%` | `0.6026` | `46.10%` | `65.99%` | `0.5590` | `0` |
| `A2` | `upstream_calibrated` | `56.54%` | `38.71%` | `46.45%` | `0.5944` | `45.09%` | `64.23%` | `0.5468` | `0` |
| `A2` | `upstream_wsi_calibrated` | `55.76%` | `38.06%` | `45.67%` | `0.5948` | `44.08%` | `65.74%` | `0.5595` | `0` |
| `A2` | `standard_bethesda` | `45.57%` | `20.91%` | `25.09%` | `0.3630` | `24.69%` | `36.02%` | `0.3578` | `0` |
| `B1` | `upstream_calibrated` | `56.00%` | `37.83%` | `45.39%` | `0.6000` | `10.08%` | `22.17%` | `0.0046` | `0` |
| `B2` | `upstream_calibrated` | `56.06%` | `38.08%` | `45.69%` | `0.5833` | `10.33%` | `22.17%` | `0.0046` | `0` |
| `B2` | `upstream_wsi_calibrated` | `55.94%` | `37.94%` | `45.53%` | `0.5928` | `10.33%` | `22.17%` | `0.0046` | `0` |
| `B2` | `standard_bethesda` | `46.84%` | `23.81%` | `28.58%` | `0.3822` | `9.07%` | `18.89%` | `0.0011` | `0` |

### 2.3 APCDATA em Nível de Caso (`by_case`, N=87 casos canônicos avaliáveis)

| Braço | Perfil de Regras | Caso Acc (6c) | Caso MF1 (6c) | Caso QWK (6c) | Caso Acc (3G) | Caso QWK (3G) | Corte 3 (`>=ASC-H`) Sens / Spec | Gland FPs |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1` | `upstream_calibrated` | `37.93%` | `28.58%` | `0.5212` | `70.11%` | `0.5015` | `47.06%` / `100.00%` | `0` |
| `A2` | `upstream_calibrated` | `26.44%` | `22.23%` | `0.4330` | `52.87%` | `0.3987` | `55.88%` / `100.00%` | `0` |
| `A2` | `upstream_wsi_calibrated` | `27.59%` | `22.08%` | `0.4255` | `55.17%` | `0.3798` | `55.88%` / `100.00%` | `0` |
| `A2` | `standard_bethesda` | `13.79%` | `10.59%` | `0.2594` | `28.74%` | `0.2406` | `41.18%` / `100.00%` | `0` |
| `B1` | `upstream_calibrated` | `17.24%` | `7.25%` | `0.0348` | `39.08%` | `-0.0096` | `97.06%` / `1.89%` | `0` |
| `B2` | `upstream_calibrated` | `18.39%` | `9.15%` | `0.1153` | `39.08%` | `-0.0096` | `97.06%` / `1.89%` | `0` |
| `B2` | `upstream_wsi_calibrated` | `18.39%` | `9.15%` | `0.1153` | `39.08%` | `-0.0096` | `97.06%` / `1.89%` | `0` |
| `B2` | `standard_bethesda` | `21.84%` | `11.34%` | `0.0638` | `37.93%` | `0.0010` | `97.06%` / `1.89%` | `0` |

![Experimento 1 — Fatorial 2x2 e Perfis](figuras/fig1_comparativo_2x2_perfis.png)

---

## 3. Experimento 2 — 3 Macro-Classes (Esquema 3A) vs. 6 Classes e Impacto dos FPs de Segmentação

Decomposição entre 6 classes Bethesda e 3 macro-níveis clínicos (`NILM`, `Baixo Grau = {ASC-US, LSIL}`, `Alto Grau = {ASC-H, HSIL, CEC}`), incluindo impacto da introdução das máscaras FP (`A2 -> B2`):

| Dataset (`by_image`) | Perfil | Δ Acc 6c (`A2→B2`) | Δ Acc 3G (`A2→B2`) | Δ QWK 6c (`A2→B2`) | Δ Over-Calling (`A2→B2`) | Δ Gland FPs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `apcdata_benchmark` | `upstream_calibrated` | `-13.06 pp` | `+0.50 pp` | `-0.0929` | `+56.53 pp` | `+0` |
| `apcdata_benchmark` | `upstream_wsi_calibrated` | `-13.32 pp` | `-0.76 pp` | `-0.0835` | `+55.28 pp` | `+0` |
| `apcdata_benchmark` | `standard_bethesda` | `-7.03 pp` | `+13.06 pp` | `-0.0807` | `+62.56 pp` | `+0` |
| `cric_pred_benchmark` | `upstream_calibrated` | `-34.76 pp` | `-42.06 pp` | `-0.4184` | `+59.70 pp` | `+0` |
| `cric_pred_benchmark` | `upstream_wsi_calibrated` | `-33.75 pp` | `-43.57 pp` | `-0.4309` | `+58.19 pp` | `+0` |
| `cric_pred_benchmark` | `standard_bethesda` | `-15.62 pp` | `-17.13 pp` | `-0.2363` | `+70.02 pp` | `+0` |

---

## 4. Experimento 3 — Determinístico vs. Motor Diferenciável PyTorch vs. ML Tabular (Nested 5-Fold Group OOF)

Todos os modelos foram avaliados exatamente nos mesmos 5 folds OOF agrupados por `case_id` (APCDATA) e `image_id` (CRIC_pred), consumindo as mesmas 19 features (`A2` calibrado). Em conformidade com `[E2]`, reportamos **ambos** os alvos de lâmina: `meta` (`gt_6c` completo, alinhado ao Exp 1) e `tensor_max` (coorte com núcleo no tensor). Intervalos de confiança de 95% via Cluster Bootstrap (`B = 2.000`) e média ± DP entre os 5 folds.

### 4.1 APCDATA A2 (`N=1.242` células / `87` casos, agrupado por `case_id`)

| Modelo / Motor | Cell Acc (6c) | Cell MF1 (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) [IC 95%] | Fold QWK (Média±DP) | Slide 3G Acc (`meta` / `tensor`) | Slide 3G QWK (`meta` / `tensor`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Determinístico `upstream_calibrated` (pareado) | `71.90%` | `32.10%` | `38.53%` | `0.5268` [0.410, 0.639] | `0.516 ± 0.138` | `41.64%` / `64.93%` | `0.1873` / `0.5102` |
| Diferenciável PyTorch (Época 0 — `standard_bethesda`) | `68.76%` | `21.92%` | `26.30%` | `0.2910` [0.196, 0.380] | `0.278 ± 0.130` | `26.85%` / `49.32%` | `0.1298` / `0.3072` |
| **Diferenciável PyTorch (Treinado Nested 5-Fold OOF)** | `74.96%` | `36.16%` | `43.39%` | `0.7757` [0.714, 0.831] | `0.764 ± 0.091` | `55.07%` / `76.99%` | `0.3189` / `0.7708` |
| Baseline ML Linear (`LinearSoftmax` L2, 5-Fold OOF) | `73.99%` | `36.35%` | `43.62%` | `0.6828` [0.595, 0.755] | `0.672 ± 0.131` | `53.15%` / `73.15%` | `0.2978` / `0.7038` |
| Baseline ML Caixa-Preta (`TabularMLP` 64→32, 5-Fold OOF) | `74.64%` | `37.20%` | `44.64%` | `0.7308` [0.648, 0.803] | `0.714 ± 0.144` | `56.71%` / `76.44%` | `0.3173` / `0.7650` |

#### Testes Estatísticos Pareados (`diff_trained_nested_oof` vs. Referências — apcdata_benchmark)

| Comparação (A = Diferenciável Treinado) | Cell 6c ΔAcc (McNemar p) | Cell 6c ΔQWK [IC 95%] (p_boot) | Cell 6c ΔMF1 (5c) [IC 95%] (p_boot) | Slide `meta` 3G ΔQWK [IC 95%] (p_boot) |
| :--- | :---: | :---: | :---: | :---: |
| vs. Determinístico (`upstream_calibrated`) | `+3.06 pp` (`p=0.0017`) | `+0.2489` [0.157, 0.351] (`p=0.0010`) | `+4.86 pp` [-2.7%, 12.5%] (`p=0.1829`) | `+0.1316` [0.059, 0.228] (`p=0.0010`) |
| vs. Diferenciável Época 0 | `+6.20 pp` (`p=0.0000`) | `+0.4847` [0.415, 0.564] (`p=0.0010`) | `+17.08 pp` [10.0%, 24.3%] (`p=0.0010`) | `+0.1891` [0.086, 0.330] (`p=0.0010`) |
| vs. `LinearSoftmax` OOF | `+0.97 pp` (`p=0.4368`) | `+0.0929` [0.037, 0.152] (`p=0.0040`) | `-0.23 pp` [-6.6%, 6.6%] (`p=0.9445`) | `+0.0211` [-0.026, 0.065] (`p=0.3578`) |
| vs. `TabularMLP` OOF | `+0.32 pp` (`p=0.8202`) | `+0.0449` [-0.004, 0.101] (`p=0.0730`) | `-1.25 pp` [-6.3%, 3.6%] (`p=0.5577`) | `+0.0016` [-0.041, 0.043] (`p=0.9765`) |

### 4.2 CRIC Pred Cx22 A2 (`N=1.659` células / `397` imagens, agrupado por `image_id`)

| Modelo / Motor | Cell Acc (6c) | Cell MF1 (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) [IC 95%] | Fold QWK (Média±DP) | Slide 3G Acc (`meta` / `tensor`) | Slide 3G QWK (`meta` / `tensor`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Determinístico `upstream_calibrated` (pareado) | `56.54%` | `38.71%` | `46.45%` | `0.5944` [0.519, 0.656] | `0.592 ± 0.027` | `66.15%` / `71.88%` | `0.5882` / `0.6347` |
| Diferenciável PyTorch (Época 0 — `standard_bethesda`) | `49.31%` | `28.25%` | `33.90%` | `0.4276` [0.350, 0.502] | `0.428 ± 0.032` | `44.01%` / `50.26%` | `0.4111` / `0.4547` |
| **Diferenciável PyTorch (Treinado Nested 5-Fold OOF)** | `60.10%` | `44.89%` | `49.55%` | `0.7972` [0.746, 0.837] | `0.793 ± 0.047` | `74.22%` / `78.39%` | `0.6766` / `0.7228` |
| Baseline ML Linear (`LinearSoftmax` L2, 5-Fold OOF) | `60.58%` | `47.37%` | `50.61%` | `0.7719` [0.722, 0.813] | `0.769 ± 0.040` | `68.49%` / `72.92%` | `0.6128` / `0.6604` |
| Baseline ML Caixa-Preta (`TabularMLP` 64→32, 5-Fold OOF) | `63.65%` | `52.64%` | `55.44%` | `0.7909` [0.742, 0.829] | `0.785 ± 0.058` | `72.40%` / `76.30%` | `0.6265` / `0.6704` |

#### Testes Estatísticos Pareados (`diff_trained_nested_oof` vs. Referências — cric_pred_benchmark)

| Comparação (A = Diferenciável Treinado) | Cell 6c ΔAcc (McNemar p) | Cell 6c ΔQWK [IC 95%] (p_boot) | Cell 6c ΔMF1 (5c) [IC 95%] (p_boot) | Slide `meta` 3G ΔQWK [IC 95%] (p_boot) |
| :--- | :---: | :---: | :---: | :---: |
| vs. Determinístico (`upstream_calibrated`) | `+3.56 pp` (`p=0.0003`) | `+0.2028` [0.135, 0.275] (`p=0.0010`) | `+3.10 pp` [-1.6%, 7.3%] (`p=0.1869`) | `+0.0884` [0.029, 0.152] (`p=0.0080`) |
| vs. Diferenciável Época 0 | `+10.79 pp` (`p=0.0000`) | `+0.3696` [0.290, 0.449] (`p=0.0010`) | `+15.65 pp` [10.8%, 20.3%] (`p=0.0010`) | `+0.2655` [0.200, 0.336] (`p=0.0010`) |
| vs. `LinearSoftmax` OOF | `-0.48 pp` (`p=0.7210`) | `+0.0253` [-0.003, 0.053] (`p=0.0780`) | `-1.06 pp` [-6.9%, 5.1%] (`p=0.7456`) | `+0.0638` [0.009, 0.126] (`p=0.0320`) |
| vs. `TabularMLP` OOF | `-3.56 pp` (`p=0.0058`) | `+0.0063` [-0.016, 0.031] (`p=0.5867`) | `-5.90 pp` [-13.2%, 1.4%] (`p=0.1509`) | `+0.0501` [-0.008, 0.108] (`p=0.0910`) |

![Experimento 3 — Determinístico vs Diferenciável vs ML](figuras/fig2_deterministico_vs_diferenciavel_vs_ml.png)

![Matrizes de Confusão OOF](figuras/fig3_matrizes_confusao_diferenciavel_oof.png)

---

## 5. Transferência Cross-Dataset (Zero-Shot, Zero Overlap) e Auditoria XAI de Parâmetros

### 5.1 Transferência Zero-Shot Entre Domínios (Motor Diferenciável PyTorch)

> **`[E1]` Correção de Vazamento:** `CRIC GT → CRIC Pred A2` agora executa em protocolo **5-Fold OOF pareado por `image_id`** (treino apenas nas imagens fora do fold k; teste exclusivamente no fold k de `CRIC Pred`), garantindo zero sobreposição de imagens.

| Origem (Treino) → Alvo (Teste Zero-Shot) | Protocolo / Shift | Cell Acc (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) [IC 95%] | Slide 3G Acc (`meta` / `tensor`) | Slide 3G QWK (`meta` / `tensor`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CRIC GT → CRIC Pred A2** | 5-Fold OOF pareado por `image_id` (GT → Cx22) | `57.14%` | `45.85%` | `0.7442` [0.690, 0.784] | `63.54%` / `69.27%` | `0.5945` / `0.6371` |
| **CRIC GT → APCDATA A2** | Cross-dataset CPS → LBC (`use_obscuration_cec=True`) | `72.87%` | `39.93%` | `0.5164` [0.404, 0.612] | `37.53%` / `60.27%` | `0.1790` / `0.4446` |
| **CRIC GT → APCDATA A2 (sem obsc.)** | Cross-dataset CPS → LBC (`use_obscuration_cec=False`) | `72.54%` | `38.56%` | `0.6179` [0.514, 0.713] | `40.82%` / `63.56%` | `0.2474` / `0.5664` |
| **APCDATA A2 → CRIC Pred A2** | Cross-dataset LBC → CPS | `53.59%` | `42.38%` | `0.7682` [0.713, 0.810] | `66.15%` / `70.57%` | `0.6264` / `0.6562` |

### 5.2 Auditoria XAI — Limiares Simbólicos Aprendidos (`t_init` → Média ± DP nos 5 Folds)

| Predicado Simbólico | `t_init` (`standard_bethesda`) | APCDATA (LBC) `t` (Média ± DP) | APCDATA `w` | CRIC Pred (CPS) `t` (Média ± DP) | CRIC Pred `w` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `area_ascus` | `2.500` | `1.713 ± 0.212` | `0.624` | `2.366 ± 0.073` | `0.987` |
| `area_lsil` | `3.000` | `2.984 ± 0.182` | `0.990` | `2.701 ± 0.070` | `0.861` |
| `nc_high` | `0.500` | `0.324 ± 0.028` | `1.067` | `0.266 ± 0.028` | `1.025` |
| `nc_hsil_primary` | `0.560` | `0.326 ± 0.378` | `0.987` | `0.560 ± 0.445` | `1.001` |
| `hyper_hsil_primary` | `1.300` | `0.660 ± 0.211` | `0.567` | `1.134 ± 0.282` | `0.935` |
| `irreg_hsil` | `0.120` | `0.155 ± 0.215` | `1.052` | `0.055 ± 0.052` | `0.906` |

![Transferência Cross-Dataset e Auditoria XAI](figuras/fig4_cross_dataset_transfer_e_xai.png)

---

## 6. Estudo de Ablação Controlado (`[E5]` — 5-Fold OOF nos 3 Datasets)

Avaliação controlada de 6 variantes sobre exatamente os mesmos 5 folds OOF em `CRIC GT`, `APCDATA A2` e `CRIC Pred A2`:

| Dataset | Variante de Ablação | Cell Acc (6c) | Cell MF1 (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) [IC 95%] | Slide 3G Acc | Slide 3G QWK |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CRIC GT | `full_default` | `72.49%` | `63.18%` | `68.55%` | `0.8693` [0.809, 0.907] | `94.75%` | `0.9137` |
| CRIC GT | `fixed_symbolic_head` | `71.81%` | `63.34%` | `67.62%` | `0.8618` [0.808, 0.897] | `91.00%` | `0.8493` |
| CRIC GT | `diagonal_head_only` | `71.65%` | `63.16%` | `67.30%` | `0.8718` [0.818, 0.906] | `94.75%` | `0.9017` |
| CRIC GT | `no_ordinal_loss` | `72.05%` | `62.36%` | `67.84%` | `0.8681` [0.808, 0.906] | `94.75%` | `0.9137` |
| CRIC GT | `cell_only_training` | `72.89%` | `63.08%` | `68.29%` | `0.8761` [0.818, 0.913] | `93.75%` | `0.9007` |
| CRIC GT | `no_obscuration_cec` | `71.43%` | `61.92%` | `67.05%` | `0.8669` [0.811, 0.904] | `95.25%` | `0.9091` |
| APCDATA A2 | `full_default` | `74.96%` | `36.16%` | `43.39%` | `0.7757` [0.714, 0.831] | `55.07%` | `0.3189` |
| APCDATA A2 | `fixed_symbolic_head` | `72.95%` | `32.13%` | `38.56%` | `0.7181` [0.642, 0.785] | `37.81%` | `0.2046` |
| APCDATA A2 | `diagonal_head_only` | `74.15%` | `32.32%` | `38.78%` | `0.7299` [0.671, 0.782] | `51.78%` | `0.2807` |
| APCDATA A2 | `no_ordinal_loss` | `75.68%` | `38.08%` | `45.69%` | `0.7727` [0.701, 0.835] | `54.79%` | `0.3147` |
| APCDATA A2 | `cell_only_training` | `74.07%` | `35.15%` | `42.17%` | `0.7740` [0.702, 0.832] | `55.34%` | `0.3105` |
| APCDATA A2 | `no_obscuration_cec` | `74.07%` | `33.93%` | `40.72%` | `0.7793` [0.710, 0.839] | `56.16%` | `0.3336` |
| CRIC Pred A2 | `full_default` | `60.10%` | `44.89%` | `49.55%` | `0.7972` [0.746, 0.837] | `74.22%` | `0.6766` |
| CRIC Pred A2 | `fixed_symbolic_head` | `57.44%` | `43.40%` | `47.54%` | `0.7410` [0.689, 0.783] | `57.29%` | `0.5321` |
| CRIC Pred A2 | `diagonal_head_only` | `59.61%` | `46.89%` | `49.61%` | `0.7914` [0.744, 0.828] | `63.02%` | `0.5860` |
| CRIC Pred A2 | `no_ordinal_loss` | `59.55%` | `43.46%` | `49.30%` | `0.7922` [0.740, 0.833] | `73.70%` | `0.6707` |
| CRIC Pred A2 | `cell_only_training` | `59.13%` | `45.48%` | `48.39%` | `0.7975` [0.751, 0.834] | `70.83%` | `0.6667` |
| CRIC Pred A2 | `no_obscuration_cec` | `59.61%` | `45.50%` | `49.66%` | `0.7902` [0.739, 0.830] | `73.96%` | `0.6711` |

---

## 7. Síntese das Conclusões e Próximos Passos

1. **Efeito do Shift de Domínio e de Segmentação no Motor Determinístico Fixo:** Limiares fixos calibrados no CRIC GT sofrem queda quando expostos a outro preparo/dataset (APCDATA Meio Líquido `mpp=0`) ou a máscaras automáticas com alta taxa de FPs (`CellposeSAM Cx22`, `FP@50 = 16.876` citoplasmas em `B1/B2`).
2. **Impacto dos FPs de Segmentação (`A2 → B2`) sob Regra R1 (Máximo):** Pela regra normativa do Bethesda (R1 — máximo de gravidade), falsos positivos de segmentação em `B1/B2` elevam o *over-calling* em nível de imagem/caso. Filtragem de confiança/qualidade por instância na segmentação (Etapa 2, `P2.4`) é o maior multiplicador de ganho end-to-end.
3. **Poder de Adaptação do Motor Diferenciável PyTorch (XAI):** Mantendo os 24 predicados simbólicos interpretáveis e agregação `max` imune à saturação (`[P2]`), o treinamento Nested 5-Fold OOF sem *data leakage* adapta automaticamente os limiares para o novo domínio (`APCDATA` e `CRIC Pred`), superando o motor determinístico fixo com significância estatística pareada e competindo de perto com baselines caixa-preta (`LinearSoftmax` / `TabularMLP`).
4. **Zero Falsos Positivos Glandulares (`P0.3`) e Segurança Pré-Analítica (`P0`):** A auditoria de FPs glandulares e o bloqueio de lâminas vazias (`cells=[]`, 27 imagens no APCDATA e 3 no CRIC_pred) foram verificados end-to-end; casos glandulares reais (`n=0`) permanecem escopo futuro (`P2.4`).