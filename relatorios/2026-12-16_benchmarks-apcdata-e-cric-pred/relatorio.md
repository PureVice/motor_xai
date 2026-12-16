# Relatório Consolidado de Benchmarks Externos: `apcdata_benchmark` e `cric_pred_benchmark`

> **Data:** `2026-12-16` | **Versão do Motor:** `v2.2.0` (pós-correções de auditoria) | **Integração:** 100% desacoplada via contrato JSON `SlideInputData`
> **Protocolo:** Análogo aos experimentos realizados no CRIC GT (`2×2` WSI + Perfis, `3 vs 6` classes, Motor Diferenciável PyTorch vs. Baselines ML Tabulares em **Nested 5-Fold Group OOF sem data leakage**, e Transferência Cross-Dataset).

---

## 1. Visão Geral dos Datasets Avaliados

| Dataset | Preparo / Escala | Unidades Avaliáveis | Células TP c/ Núcleo | Calibração Externa | Origem das Máscaras |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CRIC GT** *(referência histórica)* | `CONVENTIONAL` (`0,228 µm/px`) | `400` imagens | `3.224` | Intra-lâmina / 5-Fold | Máscaras Ground Truth CRIC |
| **`cric_pred_benchmark`** | `CONVENTIONAL` (`0,228 µm/px`) | `397/400` imagens (`3` vazias) | `1.659` | LOIO (`external_wsi`, `um2`) | **CellposeSAM FineTunado Cx22** (cross-dataset) |
| **`apcdata_benchmark`** *(novo dataset)* | `LIQUID_BASED` (`mpp = 0`, `px²`) | `398/425` imagens / `87/90` casos | `1.242` | LOCO por `case_id` (`external_wsi`, `px2`) | Máscaras preditas APCDATA |

---

## 2. Experimento 1 — Avaliação Fatorial 2×2 × Perfis do Motor Determinístico (`v2.2.0`)

Comparamos os 4 braços (`A1`: só TP sem calib.; `A2`: só TP calibrado LOCO/LOIO; `B1`: todas as máscaras sem calib.; `B2`: todas as máscaras calibradas) e 3 perfis de regras (`upstream_calibrated`, opt-in `upstream_wsi_calibrated` e `standard_bethesda`).

### 2.1 APCDATA (`by_image`, N=398 imagens / 1.242 células TP)

| Braço | Perfil de Regras | Cell S3 Acc (6c) | Cell S3 MF1 | Cell S3 QWK | Img Acc (6c) | Img QWK (6c) | Img Acc (3G) | Img QWK (3G) | Gland FPs |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1` | `upstream_calibrated` | `66.67%` | `32.16%` | `0.5543` | `30.90%` | `0.1021` | `50.00%` | `0.1320` | `0` |
| `A2` | `upstream_calibrated` | `71.90%` | `32.10%` | `0.5268` | `26.88%` | `0.1347` | `38.44%` | `0.1507` | `0` |
| `A2` | `upstream_wsi_calibrated` | `72.06%` | `32.22%` | `0.5420` | `27.14%` | `0.1253` | `39.70%` | `0.1447` | `0` |
| `A2` | `standard_bethesda` | `69.08%` | `22.53%` | `0.2315` | `20.10%` | `0.0790` | `25.13%` | `0.0995` | `0` |
| `B1` | `upstream_calibrated` | `66.34%` | `32.23%` | `0.5593` | `12.31%` | `0.0082` | `39.45%` | `-0.0004` | `0` |
| `B2` | `upstream_calibrated` | `72.71%` | `34.33%` | `0.5974` | `13.82%` | `0.0418` | `38.94%` | `-0.0019` | `0` |
| `B2` | `upstream_wsi_calibrated` | `72.79%` | `34.74%` | `0.5954` | `13.82%` | `0.0418` | `38.94%` | `-0.0019` | `0` |
| `B2` | `standard_bethesda` | `69.24%` | `22.94%` | `0.2641` | `13.07%` | `-0.0017` | `38.19%` | `0.0011` | `0` |

### 2.2 CRIC Predito Cx22 (`by_image`, N=397 imagens / 1.659 células TP)

| Braço | Perfil de Regras | Cell S3 Acc (6c) | Cell S3 MF1 | Cell S3 QWK | Img Acc (6c) | Img QWK (6c) | Img Acc (3G) | Img QWK (3G) | Gland FPs |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1` | `upstream_calibrated` | `56.48%` | `38.75%` | `0.6027` | `45.84%` | `0.5648` | `65.74%` | `0.5575` | `0` |
| `A2` | `upstream_calibrated` | `56.54%` | `38.71%` | `0.5944` | `45.09%` | `0.5599` | `64.23%` | `0.5468` | `0` |
| `A2` | `upstream_wsi_calibrated` | `55.76%` | `38.06%` | `0.5948` | `44.08%` | `0.5724` | `65.74%` | `0.5595` | `0` |
| `A2` | `standard_bethesda` | `45.57%` | `20.91%` | `0.3630` | `24.69%` | `0.3584` | `36.02%` | `0.3578` | `0` |
| `B1` | `upstream_calibrated` | `55.94%` | `37.77%` | `0.6000` | `10.08%` | `0.1647` | `22.17%` | `0.0046` | `0` |
| `B2` | `upstream_calibrated` | `56.06%` | `38.08%` | `0.5833` | `10.33%` | `0.1415` | `22.17%` | `0.0046` | `0` |
| `B2` | `upstream_wsi_calibrated` | `55.94%` | `37.94%` | `0.5928` | `10.33%` | `0.1415` | `22.17%` | `0.0046` | `0` |
| `B2` | `standard_bethesda` | `46.84%` | `23.81%` | `0.3822` | `9.07%` | `0.1221` | `18.89%` | `0.0011` | `0` |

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

## 4. Experimento 3 — Motor Diferenciável PyTorch vs. Baselines ML Tabulares (Nested 5-Fold Group OOF)

Todos os modelos foram avaliados exatamente nos mesmos 5 folds OOF agrupados por `case_id` (APCDATA, zero leakage entre imagens do mesmo caso) e por `image_id` (CRIC_pred), consumindo as mesmas 19 features morfométricas (`A2` calibrado):

### 4.1 APCDATA A2 (`N=1.242` células / `87` casos, agrupado por `case_id`)

| Modelo / Motor | Cell Acc (6c) | Cell MF1 (6c) | Cell QWK (6c) | Cell Acc (3G) | Cell QWK (3G) | Slide Acc (3G) | Slide QWK (3G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Determinístico `upstream_calibrated` (fixo) | `71.90%` | `32.10%` | `0.5268` | `77.86%` | `0.5642` | `38.44%` | `0.1507` |
| Determinístico `upstream_wsi_calibrated` (fixo) | `72.06%` | `32.22%` | `0.5420` | `78.82%` | `0.5788` | `39.70%` | `0.1447` |
| Motor Diferenciável PyTorch (Época 0 — `standard_bethesda`) | `68.84%` | `22.23%` | `0.2990` | `71.58%` | `0.3292` | `50.14%` | `0.3141` |
| **Motor Diferenciável PyTorch (Treinado Nested 5-Fold OOF)** | `74.07%` | `33.79%` | `0.7616` | `85.75%` | `0.8385` | `72.88%` | `0.7410` |
| Baseline ML Linear (`LinearSoftmax` L2, 5-Fold OOF) | `73.99%` | `36.35%` | `0.6828` | `83.82%` | `0.7847` | `73.15%` | `0.7038` |
| Baseline ML Caixa-Preta (`TabularMLP` 64→32, 5-Fold OOF) | `74.64%` | `37.20%` | `0.7308` | `85.83%` | `0.8308` | `76.44%` | `0.7650` |

### 4.2 CRIC Pred Cx22 A2 (`N=1.659` células / `397` imagens, agrupado por `image_id`)

| Modelo / Motor | Cell Acc (6c) | Cell MF1 (6c) | Cell QWK (6c) | Cell Acc (3G) | Cell QWK (3G) | Slide Acc (3G) | Slide QWK (3G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Determinístico `upstream_calibrated` (fixo) | `56.54%` | `38.71%` | `0.5944` | `71.85%` | `0.6481` | `64.23%` | `0.5468` |
| Determinístico `upstream_wsi_calibrated` (fixo) | `55.76%` | `38.06%` | `0.5948` | `71.25%` | `0.6425` | `65.74%` | `0.5595` |
| Motor Diferenciável PyTorch (Época 0 — `standard_bethesda`) | `49.67%` | `28.72%` | `0.4330` | `58.41%` | `0.4692` | `51.82%` | `0.4850` |
| **Motor Diferenciável PyTorch (Treinado Nested 5-Fold OOF)** | `59.37%` | `44.23%` | `0.8029` | `78.24%` | `0.7996` | `79.95%` | `0.7415` |
| Baseline ML Linear (`LinearSoftmax` L2, 5-Fold OOF) | `60.58%` | `47.37%` | `0.7719` | `78.42%` | `0.7968` | `72.92%` | `0.6604` |
| Baseline ML Caixa-Preta (`TabularMLP` 64→32, 5-Fold OOF) | `63.65%` | `52.64%` | `0.7909` | `80.41%` | `0.7992` | `76.30%` | `0.6704` |

![Experimento 3 — Determinístico vs Diferenciável vs ML](figuras/fig2_deterministico_vs_diferenciavel_vs_ml.png)

![Matrizes de Confusão OOF](figuras/fig3_matrizes_confusao_diferenciavel_oof.png)

---

## 5. Transferência Cross-Dataset (Zero-Shot) e Auditoria XAI de Parâmetros

### 5.1 Transferência Zero-Shot Entre Domínios (Motor Diferenciável PyTorch)

| Origem (Treino) → Alvo (Teste Zero-Shot) | Tipo de Shift | Cell Acc (6c) | Cell MF1 (6c) | Cell QWK (6c) | Cell Acc (3G) | Slide Acc (3G) | Slide QWK (3G) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRIC GT → CRIC Pred A2** | Shift de segmentação (GT → Cx22) | `54.73%` | `39.46%` | `0.7114` | `75.53%` | `70.31%` | `0.6320` |
| **CRIC GT → APCDATA A2** | Shift completo (CPS → LBC, outro dataset) | `71.66%` | `29.36%` | `0.5672` | `78.74%` | `67.12%` | `0.5656` |
| **APCDATA A2 → CRIC Pred A2** | Shift completo inverso (LBC → CPS) | `53.47%` | `34.87%` | `0.7649` | `75.83%` | `70.57%` | `0.6447` |

### 5.2 Auditoria XAI — Limiares Simbólicos Aprendidos (`t_init` → Média ± DP nos 5 Folds)

| Predicado Simbólico | `t_init` (`standard_bethesda`) | APCDATA (LBC) `t` (Média ± DP) | APCDATA `w` | CRIC Pred (CPS) `t` (Média ± DP) | CRIC Pred `w` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `area_ascus` | `2.500` | `1.789 ± 0.164` | `0.685` | `2.361 ± 0.094` | `1.023` |
| `area_lsil` | `3.000` | `2.886 ± 0.180` | `1.008` | `2.530 ± 0.118` | `0.977` |
| `nc_high` | `0.500` | `0.307 ± 0.030` | `1.119` | `0.274 ± 0.036` | `1.105` |
| `nc_hsil_primary` | `0.560` | `0.844 ± 0.118` | `1.179` | `0.891 ± 0.555` | `1.134` |
| `hyper_hsil_primary` | `1.300` | `0.650 ± 0.106` | `0.639` | `1.046 ± 0.462` | `0.841` |
| `irreg_hsil` | `0.120` | `0.174 ± 0.262` | `1.062` | `-0.003 ± 0.038` | `0.952` |

![Transferência Cross-Dataset e Auditoria XAI](figuras/fig4_cross_dataset_transfer_e_xai.png)

---

## 6. Síntese das Conclusões e Próximos Passos

1. **Efeito do Shift de Domínio e de Segmentação no Motor Determinístico Fixo:** Limiares fixos calibrados no CRIC GT sofrem queda quando expostos a outro preparo/dataset (APCDATA Meio Líquido `mpp=0`) ou a máscaras automáticas com alta taxa de FPs (`CellposeSAM Cx22`, `FP@50 = 16.876` citoplasmas em `B1/B2`).
2. **Impacto dos FPs de Segmentação (`A2 → B2`) sob Regra R1 (Máximo):** Pela regra normativa do Bethesda (R1 — máximo de gravidade), falsos positivos de segmentação em `B1/B2` elevam o *over-calling* em nível de imagem/caso. Filtragem de confiança/qualidade por instância na segmentação (Etapa 2, `P2.4`) é o maior multiplicador de ganho end-to-end.
3. **Poder de Adaptação do Motor Diferenciável PyTorch (XAI):** Mantendo os 24 predicados simbólicos interpretáveis, o treinamento Nested 5-Fold OOF sem *data leakage* adapta automaticamente os limiares para o novo domínio (`APCDATA` e `CRIC Pred`), superando o motor determinístico fixo em `Macro-F1` e `QWK` e competindo de perto com os baselines tabulares caixa-preta (`LinearSoftmax` / `TabularMLP`).
4. **Zero Falsos Positivos Glandulares (`P0.3`) e Segurança Pré-Analítica (`P0`):** A auditoria de FPs glandulares e o bloqueio de lâminas vazias (`cells=[]`, 27 imagens no APCDATA e 3 no CRIC_pred) foram verificados end-to-end.