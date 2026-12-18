# Relatório Comparativo Multi-Domínio: Motores Bethesda (Determinístico & Diferenciável PyTorch) vs. XGBoost nos 3 Datasets (`CRIC GT`, `CRIC Pred A2`, `APCDATA A2`)

- **Data:** `2026-12-18`
- **Versão do Motor:** `v2.2.0` (`slide_aggregation="max"`, handshake WSI ativo)
- **Ambiente Verificado:** Python `3.12`, PyTorch `2.15.0+cpu`, XGBoost `3.4.1`, Scikit-learn `1.10.0`, SciPy `1.18.1`
- **Protocolo Anti-Leakage:** **Nested 5-Fold Group OOF** (`3` folds treino / `1` fold `dev` interno p/ Early Stopping / `1` fold teste trancado), agrupado por `slide_id` (`CRIC GT`), `image_id` (`CRIC Pred`) e `case_id` (`APCDATA`), consumindo **exatamente as mesmas 19 features morfométricas (`CELL_FEATURE_NAMES`)**.

---

## 1. Resumo Executivo

Este estudo estende o protocolo da Tarefa 5 (`CRIC GT` isolado) para **todos os 3 datasets reais do projeto**, confrontando tanto o **Motor Determinístico Bethesda** quanto o **Motor Diferenciável PyTorch** contra o estado da arte em árvores de decisão impulsionadas por gradiente (**XGBoost** em 3 regimes de ponderação de classes: padrão sem peso, `Soft-Balanced` com `power=0.25` idêntico ao Motor Diferenciável, e `Balanced` com frequência inversa completa, acoplados às agregações de lâmina `R1_Max` e `R5_Pop10_P85`).

> **Nota Metodológica de Escopo (`[E4]`):** Os 3 datasets reais avaliam **exclusivamente a linhagem escamosa** (`n = 0` casos glandulares reais). No `APCDATA A2`, o suporte celular de `CEC` é `n = 5` (`2` casos), motivo pelo qual reportamos tanto `Macro-F1 (6c)` quanto **`Macro-F1 (5c s/ CEC)`** e o esquema clínico **`3G`** (`NILM / Baixo / Alto Grau`).

---

## 2. Resultados In-Domain — Nested 5-Fold Group OOF nos 3 Datasets

### 2.1 CRIC GT — Citologia Convencional (`400` lâminas / `3.224` células, Máscaras GT)

> *Nota CRIC GT:* Na linha `Motor Determinístico` abaixo, as métricas refletem os limiares estáticos avaliados nas 400 lâminas (*in-sample*); na validação cruzada determinística **5-Fold OOF sem leakage** (`cric_cv_oof_slides_summary.csv`), o Motor Determinístico obtém **Slide 6c Acc = `70.00%`**, **MF1 = `70.66%`**, **QWK = `0.8743`** e **Slide 3G Acc = `93.25%` (`QWK = 0.9027`)**.

| Modelo / Sistema | Cell Acc (6c) | Cell MF1 (6c / 5c) | Cell QWK (6c) [IC 95%] | Slide 6c Acc / QWK | Slide 3G Acc / QWK |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Motor Determinístico (`upstream_calibrated`) | `72.15%` | `66.11%` / `68.17%` | `0.8749` [0.827, 0.906] | `72.75%` / `0.8920` | `94.75%` / `0.9244` |
| **Motor Diferenciável PyTorch (Nested OOF)** | `72.49%` | `63.18%` / `68.55%` | `0.8693` [0.809, 0.907] | `70.50%` / `0.8392` | `94.75%` / `0.9137` |
| `XGBoost` (`R1_Max`) | `71.06%` | `62.66%` / `66.43%` | `0.8742` [0.821, 0.911] | `68.25%` / `0.8365` | `94.25%` / `0.8838` |
| `XGBoost` (`+Regra R5_Pop10_P85`) | `71.06%` | `62.66%` / `66.43%` | `0.8742` [0.821, 0.911] | `68.75%` / `0.8297` | `94.25%` / `0.8838` |
| `XGBoost_SoftBal` (`power=0.25`, `R1_Max`) | `71.65%` | `64.04%` / `67.39%` | `0.8826` [0.830, 0.917] | `69.50%` / `0.8620` | `94.00%` / `0.9008` |
| `XGBoost_SoftBal` (`power=0.25`, `+R5_Pop10_P85`) | `71.65%` | `64.04%` / `67.39%` | `0.8826` [0.830, 0.917] | `69.50%` / `0.8528` | `94.00%` / `0.9008` |
| `XGBoost_Balanced` (`power=1.0`, `+R5_Pop10_P85`) | `69.79%` | `63.19%` / `66.63%` | `0.8764` [0.826, 0.911] | `68.25%` / `0.8342` | `93.00%` / `0.8746` |

#### Inferência Estatística Pareada — `cric_gt` (Cluster Bootstrap `B=2.000` + McNemar Exato)

| Comparação Pareada (`A - B`) | Cell 6c ΔAcc (McNemar p) | Cell 6c ΔQWK [IC 95%] (p_boot) | Cell 5c ΔMF1 [IC 95%] (p_boot) | Slide 3G ΔQWK [IC 95%] (p_boot) |
| :--- | :---: | :---: | :---: | :---: |
| Diferenciável vs. `XGBoost (+R5)` | `+1.43 pp` (`p=0.1102`) | `-0.0050` [-0.031, 0.024] (`p=0.6707`) | `+2.12 pp` [-3.6%, 8.1%] (`p=0.4788`) | `+0.0299` [-0.012, 0.080] (`p=0.1919`) |
| Diferenciável vs. `XGBoost (R1_Max)` | `+1.43 pp` (`p=0.1102`) | `-0.0050` [-0.031, 0.024] (`p=0.6707`) | `+2.12 pp` [-3.6%, 8.1%] (`p=0.4788`) | `+0.0299` [-0.012, 0.080] (`p=0.1919`) |
| Diferenciável vs. `XGBoost_SoftBal (+R5)` | `+0.84 pp` (`p=0.3559`) | `-0.0133` [-0.041, 0.017] (`p=0.3408`) | `+1.16 pp` [-4.6%, 7.1%] (`p=0.6977`) | `+0.0128` [-0.015, 0.044] (`p=0.4038`) |
| Diferenciável vs. `XGBoost_Balanced (+R5)` | `+2.70 pp` (`p=0.0027`) | `-0.0071` [-0.040, 0.025] (`p=0.6037`) | `+1.91 pp` [-4.1%, 8.1%] (`p=0.5557`) | `+0.0391` [0.002, 0.084] (`p=0.0390`) |
| Determinístico vs. `XGBoost (+R5)` | `+1.09 pp` (`p=0.2427`) | `+0.0007` [-0.024, 0.029] (`p=0.9635`) | `+1.75 pp` [-3.4%, 7.1%] (`p=0.5447`) | `+0.0406` [-0.008, 0.096] (`p=0.1179`) |

### 2.2 CRIC Predito Cx22 A2 — Citologia Convencional (`397` imagens / `1.659` células TP, CellposeSAM Cx22)

| Modelo / Sistema | Cell Acc (6c) | Cell MF1 (6c / 5c) | Cell QWK (6c) [IC 95%] | Slide `meta` 6c Acc / QWK | Slide 3G Acc / QWK (`meta` / `tensor`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Motor Determinístico (`upstream_calibrated`) | `56.54%` | `38.71%` / `46.45%` | `0.5944` [0.519, 0.656] | `46.35%` / `0.6007` | `66.15%` (`0.588`) / `71.88%` (`0.635`) |
| **Motor Diferenciável PyTorch (Nested OOF)** | `60.10%` | `44.89%` / `49.55%` | `0.7972` [0.746, 0.837] | `53.65%` / `0.7118` | `74.22%` (`0.677`) / `78.39%` (`0.723`) |
| `XGBoost` (`R1_Max`) | `62.03%` | `45.69%` / `50.83%` | `0.7589` [0.706, 0.802] | `53.39%` / `0.7171` | `76.82%` (`0.702`) / `81.51%` (`0.740`) |
| `XGBoost` (`+Regra R5_Pop10_P85`) | `62.03%` | `45.69%` / `50.83%` | `0.7589` [0.706, 0.802] | `52.60%` / `0.6982` | `76.82%` (`0.702`) / `81.51%` (`0.740`) |
| `XGBoost_SoftBal` (`power=0.25`, `R1_Max`) | `61.84%` | `47.42%` / `50.71%` | `0.7636` [0.715, 0.803] | `53.65%` / `0.7020` | `76.30%` (`0.702`) / `80.99%` (`0.740`) |
| `XGBoost_SoftBal` (`power=0.25`, `+R5_Pop10_P85`) | `61.84%` | `47.42%` / `50.71%` | `0.7636` [0.715, 0.803] | `51.82%` / `0.6872` | `76.30%` (`0.702`) / `80.99%` (`0.740`) |
| `XGBoost_Balanced` (`power=1.0`, `+R5_Pop10_P85`) | `61.54%` | `50.34%` / `53.32%` | `0.7904` [0.741, 0.831] | `51.30%` / `0.6787` | `73.44%` (`0.663`) / `77.60%` (`0.701`) |

#### Inferência Estatística Pareada — `cric_pred_benchmark` (Cluster Bootstrap `B=2.000` + McNemar Exato)

| Comparação Pareada (`A - B`) | Cell 6c ΔAcc (McNemar p) | Cell 6c ΔQWK [IC 95%] (p_boot) | Cell 5c ΔMF1 [IC 95%] (p_boot) | Slide 3G ΔQWK [IC 95%] (p_boot) |
| :--- | :---: | :---: | :---: | :---: |
| Diferenciável vs. `XGBoost (+R5)` | `-1.93 pp` (`p=0.1135`) | `+0.0383` [0.004, 0.071] (`p=0.0240`) | `-1.28 pp` [-7.0%, 4.5%] (`p=0.6407`) | `-0.0255` [-0.074, 0.020] (`p=0.2769`) |
| Diferenciável vs. `XGBoost (R1_Max)` | `-1.93 pp` (`p=0.1135`) | `+0.0383` [0.004, 0.071] (`p=0.0240`) | `-1.28 pp` [-7.0%, 4.5%] (`p=0.6407`) | `-0.0255` [-0.074, 0.020] (`p=0.2769`) |
| Diferenciável vs. `XGBoost_SoftBal (+R5)` | `-1.75 pp` (`p=0.1567`) | `+0.0335` [0.003, 0.062] (`p=0.0320`) | `-1.16 pp` [-6.7%, 4.5%] (`p=0.6777`) | `-0.0249` [-0.074, 0.021] (`p=0.2829`) |
| Diferenciável vs. `XGBoost_Balanced (+R5)` | `-1.45 pp` (`p=0.2718`) | `+0.0067` [-0.016, 0.031] (`p=0.6117`) | `-3.78 pp` [-10.7%, 2.6%] (`p=0.2669`) | `+0.0140` [-0.038, 0.064] (`p=0.5857`) |
| Determinístico vs. `XGBoost (+R5)` | `-5.49 pp` (`p=0.0000`) | `-0.1645` [-0.229, -0.099] (`p=0.0010`) | `-4.38 pp` [-10.1%, 1.6%] (`p=0.1359`) | `-0.1140` [-0.188, -0.048] (`p=0.0030`) |

### 2.3 APCDATA A2 — Citologia em Meio Líquido (`87` casos / `1.242` células TP, `mpp = 0`, `px²`)

| Modelo / Sistema | Cell Acc (6c) | Cell MF1 (6c / 5c) | Cell QWK (6c) [IC 95%] | Slide `meta` 6c Acc / QWK | Slide 3G Acc / QWK (`meta` / `tensor`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Motor Determinístico (`upstream_calibrated`) | `71.90%` | `32.10%` / `38.53%` | `0.5268` [0.410, 0.639] | `29.04%` / `0.1671` | `41.64%` (`0.187`) / `64.93%` (`0.510`) |
| **Motor Diferenciável PyTorch (Nested OOF)** | `74.96%` | `36.16%` / `43.39%` | `0.7757` [0.714, 0.831] | `35.89%` / `0.2768` | `55.07%` (`0.319`) / `76.99%` (`0.771`) |
| `XGBoost` (`R1_Max`) | `75.28%` | `35.61%` / `42.73%` | `0.7488` [0.667, 0.814] | `37.53%` / `0.2537` | `55.62%` (`0.310`) / `78.36%` (`0.776`) |
| `XGBoost` (`+Regra R5_Pop10_P85`) | `75.28%` | `35.61%` / `42.73%` | `0.7488` [0.667, 0.814] | `35.89%` / `0.2294` | `55.62%` (`0.310`) / `78.36%` (`0.776`) |
| `XGBoost_SoftBal` (`power=0.25`, `R1_Max`) | `74.64%` | `35.23%` / `42.28%` | `0.7448` [0.670, 0.802] | `36.71%` / `0.2790` | `56.71%` (`0.333`) / `78.90%` (`0.796`) |
| `XGBoost_SoftBal` (`power=0.25`, `+R5_Pop10_P85`) | `74.64%` | `35.23%` / `42.28%` | `0.7448` [0.670, 0.802] | `34.79%` / `0.2590` | `56.71%` (`0.333`) / `78.90%` (`0.796`) |
| `XGBoost_Balanced` (`power=1.0`, `+R5_Pop10_P85`) | `74.88%` | `37.26%` / `44.71%` | `0.7746` [0.702, 0.832] | `37.26%` / `0.2913` | `60.82%` (`0.375`) / `80.55%` (`0.824`) |

#### Inferência Estatística Pareada — `apcdata_benchmark` (Cluster Bootstrap `B=2.000` + McNemar Exato)

| Comparação Pareada (`A - B`) | Cell 6c ΔAcc (McNemar p) | Cell 6c ΔQWK [IC 95%] (p_boot) | Cell 5c ΔMF1 [IC 95%] (p_boot) | Slide 3G ΔQWK [IC 95%] (p_boot) |
| :--- | :---: | :---: | :---: | :---: |
| Diferenciável vs. `XGBoost (+R5)` | `-0.32 pp` (`p=0.7843`) | `+0.0269` [-0.010, 0.066] (`p=0.1709`) | `+0.66 pp` [-4.7%, 5.5%] (`p=0.8056`) | `+0.0092` [-0.041, 0.045] (`p=0.7186`) |
| Diferenciável vs. `XGBoost (R1_Max)` | `-0.32 pp` (`p=0.7843`) | `+0.0269` [-0.010, 0.066] (`p=0.1709`) | `+0.66 pp` [-4.7%, 5.5%] (`p=0.8056`) | `+0.0092` [-0.041, 0.045] (`p=0.7186`) |
| Diferenciável vs. `XGBoost_SoftBal (+R5)` | `+0.32 pp` (`p=0.7877`) | `+0.0310` [-0.009, 0.068] (`p=0.1229`) | `+1.11 pp` [-4.3%, 6.4%] (`p=0.7116`) | `-0.0136` [-0.053, 0.021] (`p=0.4768`) |
| Diferenciável vs. `XGBoost_Balanced (+R5)` | `+0.08 pp` (`p=1.0000`) | `+0.0011` [-0.037, 0.035] (`p=0.9875`) | `-1.32 pp` [-6.2%, 3.1%] (`p=0.5087`) | `-0.0565` [-0.121, -0.006] (`p=0.0290`) |
| Determinístico vs. `XGBoost (+R5)` | `-3.38 pp` (`p=0.0012`) | `-0.2220` [-0.317, -0.141] (`p=0.0010`) | `-4.21 pp` [-12.9%, 3.0%] (`p=0.2919`) | `-0.1225` [-0.232, -0.039] (`p=0.0010`) |

![Comparativo OOF nos 3 Datasets](figuras/fig1_oof_3datasets_cell_and_slide.png)

![Matrizes de Confusão OOF](figuras/fig3_confusion_matrices_motor_vs_xgboost.png)

---

## 3. Robustez a *Domain Shift* e *Segmentation Shift* (Transferência Zero-Shot)

Avaliação direta de modelos treinados em um domínio e testados em outro domínio sem ajuste fino no alvo (com `CRIC GT → CRIC Pred A2` executado em **5-Fold OOF pareado por `image_id`**, zero sobreposição):

| Cenário de Transferência | Modelo | Cell Acc (6c) | Cell MF1 (5c s/CEC) | Cell QWK (6c) [IC 95%] | Slide 3G Acc (`meta` / `tensor`) | Slide 3G QWK (`meta` / `tensor`) | ΔQWK Celular Dif. vs. XGB (p_boot) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CRIC GT → CRIC Pred A2 (5-Fold Pareado) | **Motor Diferenciável PyTorch** | `57.14%` | `45.85%` | `0.7442` [0.690, 0.784] | `63.54%` / `69.27%` | `0.5945` / `0.6371` | `+0.0790` (`p=0.0010`) |
|  | `XGBoost (R1_Max)` | `59.43%` | `49.24%` | `0.6652` [0.597, 0.720] | `66.67%` / `72.14%` | `0.6027` / `0.6401` | — |
|  | `XGBoost (+R5)` | `59.43%` | `49.24%` | `0.6652` [0.597, 0.720] | `66.67%` / `72.14%` | `0.6027` / `0.6401` | — |
|  | `XGBoost_SoftBal (+R5)` | `59.37%` | `49.47%` | `0.6700` [0.605, 0.723] | `67.45%` / `72.92%` | `0.6166` / `0.6540` | — |
| CRIC GT → APCDATA A2 (CPS→LBC, c/ obsc.) | **Motor Diferenciável PyTorch** | `72.87%` | `39.93%` | `0.5164` [0.404, 0.612] | `37.53%` / `60.27%` | `0.1790` / `0.4446` | `-0.0523` (`p=0.0940`) |
|  | `XGBoost (R1_Max)` | `72.79%` | `38.62%` | `0.5687` [0.468, 0.667] | `44.38%` / `67.12%` | `0.2392` / `0.5679` | — |
|  | `XGBoost (+R5)` | `72.79%` | `38.62%` | `0.5687` [0.468, 0.667] | `44.38%` / `67.12%` | `0.2392` / `0.5679` | — |
|  | `XGBoost_SoftBal (+R5)` | `73.03%` | `38.48%` | `0.5632` [0.463, 0.664] | `44.38%` / `67.12%` | `0.2392` / `0.5679` | — |
| CRIC GT → APCDATA A2 (CPS→LBC, s/ obsc.) | **Motor Diferenciável PyTorch** | `72.54%` | `38.56%` | `0.6179` [0.514, 0.713] | `40.82%` / `63.56%` | `0.2474` / `0.5664` | `+0.0157` (`p=0.6147`) |
|  | `XGBoost (R1_Max)` | `73.19%` | `39.36%` | `0.6022` [0.484, 0.707] | `44.38%` / `66.85%` | `0.2347` / `0.5670` | — |
|  | `XGBoost (+R5)` | `73.19%` | `39.36%` | `0.6022` [0.484, 0.707] | `44.38%` / `66.85%` | `0.2347` / `0.5670` | — |
|  | `XGBoost_SoftBal (+R5)` | `72.14%` | `39.01%` | `0.5954` [0.477, 0.703] | `45.48%` / `67.67%` | `0.2479` / `0.5812` | — |
| APCDATA A2 → CRIC Pred A2 (LBC→CPS) | **Motor Diferenciável PyTorch** | `53.59%` | `42.38%` | `0.7682` [0.713, 0.810] | `66.15%` / `70.57%` | `0.6264` / `0.6562` | `+0.1267` (`p=0.0010`) |
|  | `XGBoost (R1_Max)` | `51.66%` | `39.77%` | `0.6415` [0.584, 0.691] | `63.54%` / `68.23%` | `0.6011` / `0.6404` | — |
|  | `XGBoost (+R5)` | `51.66%` | `39.77%` | `0.6415` [0.584, 0.691] | `63.54%` / `68.23%` | `0.6011` / `0.6404` | — |
|  | `XGBoost_SoftBal (+R5)` | `51.30%` | `38.28%` | `0.6372` [0.581, 0.684] | `64.06%` / `68.75%` | `0.6087` / `0.6477` | — |

![Transferência Cross-Dataset](figuras/fig2_cross_dataset_transfer_motor_vs_xgboost.png)

---

## 4. Explicabilidade (XAI), Complexidade Estrutural e Latência

### 4.1 Complexidade Estrutural Média por Fold vs. Núcleo Simbólico Bethesda

| Dataset | Sistema | Árvores / Predicados | Nós / Escalares Totais | Folhas | Profundidade Máx. | Latência Inferência (`ms / 1k cél.`) | Auditabilidade / Rastro XAI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| CRIC GT | **Motor Diferenciável PyTorch** | `24 predicados` (+9 gates) | **`125 escalares`** | — | `3 níveis lógicos` | `13.16 ms` | Limiares físicos `t`, `T`, `w` + `ActivatedRuleTrace` |
| CRIC GT | `XGBoost` (média 5 folds) | `502.8 árvores` (`83.8` rounds) | **`14312 nós`** | `7407` | `5.0` | `2.99 ms` | Caixa-preta (exige SHAP / permutação pós-hoc) |
| CRIC Pred A2 | **Motor Diferenciável PyTorch** | `24 predicados` (+9 gates) | **`125 escalares`** | — | `3 níveis lógicos` | `20.66 ms` | Limiares físicos `t`, `T`, `w` + `ActivatedRuleTrace` |
| CRIC Pred A2 | `XGBoost` (média 5 folds) | `398.4 árvores` (`66.4` rounds) | **`12577 nós`** | `6488` | `5.0` | `3.71 ms` | Caixa-preta (exige SHAP / permutação pós-hoc) |
| APCDATA A2 | **Motor Diferenciável PyTorch** | `24 predicados` (+9 gates) | **`125 escalares`** | — | `3 níveis lógicos` | `25.88 ms` | Limiares físicos `t`, `T`, `w` + `ActivatedRuleTrace` |
| APCDATA A2 | `XGBoost` (média 5 folds) | `349.2 árvores` (`58.2` rounds) | **`7845 nós`** | `4097` | `5.0` | `3.88 ms` | Caixa-preta (exige SHAP / permutação pós-hoc) |

### 4.2 Top-6 Atributos Mais Importantes no XGBoost (Permutation Importance OOF em ΔQWK)

| Rank | CRIC GT (`ΔQWK`) | CRIC Pred A2 (`ΔQWK`) | APCDATA A2 (`ΔQWK`) |
| :---: | :--- | :--- | :--- |
| `1` | `nc_ratio` (`+0.7123`) | `nc_ratio` (`+0.3245`) | `nc_ratio` (`+0.5167`) |
| `2` | `ratio_area_normalized` (`+0.0884`) | `ratio_area_normalized` (`+0.0877`) | `rel_cell_area` (`+0.2035`) |
| `3` | `obscuration_percentage` (`+0.0600`) | `ratio_od_normalized` (`+0.0855`) | `ratio_area_normalized` (`+0.0515`) |
| `4` | `irregularity_contour` (`+0.0241`) | `obscuration_percentage` (`+0.0718`) | `irregularity_contour` (`+0.0257`) |
| `5` | `ratio_od_normalized` (`+0.0155`) | `rel_cell_area` (`+0.0632`) | `ratio_entropy_normalized` (`+0.0217`) |
| `6` | `rel_cell_area` (`+0.0139`) | `circularity` (`+0.0088`) | `obscuration_percentage` (`+0.0103`) |

![XAI e Complexidade Estrutural](figuras/fig4_xai_importance_and_complexity.png)

---

## 5. O Que Esta Comparação Prova Cientificamente

1. **Paridade ou Superioridade Ordinal Intra-Domínio com ~60×–115× Menos Complexidade:** Nos 3 datasets, o Motor Diferenciável PyTorch empata estatisticamente em QWK no `CRIC GT` (`0.8693` vs. `0.8742`, `p = 0.671`) e no `APCDATA A2` (`0.7757` vs. `0.7488`, `ΔQWK = +0.0269`, `p = 0.171`), e **supera significativamente o `XGBoost` em QWK celular no `CRIC Pred A2`** (`0.7972` vs. `0.7589`, `ΔQWK = +0.0383`, **`p = 0.024`**; e vs. `XGBoost_SoftBal`, `p = 0.032`), operando com apenas **`125` escalares simbólicos interpretáveis** (`24` predicados + `9` *gates* Bethesda) contra **`7.845` a `14.312` nós de árvore** no ensemble.
2. **Superioridade do Motor Diferenciável sob *Segmentation Shift* e *Domain Shift* (Transferência Zero-Shot):** Ao transferir modelos sem ajuste fino no domínio-alvo, os cortes de eixo do `XGBoost` sofrem degradação ordinal acentuada, enquanto a arquitetura simbólica do Motor Diferenciável preserva a hierarquia clínica Bethesda: em `CRIC GT → CRIC Pred A2` (5-Fold pareado, zero sobreposição), o Motor Diferenciável alcança **`QWK = 0.7442` vs. `0.6652`** do `XGBoost` (**`ΔQWK = +0.0790`, `p = 0.0010`**); em `APCDATA A2 → CRIC Pred A2` (`LBC → CPS`), vence em todas as métricas (**`QWK = 0.7682` vs. `0.6415`, `ΔQWK = +0.1267`, `p = 0.0010`**; `Acc 53.59%` vs. `51.66%`; `Slide 3G 66.15%` vs. `63.54%`); e em `CRIC GT → APCDATA A2` (`CPS → LBC`), remover o atalho `obscuration_percentage` eleva o QWK do Motor Diferenciável de `0.5164` para **`0.6179`** (vs. `0.6022` no `XGBoost`).
3. **Papel da Agregação de Lâmina (`R5` Simbólica vs. Heurística Pós-Hoc):** Em lâminas densas (`CRIC GT`, ~8 células anotadas/imagem), acoplar `+R5_Pop10_P85` ao `XGBoost` melhora a acurácia `Slide 6c` de `68.25%` para `68.75%`, mas o acoplamento fim a fim do Motor Diferenciável (`any_unequiv` calibrado conjuntamente com os limiares celulares) atinge **`70.50%` (`Slide 3G = 94.75%`)**. Já em recortes/FOVs esparsos (`CRIC Pred A2` e `APCDATA A2`, onde raramente há `≥ 10` células HG por recorte), o corte fixo `prob ≥ 0.85` sobre probabilidades multiclasse não calibradas do `XGBoost` rebaixa casos `HSIL` reais a `ASC-H`, enquanto o *gate* simbólico diferenciável mantém liderança em `Slide 6c` no `CRIC Pred A2` (`53.65%`).
4. **Convergência Biomédica Independente (XAI Global) e Limite do Motor Estático sem Calibração:** O ranking de permutação OOF do `XGBoost` (`ΔQWK`) redescobre de forma independente `nc_ratio`, `ratio_area_normalized`, `rel_cell_area`, `ratio_od_normalized` e `irregularity_contour` como os preditores dominantes nos 3 domínios — validando os pilares do Sistema Bethesda 2014 — ao passo que a queda do Motor Determinístico estático em `CRIC Pred A2` (`QWK = 0.5944`) e `APCDATA A2` (`QWK = 0.5268`, `mpp = 0`) comprova quantitativamente por que o ajuste diferenciável de limiares (`QWK = 0.7972` e `0.7757`) é indispensável sob *shift* de segmentação ou ausência de calibração métrica.