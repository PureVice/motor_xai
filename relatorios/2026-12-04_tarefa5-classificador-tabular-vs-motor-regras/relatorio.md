# Relatório da Tarefa 5 — Classificadores Tabulares (XGBoost / Gradient Boosting / Random Forest / Decision Tree) vs. Motor de Regras Determinístico Bethesda

- **Data:** 2026-12-04
- **Equipe:** `motor-xai-squad` (Orquestrador, Testador `f6920118`, Revisor de Pesquisa `52d4bab8`, Redator `squad-redator`)
- **Workspace:** `c:\Users\gabri\OneDrive\Área de Trabalho\estudos\lab\projeto_unido`

---

## 1. Resumo Executivo

- **Objetivo:** Comparar rigorosamente o desempenho preditivo, a significância estatística pareada, a latência computacional, a complexidade estrutural e a explicabilidade (XAI global, local e clínica/regulatória) entre classificadores tabulares de aprendizado de máquina (`XGBoost`, `HistGradientBoostingClassifier`, `GradientBoostingClassifier`, `RandomForestClassifier` e `DecisionTreeClassifier`) e o Motor de Regras Determinístico Bethesda (`BethesdaDeterministicRuleEngine`) sobre o conjunto CRIC.
- **Status final:** **Concluída** (veredito **`APROVADO`** no Ciclo 1 pelo Revisor de Pesquisa `52d4bab8`, com 6 ressalvas metodológicas não-bloqueantes integralmente registradas na Seção 7).

### Síntese dos Resultados Principais

1. **Cenário A — Nível Celular ("Maçã com Maçã", $N = 3.224$ células, $400$ lâminas, $9$ features):**
   - O `Motor_Regras_Stage3` obteve **Accuracy = 72,15%**, **Balanced Accuracy = 64,43%**, **Macro-F1 = 66,14%**, **Weighted-F1 = 72,33%** e **QWK = 0,8750**.
   - Os melhores modelos tabulares em validação cruzada 100% *Out-of-Fold* (OOF) com `StratifiedGroupKFold` alcançaram **QWK = 0,8802** (`RandomForest`), **Accuracy = 72,27%** (`XGBoost`) e **Macro-F1 = 61,53%** (`RandomForest_Balanced`).
   - Nos testes estatísticos pareados agrupados por `slide_id` (bootstrap com $B = 1.000$ reamostragens, $400$ clusters), houve **empate estatístico** em QWK ($\Delta\text{QWK} = +0,0052$, $p_{\text{boot}} = 0,6060$ para `RandomForest` vs. Estágio 3; $\Delta\text{QWK} = +0,0033$, $p_{\text{boot}} = 0,7100$ para `XGBoost` vs. Estágio 3) e em Accuracy ($p_{\text{boot}} = 0,8080$ e $0,9400$; McNemar $p = 0,6690$ e $0,9043$), porém o **Motor de Regras superou estatisticamente** os modelos tabulares em **Macro-F1** ($\Delta\text{Macro-F1} = -0,0492$, IC 95% $[-0,0841, -0,0180]$, $p_{\text{boot}} = 0,0040$ para `RandomForest`; $\Delta\text{Macro-F1} = -0,0524$, $p_{\text{boot}} = 0,0080$ para `XGBoost`), em função do melhor equilíbrio nas classes minoritárias `ASC-US` (F1 48,2% vs. 38,0%–44,7%) e `CEC` (F1 55,8% vs. 28,6%–39,2%).
2. **Cenário A — Nível de Lâmina ($N = 400$ lâminas):**
   - O `Motor_Regras_Slide (CSV)` obteve **Accuracy = 73,00%**, **Balanced Accuracy = 75,29%**, **Macro-F1 = 74,26%** e **QWK = 0,8934**, superando estatisticamente a melhor agregação ML OOF (`RandomForest+R5_Pop10_P85`: Accuracy 69,25%, Macro-F1 66,19%, QWK 0,8442) tanto em **QWK** ($\Delta\text{QWK} = -0,0491$, IC 95% $[-0,1057, -0,0049]$, $p_{\text{boot}} = 0,0200$) quanto em **Macro-F1** ($\Delta\text{Macro-F1} = -0,0807$, IC 95% $[-0,1361, -0,0293]$, $p_{\text{boot}} = 0,0040$).
3. **Cenário B — Features Enriquecidas da Segmentação ($N = 3.233$ núcleos, $400$ imagens, $17$ features):**
   - A inclusão das 17 features de segmentação elevou consistentemente o desempenho OOF de todos os ensembles: `RandomForest_Balanced` atingiu **QWK = 0,8944** e **Macro-F1 = 66,18%**, `RandomForest` atingiu **Accuracy = 75,41%** e `XGBoost` alcançou **AUC-OvR = 0,9386**.
4. **Explicabilidade (XAI) e Complexidade:**
   - Embora os métodos tabulares e o Motor concordem quanto à primazia de `nc_ratio`, área celular/nuclear e densidade óptica (`ratio_od_normalized`/`od`), os ensembles requerem entre **16.672 e 169.052 nós** (em média por fold), enquanto o Motor de Regras opera com **43 `rule_id`s declarados**, **129 parâmetros escalares em `thresholds.yaml`** e média dinâmica de **11,25 regras/lâmina** (**0,703 regras/célula** no Estágio 2) com rastreabilidade simbólica exata via `ActivatedRuleTrace`.

---

## 2. Plano e Subtarefas

A Tarefa 5 foi estruturada nas seguintes frentes experimentais executadas no script reprodutível `engine_pipeline/experiments/eval_tabular_vs_rules_engine.py`:

1. **Auditoria de Ambiente e Reprodutibilidade:**
   - Inventário explícito do runtime Python `3.14.0` e bibliotecas instaladas (`numpy 2.5.2`, `pandas 3.0.5`, `scipy 1.18.1`, `scikit-learn 1.9.0`, `xgboost 3.4.1`), documentando a ausência de `lightgbm`, `catboost` e `shap`.
2. **Subtarefa A — Cenário A ("Maçã com Maçã", Nível Celular e Nível de Lâmina):**
   - Uso exclusivo das **9 features morfométricas** consumidas pelo motor sobre as **3.224 células** de **400 lâminas** (`engine_pipeline/tests/cric_csv_evaluation/results/cric_filtered_morphometry_cells.csv` e `cric_400_slides_summary.csv`):
     `['area_nuclear', 'area_cell', 'ratio_area_normalized', 'nc_ratio', 'ratio_od_normalized', 'solidity', 'irregularity_contour', 'has_perinuclear_halo', 'num_nuclei']`.
   - Avaliação no nível celular contra o Ground Truth (`cric_canonical_class`) e confronto direto com `engine_stage2_cell_class` e `engine_stage3_cell_class`.
   - Avaliação no nível de lâmina ($N = 400$) agregando as predições OOF celulares via três estratégias (`R1_Max`: pior classe celular ordinal; `R5_Pop10`: rebaixamento de `HSIL` para `ASC-H` quando `count(HSIL) < 10`; `R5_Pop10_P85`: confirmação de `HSIL` se `count(HSIL) >= 10` ou `max P(HSIL) >= 0.85`), confrontadas contra `cric_gt_max_class` e `engine_predicted_class`.
   - Inferência estatística pareada entre os melhores modelos ML OOF e o Motor de Regras via teste de McNemar (binomial exato bicaudal + $\chi^2$ de Edwards) e **Bootstrap pareado por cluster `slide_id`** ($B = 1.000$ reamostragens, $400$ clusters).
3. **Subtarefa B — Cenário B (Features Enriquecidas da Segmentação):**
   - Avaliação sobre **3.233 núcleos** em **400 imagens** de `segmentation_pipeline/resultados_testes/completo_mpp0228/nucleos.csv` (mapeando `"Normal" -> "NILM"` e `"Invasive Carcinoma" -> "CEC"`), empregando **17 features**:
     `['cel_area', 'nc_ratio', 'cel_solidity', 'cel_irregularity', 'nuc_area', 'nuc_perim', 'nuc_solidity', 'nuc_irregularity', 'nuc_circularity', 'axis_ratio', 'od', 'cv_od', 'iod', 'entropy', 'halo', 'is_orphan', 'maturity']`.
   - Quantificação descritiva do ganho obtido com o enriquecimento de features frente ao Cenário A.
4. **Modelos Tabulares Avaliados e Protocolo `StratifiedGroupKFold`:**
   - Modelos avaliados (`random_state=42`): `XGBoost` e `XGBoost_Balanced` (`n_estimators=120, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9`), `HistGB` e `HistGB_Balanced` (`HistGradientBoostingClassifier`, `max_iter=100, max_depth=6, learning_rate=0.08`), `GradientBoosting` (`SimpleImputer(strategy="median")` + `GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08)`), `RandomForest` e `RandomForest_Balanced` (`n_estimators=200`), `DecisionTree_d5` e `DecisionTree_d5_Bal` (`max_depth=5`). Variantes `_Balanced` utilizaram `compute_sample_weight("balanced", y_tr)` ou `class_weight="balanced"`.
   - Validação cruzada estritamente **100% Out-of-Fold (OOF)** via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, agrupada por `slide_id` (Cenário A) e `image` (Cenário B), com asserções explícitas de zero sobreposição de grupos entre treino e teste.
5. **Subtarefa C — Análise Comparativa Sistemática de Explicabilidade (XAI) e Profiling:**
   - **XAI Global:** `permutation_importance` OOF em 5 folds $\times$ 10 repetições medido pela queda em QWK ($\Delta\text{QWK}$) e Macro-F1 ($\Delta\text{F1}$), confrontado com as regras determinísticas em `thresholds.yaml` e `rules_engine.py`.
   - **Complexidade Estrutural e Latência:** contagem média de árvores, nós/predicados, folhas e profundidade máxima vs. `rule_id`s declarados, folhas escalares do YAML e disparos dinâmicos por estágio do Motor; medição de latência (`ms/1k cél` e `ms/lâmina`).
   - **XAI Local (3 casos reais CRIC):** comparação lado a lado entre oclusão local OOF (substituição pela mediana do fold de treino), caminho exato da `DecisionTree_d5` OOF e `ActivatedRuleTrace` do Motor.
   - **Análise Clínica e Regulatória:** comparação qualitativa quanto à fidelidade explicativa, auditabilidade determinística, cobertura ontológica e invariância *cross-lab* sem retreino.

---

## 3. Frente Científica

### 3.1 Metodologia Experimental e Distribuição dos Dados

- **Ordem clínica canônica (6 classes escamosas):** `NILM (0) < ASC-US (1) < LSIL (2) < ASC-H (3) < HSIL (4) < CEC (5)`.
- **Ambiente verificado:** Python `3.14.0`, NumPy `2.5.2`, Pandas `3.0.5`, SciPy `1.18.1`, Scikit-learn `1.9.0`, XGBoost `3.4.1`; `lightgbm`, `catboost` e `shap` ausentes (não instalados).
- **Distribuição do Ground Truth:**
  - **Cenário A ($N = 3.224$ células, $400$ lâminas):** `NILM`: 873, `ASC-US`: 287, `LSIL`: 594, `ASC-H`: 532, `HSIL`: 865, `CEC`: 73. Nulos: `area_cell = 7` (núcleos órfãos), demais features = 0.
  - **Cenário B ($N = 3.233$ núcleos, $400$ imagens):** `NILM`: 862, `ASC-US`: 286, `LSIL`: 598, `ASC-H`: 536, `HSIL`: 874, `CEC`: 77. Nulos: `halo = 823`, `cel_area/nc_ratio/cel_solidity/cel_irregularity = 7`.
- **Profiling do Motor de Regras:**
  - Execução de `BethesdaDeterministicRuleEngine.evaluate_slide()` sobre 400 lâminas CRIC reconstruídas a partir do CSV (3.224 células): **0,83 ms/lâmina** | **103,30 ms/1.000 cél.** (acordo da reconstrução vs. CSV original: **S2 = 97,12%**, **S3 = 97,18%**).
  - Execução sobre lote mockado real (35 JSONs / 287 células): **0,74 ms/lâmina** | **90,35 ms/1.000 cél.**
  - *Nota metodológica:* os tempos dos modelos ML medem apenas `predict_proba()` tabular em matriz numérica, ao passo que o Motor executa validação Pydantic + 6 estágios + emissão de laudo Bethesda/INCA.

---

### 3.2 Resultados Quantitativos — Cenário A (Nível Celular, $N = 3.224$)

#### Desempenho Global (Nível Celular — Cenário A)

| Modelo / Sistema | Acc | BalAcc | Mac-F1 | Wgt-F1 | QWK | AUC-OvR | ms/1k cél |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Motor_Regras_Stage2 (CSV)` | 71,81% | 63,94% | 65,77% | 71,94% | 0,8749 | N/A | 103,30 |
| `Motor_Regras_Stage3 (CSV)` | 72,15% | **64,43%** | **66,14%** | **72,33%** | 0,8750 | N/A | 103,30 |
| `XGBoost` | **72,27%** | 59,44% | 60,90% | 71,34% | 0,8783 | **0,9128** | 14,66 |
| `XGBoost_Balanced` | 69,85% | 60,49% | 59,91% | 70,30% | 0,8646 | 0,9126 | 17,77 |
| `HistGB` | 71,53% | 58,71% | 59,98% | 70,61% | 0,8685 | 0,9122 | 37,80 |
| `HistGB_Balanced` | 69,94% | 59,20% | 59,37% | 70,07% | 0,8591 | 0,9111 | 37,53 |
| `GradientBoosting` | 71,18% | 58,85% | 59,82% | 70,35% | 0,8716 | 0,9092 | 27,73 |
| `RandomForest` | 71,77% | 59,43% | 61,22% | 70,84% | **0,8802** | 0,9097 | 171,34 |
| `RandomForest_Balanced` | 71,15% | 61,11% | 61,53% | 71,29% | 0,8772 | 0,9051 | 101,96 |
| `DecisionTree_d5` | 70,87% | 56,64% | 57,55% | 69,59% | 0,8698 | 0,8884 | 3,11 |
| `DecisionTree_d5_Bal` | 62,34% | 55,72% | 53,50% | 65,10% | 0,8128 | 0,8749 | **1,97** |

> *Destaques OOF ML no Cenário A (célula):* Melhor QWK = `RandomForest` (0,8802) | Melhor Macro-F1 = `RandomForest_Balanced` (61,53%) | Melhor Acc = `XGBoost` (72,27%).

#### Métricas por Classe (Precision% / Recall% / F1%) — Nível Celular Cenário A

| Modelo | NILM (P/R/F1) | ASC-US (P/R/F1) | LSIL (P/R/F1) | ASC-H (P/R/F1) | HSIL (P/R/F1) | CEC (P/R/F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Motor_Regras_Stage2 (CSV)` | 84,8 / 90,8 / 87,7 | 43,5 / 54,0 / 48,2 | 72,5 / 60,4 / 65,9 | 56,0 / 66,2 / 60,6 | 80,6 / 72,5 / 76,3 | 93,5 / 39,7 / 55,8 |
| `Motor_Regras_Stage3 (CSV)` | 84,8 / 90,8 / 87,7 | 43,5 / 54,0 / 48,2 | 72,5 / 60,4 / 65,9 | 56,3 / 70,5 / 62,6 | 83,0 / 71,1 / 76,6 | 93,5 / 39,7 / 55,8 |
| `XGBoost` | 92,0 / 89,3 / 90,6 | 51,5 / 30,7 / 38,4 | 68,9 / 81,3 / 74,6 | 52,5 / 50,8 / 51,6 | 72,1 / 79,9 / 75,8 | 56,2 / 24,7 / 34,3 |
| `XGBoost_Balanced` | 94,0 / 87,9 / 90,8 | 44,4 / 44,6 / 44,5 | 69,7 / 71,5 / 70,6 | 50,6 / 54,7 / 52,6 | 73,5 / 71,3 / 72,4 | 25,3 / 32,9 / 28,6 |
| `HistGB` | 90,8 / 88,5 / 89,7 | 46,7 / 29,6 / 36,2 | 67,2 / 78,8 / 72,6 | 53,8 / 50,6 / 52,1 | 72,2 / 80,1 / 75,9 | 51,4 / 24,7 / 33,3 |
| `HistGB_Balanced` | 92,7 / 87,1 / 89,8 | 41,5 / 40,1 / 40,8 | 68,8 / 72,2 / 70,4 | 51,9 / 54,1 / 53,0 | 73,0 / 74,3 / 73,7 | 29,9 / 27,4 / 28,6 |
| `GradientBoosting` | 91,2 / 89,0 / 90,1 | 52,4 / 31,0 / 38,9 | 67,8 / 80,3 / 73,5 | 51,1 / 49,1 / 50,0 | 71,4 / 77,7 / 74,4 | 41,3 / 26,0 / 31,9 |
| `RandomForest` | 91,9 / 89,1 / 90,5 | 50,9 / 30,3 / 38,0 | 68,3 / 81,5 / 74,3 | 52,1 / 49,4 / 50,7 | 70,8 / 78,8 / 74,6 | 69,0 / 27,4 / 39,2 |
| `RandomForest_Balanced` | 94,5 / 88,3 / 91,3 | 46,0 / 43,6 / 44,7 | 70,4 / 74,2 / 72,3 | 51,2 / 54,7 / 52,9 | 73,0 / 74,3 / 73,7 | 37,7 / 31,5 / 34,3 |
| `DecisionTree_d5` | 90,1 / 88,8 / 89,4 | 54,0 / 23,3 / 32,6 | 64,9 / 82,7 / 72,7 | 51,9 / 55,1 / 53,4 | 72,2 / 74,9 / 73,5 | 55,0 / 15,1 / 23,7 |
| `DecisionTree_d5_Bal` | 95,0 / 81,9 / 87,9 | 39,5 / 44,6 / 41,9 | 65,4 / 66,3 / 65,9 | 48,4 / 50,8 / 49,5 | 74,1 / 55,1 / 63,2 | 7,6 / 35,6 / 12,5 |

#### Cortes Clínicos Binários — Nível Celular Cenário A

| Corte Clínico | Modelo | Sens. | Espec. | VPP | VPN | TP | FP | FN | TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\ge$ ASC-US (Triagem)** | `Motor_Regras_Stage2 (CSV)` | 93,96% | 90,84% | 96,51% | 84,81% | 2209 | 80 | 142 | 793 |
| $\ge$ ASC-US (Triagem) | `Motor_Regras_Stage3 (CSV)` | 93,96% | 90,84% | 96,51% | 84,81% | 2209 | 80 | 142 | 793 |
| $\ge$ ASC-US (Triagem) | `XGBoost` | 97,11% | 89,35% | 96,09% | 91,98% | 2283 | 93 | 68 | 780 |
| $\ge$ ASC-US (Triagem) | `HistGB` | 96,68% | 88,55% | 95,79% | 90,83% | 2273 | 100 | 78 | 773 |
| $\ge$ ASC-US (Triagem) | `RandomForest` | 97,07% | 89,12% | 96,00% | 91,85% | 2282 | 95 | 69 | 778 |
| $\ge$ ASC-US (Triagem) | `RandomForest_Balanced` | 98,09% | 88,32% | 95,76% | 94,49% | 2306 | 102 | 45 | 771 |
| $\ge$ ASC-US (Triagem) | `DecisionTree_d5` | 96,38% | 88,77% | 95,85% | 90,12% | 2266 | 98 | 85 | 775 |
| **$\ge$ LSIL (Lesão Intraep.)** | `Motor_Regras_Stage2 (CSV)` | 86,72% | 87,67% | 92,60% | 78,78% | 1790 | 143 | 274 | 1017 |
| $\ge$ LSIL (Lesão Intraep.) | `Motor_Regras_Stage3 (CSV)` | 86,72% | 87,67% | 92,60% | 78,78% | 1790 | 143 | 274 | 1017 |
| $\ge$ LSIL (Lesão Intraep.) | `XGBoost` | 94,53% | 78,10% | 88,48% | 88,91% | 1951 | 254 | 113 | 906 |
| $\ge$ LSIL (Lesão Intraep.) | `HistGB` | 93,46% | 77,41% | 88,04% | 86,93% | 1929 | 262 | 135 | 898 |
| $\ge$ LSIL (Lesão Intraep.) | `RandomForest` | 94,43% | 77,84% | 88,35% | 88,70% | 1949 | 257 | 115 | 903 |
| $\ge$ LSIL (Lesão Intraep.) | `RandomForest_Balanced` | 92,64% | 80,69% | 89,51% | 86,03% | 1912 | 224 | 152 | 936 |
| $\ge$ LSIL (Lesão Intraep.) | `DecisionTree_d5` | 95,25% | 76,38% | 87,77% | 90,04% | 1966 | 274 | 98 | 886 |
| **$\ge$ ASC-H (Alto Grau)** | `Motor_Regras_Stage2 (CSV)` | 94,49% | 97,21% | 96,59% | 95,46% | 1389 | 49 | 81 | 1705 |
| $\ge$ ASC-H (Alto Grau) | `Motor_Regras_Stage3 (CSV)` | 94,49% | 97,21% | 96,59% | 95,46% | 1389 | 49 | 81 | 1705 |
| $\ge$ ASC-H (Alto Grau) | `XGBoost` | 97,28% | 95,78% | 95,08% | 97,67% | 1430 | 74 | 40 | 1680 |
| $\ge$ ASC-H (Alto Grau) | `HistGB` | 96,53% | 95,67% | 94,92% | 97,05% | 1419 | 76 | 51 | 1678 |
| $\ge$ ASC-H (Alto Grau) | `RandomForest` | 97,28% | 96,18% | 95,52% | 97,68% | 1430 | 67 | 40 | 1687 |
| $\ge$ ASC-H (Alto Grau) | `RandomForest_Balanced` | 97,69% | 95,78% | 95,10% | 98,02% | 1436 | 74 | 34 | 1680 |
| $\ge$ ASC-H (Alto Grau) | `DecisionTree_d5` | 95,92% | 95,84% | 95,08% | 96,55% | 1410 | 73 | 60 | 1681 |
| **$\ge$ HSIL (Lesão Franca)** | `Motor_Regras_Stage2 (CSV)` | 72,17% | 94,23% | 83,68% | 89,19% | 677 | 132 | 261 | 2154 |
| $\ge$ HSIL (Lesão Franca) | `Motor_Regras_Stage3 (CSV)` | 70,79% | 95,28% | 86,01% | 88,83% | 664 | 108 | 274 | 2178 |
| $\ge$ HSIL (Lesão Franca) | `XGBoost` | 78,25% | 88,80% | 74,14% | 90,87% | 734 | 256 | 204 | 2030 |
| $\ge$ HSIL (Lesão Franca) | `HistGB` | 78,89% | 88,85% | 74,37% | 91,12% | 740 | 255 | 198 | 2031 |
| $\ge$ HSIL (Lesão Franca) | `RandomForest` | 77,93% | 88,58% | 73,69% | 90,73% | 731 | 261 | 207 | 2025 |
| $\ge$ HSIL (Lesão Franca) | `RandomForest_Balanced` | 74,73% | 89,46% | 74,42% | 89,61% | 701 | 241 | 237 | 2045 |
| $\ge$ HSIL (Lesão Franca) | `DecisionTree_d5` | 73,13% | 89,85% | 74,73% | 89,07% | 686 | 232 | 252 | 2054 |

#### Matrizes de Confusão 6$\times$6 — Nível Celular Cenário A

**`Motor_Regras_Stage3 (CSV)` (Linhas: GT | Colunas: Pred)**

| GT \ Pred | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 793 | 27 | 14 | 35 | 4 | 0 | 873 |
| **ASC-US** | 42 | 155 | 86 | 4 | 0 | 0 | 287 |
| **LSIL** | 72 | 157 | 359 | 5 | 1 | 0 | 594 |
| **ASC-H** | 18 | 11 | 25 | 375 | 102 | 1 | 532 |
| **HSIL** | 2 | 5 | 9 | 233 | 615 | 1 | 865 |
| **CEC** | 8 | 1 | 2 | 14 | 19 | 29 | 73 |

**`RandomForest (OOF)` (Linhas: GT | Colunas: Pred)**

| GT \ Pred | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 778 | 18 | 26 | 40 | 9 | 2 | 873 |
| **ASC-US** | 20 | 87 | 176 | 3 | 0 | 1 | 287 |
| **LSIL** | 34 | 64 | 484 | 9 | 1 | 2 | 594 |
| **ASC-H** | 10 | 0 | 13 | 263 | 244 | 2 | 532 |
| **HSIL** | 0 | 1 | 4 | 176 | 682 | 2 | 865 |
| **CEC** | 5 | 1 | 6 | 14 | 27 | 20 | 73 |

**`RandomForest_Balanced (OOF)` (Linhas: GT | Colunas: Pred)**

| GT \ Pred | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 771 | 25 | 22 | 42 | 8 | 5 | 873 |
| **ASC-US** | 15 | 125 | 143 | 3 | 0 | 1 | 287 |
| **LSIL** | 21 | 117 | 441 | 8 | 0 | 7 | 594 |
| **ASC-H** | 6 | 1 | 14 | 291 | 205 | 15 | 532 |
| **HSIL** | 0 | 1 | 2 | 209 | 643 | 10 | 865 |
| **CEC** | 3 | 3 | 4 | 15 | 25 | 23 | 73 |

---

### 3.3 Resultados Quantitativos — Cenário A (Nível de Lâmina, $N = 400$)

#### Desempenho Global (Nível de Lâmina — Cenário A)

| Modelo / Sistema | Acc | BalAcc | Mac-F1 | Wgt-F1 | QWK |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Motor_Regras_Slide (CSV)` | **73,00%** | **75,29%** | **74,26%** | **72,50%** | **0,8934** |
| `XGBoost+R1_Max` | 66,50% | 62,88% | 57,37% | 62,69% | 0,8296 |
| `XGBoost+R5_Pop10` | 68,50% | 66,49% | 64,57% | 65,81% | 0,8194 |
| `XGBoost+R5_Pop10_P85` | 69,00% | 68,16% | 65,30% | 66,08% | 0,8293 |
| `XGBoost_Balanced+R1_Max` | 65,25% | 60,01% | 55,83% | 63,62% | 0,8078 |
| `XGBoost_Balanced+R5_Pop10` | 66,50% | 61,95% | 59,28% | 65,30% | 0,8026 |
| `XGBoost_Balanced+R5_Pop10_P85` | 66,75% | 62,79% | 60,26% | 65,65% | 0,8073 |
| `HistGB+R1_Max` | 64,50% | 60,78% | 55,25% | 60,85% | 0,7962 |
| `HistGB+R5_Pop10` | 66,50% | 64,39% | 62,46% | 63,97% | 0,7871 |
| `HistGB+R5_Pop10_P85` | 66,75% | 65,64% | 62,35% | 63,87% | 0,8012 |
| `HistGB_Balanced+R1_Max` | 64,00% | 58,75% | 54,16% | 61,82% | 0,7725 |
| `HistGB_Balanced+R5_Pop10` | 66,00% | 62,50% | 60,07% | 64,44% | 0,7706 |
| `HistGB_Balanced+R5_Pop10_P85` | 65,75% | 62,36% | 59,62% | 64,19% | 0,7790 |
| `GradientBoosting+R1_Max` | 67,00% | 62,70% | 57,86% | 64,02% | 0,8125 |
| `GradientBoosting+R5_Pop10` | 68,25% | 64,65% | 62,70% | 66,19% | 0,8000 |
| `GradientBoosting+R5_Pop10_P85` | 69,25% | 67,56% | 64,78% | 66,98% | 0,8113 |
| `RandomForest+R1_Max` | 66,25% | 62,26% | 56,81% | 62,16% | 0,8406 |
| `RandomForest+R5_Pop10` | 68,75% | 66,98% | 65,37% | 65,89% | 0,8317 |
| `RandomForest+R5_Pop10_P85` | 69,25% | 68,65% | 66,19% | 66,21% | 0,8442 |
| `RandomForest_Balanced+R1_Max` | 67,25% | 63,62% | 59,48% | 65,33% | 0,8240 |
| `RandomForest_Balanced+R5_Pop10` | 68,75% | 66,12% | 64,49% | 67,58% | 0,8169 |
| `RandomForest_Balanced+R5_Pop10_P85` | 69,00% | 66,96% | 65,17% | 67,82% | 0,8190 |
| `DecisionTree_d5+R1_Max` | 63,75% | 57,43% | 53,30% | 59,34% | 0,8023 |
| `DecisionTree_d5+R5_Pop10` | 65,50% | 60,49% | 59,10% | 61,80% | 0,7802 |
| `DecisionTree_d5+R5_Pop10_P85` | 65,25% | 60,21% | 58,13% | 61,44% | 0,7961 |
| `DecisionTree_d5_Bal+R1_Max` | 61,75% | 59,65% | 56,03% | 62,14% | 0,6708 |
| `DecisionTree_d5_Bal+R5_Pop10` | 61,75% | 58,95% | 56,02% | 62,30% | 0,6613 |
| `DecisionTree_d5_Bal+R5_Pop10_P85` | 61,75% | 58,95% | 56,02% | 62,30% | 0,6613 |

> *Destaques Lâmina Cenário A (ML):* Melhor QWK = `RandomForest+R5_Pop10_P85` (0,8442) | Melhor Macro-F1 = `RandomForest+R5_Pop10_P85` (66,19%).

#### Por Classe e Cortes Clínicos — Nível de Lâmina Cenário A

| Modelo | NILM (P/R/F1) | ASC-US (P/R/F1) | LSIL (P/R/F1) | ASC-H (P/R/F1) | HSIL (P/R/F1) | CEC (P/R/F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Motor_Regras_Slide (CSV)` | 86,4 / 95,0 / 90,5 | 66,2 / 50,5 / 57,3 | 72,7 / 78,0 / 75,3 | 61,3 / 63,3 / 62,3 | 59,4 / 79,2 / 67,9 | 100,0 / 85,7 / 92,3 |
| `RandomForest+R1_Max` | 98,2 / 90,0 / 93,9 | 71,4 / 24,8 / 36,8 | 65,6 / 89,6 / 75,8 | 22,2 / 6,7 / 10,3 | 41,1 / 95,8 / 57,5 | 66,7 / 66,7 / 66,7 |
| `RandomForest+R5_Pop10` | 98,2 / 90,0 / 93,9 | 71,4 / 24,8 / 36,8 | 65,6 / 89,6 / 75,8 | 48,6 / 60,0 / 53,7 | 60,7 / 70,8 / 65,4 | 66,7 / 66,7 / 66,7 |
| `RandomForest+R5_Pop10_P85` | 98,2 / 90,0 / 93,9 | 71,4 / 24,8 / 36,8 | 65,6 / 89,6 / 75,8 | 57,1 / 53,3 / 55,2 | 56,8 / 87,5 / 68,9 | 66,7 / 66,7 / 66,7 |

| Corte Clínico | Modelo | Sens. | Espec. | VPP | VPN | TP | FP | FN | TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\ge$ ASC-US** | `Motor_Regras_Slide (CSV)` | 97,35% | 95,00% | 99,10% | 86,36% | 331 | 3 | 9 | 57 |
| $\ge$ ASC-US | `RandomForest+R1_Max / R5_*` | 99,71% | 90,00% | 98,26% | 98,18% | 339 | 6 | 1 | 54 |
| **$\ge$ LSIL** | `Motor_Regras_Slide (CSV)` | 87,03% | 69,57% | 80,93% | 78,32% | 208 | 49 | 31 | 112 |
| $\ge$ LSIL | `RandomForest+R1_Max / R5_*` | 97,07% | 51,55% | 74,84% | 92,22% | 232 | 78 | 7 | 83 |
| **$\ge$ ASC-H** | `Motor_Regras_Slide (CSV)` | 98,67% | 97,85% | 91,36% | 99,69% | 74 | 7 | 1 | 318 |
| $\ge$ ASC-H | `RandomForest+R1_Max / R5_*` | 97,33% | 96,00% | 84,88% | 99,36% | 73 | 13 | 2 | 312 |
| **$\ge$ HSIL** | `Motor_Regras_Slide (CSV)` | 88,89% | 97,18% | 80,00% | 98,57% | 40 | 10 | 5 | 345 |
| $\ge$ HSIL | `RandomForest+R1_Max` | 97,78% | 90,70% | 57,14% | 99,69% | 44 | 33 | 1 | 322 |
| $\ge$ HSIL | `RandomForest+R5_Pop10` | 75,56% | 95,77% | 69,39% | 96,87% | 34 | 15 | 11 | 340 |
| $\ge$ HSIL | `RandomForest+R5_Pop10_P85` | 91,11% | 95,21% | 70,69% | 98,83% | 41 | 17 | 4 | 338 |

#### Matrizes de Confusão 6$\times$6 — Nível de Lâmina Cenário A

**`Motor_Regras_Slide (CSV)` (Linhas: GT | Colunas: Pred)**

| GT \ Pred | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 57 | 2 | 1 | 0 | 0 | 0 | 60 |
| **ASC-US** | 2 | 51 | 46 | 2 | 0 | 0 | 101 |
| **LSIL** | 7 | 24 | 128 | 5 | 0 | 0 | 164 |
| **ASC-H** | 0 | 0 | 1 | 19 | 10 | 0 | 30 |
| **HSIL** | 0 | 0 | 0 | 5 | 19 | 0 | 24 |
| **CEC** | 0 | 0 | 0 | 0 | 3 | 18 | 21 |

**`RandomForest+R5_Pop10_P85` (Linhas: GT | Colunas: Pred)**

| GT \ Pred | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 54 | 3 | 2 | 0 | 0 | 1 | 60 |
| **ASC-US** | 1 | 25 | 73 | 2 | 0 | 0 | 101 |
| **LSIL** | 0 | 7 | 147 | 7 | 0 | 3 | 164 |
| **ASC-H** | 0 | 0 | 1 | 16 | 11 | 2 | 30 |
| **HSIL** | 0 | 0 | 0 | 2 | 21 | 1 | 24 |
| **CEC** | 0 | 0 | 1 | 1 | 5 | 14 | 21 |

---

### 3.4 Testes Estatísticos Pareados (McNemar e Bootstrap Pareado por `slide_id`, Cenário A)

| Comparação (ML OOF vs. Motor) | McNemar (ML_ok/Eng_err ; Eng_ok/ML_err ; ambos_ok ; ambos_err) | $\chi^2_{\text{Edwards}}$ ($p$ binomial exato) | $\Delta\text{QWK}$ [IC 95%] ($p_{\text{boot}}$) | $\Delta\text{Macro-F1}$ [IC 95%] ($p_{\text{boot}}$) | $\Delta\text{Accuracy}$ [IC 95%] ($p_{\text{boot}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Célula:** `RandomForest` vs. `Stage3` | 325 ; 337 ; 1989 ; 573 | 0,183 ($p=0,6690$) | +0,0052 [-0,0129, +0,0244] ($p=0,6060$) | **-0,0492 [-0,0841, -0,0180] ($p=0,0040$)** | -0,0037 [-0,0336, +0,0257] ($p=0,8080$) |
| **Célula:** `RandomForest` vs. `Stage2` | 321 ; 322 ; 1993 ; 588 | 0,000 ($p=1,0000$) | +0,0053 [-0,0131, +0,0243] ($p=0,5860$) | **-0,0455 [-0,0793, -0,0137] ($p=0,0060$)** | -0,0003 [-0,0266, +0,0250] ($p=0,9860$) |
| **Célula:** `RandomForest_Balanced` vs. `Stage3` | 301 ; 333 ; 1993 ; 597 | 1,516 ($p=0,2182$) | +0,0021 [-0,0192, +0,0232] ($p=0,8060$) | **-0,0460 [-0,0799, -0,0160] ($p=0,0100$)** | -0,0099 [-0,0356, +0,0160] ($p=0,4320$) |
| **Célula:** `RandomForest_Balanced` vs. `Stage2` | 300 ; 321 ; 1994 ; 609 | 0,644 ($p=0,4222$) | +0,0023 [-0,0187, +0,0231] ($p=0,7920$) | **-0,0423 [-0,0769, -0,0135] ($p=0,0100$)** | -0,0065 [-0,0291, +0,0168] ($p=0,5680$) |
| **Célula:** `XGBoost` vs. `Stage3` | 313 ; 309 ; 2017 ; 585 | 0,014 ($p=0,9043$) | +0,0033 [-0,0144, +0,0239] ($p=0,7100$) | **-0,0524 [-0,0882, -0,0207] ($p=0,0080$)** | +0,0012 [-0,0262, +0,0287] ($p=0,9400$) |
| **Célula:** `XGBoost` vs. `Stage2` | 310 ; 295 ; 2020 ; 599 | 0,324 ($p=0,5693$) | +0,0034 [-0,0141, +0,0236] ($p=0,7100$) | **-0,0487 [-0,0823, -0,0176] ($p=0,0100$)** | +0,0047 [-0,0187, +0,0288] ($p=0,7320$) |
| **Lâmina ($N=400$):** `RF+R5_Pop10_P85` vs. `Slide` | 35 ; 50 ; 242 ; 73 | 2,306 ($p=0,1284$) | **-0,0491 [-0,1057, -0,0049] ($p=0,0200$)** | **-0,0807 [-0,1361, -0,0293] ($p=0,0040$)** | -0,0375 [-0,0800, +0,0100] ($p=0,1320$) |

---

### 3.5 Resultados Quantitativos — Cenário B (17 Features Enriquecidas, $N = 3.233$ núcleos, $400$ imagens)

#### Desempenho Global (Nível Celular — Cenário B)

| Modelo / Sistema | Acc | BalAcc | Mac-F1 | Wgt-F1 | QWK | AUC-OvR | ms/1k cél |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost` | 74,95% | 63,09% | 65,03% | 74,12% | 0,8883 | **0,9386** | 30,37 |
| `XGBoost_Balanced` | 73,62% | 64,38% | 65,07% | 73,70% | 0,8902 | 0,9379 | 22,81 |
| `HistGB` | 74,79% | 62,10% | 63,76% | 74,03% | 0,8833 | 0,9351 | 38,82 |
| `HistGB_Balanced` | 73,43% | 63,00% | 64,28% | 73,36% | 0,8885 | 0,9340 | 38,40 |
| `GradientBoosting` | 73,65% | 61,35% | 62,89% | 72,87% | 0,8790 | 0,9310 | 12,42 |
| `RandomForest` | **75,41%** | 63,23% | 65,59% | 74,32% | 0,8937 | 0,9363 | 59,99 |
| `RandomForest_Balanced` | 74,57% | **65,06%** | **66,18%** | **74,57%** | **0,8944** | 0,9359 | 106,11 |
| `DecisionTree_d5` | 71,57% | 58,33% | 59,17% | 70,22% | 0,8619 | 0,8888 | **1,21** |
| `DecisionTree_d5_Bal` | 64,83% | 61,68% | 56,80% | 67,29% | 0,8527 | 0,8850 | **1,21** |

#### Métricas por Classe (Precision% / Recall% / F1%) — Cenário B

| Modelo | NILM (P/R/F1) | ASC-US (P/R/F1) | LSIL (P/R/F1) | ASC-H (P/R/F1) | HSIL (P/R/F1) | CEC (P/R/F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost` | 91,9 / 89,7 / 90,8 | 51,9 / 32,9 / 40,3 | 69,9 / 82,6 / 75,7 | 59,8 / 57,6 / 58,7 | 76,4 / 83,3 / 79,7 | 73,5 / 32,5 / 45,0 |
| `XGBoost_Balanced` | 92,8 / 89,4 / 91,1 | 47,3 / 45,8 / 46,5 | 72,2 / 74,4 / 73,3 | 56,5 / 62,3 / 59,3 | 77,9 / 76,7 / 77,3 | 50,0 / 37,7 / 43,0 |
| `HistGB` | 91,8 / 89,9 / 90,9 | 48,2 / 33,2 / 39,3 | 70,2 / 80,3 / 74,9 | 59,9 / 60,3 / 60,1 | 77,2 / 83,0 / 80,0 | 66,7 / 26,0 / 37,4 |
| `HistGB_Balanced` | 93,3 / 89,2 / 91,2 | 45,1 / 42,0 / 43,5 | 71,0 / 74,9 / 72,9 | 56,8 / 61,2 / 58,9 | 76,7 / 78,3 / 77,5 | 58,1 / 32,5 / 41,7 |
| `GradientBoosting` | 91,7 / 89,8 / 90,7 | 54,0 / 35,3 / 42,7 | 70,6 / 82,1 / 75,9 | 55,4 / 54,5 / 54,9 | 74,4 / 80,4 / 77,3 | 57,1 / 26,0 / 35,7 |
| `RandomForest` | 92,3 / 90,8 / 91,6 | 58,9 / 32,5 / 41,9 | 70,6 / 85,3 / 77,3 | 59,1 / 53,7 / 56,3 | 74,7 / 84,6 / 79,3 | 86,2 / 32,5 / 47,2 |
| `RandomForest_Balanced` | 94,2 / 90,0 / 92,1 | 49,8 / 43,7 / 46,6 | 72,5 / 77,9 / 75,1 | 56,7 / 64,4 / 60,3 | 78,2 / 76,7 / 77,4 | 58,0 / 37,7 / 45,7 |
| `DecisionTree_d5` | 91,2 / 89,4 / 90,3 | 71,2 / 25,9 / 37,9 | 67,3 / 86,5 / 75,7 | 49,4 / 46,5 / 47,9 | 71,1 / 78,4 / 74,6 | 36,7 / 23,4 / 28,6 |
| `DecisionTree_d5_Bal` | 95,8 / 84,7 / 89,9 | 37,2 / 47,2 / 41,6 | 66,7 / 66,9 / 66,8 | 54,9 / 68,5 / 61,0 | 85,9 / 48,3 / 61,8 | 12,0 / 54,5 / 19,7 |

#### Cortes Clínicos Binários (Modelos Selecionados na Saída 5.3) e Matriz 6$\times$6 — Cenário B

| Corte Clínico | Modelo | Sens. | Espec. | VPP | VPN | TP | FP | FN | TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\ge$ ASC-US** | `HistGB` | 97,09% | 89,91% | 96,36% | 91,82% | 2302 | 87 | 69 | 775 |
| $\ge$ ASC-US | `RandomForest` | 97,26% | 90,84% | 96,69% | 92,33% | 2306 | 79 | 65 | 783 |
| $\ge$ ASC-US | `RandomForest_Balanced` | 97,98% | 90,02% | 96,43% | 94,17% | 2323 | 86 | 48 | 776 |
| $\ge$ ASC-US | `DecisionTree_d5` | 96,88% | 89,44% | 96,19% | 91,24% | 2297 | 91 | 74 | 771 |
| **$\ge$ LSIL** | `HistGB` | 93,62% | 79,09% | 89,05% | 87,22% | 1952 | 240 | 133 | 908 |
| $\ge$ LSIL | `RandomForest` | 95,30% | 79,09% | 89,22% | 90,26% | 1987 | 240 | 98 | 908 |
| $\ge$ LSIL | `RandomForest_Balanced` | 93,53% | 81,88% | 90,36% | 87,44% | 1950 | 208 | 135 | 940 |
| $\ge$ LSIL | `DecisionTree_d5` | 96,40% | 76,13% | 88,00% | 92,10% | 2010 | 274 | 75 | 874 |
| **$\ge$ ASC-H** | `HistGB` | 96,97% | 96,22% | 95,62% | 97,39% | 1442 | 66 | 45 | 1680 |
| $\ge$ ASC-H | `RandomForest` | 96,97% | 96,39% | 95,81% | 97,40% | 1442 | 63 | 45 | 1683 |
| $\ge$ ASC-H | `RandomForest_Balanced` | 97,58% | 96,33% | 95,78% | 97,90% | 1451 | 64 | 36 | 1682 |
| $\ge$ ASC-H | `DecisionTree_d5` | 95,90% | 94,85% | 94,06% | 96,45% | 1426 | 90 | 61 | 1656 |
| **$\ge$ HSIL** | `HistGB` | 81,18% | 91,37% | 79,67% | 92,09% | 772 | 197 | 179 | 2085 |
| $\ge$ HSIL | `RandomForest` | 83,18% | 90,05% | 77,70% | 92,78% | 791 | 227 | 160 | 2055 |
| $\ge$ HSIL | `RandomForest_Balanced` | 76,76% | 92,24% | 80,49% | 90,50% | 730 | 177 | 221 | 2105 |
| $\ge$ HSIL | `DecisionTree_d5` | 76,97% | 87,73% | 72,33% | 90,14% | 732 | 280 | 219 | 2002 |

**Matriz de Confusão 6$\times$6 — Cenário B — `RandomForest_Balanced (OOF)`**

| GT \ Pred | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NILM** | 776 | 24 | 18 | 39 | 0 | 5 | 862 |
| **ASC-US** | 15 | 125 | 142 | 4 | 0 | 0 | 286 |
| **LSIL** | 19 | 97 | 466 | 12 | 1 | 3 | 598 |
| **ASC-H** | 9 | 4 | 10 | 345 | 163 | 5 | 536 |
| **HSIL** | 0 | 0 | 4 | 192 | 670 | 8 | 874 |
| **CEC** | 5 | 1 | 3 | 16 | 23 | 29 | 77 |

#### Impacto Descritivo das 17 Features (Cenário A 9 feat. vs. Cenário B 17 feat.)

| Modelo | Accuracy (A $\to$ B) | $\Delta$ Acc | Macro-F1 (A $\to$ B) | $\Delta$ Macro-F1 | QWK (A $\to$ B) | $\Delta$ QWK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost` | 72,27% $\to$ 74,95% | +2,68 pp | 60,90% $\to$ 65,03% | +4,13 pp | 0,8783 $\to$ 0,8883 | +0,0100 |
| `XGBoost_Balanced` | 69,85% $\to$ 73,62% | +3,76 pp | 59,91% $\to$ 65,07% | +5,16 pp | 0,8646 $\to$ 0,8902 | +0,0257 |
| `HistGB` | 71,53% $\to$ 74,79% | +3,27 pp | 59,98% $\to$ 63,76% | +3,77 pp | 0,8685 $\to$ 0,8833 | +0,0148 |
| `HistGB_Balanced` | 69,94% $\to$ 73,43% | +3,49 pp | 59,37% $\to$ 64,28% | +4,91 pp | 0,8591 $\to$ 0,8885 | +0,0294 |
| `GradientBoosting` | 71,18% $\to$ 73,65% | +2,46 pp | 59,82% $\to$ 62,89% | +3,07 pp | 0,8716 $\to$ 0,8790 | +0,0074 |
| `RandomForest` | 71,77% $\to$ 75,41% | +3,64 pp | 61,22% $\to$ 65,59% | +4,38 pp | 0,8802 $\to$ 0,8937 | +0,0135 |
| `RandomForest_Balanced` | 71,15% $\to$ 74,57% | +3,42 pp | 61,53% $\to$ 66,18% | +4,65 pp | 0,8772 $\to$ 0,8944 | +0,0173 |
| `DecisionTree_d5` | 70,87% $\to$ 71,57% | +0,70 pp | 57,55% $\to$ 59,17% | +1,62 pp | 0,8698 $\to$ 0,8619 | -0,0079 |
| `DecisionTree_d5_Bal` | 62,34% $\to$ 64,83% | +2,49 pp | 53,50% $\to$ 56,80% | +3,30 pp | 0,8128 $\to$ 0,8527 | +0,0400 |

---

### 3.6 Análise Comparativa de Explicabilidade (XAI)

#### A) XAI Global — `permutation_importance` OOF (5 folds $\times$ 10 repetições)

- **Cenário A (Top-5 por $\Delta\text{QWK}$ OOF):**
  - `RandomForest`: `nc_ratio` ($\Delta\text{QWK}=+0,2903\pm0,0485$, $\Delta\text{F1}=+0,2005$), `area_cell` ($+0,0908\pm0,0084$, $+0,0770$), `ratio_od_normalized` ($+0,0459\pm0,0088$, $+0,0915$), `area_nuclear` ($+0,0264\pm0,0132$, $+0,0505$), `ratio_area_normalized` ($+0,0250\pm0,0117$, $+0,0372$).
  - `RandomForest_Balanced`: `area_cell` ($\Delta\text{QWK}=+0,2493\pm0,0579$, $\Delta\text{F1}=+0,1344$), `nc_ratio` ($+0,2149\pm0,0528$, $+0,1697$), `ratio_od_normalized` ($+0,0450\pm0,0121$, $+0,0979$), `ratio_area_normalized` ($+0,0267\pm0,0181$, $+0,0399$), `area_nuclear` ($+0,0195\pm0,0064$, $+0,0372$).
  - `HistGB`: `nc_ratio` ($\Delta\text{QWK}=+0,4279\pm0,0444$, $\Delta\text{F1}=+0,2334$), `area_cell` ($+0,1148\pm0,0448$, $+0,0963$), `ratio_area_normalized` ($+0,0536\pm0,0272$, $+0,0613$), `ratio_od_normalized` ($+0,0532\pm0,0098$, $+0,0950$), `area_nuclear` ($+0,0371\pm0,0179$, $+0,0488$).
  - `GradientBoosting`: `nc_ratio` ($\Delta\text{QWK}=+0,5634\pm0,0555$, $\Delta\text{F1}=+0,2641$), `ratio_area_normalized` ($+0,1076\pm0,0406$, $+0,0995$), `area_cell` ($+0,1068\pm0,0520$, $+0,1226$), `ratio_od_normalized` ($+0,0512\pm0,0102$, $+0,0927$), `area_nuclear` ($+0,0233\pm0,0129$, $+0,0422$).
  - `DecisionTree_d5`: `nc_ratio` ($\Delta\text{QWK}=+0,6623\pm0,0559$, $\Delta\text{F1}=+0,2871$), `ratio_area_normalized` ($+0,0728\pm0,0513$, $+0,0813$), `area_nuclear` ($+0,0447\pm0,0399$, $+0,0584$), `ratio_od_normalized` ($+0,0367\pm0,0138$, $+0,0797$), `solidity` ($+0,0220\pm0,0163$, $+0,0287$).
- **Cenário B (Top-6 por $\Delta\text{QWK}$ OOF):**
  - `RandomForest_Balanced`: `nc_ratio` ($\Delta\text{QWK}=+0,0772$, $\Delta\text{F1}=+0,0804$), `cel_area` ($+0,0406$, $+0,0420$), `od` ($+0,0279$, $+0,0632$), `nuc_perim` ($+0,0081$, $+0,0152$), `iod` ($+0,0048$, $+0,0097$), `nuc_irregularity` ($+0,0046$, $+0,0056$).
  - `HistGB`: `nc_ratio` ($+0,5353$, $+0,2396$), `od` ($+0,0256$, $+0,0802$), `cel_area` ($+0,0229$, $+0,0577$), `nuc_perim` ($+0,0139$, $+0,0205$), `nuc_solidity` ($+0,0089$, $+0,0118$), `iod` ($+0,0019$, $+0,0056$).
  - `GradientBoosting`: `nc_ratio` ($+0,4896$, $+0,2358$), `nuc_perim` ($+0,0661$, $+0,0620$), `od` ($+0,0383$, $+0,0865$), `cel_area` ($+0,0380$, $+0,0690$), `iod` ($+0,0273$, $+0,0209$), `nuc_solidity` ($+0,0085$, $+0,0108$).
  - `RandomForest`: `nc_ratio` ($+0,0763$, $+0,0806$), `od` ($+0,0184$, $+0,0625$), `cel_area` ($+0,0140$, $+0,0329$), `nuc_perim` ($+0,0093$, $+0,0308$), `maturity` ($+0,0062$, $+0,0079$), `iod` ($+0,0045$, $+0,0141$).
  - `DecisionTree_d5`: `nc_ratio` ($+0,6615$, $+0,2820$), `nuc_perim` ($+0,1580$, $+0,1613$), `od` ($+0,0282$, $+0,0790$), `axis_ratio` ($+0,0187$, $+0,0140$), `nuc_area` ($+0,0142$, $+0,0393$), `iod` ($+0,0110$, $+0,0300$).
- **Confronto com as variáveis explícitas do Motor de Regras (Estágio 2):**
  1. `nc_ratio` (D2): eixo Alto Grau ($N/C \ge 0,48$ direto; $\ge 0,35$ se `rel_ac < 7,5`; $\ge 0,56/0,64/0,50$ para HSIL; $\ge 0,62/0,68$ inequívoco).
  2. `ratio_area_normalized` (D1 $= A_n / A_{\text{ref}}$): eixo Epidérmico (ASC-US $\ge 1,65$; LSIL $\ge 2,00$; HPV $\ge 2,60$).
  3. `ratio_od_normalized` (D3 $= OD / OD_{\text{ref}}$): hipercromasia (LSIL $\ge 0,74/0,86$; HSIL $\ge 1,00/1,20/1,45$; Inequívoco $\ge 1,40/1,60$).
  4. `solidity` / `irregularity_contour` (M2/D4): núcleo órfão ASC-H ($\ge 0,75$); LSIL $I_c \ge 0,050$; CEC $I_c \ge 0,065/0,11$.
  5. `has_perinuclear_halo` & `num_nuclei` (D7/M6): citopatia clássica de HPV $\to$ LSIL.
  6. `area_cell` (M5) e `area_nuclear` (M1): cálculo de `rel_ac`, calibração intra-lâmina $A_{\text{ref}}$ e detecção de núcleo órfão (`area_cell=None`).

#### B) Complexidade Estrutural (Média por Fold vs. Motor de Regras)

| Modelo / Sistema | Árvores / Regras | Nós / Predicados | Folhas | Prof. Máx |
| :--- | :---: | :---: | :---: | :---: |
| `CenA XGBoost` | 720,0 | 22.474,8 | 11.597,4 | 5,0 |
| `CenA XGBoost_Balanced` | 720,0 | 23.090,0 | 11.905,0 | 5,0 |
| `CenA HistGB` | 600,0 | 28.592,4 | 14.596,2 | 6,0 |
| `CenA HistGB_Balanced` | 600,0 | 28.849,2 | 14.724,6 | 6,0 |
| `CenA GradientBoosting` | 600,0 | 16.672,0 | 8.636,0 | 4,0 |
| `CenA RandomForest` | 200,0 | 165.606,4 | 82.903,2 | 28,4 |
| `CenA RandomForest_Balanced` | 200,0 | 169.052,4 | 84.626,2 | 29,0 |
| `CenA DecisionTree_d5` | 1,0 | 61,4 | 31,2 | 5,0 |
| `CenA DecisionTree_d5_Bal` | 1,0 | 59,8 | 30,4 | 5,0 |
| `CenB RandomForest_Balanced` | 200,0 | 142.317,6 | 71.258,8 | 25,4 |
| `CenB HistGB` | 600,0 | 30.613,2 | 15.606,6 | 6,0 |
| `CenB RandomForest` | 200,0 | 140.101,2 | 70.150,6 | 27,4 |
| `CenB DecisionTree_d5` | 1,0 | 61,4 | 31,2 | 5,0 |
| **`Motor_Regras (Estático)`** | **43 `rule_id`s decl.** | **129 params YAML** | **N/A (DAG)** | **Estágios 0–6** |
| **`Motor_Regras (Dinâm. CRIC)`** | **11,25 regras/lâm.** | **0,703 reg/cél (S2)** | **Determiníst.** | **3–5 cond/cél** |

> Disparos acumulados do Motor por estágio nas 400 lâminas CRIC: `{0: 800, 1: 400, 2: 2265, 3: 78, 4: 158, 5: 400, 6: 400}`.

#### C) XAI Local Comparativa (3 Casos Reais do CRIC — Cenário A)

1. **CASO 1 — Ambos acertam (`ML OOF == GT == Motor Estágio 3`)**
   - Identificação: `slide_id=f29860b096765cfacea56a44c4fd805d`, `instance_id=f29860b096765cfacea56a44c4fd805d_C41`, `cric_image_id=68`, `cric_cell_id=8967`.
   - Features reais: `area_nuclear=1187`, `area_cell=1686`, `ratio_area_normalized=1.583`, `nc_ratio=0.704`, `ratio_od_normalized=2.419`, `solidity=0.9565`, `irregularity_contour=0.0435`, `has_perinuclear_halo=False`, `num_nuclei=1`.
   - Predições: `GT=HSIL` | `RandomForest OOF=HSIL` (`P(HSIL)=1.000`) | `DecisionTree_d5 OOF=HSIL` | `Motor S2=HSIL`, `Motor S3=HSIL`, `Laudo Lâmina=['HSIL']`.
   - Oclusão local (`RandomForest`): `nc_ratio` ($\Delta P(\text{pred})=+0,7450$), `area_cell` ($+0,6900$), `ratio_od_normalized` ($+0,1050$), `irregularity_contour` ($+0,0450$), `ratio_area_normalized` ($+0,0350$).
   - Caminho `DecisionTree_d5`: `nc_ratio=0.704 > 0.3125 -> nc_ratio=0.704 > 0.5306 -> ratio_od_normalized=2.419 > 0.8045 -> ratio_od_normalized=2.419 > 1.332 -> area_cell=1686 <= 3242 -> Folha -> HSIL` (`dist=[0.005, 0.0, 0.0, 0.069, 0.888, 0.037]`).
   - Motor (`ActivatedRuleTrace`): Estágio 1 (`cohort_calibrated_reference_px`, $n_{\text{ref}}=0$, $A_{\text{ref}}=750,0\text{ px}^2$, $OD_{\text{ref}}=0,49$) $\to$ Estágio 2 `R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL` (`AND`, `nc_min=0.62`: $N/C=0,704$, $H_{\text{rel}}=2,42$, $I_c=0,043$) $\to$ Estágio 3 `R5_HIGH_GRADE_UNEQUIVOCAL_HSIL` (45 células inequívocas na lâmina).

2. **CASO 2 — ML acerta e Motor erra (`ML OOF == GT != Motor Estágio 3`)**
   - Identificação: `slide_id=ce433f891aafce35a31e058364a98194`, `instance_id=ce433f891aafce35a31e058364a98194_C20`, `cric_image_id=67`, `cric_cell_id=8905`.
   - Features reais: `area_nuclear=1774`, `area_cell=2506`, `ratio_area_normalized=2.365`, `nc_ratio=0.7079`, `ratio_od_normalized=1.302`, `solidity=0.9699`, `irregularity_contour=0.0301`, `has_perinuclear_halo=False`, `num_nuclei=1`.
   - Predições: `GT=HSIL` | `RandomForest OOF=HSIL` (`P(HSIL)=0.920, P(ASC-H)=0.080`) | `DecisionTree_d5 OOF=HSIL` | `Motor S2=HSIL`, **`Motor S3=ASC-H`**, `Laudo Lâmina=['LSIL', 'ASC-H']`.
   - Oclusão local (`RandomForest`): `nc_ratio` ($\Delta P=+0,6350$), `ratio_area_normalized` ($+0,4400$), `area_cell` ($+0,4250$), `solidity` ($+0,1150$), `irregularity_contour` ($+0,1150$).
   - Caminho `DecisionTree_d5`: `nc_ratio=0.7079 > 0.3125 -> nc_ratio=0.7079 > 0.5306 -> ratio_od_normalized=1.302 > 0.8045 -> ratio_od_normalized=1.302 <= 1.332 -> irregularity_contour=0.0301 <= 0.04775 -> Folha -> HSIL` (`dist=[0.008, 0.0, 0.0, 0.206, 0.786, 0.0]`).
   - Diagnóstico do erro do Motor: no Estágio 2, `R2A_BASAL_HIGH_GRADE` classificou corretamente como `HSIL` (`inequívoca=False`, pois $H_{\text{rel}}=1,30$ e $I_c=0,03$), mas no Estágio 3 a Regra `R5_HIGH_GRADE_DOWNGRADE_ASCH` rebaixou para `ASC-H` (22 células na lâmina sem suporte inequívoco suficiente).

3. **CASO 3 — Motor acerta e ML erra (`Motor Estágio 3 == GT != ML OOF`)**
   - Identificação: `slide_id=bef90ce102d8ea3841e78ed81d2d03ea`, `instance_id=bef90ce102d8ea3841e78ed81d2d03ea_C6`, `cric_image_id=389`, `cric_cell_id=648`.
   - Features reais: `area_nuclear=2142`, `area_cell=2956`, `ratio_area_normalized=2.856`, `nc_ratio=0.7246`, `ratio_od_normalized=1.184`, `solidity=0.9684`, `irregularity_contour=0.0316`, `has_perinuclear_halo=False`, `num_nuclei=1`.
   - Predições: `GT=ASC-H` | `RandomForest OOF=HSIL` (`P(HSIL)=0.985, P(ASC-H)=0.015`) | `DecisionTree_d5 OOF=HSIL` | `Motor S2=HSIL`, **`Motor S3=ASC-H`**, `Laudo Lâmina=['LSIL', 'ASC-H']`.
   - Oclusão local (`RandomForest`): `nc_ratio` ($\Delta P(\text{pred})=+0,7300$, $\Delta P(\text{GT})=-0,2350$), `area_cell` ($+0,4850$, $-0,2800$), `ratio_area_normalized` ($+0,3950$, $-0,3900$), `solidity` ($+0,1600$, $-0,1600$), `irregularity_contour` ($+0,1400$, $-0,1350$).
   - Caminho `DecisionTree_d5`: `nc_ratio=0.7246 > 0.3121 -> ratio_od_normalized=1.184 <= 1.269 -> nc_ratio=0.7246 > 0.7008 -> ratio_od_normalized=1.184 > 0.844 -> ratio_area_normalized=2.856 > 1.372 -> Folha -> HSIL` (`dist=[0.014, 0.0, 0.0, 0.114, 0.871, 0.0]`).
   - Acerto do Motor por contexto de lâmina: Estágio 2 `R2A_BASAL_HIGH_GRADE` (`N/C=0,725`, `H_rel=1,18`, `Ic=0,032`, `inequívoca=False`), seguido pela consolidação contextual `R5_HIGH_GRADE_DOWNGRADE_ASCH` (apenas 7 células suspeitas de alto grau na lâmina, $< 10$ e sem critério inequívoco $\to$ `ASC-H`).

#### D) Comparação Qualitativa Clínica e Regulatória

| Dimensão | ML Tabular | Motor de Regras Determinístico |
| :--- | :--- | :--- |
| **Fidelidade Explicativa** | *Post-hoc* aproximada (permutação/oclusão/SHAP) em ensembles (XGB/HistGB/RF); `DT(depth=5)` é intrínseca, mas cortes numéricos não carregam semântica citológica. | Intrínseca e exata por construção (derivação simbólica direta de `thresholds.yaml` $\to$ `ActivatedRuleTrace`). |
| **Auditabilidade Determinística** | Requer versionamento do pickle/semente; decisão é soma de dezenas/centenas de árvores opacas sem rastro médico-legal padronizado. | 100% determinística com `AuditLog`, regra disparada, valor medido, operador, limiar e laudo canônico Bethesda/INCA (6 blocos). |
| **Cobertura Ontológica** | Restrita às 6 classes escamosas do conjunto de treino CRIC (`NILM..CEC`); não modela glandular (AGC/AIS/Adeno), adequabilidade, ZT, microrganismos ou idade $\ge 45$. | 18 categorias canônicas (escamosa, glandular com origem, outras malignidades), Camada A (adequabilidade revogável) e Camada D. |
| **Invariância Cross-Lab sem Retreino** | Sensível a mudança de escala ($\text{px}^2$ vs. $\mu\text{m}^2$), coloração ou preparo (CPS vs. CML); exige calibração externa ou retreino para novo microscópio/scanner. | Invariante via Estágio 1 (calibração intra-lâmina por células intermediárias $A_{\text{ref}}/OD_{\text{ref}}/E_{\text{ref}}$), `mpp` opcional e perfis CPS/CML. |

### 3.7 Veredito da Revisão Científica

- **Revisor de Pesquisa (`52d4bab8`):** Veredito **`APROVADO`** no Ciclo 1.
- A revisão auditou a coerência matemática e estatística (zero *data leakage*, uso adequado de cluster bootstrap por `slide_id`, aderência literal aos logs reais e transparência quanto às limitações descritas na Seção 7).

---

## 4. Frente de Engenharia

- **Edição de código da aplicação:** **Nenhuma.** Nenhum arquivo de produção em `engine_pipeline/` (motor de regras, schemas, mapeamentos, diretrizes clínicas, servidor ou GUI) nem em `segmentation_pipeline/` foi alterado nesta tarefa.
- **Artefato de teste criado:** `engine_pipeline/experiments/eval_tabular_vs_rules_engine.py` (1.650 linhas), script experimental autocontido e reprodutível que implementa o benchmark OOF completo, a agregação no nível de lâmina, os testes estatísticos pareados (McNemar + bootstrap por cluster), o *profiling* do motor e a auditoria XAI global, estrutural e local.
- **Limpeza de workspace:** O arquivo temporário auxiliar `scratch_t5.txt` foi removido após a execução, restando apenas o script versionável em `engine_pipeline/tests/`.

---

## 5. Validação Final

- **Comando executado (Windows PowerShell 5.1, em `engine_pipeline/`):**
  ```powershell
  $env:PYTHONIOENCODING = "utf-8"
  python experiments/eval_tabular_vs_rules_engine.py
  ```
- **Resultado real observado:**
  - `EXIT_CODE=0`
  - **Duração total:** `386.60s`
- **Verificações formais integradas na execução:**
  - **Zero Data Leakage:** asserções explícitas por fold confirmaram interseção vazia de `slide_id` (Cenário A) e `image` (Cenário B) entre treino e teste nos 5 folds, presença das 6 classes em todos os folds de treino/teste e cobertura integral/sem duplicação das predições OOF ($N = 3.224$ e $N = 3.233$).
  - **Preservação dos invariantes arquiteturais:** nenhum acoplamento entre `segmentation_pipeline/` e `engine_pipeline/` foi introduzido no código de produção; a Camada E (`clinical_management.py`) permaneceu isolada; retrocompatibilidade de payloads, cobertura ontológica e compatibilidade Pydantic v1/v2 permaneceram intactas.

---

## 6. Ciclos de Reprovação e Como Foram Resolvidos

- **Ciclos de reprovação:** **0 (zero reprovações).**
- A Tarefa 5 foi submetida pelo Testador (`f6920118`) e aprovada diretamente no **Ciclo 1** pelo Revisor de Pesquisa (`52d4bab8`) com veredito **`APROVADO`**, condicionado ao registro transparente de **6 ressalvas metodológicas** no relatório final (consolidadas integralmente na Seção 7 abaixo).

---

## 7. Pendências, Riscos e Próximos Passos

### Ressalvas Metodológicas Obrigatórias (Revisor de Pesquisa `52d4bab8`)

1. **Assimetria de calibração *in-sample* do Motor no CRIC vs. avaliação estritamente OOF do ML:**
   - Os parâmetros do Motor de Regras em `thresholds.yaml` foram ajustados/calibrados utilizando conhecimento do conjunto CRIC (*in-sample* em relação à coorte CRIC), ao passo que os modelos tabulares foram avaliados estritamente *Out-of-Fold* via `StratifiedGroupKFold`. Comparações futuras de capacidade de generalização exigem **validação externa *cross-lab*** em uma coorte independente não vista por nenhum dos dois paradigmas.
2. **Viés de prevalência do CRIC e cobertura restrita às 6 classes escamosas:**
   - O subconjunto de 400 lâminas CRIC contém apenas **15% de lâminas `NILM` (60/400)** — muito distante da prevalência real de rastreamento populacional (~90–95% `NILM`), o que infla artificialmente o VPP e reduz o VPN observados nos cortes clínicos binários. Além disso, o experimento cobre apenas as **6 classes escamosas** (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`), enquanto o Motor de Regras abrange **18 categorias canônicas** (incluindo linhagem glandular e outras neoplasias), Camada A e Camada D.
3. **Independência no teste de McNemar celular e ausência de correção de multiplicidade:**
   - No nível celular ($N = 3.224$), as células pertencem a $400$ lâminas (`slide_id`), violando a premissa de independência estrita do teste de McNemar celular. Esse risco foi mitigado pela adoção do **bootstrap pareado por cluster `slide_id`** ($400$ clusters, $B = 1.000$) como inferência primária. Adicionalmente, não foi aplicada correção formal de multiplicidade (ex.: Holm-Bonferroni) sobre os $p$-valores reportados.
4. **Reconstrução aproximada de `SlideInputData` a partir do CSV para profiling de latência e casos locais:**
   - Como o pipeline completo não dispunha das imagens originais no workspace, a reexecução de `evaluate_slide()` para medir latência e extrair `ActivatedRuleTrace` reconstruiu `SlideInputData` a partir das 9 features do CSV (com `od_approx = ratio_od_normalized * 0.49`, `chromatin_entropy = 3.35`, `squamous_cellularity_count = 8000`). A reconstrução alcançou **97,12%** (Estágio 2) e **97,18%** (Estágio 3) de concordância com o CSV original, e os 3 casos locais foram explicitamente filtrados para exigir **100% de consistência** entre o CSV e a reconstrução.
5. **Omissão de `XGBoost` nas tabelas resumidas de exibição das seções 5.3 e 6.1 do script:**
   - Embora `XGBoost` e `XGBoost_Balanced` tenham sido integralmente avaliados em todas as métricas globais (2.1, 3.1, 5.1), por classe (2.2, 5.2), impacto A$\to$B (5.4), complexidade estrutural (6.2) e testes estatísticos (Seção 4), os blocos de exibição resumida das seções **5.3** (cortes binários do Cenário B) e **6.1** (`permutation_importance` A/B) imprimiram apenas o subconjunto selecionado em `rows_b_cut` e `pi_focus_models`/`pi_focus_b` (que não incluiu `XGBoost` no Cenário B porque os líderes em QWK/Macro-F1/Acc foram `RandomForest_Balanced` e `RandomForest`).
6. **Diferença amostral ($N = 3.224$ vs. $N = 3.233$) entre Cenário A e Cenário B:**
   - O Cenário A utiliza $3.224$ células (`cric_filtered_morphometry_cells.csv`), enquanto o Cenário B utiliza $3.233$ núcleos (`nucleos.csv`), tornando a comparação **Cenário A vs. Cenário B** (Seção 5.4) estritamente descritiva e **não pareada** instância a instância.

### Limitações de Ambiente e Próximos Passos

- **Pacotes ausentes no Python 3.14:** `lightgbm`, `catboost` e `shap` não estavam instalados no ambiente `3.14.0`, impedindo a inclusão dessas bibliotecas e substituindo SHAP por oclusão local OOF + caminho exato da árvore. Caso se deseje avaliá-los futuramente, recomenda-se ambiente compatível (ex.: Python 3.11/3.12 com wheels compilados).
- **Próximos passos recomendados:**
  1. Executar validação externa *cross-lab* independente (fora da coorte CRIC) para comparar generalização pura entre o Motor determinístico e modelos tabulares treinados no CRIC.
  2. Avaliar arquiteturas híbridas neuro-simbólicas (conforme especificado na Tarefa 4) em que classificadores tabulares ou features contínuas alimentem um agregador pós-motor com restrições clínicas R5/Bethesda e calibração *cross-lab*.
  3. Expandir os cortes de impressão das seções 5.3 e 6.1 do script caso se deseje inspecionar `XGBoost` em `permutation_importance` e cortes binários do Cenário B.

---

## 8. Referências aos Logs

- Log consolidado da orquestração (contendo o registro das tarefas 1–5, resultados resumidos e veredito da Tarefa 5):
  - `.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md`
- Script experimental validado:
  - `engine_pipeline/experiments/eval_tabular_vs_rules_engine.py`
