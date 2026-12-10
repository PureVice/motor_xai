# Relatório — Tarefa 2: Características Morfométricas Mais Importantes por Classe Bethesda

- **Data:** `2026-12-04`
- **Tarefa:** Tarefa 2 — Levantamento empírico e normativo das características morfométricas mais discriminantes por classe do Sistema Bethesda (TBS 2014 / INCA 2012) e contraste com o `motor_xai`
- **Responsáveis:** Orquestrador (`c4520901`), Pesquisador de Dados (`squad-pesquisador-dados` / `26c4d87b`), Revisor de Pesquisa (`5ade88af`), Redator (`squad-redator`)

---

## 1. Resumo Executivo

- **Objetivo:** Determinar, com base empírica nos dados CRIC extraídos pelo pipeline do repositório e em contraste com os critérios normativos TBS 2014 / INCA 2012 implementados no `motor_xai`, quais variáveis morfométricas distinguem cada categoria diagnóstica de Bethesda — tanto em cenário um-contra-todos (OvR) quanto nas fronteiras clínicas adjacentes —, documentando também as categorias sem amostras na base CRIC.
- **Status final:** **Concluída**
- **Síntese da entrega:** A análise científica foi aprovada no Ciclo 1 pelo Revisor de Pesquisa (`5ade88af`, **`VEREDITO: APROVADO`**), sem reprovações, com integração de duas notas menores não-bloqueantes. Os achados confirmam que `nc_ratio` ($\epsilon^2 = 0,8145$) e `cel_area` ($\epsilon^2 = 0,7132$) dominam a separação do eixo escamoso, com destaque para a fronteira mais nítida do conjunto entre `LSIL vs ASC-H` (`AUC = 0,994` para `nc_ratio`). Por outro lado, revelam três pontos críticos para o `motor_xai`: (i) `entropy` e `cv_od` invertem direção em `HSIL` (`AUC = 0,323` e `0,349` em `NILM vs >=HSIL`); (ii) `nc_ratio` cai acentuadamente em `CEC` (mediana `0,341`, `AUC = 0,164` em `HSIL vs CEC`), ficando `CEC queratinizante` bloqueado pelo teto `nc >= 0,50` no ramo `standard_bethesda` (`rules_engine.py:1540-1582`); e (iii) não há casos positivos rotulados no CRIC para linhagem glandular (`AGC`, `AIS`, `Adenocarcinoma`) nem `Outras neoplasias malignas`, cujos critérios permanecem estritamente normativos no Ramo 2B / Estágio 4.

---

## 2. Plano e Subtarefas

A Tarefa 2 seguiu o fluxo científico `squad-pesquisador-dados` (`26c4d87b`) $\to$ `revisor-pesquisa` (`5ade88af`) $\to$ `squad-redator`, organizada nas seguintes subtarefas:

1. **Subtarefa 2.1 — Auditoria amostral e qualidade dos dados CRIC:** caracterizar a distribuição das 6 classes escamosas em `nucleos.csv` ($N = 3.233$, 400 imagens) e `cric_filtered_morphometry_cells.csv` ($N = 3.224$), incluindo prevalência de núcleos órfãos (`is_orphan`) e padrão de ausência em `halo`.
2. **Subtarefa 2.2 — Análise univariada, tamanho de efeito e fronteiras clínicas:** computar testes de Kruskal-Wallis ($H$, $\epsilon^2$), medianas (e IQR quando disponível), AUC ROC OvR com Cliff's $\delta$ e AUC nas fronteiras adjacentes de progressão Bethesda.
3. **Subtarefa 2.3 — Modelagem multivariada sem vazamento (OOF):** treinar modelos de Regressão Logística (LR) e Random Forest (RF) com `StratifiedGroupKFold(n_splits=5)` agrupado por `image` para estimar AUC OOF e importância por permutação (`permutation_importance`).
4. **Subtarefa 2.4 — Contraste classe a classe com TBS 2014 / INCA / `motor_xai` e cobertura de classes ausentes:** confrontar as assinaturas empíricas com `rules_engine.py` e `thresholds.yaml`, além de documentar critérios normativos para classes glandulares e `Outras neoplasias malignas` (0 amostras no CRIC).
5. **Subtarefa 2.5 — Revisão científica e compilação:** submeter a análise ao Revisor de Pesquisa (`5ade88af`), incorporar notas menores e consolidar este relatório.

---

## 3. Frente Científica

- **Veredito final do Revisor de Pesquisa (`5ade88af`):** **`APROVADO`** (Ciclo 1, com 2 notas menores não-bloqueantes devidamente incorporadas).
- **Fontes analisadas:**
  - Datasets e estatísticas do repositório: `segmentation_pipeline/resultados_testes/completo_mpp0228/nucleos.csv` ($N = 3.233$, 400 imagens), `segmentation_pipeline/resultados_testes/completo_mpp0228/estatisticas_features.csv` e `engine_pipeline/tests/cric_csv_evaluation/results/cric_filtered_morphometry_cells.csv` ($N = 3.224$).
  - Código e configurações normativas (leitura): `engine_pipeline/engine/rules_engine.py`, `engine_pipeline/config/thresholds.yaml`, `engine_pipeline/mappings/inca_mapping.py`.
  - Referências normativas adotadas no código: The Bethesda System for Reporting Cervical Cytology (TBS 2014 / Nayar & Wilbur 2015) e Nomenclatura Brasileira para Laudos Citopatológicos Cervicais (INCA 2012 / 2016).

### 3.1 Caracterização da Amostra CRIC (`Evidência consolidada`)

- **`nucleos.csv` ($N = 3.233$ núcleos em 400 imagens):**
  - `is_orphan` global = `7/3.233` (`0,22%`).
  - A ausência de `halo` (`NaN`) segue mecanismo **MNAR (*Missing Not At Random*)**, concentrado em lesões de alto grau devido ao colapso/escassez citoplasmática.

| Classe Bethesda | $n$ (núcleos) | Imagens | `is_orphan` (%) | `halo` NaN (%) |
| --- | ---: | ---: | ---: | ---: |
| **NILM** | 862 | 314 | 0,23% | 1,39% |
| **ASC-US** | 286 | 137 | 0,00% | 0,00% |
| **LSIL** | 598 | 165 | 0,00% | 0,00% |
| **ASC-H** | 536 | 33 | 0,93% | 34,89% |
| **HSIL** | 874 | 41 | 0,00% | 69,34% |
| **CEC** | 77 | 21 | 0,00% | 23,38% |

### 3.2 Análise Univariada: Kruskal-Wallis e Medianas por Classe (`Evidência consolidada`)

#### 3.2.1 `nucleos.csv` ($N = 3.233$; `halo` com $n = 2.410$)

> **Nota de transparência:** Para `nc_ratio`, estão disponíveis as medianas e intervalos interquartis (IQR Q25–Q75) completos; para `cel_irregularity` em `CEC`, consta `Q75 = 0,283`. Para as demais combinações feature × classe, apenas as medianas foram consolidadas no material verificado (IQRs completos: *não informado*).

- **`nc_ratio` — Mediana (IQR Q25–Q75)** ($H = 2627,72$; $\epsilon^2 = 0,8145$):
  - **NILM:** `0,026` (`0,015–0,041`)
  - **ASC-US:** `0,129` (`0,091–0,184`)
  - **LSIL:** `0,140` (`0,096–0,199`)
  - **ASC-H:** `0,530` (`0,451–0,624`)
  - **HSIL:** `0,646` (`0,560–0,713`)
  - **CEC:** `0,341` (`0,171–0,539`)

| Feature | $H$ | $\epsilon^2$ | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nc_ratio` | 2627,72 | 0,8145 | 0,026 | 0,129 | 0,140 | 0,530 | 0,646 | 0,341 |
| `cel_area` ($\mu\text{m}^2$) | 2301,66 | 0,7132 | 1407,6 | 969,8 | 933,4 | 140,5 | 110,8 | 170,3 |
| `nuc_perim` ($\mu\text{m}$) | 1772,44 | 0,5477 | 26,2 | 47,5 | 47,6 | 38,4 | 37,2 | 32,5 |
| `nuc_area` ($\mu\text{m}^2$) | 1609,45 | 0,4972 | 39,0 | 123,5 | 123,7 | 76,8 | 71,4 | 45,7 |
| `iod` | 1478,44 | 0,4566 | 16,4 | 39,3 | 50,4 | 36,3 | 52,3 | 37,1 |
| `od` | 1068,40 | 0,3295 | 0,488 | 0,306 | 0,421 | 0,539 | 0,768 | 0,757 |
| `entropy` | 572,72 | 0,1759 | 3,349 | 3,453 | 3,658 | 3,162 | 2,972 | 2,974 |
| `cv_od` | 354,10 | 0,1082 | 0,272 | 0,279 | 0,295 | 0,219 | 0,227 | 0,233 |
| `axis_ratio` | 326,97 | 0,0998 | 1,270 | 1,375 | 1,421 | 1,570 | 1,524 | 1,786 |
| `nuc_circularity` | 243,08 | 0,0738 | 0,718 | 0,718 | 0,693 | 0,668 | 0,670 | 0,594 |
| `cel_irregularity` | 171,85 | 0,0518 | 0,047 | 0,052 | 0,056 | 0,039 | 0,039 | 0,051 (`Q75=0,283`) |
| `nuc_irregularity` | 126,90 | 0,0378 | 0,045 | 0,040 | 0,051 | 0,049 | 0,046 | 0,079 |
| `halo` ($n = 2.410$) | 74,67 | 0,0290 | *não informado* | *não informado* | *não informado* | *não informado* | *não informado* | *não informado* |

#### 3.2.2 Descritores normalizados e citoplasmáticos em `cric_filtered_morphometry_cells.csv` ($N = 3.224$)

| Descritor | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ratio_area_normalized` (mediana) | 1,026 | 3,191 | 3,213 | 1,917 | 1,832 | 1,220 |
| `ratio_od_normalized` (mediana) | 0,971 | 0,634 | 0,871 | 1,113 | 1,538 | 1,537 |
| `has_perinuclear_halo` (%) | 19,1% | 15,7% | 25,8% | 7,0% | 8,6% | 11,0% |
| `num_nuclei > 1` (%) | *não informado* | *não informado* | 0,7% | *não informado* | *não informado* | 2,7% |

### 3.3 Discriminância Um-contra-Todos: AUC ROC OvR e Cliff's $\delta$ (`Evidência consolidada`)

| Classe (positiva vs. demais) | Principais features — AUC ROC OvR (Cliff's $\delta$) |
| --- | --- |
| **NILM** | `nc_ratio` `0,041` (`-0,92`), `nuc_perim` `0,072` (`-0,86`), `iod` `0,075` (`-0,85`), `nuc_area` `0,111` (`-0,78`), `cel_area` `0,858` (`+0,72`) |
| **ASC-US** | `nuc_area` `0,792` (`+0,58`), `nuc_perim` `0,777` (`+0,55`), `od` `0,214` (`-0,57`), `cel_area` `0,708` (`+0,42`) |
| **LSIL** | `nuc_perim` `0,825` (`+0,65`), `nuc_area` `0,822` (`+0,64`), `entropy` `0,745` (`+0,49`), `cel_area` `0,722` (`+0,44`), `iod` `0,688` (`+0,38`) |
| **ASC-H** | `nc_ratio` `0,751` (`+0,50`), `cel_area` `0,224` (`-0,55`), `axis_ratio` `0,620` (`+0,24`) |
| **HSIL** | `nc_ratio` `0,931` (`+0,86`), `cel_area` `0,105` (`-0,79`), `od` `0,814` (`+0,63`), `iod` `0,730` (`+0,46`), `entropy` `0,306` (`-0,39`), `cv_od` `0,367` (`-0,27`) |
| **CEC** | `nuc_irregularity` `0,754` (`+0,51`), `od` `0,752` (`+0,50`), `axis_ratio` `0,671` (`+0,34`), `cel_irregularity` `0,641` (`+0,28`), `nuc_circularity` `0,305` (`-0,39`) |

### 3.4 Fronteiras Clínicas Adjacentes (`Evidência consolidada`)

Na tabela abaixo, a classe clinicamente mais grave de cada par é codificada como positiva (`1`):

| Fronteira | AUC por feature (classe mais grave = 1) | Interpretação empírica |
| --- | --- | --- |
| **NILM vs ASC-US** | `nuc_perim` `0,978`, `nuc_area` `0,975`, `ratio_area_norm` `0,964`, `nc_ratio` `0,904`, `iod` `0,894`, `od` `0,266` (`ratio_od_norm` `0,260`) | Separação nuclear forte; `ASC-US` apresenta perfil **hipocrômico** frente a `NILM`. |
| **ASC-US vs LSIL** | `ratio_od_norm` `0,674`, `od` `0,661`, `entropy` `0,642`, `iod` `0,632`, `nuc_irregularity` `0,613`, `ratio_area_norm` `0,514` | Forte sobreposição de área nuclear (`ratio_area_norm` próximo ao acaso); distinção moderada via densidade óptica e textura/halo. |
| **LSIL vs ASC-H** | `nc_ratio` `0,994`, `cel_area` `0,008` | **Fronteira mais nítida de todo o dataset**, separando o eixo maduro/superficial do eixo basal/metaplásico. |
| **ASC-H vs HSIL** | `nc_ratio` `0,726`, `od` `0,724`, `ratio_od_norm` `0,721`, `iod` `0,647`, `nuc_area` `0,479`, `nuc_irregularity` `0,448` | Área e irregularidade nucleares não separam bem o par; a progressão apoia-se em `nc_ratio`, `od`/`ratio_od_norm` e `iod`. |
| **HSIL vs CEC** | `nc_ratio` `0,164`, `nuc_irregularity` `0,756`, `cel_area` `0,696`, `cel_irregularity` `0,687`, `axis_ratio` `0,606`, `nuc_circularity` `0,359` | `nc_ratio` **cai** em `CEC` (citoplasma queratinizado/alongado residual); ganham destaque irregularidade nuclear/celular, área celular maior e alongamento (`axis_ratio`). |
| **NILM vs >=HSIL** (`HSIL + CEC`) | `nc_ratio` `0,991`, `cel_area` `0,024`, `iod` `0,957`, `ratio_od_norm` `0,842`, `od` `0,814`, `entropy` `0,323`, `cv_od` `0,349` | `entropy` e `cv_od` apresentam **inversão de direção** ($\text{AUC} < 0,35$) em lesões de alto grau. |

> **Nota metodológica explícita (conforme parecer do Revisor de Pesquisa `5ade88af`):** O recorte **`NILM vs >=HSIL`** na tabela de fronteiras refere-se exclusivamente a **`HSIL + CEC`** (**excluindo `ASC-H`**). Isso explica a diferença legítima frente à coluna `auc_normal_vs_alto_grau` de `estatisticas_features.csv` (`nc_ratio = 0,9901`, `cel_area = 0,0259`, `iod = 0,9229`, `od = 0,7288`, `entropy = 0,3518`, `cv_od = 0,3445`), cujo grupo positivo agrega **`ASC-H + HSIL + CEC`**.

### 3.5 Importância Multivariada OOF sem Vazamento (`Evidência consolidada`)

Validação realizada com `StratifiedGroupKFold(n_splits=5)` agrupado por `image` (zero *data leakage* entre núcleo/imagem de treino e validação):

| Classe (OvR) | LR OOF AUC | RF OOF AUC | Top 5 RF `permutation_importance` |
| --- | ---: | ---: | --- |
| **NILM** | 0,9775 | 0,9803 | `nc_ratio` (`+0,0445`), `nuc_perim` (`+0,0214`), `iod` (`+0,0131`), `nuc_area` (`+0,0109`), `cel_area` (`+0,0078`) |
| **ASC-US** | 0,9063 | 0,9148 | `cel_area` (`+0,0733`), `nc_ratio` (`+0,0409`), `nuc_perim` (`+0,0229`), `od` (`+0,0179`), `nuc_area` (`+0,0137`) |
| **LSIL** | 0,9332 | 0,9543 | `nc_ratio` (`+0,0556`), `cel_area` (`+0,0434`), `nuc_perim` (`+0,0136`), `nuc_area` (`+0,0091`), `iod` (`+0,0057`) |
| **ASC-H** | 0,8677 | 0,8966 | `nc_ratio` (`+0,2098`), `cel_area` (`+0,0371`), `od` (`+0,0294`), `iod` (`+0,0080`), `axis_ratio` (`+0,0063`) |
| **HSIL** | 0,9481 | 0,9467 | `nc_ratio` (`+0,0995`), `cel_area` (`+0,0295`), `od` (`+0,0271`), `iod` (`+0,0192`), `halo` (`+0,0051`) |
| **CEC** | 0,9464 | 0,9360 | `od` (`+0,0646`), `cel_area` (`+0,0410`), `cel_solidity` (`+0,0111`), `cel_irregularity` (`+0,0087`), `nuc_circularity` (`+0,0083`) |

### 3.6 Contraste Classe a Classe: TBS 2014 / INCA 2012 vs. Achados Empíricos vs. `motor_xai` (`Evidência consolidada` / `Recomendação`)

| Classe | Critério TBS 2014 / INCA 2012 & `motor_xai` (`rules_engine.py` / `thresholds.yaml`) | Assinatura Empírica CRIC e Aderência / Lacuna |
| --- | --- | --- |
| **NILM** | Células escamosas maduras/intermediárias de referência (`nc_ratio <= 0,14` no padrão, `<= 0,08` em `px`; `A_ref` ~ `35-39 um²`). | `nc_ratio` mediano `0,026`, `cel_area` `1407,6 um²`, `nuc_area` `39,0 um²`. Separação excelente do espectro neoplásico (`RF OOF AUC = 0,9803`). |
| **ASC-US** | Aumento nuclear discreto em citoplasma maduro (`ratio_area_ascus_min = 2,5` padrão / `1,65` upstream; `nc_ratio` `0,15–0,40` padrão / `>= 0,06` upstream), ou rota por incerteza/dessecamento. | `nuc_area` `123,5 um²` (`ratio_area_norm = 3,191`), porém **hipocrômico** (`od = 0,306`, `ratio_od_norm = 0,634`). O motor já contempla limiar upstream `1,65x` e rota de incerteza; `ASC-US vs LSIL` depende mais de `od`/`ratio_od_norm` e textura que de `ratio_area_norm` (`AUC = 0,514`). |
| **LSIL** | Cariomegalia marcada (`ratio_area_lsil_min = 3,0` padrão / `2,00` upstream) e/ou efeito citopático de HPV (`has_perinuclear_halo`, multinucleação `num_nuclei > 1`). | `nuc_area` `123,7 um²` (`ratio_area_norm = 3,213`), `ratio_od_norm = 0,871`, maior `entropy` (`3,658`) e maior prevalência de `has_perinuclear_halo` (`25,8%`). `num_nuclei > 1` ocorre em `0,7%` (baixa cobertura isolada, coerente com regra auxiliar). |
| **ASC-H** | Eixo basal/metaplásico com `N/C` elevado (`nc_ratio_high_grade_min = 0,50` padrão / sub-regras de células pequenas em upstream) sem critérios suficientes de `HSIL` ou retido pela Regra `R5`. | `nc_ratio` `0,530`, `cel_area` `140,5 um²`, `od` `0,539`, `axis_ratio` `1,570`, `is_orphan = 0,93%`, `halo NaN = 34,89%`. Fronteira `LSIL vs ASC-H` é quase perfeitamente linear em `nc_ratio` (`AUC = 0,994`). |
| **HSIL** | `N/C` acentuado (`>= 0,50–0,68`), hipercromasia (`H_rel`), irregularidade nuclear (`Ic >= 0,12` ou solidez `<= 0,88`) e confirmação populacional (`R5`). | `nc_ratio` `0,646`, `cel_area` `110,8 um²`, `od` `0,768` (`ratio_od_norm = 1,538`), `iod` `52,3`, `halo NaN = 69,34%`. **Inversão crítica:** `entropy` (`2,972`) e `cv_od` (`0,227`) caem em `HSIL` (`AUC = 0,306` e `0,367` OvR). |
| **CEC** | No ramo `standard_bethesda` (`rules_engine.py:1540-1582`), `R2A_BASAL_CEC_DIATHESIS` e `R2A_BASAL_CEC_KERATINIZING` estão aninhados sob `if is_high_nc:` (`nc >= 0,50`). No ramo upstream (`px_calib`), há perfis `tadpole`, `bizarre`, `basaloid` com `nc` mínimo reduzido (`0,04`, `0,09`, `0,13`). | `nc_ratio` mediano cai para `0,341` (Q25=`0,171`), tornando o teto `nc >= 0,50` em `standard_bethesda` um **bloqueio estrutural** para `CEC queratinizante`. Os marcadores reais de `CEC` são `nuc_irregularity` (`0,079`, `AUC=0,754`), `od` (`0,757`, `AUC=0,752`), `axis_ratio` (`1,786`), `cel_irregularity` (`Q75=0,283`), `nuc_circularity` (`0,594`) e `cel_solidity`. |

### 3.7 Cobertura das Classes Ausentes no CRIC: Linhagem Glandular e Outras Neoplasias (`Evidência consolidada`)

Na base CRIC avaliada, existem **`0` amostras positivas rotuladas** para `AGC`, `AIS`, `Adenocarcinoma` e `Outras neoplasias malignas`. Portanto, não há métricas empíricas CRIC para essas categorias; seus critérios vigentes no `motor_xai` são estritamente normativos (TBS 2014 / INCA 2012), implementados em `rules_engine.py` (Ramo 2B, `L1928-2215`, e Estágio 4, `L2843-2876`) e `thresholds.yaml` (`L241-246`):

| Categoria Bethesda / INCA | Critérios normativos e variáveis exigidas no `motor_xai` | Regras / Guardas arquiteturais |
| --- | --- | --- |
| **AGC** (`AGC_NOS`, `AGC_ENDOCERVICAL`, `AGC_ENDOMETRIAL`, `AGC_FAVOR_NEOPLASIA`) | Arquitetura glandular positiva (`has_3d_overlap` via `is_3d_overlapping` ou `nuclear_overlapping_ratio >= 0,30`, combinada a `loss_of_honeycomb`, `has_palisading`, `has_feathering` ou `has_rosettes`), ou `glandular_origin` explícita (`endocervic*`, `endometrial`). Para `AGC_FAVOR_NEOPLASIA`: `has_marked_nuclear_atypia` ou (`nuclear_overlapping_ratio >= 0,40` + `loss_of_honeycomb` + `rosettes`/`feathering`/`palisading`), ou retenção por má preservação/incerteza. | No modo upstream, exige cluster HCG denso (`num_cells >= min_upstream_cluster_cells = 4`). Ignora `is_reparative_syncytium`. |
| **AIS** (*Adenocarcinoma in situ*) | Exige arquitetura glandular positiva (nunca apenas alongamento isolado) associada a `has_mitoses`, `has_apoptotic_bodies` ou `nuclear_elongation_ratio >= 1,80` (`ais_elongation_min`). | Sob artefato/incerteza sem diátese+macronucléolos, sofre rebaixamento de segurança para `AGC_FAVOR_NEOPLASIA` (`R2B_GLAND_AIS_ARTIFACT_UNCERTAINTY_DOWNGRADE`). |
| **Adenocarcinoma** (`Endocervical`, `Endometrial`, `Extrauterino`, `NOS` / genérico) | Arquitetura glandular positiva ou atipia marcante **com** `has_macronucleoli` **e** (`has_dirty_background_diathesis` ou `has_tumor_diathesis` ou `has_marked_nuclear_atypia`), subespecificado por `glandular_origin`. | Sob artefato/incerteza e sem combinação inequívoca de `has_macronucleoli` + diátese, é retido em `AGC_FAVOR_NEOPLASIA` (`R2B_GLAND_ARTIFACT_UNCERTAINTY_DOWNGRADE`). |
| **Outras neoplasias malignas** | Sinalizador global de lâmina `has_other_malignant_neoplasms` (e campo opcional `other_malignant_neoplasms_details`) no Estágio 4 (`R4_OTHER_MALIGNANT_NEOPLASMS`). | Submetida à Regra `R4` de multivaloração independente entre linhagens (escamosa, glandular e outras malignidades). |

### 3.8 Recomendações Aplicáveis ao `motor_xai` (`Recomendação` / `Hipótese`)

1. **Não ativar `E_rel` nem substituí-lo ingenuamente por `cv_od >= limiar` em `HSIL`** (`Evidência consolidada` / `Recomendação`): tanto `entropy` (`AUC = 0,323` em `NILM vs >=HSIL`) quanto `cv_od` (`AUC = 0,349`) apresentam valores **menores** no alto grau do que em `NILM`/`LSIL`. Qualquer limiar de textura em `HSIL` deve respeitar a inversão empírica ou investigar textura diretamente no espaço de densidade óptica (OD).
2. **Desacoplar `CEC queratinizante` do teto `nc >= 0,50` em `standard_bethesda`** (`Recomendação`): retirar `R2A_BASAL_CEC_KERATINIZING` de dentro do bloco `if is_high_nc:` (`rules_engine.py:1540-1582`), explorando `nuc_irregularity`, `od`/`ratio_od_normalized`, `axis_ratio`, `cel_irregularity` e `nuc_circularity`. **Exigência de segurança:** validar rigorosamente contra falsos positivos em `LSIL`/`NILM` e preservar integralmente os `45/45` `rule_id`s auditados.
3. **Fortalecer a separação `ASC-H vs HSIL` via combinação contínua `nc_ratio + H_rel + iod`** (`Hipótese` / `Recomendação`): dado que `nuc_area` (`AUC = 0,479`) e `nuc_irregularity` (`AUC = 0,448`) não discriminam esse par no CRIC, priorizar a combinação de `nc_ratio` (`0,726`), `od`/`ratio_od_norm` (`0,724`/`0,721`) e `iod` (`0,647`).
4. **Manter a guarda arquitetural no Ramo 2B** (`Evidência consolidada` / `Recomendação`): preservar a exigência de arquitetura glandular positiva (`has_3d_overlap` + sinal arquitetural glandular ou `glandular_origin` explícita) e `min_upstream_cluster_cells >= 4`, evitando promoção de HCGs escamosos enquanto não houver base externa glandular anotada.

---

## 4. Frente de Engenharia

- **Não aplicável:** tarefa de caráter estritamente científico e empírico. Nenhum arquivo de código da aplicação ou de testes foi criado ou modificado.

---

## 5. Validação Final

- **Validação empírica em memória sem vazamento:** os modelos multivariados OvR (LR e RF) e as importâncias por permutação foram avaliados em memória sobre `nucleos.csv` ($N = 3.233$) com `StratifiedGroupKFold(n_splits=5)` agrupado por `image`, garantindo ausência de vazamento entre núcleos da mesma imagem.
- **Auditoria documental e cruzamento de valores pelo Revisor de Pesquisa (`5ade88af`):**
  - Conferência de `10/10` estatísticas de Kruskal-Wallis contra `segmentation_pipeline/resultados_testes/completo_mpp0228/estatisticas_features.csv`.
  - Conferência dos achados e limiares vigentes contra `engine_pipeline/engine/rules_engine.py` (`L1240-1620`, `L1928-2215`, `L2843-2876`) e `engine_pipeline/config/thresholds.yaml`.
  - Verificação explícita da distinção entre o recorte `NILM vs >=HSIL` (`HSIL + CEC`, sem `ASC-H`) e a coluna `auc_normal_vs_alto_grau` (`ASC-H + HSIL + CEC`) em `estatisticas_features.csv`.

---

## 6. Ciclos de Reprovação e Como Foram Resolvidos

- **Nenhuma reprovação:** a Tarefa 2 obteve **`VEREDITO: APROVADO`** já no **Ciclo 1** (`squad-pesquisador-dados` `26c4d87b` $\to$ `revisor-pesquisa` `5ade88af`).
- **Notas menores não-bloqueantes integradas neste relatório:**
  1. Explicitar na seção de fronteiras que `NILM vs >=HSIL` compreende `HSIL + CEC` (excluindo `ASC-H`), diferenciando-o da coluna `auc_normal_vs_alto_grau` (`ASC-H + HSIL + CEC`) de `estatisticas_features.csv`.
  2. Registrar a exigência de validação contra falsos positivos em `LSIL`/`NILM` (além da manutenção dos `45/45` `rule_id`s) em qualquer alteração futura para desacoplar `CEC queratinizante` de `nc >= 0,50`.

---

## 7. Pendências, Riscos e Próximos Passos

1. **Engenharia futura para `CEC queratinizante`:** ao desacoplar `R2A_BASAL_CEC_KERATINIZING` de `nc >= 0,50` em `standard_bethesda` (`rules_engine.py:1540-1582`), validar estritamente a taxa de falsos positivos em `LSIL` e `NILM` e garantir cobertura contínua dos `45/45` `rule_id`s em `evaluate_groundtruth.py`.
2. **Investigação de textura em espaço OD:** investigar descritores de textura diretamente no espaço de Densidade Óptica (OD), visto que tanto `entropy` quanto `cv_od` sofrem queda no alto grau (`HSIL`/`CEC`).
3. **Coleta de base glandular externa anotada:** obter amostras anotadas de `AGC`, `AIS`, `Adenocarcinoma` e `Outras neoplasias malignas` (atualmente `0` casos positivos no CRIC) para calibração e validação empírica do Ramo 2B.
4. **Risco de ausência de valores na base:** o padrão MNAR de `halo` NaN (`69,34%` em `HSIL` vs `0%` em `ASC-US`/`LSIL`) contraindica imputação ingênua ou uso de `halo` como critério eliminatório no alto grau.

---

## 8. Referências aos Logs

- Log consolidado da orquestração: `.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md`
