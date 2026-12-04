# Relatório de Validação — Módulo de Extração (`extract.py`)

Este relatório documenta a verificação matemática sintética ([`tests/test_synthetic_extract.py`](../../tests/test_synthetic_extract.py)) e a validação determinística no dataset público **CRIC Cervix** ([`tests/test_extract_cric.py`](../../tests/test_extract_cric.py)) usando a **calibração espacial oficial da UFOP ($\text{mpp} = 0{,}228\ \mu\text{m/pixel}$)**.

> [!NOTE]
> **Escopo:** os testes isolam e validam o módulo [`extract.py`](../../extract.py). Os contornos manuais (*ground truth*) do CRIC isolam a etapa de segmentação; na bateria `T4`, o `motor_xai` é invocado apenas para verificar integridade de contrato JSON (`SlideInputData`) e ausência de erros de execução, sem avaliar desempenho diagnóstico do motor.

---

## Sumário

1. [Resumo Executivo](#1-resumo-executivo)
2. [Parte 1 — Verificação Matemática Sintética](#2-parte-1--verificação-matemática-sintética)
3. [Parte 2 — Validação no Dataset CRIC Cervix](#3-parte-2--validação-no-dataset-cric-cervix)
   - [Dados e calibração](#31-dados-e-calibração)
   - [Metodologia e reprodução](#32-metodologia-e-reprodução)
   - [Gargalos identificados e corrigidos](#33-gargalos-identificados-e-corrigidos)
4. [Resultados `T1` a `T4`: Invariantes, Contagem, Pareamento e Contrato](#4-resultados-t1-a-t4-invariantes-contagem-pareamento-e-contrato)
5. [Resultados `T5`: Coerência Biológica nas 3.233 Células (µm²)](#5-resultados-t5-coerência-biológica-nas-3233-células-µm²)
6. [Nota sobre Execuções Anteriores sem Calibração (`mpp = 0`)](#6-nota-sobre-execuções-anteriores-sem-calibração-mpp--0)
7. [Limitações Metodológicas](#7-limitações-metodológicas)

---

## 1. Resumo Executivo

| Execução | Escopo | Calibração | Imagens / Células | Tempo total (média / med.) | Principais resultados | Artefatos |
|---|---|---|---|---|---|---|
| **Testes sintéticos** | Verificação analítica exata | Independente de `mpp` | Imagens sintéticas | < 2 s | **100% aprovado** (`M3`, `M4`, `M6`, `D7`, `D8`, alerta `mpp=0`, canais) | [`tests/test_synthetic_extract.py`](../../tests/test_synthetic_extract.py) |
| **Sanidade (CRIC)** | Amostra estratificada determinística | `0,228 µm/px` | 40 imgs / 1.136 células | 243,7 s (6,09 s / 5,52 s) | **0** erros de invariantes/contrato; pareamento **99,03%** (1.125/1.136); 6/7 hipóteses em 40 imgs | [`sanidade_40_mpp0228/`](../../resultados_testes/sanidade_40_mpp0228) |
| **Completo (CRIC)** | Dataset inteiro | `0,228 µm/px` | 400 imgs / 3.233 células | 1.341,1 s / 22,4 min (3,35 s / 2,73 s) | **3.233/3.233** estruturas conservadas; **0** erros de cálculo/schema; pareamento **99,32%** (3.211/3.233); **7/7** hipóteses confirmadas (`nc_ratio` AUC = **0,990**) | [`completo_mpp0228/`](../../resultados_testes/completo_mpp0228) |

---

## 2. Parte 1 — Verificação Matemática Sintética

Antes de interpretar tendências biológicas em dados reais, [`tests/test_synthetic_extract.py`](../../tests/test_synthetic_extract.py) valida analiticamente as fórmulas críticas de `extract.py` sobre imagens sintéticas com resposta exata conhecida:

```bash
python tests/test_synthetic_extract.py
```

| Grupo testado | Caso sintético | Esperado (analítico) | Obtido | Status |
|---|---|---|---|---|
| **Entropia ($M_4$)** | Núcleo uniforme (`I = 120`) | `0,0000` bits (`histogram` e `glcm`) | `0,0000` / `0,0000` | OK |
| **Entropia ($M_4$)** | 2 níveis 50%/50% (blocos vs. xadrez) | `~1,0000` bit no histograma; GLCM distingue arranjo espacial | Hist: `0,9993` / `1,0000`; GLCM: `1,1590` vs `1,9998` | OK |
| **Entropia ($M_4$)** | 32 níveis equiprováveis | $\log_2 32 = 5{,}0000$ bits | `5,0000` bits | OK |
| **Entropia ($M_4$)** | Núcleo pequeno (`64 px < 100 px`) | `NaN` padrão; tupla `(H, 0,64)` com `force=True` | `NaN`; `(3,702, 0,64)` | OK |
| **Beer-Lambert ($M_3$, `cv_od`, $D_8$)** | `I = 20`, `I0 = 200` | `OD = 1,0000`, `CV_OD = 0,0000`, `IOD = area × 1,0` | `1,0000`, `0,0000`, exato | OK |
| **Variabilidade óptica (`cv_od`)** | Metade `OD = 1,0` (`I = 20`), metade `OD = 2,0` (`I = 2`) | $0{,}5 / 1{,}5 = 0{,}3333$ | `0,3332` | OK |
| **Halo perinuclear ($D_7$)** | Citoplasma homogêneo (`I = 120`) | `1,0000` | `1,0000` | OK |
| **Halo perinuclear ($D_7$)** | Coilócito sintético (anel claro `I = 180`, periferia `I = 100`) | `0,1520` ($< 0{,}90$) | `0,1520` | OK |
| **Halo perinuclear ($D_7$)** | Gradiente inverso (anel denso `I = 80`, periferia `I = 150`) | `3,1851` ($> 1{,}0$) | `3,1851` | OK |
| **Alerta `mpp=0`** | `Patch(..., mpp=0)` vs `warn_no_mpp=False` | Emite `UserWarning` / suprime aviso | Verificado | OK |
| **$M_6$ ponderado** | `n_nuc = 1`, `confidence = 0,6` | `n_nuc_w = 0,60` | `0,60` | OK |
| **Canais (`intensity_channel`)** | Núcleo `R=20/200`, `G=75/150`, `B=50/100` | `red = 1,0000`, `green = 0,3010`, `0,3 < gray < 1,0` | `1,0000`, `0,3010`, `0,4532` | OK |

---

## 3. Parte 2 — Validação no Dataset CRIC Cervix

### 3.1 Dados e calibração

O dataset **CRIC Cervix** (`cric-export/`) contém **400 imagens RGB** de citologia convencional (Papanicolaou), dimensão $1376 \times 1020\text{ px}$, com **3.233 células segmentadas manualmente** (um polígono de citoplasma e um de núcleo por `cell_id`):

- **Calibração espacial oficial (UFOP):** $\text{mpp} = 0{,}228\ \mu\text{m/pixel}$ ($\text{mpp}^2 = 0{,}051984\ \mu\text{m}^2/\text{px}^2$; área por campo $= 0{,}07296\text{ mm}^2$).
- **Distribuição oficial por classe Bethesda:** `HSIL`: 874, `Normal`: 862, `LSIL`: 598, `ASC-H`: 536, `ASC-US`: 286, `Invasive Carcinoma`: 77.
- **Particularidade de leitura do CSV:** `nucleus-segmentations.csv` declara 7 colunas no cabeçalho, mas possui 8 campos nas linhas de dados (uma coluna vazia extra entre `cell_id` e `bethesda_system`). A função `load_cric_polygons()` em [`scripts/cric_io.py`](../../scripts/cric_io.py) trata isso explicitamente.

### 3.2 Metodologia e reprodução

**Como reproduzir:**

```powershell
$env:PYTHONIOENCODING="utf-8"
python tests/test_extract_cric.py                 # sanidade: 40 imagens estratificadas (mpp=0.228)
python tests/test_extract_cric.py --all           # completo: 400 imagens (mpp=0.228)
python scripts/generate_boxplots.py               # gera os boxplots de completo_mpp0228
```

A seleção parcial de 40 imagens (`select_stratified_images`) é **100% determinística**: percorre as classes em rodízio da mais rara (`Invasive Carcinoma`) para a mais frequente (`HSIL`), escolhendo as imagens mais ricas em cada classe sem sorteio aleatório.

Para cada imagem, os polígonos do CRIC são convertidos para o formato nativo **YOLO-seg** (classe `0` = citoplasma, `1` = núcleo, coordenadas normalizadas) de modo a exercitar exatamente o fluxo real de `Patch.load_polygons()` → `estimate_i0()` → `collect()` → `patch_metrics()` → `to_json()`. O cruzamento com o *ground truth* associa núcleos por distância de centroide $\le 5\text{ px}$ e citoplasmas por distância $\le 1\text{ px}$.

**As 5 baterias executadas (`T1` a `T5`):**

| Bateria | O que verifica | Critério de aprovação |
|---|---|---|
| **T1. Invariantes matemáticos** | Finitude (`NaN`/`Inf`), `area > 0`, `perim > 0`, `0 < solidity <= 1`, `nc_ratio <= 1`, `od >= 0`, `cv_od >= 0` | `0` violações de cálculo (anomalias de anotação do dataset são isoladas) |
| **T2. Conservação de contagem** | `len(cyto_rows) == n_cyto_gt` e `len(nuc_rows) == n_nuc_gt` | `0` estruturas perdidas ou duplicadas |
| **T3. Pareamento núcleo ↔ citoplasma** | Concordância entre o `cell_id` do núcleo e o do citoplasma atribuído por `Patch.build_cells()` | Acurácia $\ge 99\%$ no dataset completo |
| **T4. Contrato JSON** | Validação Pydantic (`SlideInputData`) e execução de `run_motor_xai()` sem exceções | `0` erros de schema e `0` exceções |
| **T5. Coerência biológica** | Medianas/médias por classe, **Kruskal-Wallis** ($H, p$), **Spearman** ($\rho, p$) contra gravidade ordinal (`0..5`) e **AUC de Mann-Whitney** (Normal vs. Alto Grau: `ASC-H + HSIL + Carcinoma`) | Confirmação ($p < 0{,}05$ no sentido esperado) das 7 hipóteses direcionais |

### 3.3 Gargalos identificados e corrigidos

Durante o desenvolvimento da suíte de validação, dois gargalos relevantes em `extract.py` foram diagnosticados e corrigidos (commit `56b2cc6`):

1. **Otimização de `Cel.perinuclear_halo()` (2,9× a 6× mais rápido):** o *profiling* com `cProfile` mostrou que 76% do tempo total era gasto dilatando máscaras do tamanho da imagem inteira ($1020 \times 1376\text{ px}$). Recortar as máscaras pela *bounding box* do citoplasma expandida por `radius_px` produziu resultado matematicamente idêntico e reduziu drasticamente o custo por imagem.
2. **Pareamento em duas passadas em `Patch.build_cells()` (98,24% → 99,32%):** a heurística anterior permitia que um citoplasma menor sobreposto "roubasse" o núcleo de uma célula vizinha. A separação em **1ª passada 1-para-1** (usando distância normalizada ao centroide) + **2ª passada para multinucleação** resolveu quase todos os conflitos em aglomerados.

---

## 4. Resultados `T1` a `T4`: Invariantes, Contagem, Pareamento e Contrato

Execução completa calibrada ([`resultados_testes/completo_mpp0228/`](../../resultados_testes/completo_mpp0228), `mpp = 0,228 µm/px`, 400 imagens, 3.233 células):

| Indicador / Verificação | Teste Completo (400 imgs) | Teste Sanidade (40 imgs) | Status |
|---|---|---|---|
| Citoplasmas no CRIC / extraídos (`T2`) | **3.233 / 3.233 (100%)** | 1.136 / 1.136 (100%) | **OK** |
| Núcleos no CRIC / extraídos (`T2`) | **3.233 / 3.233 (100%)** | 1.136 / 1.136 (100%) | **OK** |
| Núcleos pareados / órfãos (`-`) | 3.226 / 7 | 1.132 / 4 | — |
| `CellInstance` / `ClusterInstance` no JSON | 3.224 / 384 | 1.131 / 107 | — |
| `nan_or_inf_unexpected`, `invalid_area_or_perim`, `invalid_solidity`, `negative_od_or_cv` (`T1`) | **0** | **0** | **OK** |
| `pydantic_validation_errors` e `motor_xai_errors` (`T4`) | **0** | **0** | **OK** |
| `nc_ratio > 1.0` (`T1`) | **3** | 2 | **Anomalia do CRIC** (ver abaixo) |
| **Pareamento exato núcleo ↔ citoplasma (`T3`)** | **3.211 / 3.233 (99,32%)** | **1.125 / 1.136 (99,03%)** | **OK** |
| Tempo médio / mediano / mín / máx por imagem | 3,35 s / 2,73 s / 1,03 s / 15,79 s | 6,09 s / 5,52 s / 1,57 s / 13,84 s | — |

> [!NOTE]
> **Por que o tempo médio subiu de 1,80 s (`mpp=0`) para 3,35 s (`mpp=0,228`)?** Com `mpp = 0,228`, o raio morfológico padrão do halo (`radius_um = 3,0 µm`) passa de `5 px` (fallback sem `mpp`) para `round(3,0 / 0,228) = 13 px` (disco estruturante de $27 \times 27\text{ px}$).

### Diagnóstico das 3 anomalias de `nc_ratio > 1.0`
Nos 3 únicos casos em 3.233 células (`61b751b4... C48` = `1,153`; `19bdf3c4... C11` = `1,355`; `610487e5... C16` = `1,389`), a inspeção direta nos CSVs do CRIC confirmou que o polígono do núcleo foi anotado **fora** do seu próprio citoplasma (0% a 16% dos vértices dentro) e **100% dentro** do citoplasma vizinho, fazendo o vizinho somar dois núcleos cuja área excede a do citoplasma. Na exportação `to_json()`, `nc_ratio` é limitado a `[0,0, 1,0]`, garantindo conformidade com o schema `SlideInputData`.

### Análise das 22 divergências de pareamento (0,68%) e flags de qualidade
Das 22 divergências em 3.233 núcleos:
- **7 núcleos órfãos (`-`):** núcleos periféricos com $< 50\%$ dos vértices dentro do citoplasma anotado.
- **6 núcleos (3 pares) com troca mútua** entre duas células fortemente sobrepostas (`055cde67...`, `1f8274db...`, `6bcb8617...`).
- **9 núcleos atribuídos ao vizinho sobreposto:** inclui os 3 erros de anotação do CRIC listados acima e 6 casos em aglomerados densos.

**Acionamento dos flags geométricos (`quality_checks=True`) nos 3.233 núcleos:**
- Sem flags (alta confiança geométrica): **2.561 (79,2%)**
- `overlap` ($\ge 20\%$ de área citoplasmática compartilhada): **607 (18,8%)**
- `assignment` (núcleo parcialmente fora do citoplasma, $< 70\%$): **60 (1,9%)**
- `border` (citoplasma a $\le 5\text{ px}$ da borda): **13 (0,4%)**

---

## 5. Resultados `T5`: Coerência Biológica nas 3.233 Células (µm²)

### 5.1 Medianas por classe Bethesda (`mpp = 0,228 µm/px`)

| Classe Bethesda ($n$) | `nc_ratio` ($D_2$) | `nuc_area` ($\mu\text{m}^2$) | `cel_area` ($\mu\text{m}^2$) | `od` ($M_3$) | `iod` ($\text{OD}\cdot\mu\text{m}^2$) | `cv_od` | `entropy` ($M_4$, bits) | `nuc_irregularity` ($D_4$) | `nuc_circularity` | `halo` ($D_7$, $r=3\ \mu\text{m}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Normal** (862) | **0,0259** | **38,96** | **1.407,57** | 0,4880 | **16,44** | 0,2717 | 3,3493 | 0,0447 | **0,7180** | 1,0432 |
| **ASC-US** (286) | 0,1295 | 123,54 | 969,81 | 0,3056 | 39,25 | 0,2792 | 3,4530 | 0,0404 | 0,7180 | 1,0769 |
| **LSIL** (598) | 0,1402 | **123,72** | 933,37 | 0,4207 | 50,40 | 0,2954 | **3,6577** | 0,0507 | 0,6935 | **1,0400** |
| **ASC-H** (536) | **0,5303** | 76,78 | 140,51 | 0,5389 | 36,33 | 0,2192 | 3,1621 | 0,0494 | 0,6678 | 1,1153 |
| **HSIL** (874) | **0,6460** | 71,37 | **110,80** | **0,7679** | **52,30** | 0,2266 | 2,9719 | 0,0455 | 0,6698 | 1,1994 |
| **Invasive Carcinoma** (77) | 0,3407 | 45,75 | 170,30 | **0,7573** | 37,06 | 0,2327 | 2,9738 | **0,0794** | **0,5941** | 1,0522 |

### 5.2 Médias por classe Bethesda (`mpp = 0,228 µm/px`)

| Classe Bethesda | `nc_ratio` | `nuc_area` ($\mu\text{m}^2$) | `cel_area` ($\mu\text{m}^2$) | `od` | `iod` ($\text{OD}\cdot\mu\text{m}^2$) | `cv_od` | `entropy` | `nuc_irregularity` | `nuc_circularity` | `halo` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Normal** | 0,0543 | 39,63 | 1.462,44 | 0,5101 | 18,29 | 0,2833 | 3,2978 | 0,0484 | 0,7071 | 1,1213 |
| **ASC-US** | 0,1456 | 140,78 | 1.169,66 | 0,3574 | 45,71 | 0,2877 | 3,4141 | 0,0512 | 0,6985 | 1,0979 |
| **LSIL** | 0,1542 | **148,33** | 1.140,00 | 0,4351 | **62,68** | 0,3038 | 3,6071 | 0,0631 | 0,6713 | 1,1134 |
| **ASC-H** | 0,5368 | 82,35 | 159,51 | 0,5766 | 47,66 | 0,2335 | 3,1139 | 0,0596 | 0,6495 | 1,3120 |
| **HSIL** | **0,6380** | 79,92 | **129,54** | **0,7754** | 59,79 | 0,2358 | 2,9067 | 0,0549 | 0,6493 | 1,3089 |
| **Invasive Carcinoma** | 0,3630 | 54,12 | 226,37 | 0,7697 | 42,08 | 0,2441 | 3,0044 | **0,1023** | **0,5872** | 1,1057 |

### 5.3 Testes estatísticos (100% das hipóteses direcionais confirmadas)

| Feature | $n$ | Kruskal-Wallis $H$ ($p$) | Spearman $\rho$ ($p$) | AUC (Normal vs. Alto Grau) | Sentido esperado | Resultado |
|---|---:|---|---|---:|---|---|
| `nc_ratio` | 3.226 | $2.628$ ($p < 10^{-300}$) | **$+0{,}863$** ($p < 10^{-300}$) | **0,990** | aumenta | **confirma** |
| `cel_area` | 3.226 | $2.302$ ($p < 10^{-300}$) | **$-0{,}786$** ($p < 10^{-300}$) | **0,026** (`0,974` inv.) | diminui | **confirma** |
| `nuc_area` | 3.233 | $1.609$ ($p < 10^{-300}$) | **$+0{,}255$** ($3{,}3 \times 10^{-49}$) | **0,839** | aumenta | **confirma** |
| `iod` | 3.233 | $1.478$ ($p < 10^{-300}$) | **$+0{,}549$** ($7{,}3 \times 10^{-254}$) | **0,923** | aumenta | **confirma** |
| `od` | 3.233 | $1.068$ ($9{,}3 \times 10^{-229}$) | **$+0{,}448$** ($3{,}6 \times 10^{-159}$) | **0,729** | aumenta | **confirma** |
| `nuc_circularity` | 3.233 | $243$ ($1{,}7 \times 10^{-50}$) | **$-0{,}264$** ($1{,}6 \times 10^{-52}$) | **0,319** (`0,681` inv.) | diminui | **confirma** |
| `nuc_irregularity` | 3.233 | $127$ ($1{,}1 \times 10^{-25}$) | **$+0{,}095$** ($6{,}9 \times 10^{-8}$) | **0,567** | aumenta | **confirma** |
| `entropy` | 3.233 | $573$ ($1{,}6 \times 10^{-121}$) | $-0{,}270$ ($3{,}0 \times 10^{-55}$) | 0,352 | — | sem hipótese |
| `cv_od` | 3.233 | $354$ ($2{,}3 \times 10^{-74}$) | $-0{,}247$ ($3{,}4 \times 10^{-46}$) | 0,345 | — | sem hipótese |
| `halo` ($r=3\ \mu\text{m}$) | 2.410 | $74{,}7$ ($1{,}1 \times 10^{-14}$) | $+0{,}135$ ($3{,}0 \times 10^{-11}$) | 0,607 | — | sem hipótese |

> [!TIP]
> **Como ler os testes estatísticos:** **Kruskal-Wallis** testa se ao menos uma classe difere; **Spearman** mede tendência monotônica ao longo de `Normal = 0 … Carcinoma = 5`; **AUC (Mann-Whitney)** mede a probabilidade de uma célula de alto grau (`ASC-H`/`HSIL`/`Carcinoma`) ter valor maior que uma `Normal` (`0,5` = acaso; se `< 0,5`, o poder inverso é `1 − AUC`). Com $n = 3.233$, priorize o **tamanho do efeito** (AUC e $|\rho|$) sobre o $p$-valor.

### 5.4 Maturidade funcional (`D6`) por classe Bethesda (`mpp = 0,228`)

Com `mpp = 0,228`, `Cel.cell_maturity()` aplica simultaneamente os pisos de área celular ($\ge 1.200$, $600$, $200\ \mu\text{m}^2$) e os limiares de $N/C$:

| Classe Bethesda | `superficial` | `intermediaria` | `parabasal` | `basal` | `indefinido` |
|---|---:|---:|---:|---:|---:|
| **Normal** | **432** | **320** | 62 | 46 | 2 |
| **ASC-US** | 0 | 50 | **211** | 25 | 0 |
| **LSIL** | 2 | 80 | **446** | 70 | 0 |
| **ASC-H** | 0 | 0 | 2 | **529** | 5 |
| **HSIL** | 0 | 0 | 0 | **874** | 0 |
| **Invasive Carcinoma** | 0 | 3 | 25 | **49** | 0 |

### 5.5 Distribuições por classe (Boxplots calibrados)

Painel completo gerado por [`scripts/generate_boxplots.py`](../../scripts/generate_boxplots.py) a partir de [`completo_mpp0228/nucleos.csv`](../../resultados_testes/completo_mpp0228/nucleos.csv) (arquivos individuais em [`resultados_testes/completo_mpp0228/plots/`](../../resultados_testes/completo_mpp0228/plots)):

![Painel de boxplots calibrados por classe Bethesda (mpp=0,228)](../../resultados_testes/completo_mpp0228/plots/boxplots_painel.png)

<details>
<summary>Ver todos os 10 boxplots individuais em alta resolução</summary>

#### Razão N/C (`nc_ratio`, AUC = 0,990)
![Boxplot nc_ratio](../../resultados_testes/completo_mpp0228/plots/boxplot_nc_ratio.png)

#### Área nuclear (`nuc_area`, µm²)
![Boxplot nuc_area](../../resultados_testes/completo_mpp0228/plots/boxplot_nuc_area.png)

#### Área celular (`cel_area`, µm², escala log)
![Boxplot cel_area](../../resultados_testes/completo_mpp0228/plots/boxplot_cel_area.png)

#### Densidade óptica média (`od`)
![Boxplot od](../../resultados_testes/completo_mpp0228/plots/boxplot_od.png)

#### Massa óptica integrada (`iod`, OD·µm²)
![Boxplot iod](../../resultados_testes/completo_mpp0228/plots/boxplot_iod.png)

#### Irregularidade nuclear (`nuc_irregularity`)
![Boxplot nuc_irregularity](../../resultados_testes/completo_mpp0228/plots/boxplot_nuc_irregularity.png)

#### Circularidade nuclear (`nuc_circularity`)
![Boxplot nuc_circularity](../../resultados_testes/completo_mpp0228/plots/boxplot_nuc_circularity.png)

#### Entropia da cromatina (`entropy`, bits)
![Boxplot entropy](../../resultados_testes/completo_mpp0228/plots/boxplot_entropy.png)

#### CV da densidade óptica (`cv_od`)
![Boxplot cv_od](../../resultados_testes/completo_mpp0228/plots/boxplot_cv_od.png)

#### Halo perinuclear (`halo`, r = 3 µm)
![Boxplot halo](../../resultados_testes/completo_mpp0228/plots/boxplot_halo.png)

</details>

### 5.6 Interpretação biológica resumida

1. **Razão N/C (`nc_ratio`) e seus dois componentes (`nuc_area` × `cel_area`):** em baixo grau (`ASC-US`/`LSIL`), a razão N/C sobe para `0,13–0,14` impulsionada por **cariomegalia** (`nuc_area` triplica de `39,0` para `123,5–123,7 µm²`, enquanto o citoplasma permanece grande em `933–970 µm²`). Em alto grau (`ASC-H`/`HSIL`), a razão N/C salta para `0,53–0,65` (AUC = **0,990**) principalmente pelo **colapso citoplasmático** (`cel_area` cai ~10× para `111–141 µm²`), com núcleos ainda aumentados (`71–77 µm²`), porém menores que em baixo grau. Isso explica o comportamento não monotônico de `nuc_area` (Spearman moderado $+0{,}255$, mas Kruskal-Wallis altíssimo $1.609$).
2. **Hipercromasia (`od`) e Massa Óptica (`iod`):** `od` sobe em alto grau (`0,49` em Normal → `0,77` em HSIL e `0,76` em Carcinoma; AUC = `0,729`), mas é menor em `ASC-US`/`LSIL` (`0,31–0,42`) devido à diluição óptica em núcleos muito aumentados. O `iod` ($A_n \times OD_n$) compensa o tamanho e separa lesões de células normais com AUC = **0,923** (`16,4` em Normal → `50,4` em LSIL e `52,3 OD·µm²` em HSIL).
3. **Forma nuclear (`nuc_irregularity`, `nuc_circularity`):** efeito fraco para separar HSIL de Normal nos polígonos manuais suavizados do CRIC (AUC `0,567` e `0,681` inv.), mas **sinal claro em Carcinoma Invasivo**, que atinge a maior irregularidade (`0,079`) e a menor circularidade (`0,594`).
4. **Entropia (`entropy`) e `cv_od`:** diminuem em alto grau (`3,35` em Normal → `2,97` em HSIL; pico em `LSIL = 3,66`). Núcleos pequenos e uniformemente escuros de alto grau apresentam menor dispersão de intensidades que núcleos maiores com cromatina visivelmente texturizada.
5. **Halo perinuclear (`halo`):** com `r = 3 µm (13 px)`, muitas células pequenas de alto grau ficam sem citoplasma periférico (`n = 2.410` células válidas), e as distribuições entre Normal (`1,043`) e LSIL (`1,040`) se sobrepõem fortemente. Não atua como discriminador isolado de coilocitose.

| Feature | Poder discriminativo (Normal vs. Alto Grau) | Papel prático na extração |
|---|---|---|
| `nc_ratio` | Excelente (AUC **0,990**) | Principal biomarcador estrutural |
| `cel_area` | Excelente (AUC **0,974** inv.) | Captura perda de citoplasma em alto grau |
| `iod` | Muito bom (AUC **0,923**) | Combina cariomegalia e absorção óptica |
| `nuc_area` | Bom (AUC **0,839**) | Destaca cariomegalia de baixo grau (`ASC-US`/`LSIL`) |
| `od` | Moderado (AUC **0,729**) | Hipercromasia em alto grau (`HSIL`/`Carcinoma`) |
| `nuc_circularity` / `nuc_irregularity` | Fraco a moderado (AUC **0,681** inv. / **0,567**) | Sinal de pleomorfismo em Carcinoma Invasivo |
| `entropy` / `cv_od` | Moderado inverso (AUC **0,648** / **0,655** inv.) | Textura nuclear; comportamento inverso ao esperado em HSIL |
| `halo` | Fraco (AUC **0,607**) | Apenas sinal auxiliar em células já com cariomegalia |

---

## 6. Nota sobre Execuções Anteriores sem Calibração (`mpp = 0`)

As pastas [`resultados_testes/sanidade_40/`](../../resultados_testes/sanidade_40) e [`resultados_testes/completo/`](../../resultados_testes/completo) preservam as execuções preliminares rodadas antes de se aplicar o `mpp = 0,228` oficial da UFOP (com áreas em $\text{px}^2$). Como `nuc_area`, `cel_area` e `iod` sofrem apenas reescalonamento linear positivo ($\times 0{,}228^2$), todos os invariantes (`T1`–`T4`) e testes não paramétricos baseados em postos (`Kruskal-Wallis`, `Spearman`, `AUC`) são **idênticos** às tabelas acima, com duas exceções físicas relevantes:
- **`D6` (maturidade):** 77 células `Normal` com $N/C \le 0{,}03$ e $600 \le A_c < 1.200\ \mu\text{m}^2$ migram de `superficial` para `intermediaria` (249 → 320 intermediárias), corrigindo a régua $P_2$.
- **`D7` (halo):** raio físico passa de `5 px` para `13 px` (`3 µm`), alterando o número de células válidas (`3.195` → `2.410`) e sua distribuição.

---

## 7. Limitações Metodológicas

1. **Segmentação manual (*ground truth*) vs. automática:** os testes validam o extrator sobre contornos manuais do CRIC (mais suaves que máscaras automáticas). Ao acoplar um segmentador automático (ex.: Cellpose), métricas sensíveis à borda (`nuc_irregularity`, `nuc_circularity`, `cel_solidity`, `overlap`) deverão ser reavaliadas.
2. **Correlação intra-imagem:** células da mesma imagem compartilham iluminação, coloração e $I_0$, de modo que $p$-valores ao nível celular não assumem independência total entre lâminas. Os arquivos `nucleos.csv` e `imagens.csv` permitem agregação imediata por imagem quando necessário.
