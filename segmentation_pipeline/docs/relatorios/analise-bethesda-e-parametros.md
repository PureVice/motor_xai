# Análise Morfométrica (Bethesda) e Estudo Empírico de Parâmetros

Este relatório consolida duas investigações sobre as métricas geradas por [`extract.py`](../../extract.py) no dataset **CRIC Cervix** com a calibração oficial da UFOP ($\text{mpp} = 0{,}228\ \mu\text{m/pixel}$):

1. **Coerência com referências citopatológicas (Sistema Bethesda):** verifica se as faixas extraídas (em $\mu\text{m}^2$ e em razões relativas à régua interna $P_2$) correspondem aos valores de referência da literatura e do contrato de saída.
2. **Estudo empírico de parâmetros internos do extrator:** avalia o efeito da escolha do canal de cor (`intensity_channel`), do estimador de entropia (`histogram` vs. `glcm`) e do raio de dilatação do halo perinuclear ($1\text{ a }5\ \mu\text{m}$).

> [!NOTE]
> Este relatório substitui e consolida o relatório anterior baseado em `mpp` implícito (`mpp=0`), resumindo no [§6](#6-o-que-mudou-com-a-calibração-oficial-mpp--0228-vs-mpp--0) todas as diferenças em relação à versão preliminar.

**Como reproduzir:**

```powershell
python tests/test_extract_cric.py --all --mpp 0.228                          # gera resultados_testes/completo_mpp0228/
python scripts/comparar_bethesda.py --out resultados_testes/completo_mpp0228/comparacao_bethesda.txt
python scripts/avaliar_canais_e_parametros.py --mpp 0.228 --out resultados_testes/sanidade_40_mpp0228/comparacao_canais_halo_entropia.txt
```

Artefatos de origem: [`resultados_testes/completo_mpp0228/comparacao_bethesda.txt`](../../resultados_testes/completo_mpp0228/comparacao_bethesda.txt) e [`resultados_testes/sanidade_40_mpp0228/comparacao_canais_halo_entropia.txt`](../../resultados_testes/sanidade_40_mpp0228/comparacao_canais_halo_entropia.txt).

---

## Sumário

1. [Resumo Executivo](#1-resumo-executivo)
2. [Calibração Espacial e Referência Interna (P2)](#2-calibração-espacial-e-referência-interna-p2)
3. [Maturidade Celular (D6) e Razão N/C (D2)](#3-maturidade-celular-d6-e-razão-nc-d2)
4. [Métricas Relativas e de Contorno por Classe Bethesda](#4-métricas-relativas-e-de-contorno-por-classe-bethesda)
5. [Estudo Empírico de Parâmetros Internos de `extract.py`](#5-estudo-empírico-de-parâmetros-internos-de-extractpy)
6. [O que Mudou com a Calibração Oficial (`mpp = 0,228` vs. `mpp = 0`)](#6-o-que-mudou-com-a-calibração-oficial-mpp--0228-vs-mpp--0)
7. [Recomendações de Calibração para Consumidores Downstream](#7-recomendações-de-calibração-para-consumidores-downstream)

---

## 1. Resumo Executivo

| Grandeza / Critério | Resultado no CRIC (`mpp = 0,228`) | Veredito |
|---|---|---|
| Área celular por maturidade (`D6`, células `Normal`) | Superficial `1.815`, intermediária `1.120`, parabasal `490`, basal `128 µm²` | **Coerente** |
| Razão N/C por maturidade (`Normal`) | Superficial `0,016`, intermediária `0,036`, parabasal `0,128`, basal `0,381` | **Coerente** |
| Razão N/C por lesão | `ASC-US 0,129`, `LSIL 0,140`, `ASC-H 0,530`, `HSIL 0,646` (limiar `≥ 0,50`: sens. 74,7%, espec. 98,6%) | **Coerente** (baixo grau ligeiramente abaixo de `0,15`) |
| Régua de área nuclear (`A_ref`) vs. fallback `35 µm²` | Intermediárias `Normal`: **44,21 µm²** (+26%); todas `Normal`: **38,96 µm²** (+11%) | **Acima do fallback** |
| Tamanho nuclear relativo (`A_rel` sobre `44,21 µm²`) | `ASC-US`: mediana **2,79×** (faixa 2,5–3,0); `LSIL`: mediana **2,80×**, média **3,36×** (43% > 3,0) | **Coerente** (ASC-US e LSIL idênticos em área) |
| Hipercromasia relativa (`od_rel`) | Alto grau: `HSIL 1,59×`, `Carcinoma 1,57×` (**OK**); baixo grau: `ASC-US 0,63×`, `LSIL 0,87×` | **Sobe apenas em alto grau** |
| Entropia relativa da cromatina (`e_rel`) | `HSIL`: **0,89×** (`histogram` e `glcm` em todos os canais) | **Cai em alto grau** (direção oposta a limiares ≥ 1,15) |
| Contorno nuclear (`solidity`, `irregularity`, `circularity`) | Baixa separação em HSIL (`irregularity ≥ 0,12` em 4,1%); destaca Carcinoma (`26,0%`) | **Limitado em polígonos manuais** |
| Canal de intensidade (`intensity_channel`) | **`red`** supera `gray`, `green` e `blue` em $H$, $\rho$ e AUC (`od` AUC `0,812`; `iod` AUC `0,922`) | **Manter `red` como padrão** |
| Raio do halo perinuclear (`D7`, `1..5 µm`) | `halo < 0,90` dispara mais em `Normal` (31,0%) que em `LSIL` (27,0%) no raio padrão `3 µm` | **Apenas sinal auxiliar** |

---

## 2. Calibração Espacial e Referência Interna (P2)

O Sistema Bethesda adota o núcleo da **célula escamosa intermediária normal** como régua interna. Nas 320 células `Normal` classificadas como `intermediaria` em [`completo_mpp0228/nucleos.csv`](../../resultados_testes/completo_mpp0228/nucleos.csv):

| Parâmetro de referência | Medido no CRIC (`mpp = 0,228`) | Equivalente em pixels / diâmetro | Constante de fallback típica |
|---|---:|---|---:|
| `A_ref` (intermediárias `Normal`, $n=320$) | **44,21 µm²** | `850,5 px²` ($\varnothing \approx 7{,}5\ \mu\text{m}$) | `35,00 µm²` ($\varnothing \approx 6{,}7\ \mu\text{m}$) |
| `A_ref_all` (todas as `Normal`, $n=862$) | **38,96 µm²** | `749,5 px²` ($\varnothing \approx 7{,}0\ \mu\text{m}$) | `35,00 µm²` |
| `A_sup` (superficiais `Normal`, $n=432$) | **29,60 µm²** | `569,5 px²` ($\varnothing \approx 6{,}1\ \mu\text{m}$) | ~20–30 µm² (literatura) |
| `OD_ref` (intermediárias `Normal`, $n=320$) | **0,484** | — | `1,00` |
| `E_ref` (intermediárias `Normal`, $n=320$) | **3,356 bits** | — | `2,50 bits` |

**Implicações práticas para o módulo de extração:**
- **Validação física da escala:** os diâmetros equivalentes obtidos (`6,1 µm` superficial, `7,5 µm` intermediária) são inteiramente compatíveis com a citomorfometria clássica ($7\text{–}8\ \mu\text{m}$ em núcleos intermediários). A diferença de +26% em relação a `35 µm²` pode refletir tanto variação real da amostra quanto leve folga de polígonos desenhados manualmente.
- **Dependência do fallback em patches densos:** nas 400 imagens do CRIC, apenas **74 imagens** tinham $\ge 3$ células maduras normais de alta confiança para calcular `A_ref` intra-patch (`source = 'patch'`); as outras **326 imagens (81,5%)** recorreram a `Patch.FALLBACK_A_REF_UM2 = 35.0`. Em lâminas inteiras (WSI), recomenda-se estimar a régua global sobre múltiplos patches normais da mesma lâmina antes de cair no fallback fixo.
- **`OD_ref` e `E_ref` não possuem constante universal:** dependem de coloração, scanner, canal e $I_0$. Por isso `Patch.estimate_reference()` mantém ambos como `None` quando não há células suficientes (em vez de impor fallbacks arbitrários como `1,0` ou `2,5`).

---

## 3. Maturidade Celular (D6) e Razão N/C (D2)

### 3.1 Células `Normal` estratificadas por maturidade (`D6`)

| Maturidade (`D6`) | N/C mediana | N/C média | Referência citológica | Área nuclear med. ($\mu\text{m}^2$) | Área celular med. ($\mu\text{m}^2$) | Limiar `D6` ($A_c$ e $N/C$) | $n$ |
|---|---:|---:|---|---:|---:|---|---:|
| `superficial` | **0,0160** | 0,0170 | 0,02–0,03 | 29,6 | **1.815,3** | $\ge 1.200\ \mu\text{m}^2$, $N/C \le 0{,}03$ | 432 |
| `intermediaria` | **0,0358** | 0,0377 | 0,03–0,05 | 44,2 | **1.119,6** | $\ge 600\ \mu\text{m}^2$, $N/C \le 0{,}08$ | 320 |
| `parabasal` | **0,1277** | 0,1394 | ≈ 0,20 | 58,6 | **489,7** | $\ge 200\ \mu\text{m}^2$, $N/C \le 0{,}25$ | 62 |
| `basal` | **0,3805** | 0,4058 | > 0,25 | 52,3 | **128,0** | $< 200\ \mu\text{m}^2$ ou $N/C > 0{,}25$ | 46 |

*(2 células `Normal` órfãs ficaram como `indefinido`.)*

> [!WARNING]
> Essa concordância é **parcialmente circular**, pois `D6` é definida por limiares de $A_c$ e $N/C$. Ela confirma consistência interna dos limiares de `Cel.MATURITY_THRESHOLDS` no CRIC, mas não substitui validação independente por citopatologista.

### 3.2 Separação das classes pela razão N/C

| Faixa de referência | Mediana observada | % das células da classe na faixa |
|---|---|---|
| `ASC-US`: `0,15–0,40` | `0,129` | 39,9% (mediana 14% abaixo de `0,15`) |
| `LSIL`: N/C pouco aumentada (`0,15–0,40`) | `0,140` | 43,1% |
| Alto grau mínimo (`≥ 0,50`) | `ASC-H 0,530` / `HSIL 0,646` | **60,1%** (`ASC-H`) / **87,3%** (`HSIL`) / 28,6% (`Carcinoma`) |
| Alto grau marcado (`≥ 0,65`) | `HSIL 0,646` | 18,7% (`ASC-H`) / 49,1% (`HSIL`) / 11,7% (`Carcinoma`) |
| `Normal` (falsos positivos em `≥ 0,50`) | `0,026` | apenas **1,4%** (0,0% em `≥ 0,65`) |

Usando apenas `nc_ratio >= 0,50`, obtém-se **sensibilidade de 74,7%** para alto grau (`ASC-H`/`HSIL`/`Carcinoma`) e **especificidade de 98,6%** em células `Normal` (em `>= 0,65`: sensibilidade `36,3%`, especificidade `100,0%`).

---

## 4. Métricas Relativas e de Contorno por Classe Bethesda

Normalizando cada célula pelas medianas das intermediárias normais (`A_ref = 44,21 µm²`, `OD_ref = 0,484`, `E_ref = 3,356 bits`):

| Classe | `nc_ratio` med | `nuc_area` med ($\mu\text{m}^2$) | `a_rel` med ($/44{,}21$) | `a_rel` med ($/38{,}96$) | `a_rel` med ($/35{,}0$) | `od_rel` med | `e_rel` med |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal** | 0,026 | 38,96 | 0,88 | 1,00 | 1,11 | 1,01 | 1,00 |
| **ASC-US** | 0,129 | 123,54 | **2,79** | 3,17 | 3,53 | 0,63 | 1,03 |
| **LSIL** | 0,140 | 123,72 | **2,80** | 3,18 | 3,54 | 0,87 | 1,09 |
| **ASC-H** | 0,530 | 76,78 | 1,74 | 1,97 | 2,19 | 1,11 | 0,94 |
| **HSIL** | 0,646 | 71,37 | 1,61 | 1,83 | 2,04 | **1,59** | **0,89** |
| **Invasive Carcinoma** | 0,341 | 45,75 | 1,04 | 1,17 | 1,31 | **1,57** | **0,89** |

### Principais constatações por grupo de features

1. **Sensibilidade de `A_rel` à definição da régua:**
   - Usando intermediárias normais (`44,21 µm²`), `ASC-US` cai exatamente no centro da faixa clássica `2,5–3,0×` (`2,79×`) e `LSIL` tem mediana `2,80×` e média `3,36×` (`43,3% > 3,0×`).
   - Usando o fallback fixo `35,0 µm²`, as medianas sobem +26% para `3,53×` e `3,54×` (~65% acima de `3,0×`).
   - `ASC-US` (`123,5 µm²`) e `LSIL` (`123,7 µm²`) são **estatisticamente indistinguíveis por área nuclear isolada**; a separação clínica entre elas depende de sinais qualitativos (coilocitose, multinucleação).
2. **Hipercromasia relativa (`od_rel`):**
   - Funciona bem em **alto grau**: `od_rel >= 1,45` é atingido por **62,2% de HSIL** e **63,6% de Carcinoma** contra 16,8% de `Normal` (`od_rel >= 1,30`: 73,6% de HSIL e 81,8% de Carcinoma).
   - **Não se confirma em baixo grau:** em `ASC-US` (`0,63×`) e `LSIL` (`0,87×`), apenas 14,0% (`>= 1,15`) e 11,5% (`>= 1,30`) atingem limiares típicos de hipercromasia — menos do que células `Normal` (38,2% e 27,6%).
3. **Entropia da cromatina (`e_rel`):**
   - Diminui em `HSIL` (`0,89×`, apenas `5,5%` atingem `>= 1,15`) e atinge o pico em `LSIL` (`1,09×`, `29,4% >= 1,15`). Como demonstrado na [§5.2](#52-estimador-de-entropia-histogram-vs-glcm), isso **não é artefato do estimador**.
4. **Descritores de contorno nuclear (`solidity`, `irregularity`, `circularity`):**

| Limiar de referência | Normal | ASC-US | LSIL | ASC-H | HSIL | Carcinoma |
|---|---:|---:|---:|---:|---:|---:|
| `solidity <= 0,88` / `irregularity >= 0,12` (%) | 0,3 | 5,2 | 8,5 | 5,8 | 4,1 | **26,0** |
| `circularity <= 0,82` (%) | **97,9** | 95,1 | 96,0 | 99,1 | 99,7 | 97,4 |

- `solidity` e `irregularity` ($1 - S_n$) são algebricamente complementares e sinalizam sobretudo **Carcinoma Invasivo** (26,0%), mas raramente HSIL (4,1%) nos polígonos manuais suavizados do CRIC.
- `circularity <= 0,82` é satisfeita por **97,9% das células normais**, portanto não possui poder discriminativo nesse patamar.

---

## 5. Estudo Empírico de Parâmetros Internos de `extract.py`

Executado por [`scripts/avaliar_canais_e_parametros.py`](../../scripts/avaliar_canais_e_parametros.py) nas **40 imagens estratificadas** do CRIC (`1.136` células, `mpp = 0,228`).

### 5.1 Canal de intensidade (`intensity_channel`)

| Canal | KW $H$ (`od`) | Spearman $\rho$ (`od`) | AUC Alto Grau vs. Normal (`od`) | AUC Alto Grau vs. Normal (`iod`) | Mediana `od` (Normal / LSIL / HSIL) | Mediana `iod`, $\text{OD}\cdot\mu\text{m}^2$ (Normal / LSIL / HSIL) |
|---|---:|---:|---:|---:|---|---|
| **`red` (padrão)** | **386,9** | **+0,563** | **0,812** | **0,922** | 0,419 / 0,460 / **0,758** | 15,0 / 47,6 / 44,7 |
| `gray` (BT.601) | 306,8 | +0,496 | 0,780 | 0,914 | 0,524 / 0,565 / 0,787 | 17,9 / 61,4 / 45,1 |
| `green` | 224,2 | +0,421 | 0,725 | 0,892 | 0,619 / 0,675 / 0,852 | 20,6 / 72,2 / 48,7 |
| `blue` | 192,3 | +0,320 | 0,732 | 0,888 | 0,442 / 0,454 / 0,650 | 15,8 / 52,9 / 34,8 |

**Decisão:** manter **`intensity_channel="red"`** como padrão de `Patch`. Ele supera `gray`, `green` e `blue` em todas as métricas (`H`, `ρ`, `AUC`) devido à absorção da hematoxilina no espectro vermelho-alaranjado. A vantagem é expressiva em `od` (`0,812` vs. `0,780`) e pequena em `iod` (`0,922` vs. `0,914`).

### 5.2 Estimador de entropia (`histogram` vs. `glcm`)

| Método / Canal | Kruskal-Wallis $H$ | Spearman $\rho$ | AUC Alto Grau vs. Normal | Mediana Normal | Mediana LSIL | Mediana HSIL |
|---|---:|---:|---:|---:|---:|---:|
| `histogram` (`red`) | 143,5 | −0,311 | 0,297 (`0,703` inv.) | 3,475 | 3,650 | 3,045 |
| `histogram` (`gray`) | 97,2 | −0,266 | 0,302 (`0,698` inv.) | 3,276 | 3,334 | 2,864 |
| **`glcm` (`red`)** | **202,6** | **−0,371** | **0,238 (`0,762` inv.)** | 5,686 | 5,717 | 4,781 |
| `glcm` (`gray`) | 141,0 | −0,311 | 0,248 (`0,752` inv.) | 5,318 | 5,136 | 4,368 |

**Conclusões:**
- Em **ambos os métodos e todos os canais**, a entropia em `HSIL` é consistentemente **menor** que em `Normal` e `LSIL`.
- O `glcm` no canal `red` alcança maior separação (AUC inversa `0,762` vs. `0,703`), mas exige núcleos maiores (`min_area = 200 px`) e maior custo computacional. `histogram` permanece como padrão seguro de `collect()`, com `glcm` disponível via `Cel.chromatin_entropy(method="glcm")`.

### 5.3 Raio de dilatação do Halo Perinuclear (D7, 1 a 5 µm)

Com `mpp = 0,228`, os raios de 1 a 5 µm correspondem a `4, 9, 13, 18 e 22 px` (`13 px` é o padrão de `Cel.perinuclear_halo` para `radius_um = 3,0`).

| Raio / Canal | AUC Alto Grau vs. Normal | AUC LSIL vs. Normal | % `halo < 0,90` em Normal | em LSIL | em HSIL |
|---|---:|---:|---:|---:|---:|
| `1 µm` (`4 px`, `red`) | 0,413 | 0,412 | 17,8% | 16,7% | 7,8% |
| `2 µm` (`9 px`, `red`) | 0,513 | 0,498 | 28,9% | 23,8% | 9,0% |
| **`3 µm` (`13 px`, padrão `red`)** | 0,564 | 0,539 | **31,0%** | **27,0%** | 2,1% |
| `4 µm` (`18 px`, `red`) | 0,630 | 0,578 | 30,5% | 22,2% | 0,2% |
| `5 µm` (`22 px`, `red`) | 0,620 | 0,603 | 32,0% | 22,2% | 0,0% |
| `3 µm` (`13 px`, `gray`) | 0,499 | 0,522 | 18,3% | 14,3% | 1,7% |

**Conclusão:** `halo < 0,90` ocorre em frequência igual ou maior em células `Normal` (até 32%) do que em `LSIL` (22–27%) em todos os raios testados (AUC LSIL vs. Normal em torno de `0,54`). Portanto, o halo perinuclear deve ser usado apenas como **evidência auxiliar condicionada à presença de cariomegalia**, nunca como discriminador isolado.

---

## 6. O que Mudou com a Calibração Oficial (`mpp = 0,228` vs. `mpp = 0`)

Antes de se adotar a resolução oficial declarada pela UFOP (`0,228 µm/px`), uma análise preliminar havia executado `extract.py` com `mpp = 0` e inferido um `mpp` implícito (`0,194 µm/px`) forçando a mediana das intermediárias normais a equivaler a `35 µm²`. A tabela abaixo consolida o impacto real da calibração:

| Item | Execução preliminar (`mpp = 0`, implícito `0,194`) | Execução calibrada (`mpp = 0,228`) |
|---|---|---|
| Intermediárias `Normal` (`D6`) | 249 (somente $N/C$) | **320** (pisos de área em $\mu\text{m}^2$ ativos) |
| `A_ref` medido | `934,0 px²` (forçado a `35 µm²`) | **44,21 µm²** (`850,5 px²`) |
| `OD_ref` / `E_ref` | `0,444` / `3,418 bits` | **0,484** / **3,356 bits** |
| `A_rel` mediana (`ASC-US` / `LSIL`) | `2,54×` / `2,55×` | **2,79×** / **2,80×** (média LSIL: `3,36×`) |
| `od_rel` mediana (`HSIL`); `% ≥ 1,45` | `1,73×`; `71,3%` (`Normal`: `24,5%`) | **1,59×**; **62,2%** (`Normal`: cai para **16,8%**) |
| `e_rel` mediana (`HSIL`) | `0,87×` | **0,89×** |
| Raio do halo (`D7`) / DBSCAN (`P5`) | `5 px` / `60 px` | **`13 px` (`3 µm`)** / **`131,6 px` (`30 µm`)** |
| Fonte de `A_ref` nos 400 patches | 325 `"none"` / 75 `"patch"` | **326 `"fallback"` (`35 µm²`)** / **74 `"patch"`** |
| `nc_ratio`, contorno e estatísticas de postos | — | **Inalterados** (adimensionais / invariantes a escala linear) |

A mudança conceitual mais importante foi eliminar a circularidade: com a escala física real, os dados revelam que a mediana das intermediárias normais no CRIC é `44,2 µm²` (acima do fallback didático de `35 µm²`), e que as conclusões qualitativas centrais se mantêm.

---

## 7. Recomendações de Calibração para Consumidores Downstream

Para qualquer sistema que consuma as métricas ou o JSON `SlideInputData` produzido por `extract.py`:

1. **Fornecer `mpp` real sempre que possível:** sem `mpp`, áreas saem em pixels, desativam pisos de `D6`, alteram os raios físicos de `D7`/`P5` e desabilitam a escala métrica de `A_ref`.
2. **Atenção ao fallback de `A_ref` (`35 µm²`):** em campos sem células normais suficientes (81,5% das imagens do CRIC), `A_ref` cai em `35 µm²`, superestimando `ratio_area_normalized` em ~26% em relação à mediana real das intermediárias no CRIC (`44,2 µm²`). Antes de alterar o padrão para `40–44 µm²`, validar em outros scanners/datasets.
3. **Priorizar referência intra-lâmina para `OD` e `entropy`:** valores absolutos (`OD_ref = 0,484`, `E_ref = 3,356` no CRIC) variam fortemente conforme coloração, scanner e `intensity_channel`; sempre recalibrar caso o canal seja alterado.
4. **Direção das features na modelagem de regras:**
   - `nc_ratio` (junto com `cel_area` e `iod`) é o sinal mais confiável; para baixo grau (`ASC-US`/`LSIL`), a mediana de `nc_ratio` fica em `0,13–0,14`.
   - `od_rel` é informativa em **alto grau** (`HSIL`/`Carcinoma`), mas não em baixo grau.
   - `e_rel` (entropia) **diminui** em `HSIL` (`0,89×`), contradizendo regras que assumam aumento de entropia em alto grau.
   - `solidity`/`irregularity` têm baixa sensibilidade em `HSIL` sobre polígonos manuais suavizados (mas sinalizam Carcinoma) e `circularity <= 0,82` não discrimina.
   - `perinuclear_halo` (`< 0,90`) só deve operar como evidência secundária combinada com cariomegalia.
