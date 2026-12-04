# Relatório de Calibração a Nível de WSI (`calibration.py`) vs. Código Atual (`extract.py`)

Este relatório documenta a fundamentação científica, a modelagem matemática e a validação empírica do módulo opcional de calibração em nível de lâmina inteira ([`calibration.py`](../../calibration.py)), comparando-o diretamente contra o comportamento por patch do código atual ([`extract.py`](../../extract.py)) nas **400 imagens (3.233 células segmentadas, $\text{mpp} = 0{,}228\ \mu\text{m/px}$)** do dataset **CRIC Cervix**.

**Como reproduzir todos os números e gráficos deste relatório:**

```powershell
$env:PYTHONIOENCODING="utf-8"
python tests/test_calibration.py                  # verificação sintética exata e retrocompatibilidade
python scripts/avaliar_calibracao_wsi.py          # benchmark completo S0 vs. S1/S2/S3 nas 400 imagens
```

Artefatos gerados em [`resultados_testes/calibracao_wsi/`](../../resultados_testes/calibracao_wsi):
- [`relatorio_comparativo.txt`](../../resultados_testes/calibracao_wsi/relatorio_comparativo.txt) e [`resumo_comparativo.json`](../../resultados_testes/calibracao_wsi/resumo_comparativo.json)
- [`metricas_cenarios.csv`](../../resultados_testes/calibracao_wsi/metricas_cenarios.csv), [`convergencia_pseudo_wsi.csv`](../../resultados_testes/calibracao_wsi/convergencia_pseudo_wsi.csv) e [`resumo_invariancia_s3.csv`](../../resultados_testes/calibracao_wsi/resumo_invariancia_s3.csv)

---

## Sumário

1. [Resumo Executivo — Principais Ganhos Medidos](#1-resumo-executivo--principais-ganhos-medidos)
2. [Diagnóstico dos Gargalos do Código Atual (S0)](#2-diagnóstico-dos-gargalos-do-código-atual-s0)
3. [Fundamentação Científica e Arquitetura de `calibration.py`](#3-fundamentação-científica-e-arquitetura-de-calibrationpy)
4. [Resultados Comparativos no CRIC (`S0` vs. `S1`, `S2`, `S3`)](#4-resultados-comparativos-no-cric-s0-vs-s1-s2-s3)
   - [4.1 Intensidade de Fundo $I_0$ (`M4`)](#41-intensidade-de-fundo-i_0-m4)
   - [4.2 Pureza Biológica das Células de Referência (`M3`)](#42-pureza-biológica-das-células-de-referência-m3)
   - [4.3 Cobertura e Resgate de Hipercromasia / Cariomegalia / HCG (`M1` e `M5`)](#43-cobertura-e-resgate-de-hipercromasia--cariomegalia--hcg-m1-e-m5)
   - [4.4 Curva de Convergência em Pseudo-WSIs (`M2`)](#44-curva-de-convergência-em-pseudo-wsis-m2)
   - [4.5 Invariância sob Mudança de Scanner/Coloração (`S3` / `M6`)](#45-invariância-sob-mudança-de-scannercoloração-s3--m6)
   - [4.6 Integridade de Contrato `T1`–`T4` e Efeito Downstream no `motor_xai` (`M8`)](#46-integridade-de-contrato-t1t4-e-efeito-downstream-no-motor_xai-m8)
5. [Datasets Públicos Mapeados para Etapa 2 (WSI Nativa e Flat-Field)](#5-datasets-públicos-mapeados-para-etapa-2-wsi-nativa-e-flat-field)

---

## 1. Resumo Executivo — Principais Ganhos Medidos

| Dimensão avaliada | Código Atual (`S0`, por patch) | Calibração WSI (`S1` / `S2`) | Impacto prático |
|---|---|---|---|
| **Cobertura da régua interna ($A_{\text{ref}}, OD_{\text{ref}}$)** | **18,5%** (`74 / 400` imagens) | **97,5% (`k=10`) a 100,0% (`k≥20`)** | Elimina a dependência do fallback em 81,5% dos campos |
| **Pureza das células de referência ($P_2$ / JSON)** | `84,7%` (`P2`) / **`82,5%`** (`to_json`, 78 lesões infiltradas) | **`93,5%`** (`SlideCalibrator`) / **`95,3%`** (`to_json`) | Reduz em **> 3,5×** a contaminação da régua por lesões e células picnóticas |
| **Fundo $I_0$ saturado no teto (`≥ 254`)** | **71,5%** das imagens (`mediana = 254,0`) | **Vidro limpo `mediana = 246,0`** (viés `-6,54` níveis removido) | Remove viés de *glare*/clipping e protege campos densos via *Empirical Bayes* |
| **Poder discriminativo de `H_rel` (`ratio_od_normalized`, Alto Grau vs. Normal)** | **AUC = `0,492`** (*acaso puro!*, $\rho = +0{,}006$, $H = 24$) | **AUC = `0,725` a `0,744`** ($\rho = +0{,}440\text{–}0{,}466$, $H = 992\text{–}1.113$) | Restaura completamente a hipercromasia relativa que estava destruída no JSON |
| **Sensibilidade de `H_rel ≥ 1,45` em HSIL (nos 86 campos sem células normais)** | **3,8%** (`mediana H_rel = 1,000`) | **53,4% a 67,5%** (`mediana H_rel = 1,50–1,67×`) | Evita que campos puros de HSIL anulem sua própria hipercromasia |
| **Detecção de grupos HCG (`P7`) em imagens de Alto Grau** | **2** grupos detectados | **51 a 66** grupos detectados | Ativa na prática o biomarcador arquitetural `P7` |
| **Alinhamento de `A_rel` em ASC-US à faixa Bethesda (`2,5–3,0×`)** | `3,53×` (inflado pelo fallback `35 µm²`) | **`2,60× a 2,79×`** (AUC Baixo Grau vs. Normal: `0,944 → 0,974`) | Enquadra ASC-US exatamente na régua normativa do Sistema Bethesda |
| **Estabilidade sob mudança de iluminação + corante + *glare* (`S3`)** | `OD` bruta deriva **24,6%** (AUC cai `-0,091`); `H_rel` S0 preso em AUC `0,550` | **`H_rel` WSI deriva `2,95%` (`CCC = 0,996`, $\Delta\text{AUC} = -0{,}0004$)** | Quase invariante a variações severas entre laboratórios e scanners |
| **Retrocompatibilidade e contrato `SlideInputData` (`T1`–`T4`)** | Baseline preservado (`calibration=None`) | **0 erros** Pydantic / `motor_xai` / OD negativa / NaN | 100% *opt-in* sem quebrar nenhum código ou teste existente |

---

## 2. Diagnóstico dos Gargalos do Código Atual (S0)

A inspeção empírica das 400 imagens do CRIC revelou quatro falhas estruturais quando a calibração é feita isoladamente por patch:

1. **Colapso da hipercromasia (`H_rel` = `1,00`) em `Patch.to_json()`:** em **326 das 400 imagens (81,5%)**, há menos de 3 células maduras normais para formar $P_2$ (e **86 imagens — 21,5% — não possuem nenhuma célula Normal**). Nessas 326 imagens, `to_json()` recorria à **mediana de todos os núcleos do próprio patch** como fallback de `od_ref`. Em um campo dominado por `HSIL`, a régua passava a ser o próprio `HSIL`, forçando `ratio_od_normalized` para `1,00` e derrubando a AUC de `H_rel` para **`0,4918` (indistinguível de sorteio aleatório)**.
2. **Mistura de células superficiais picnóticas e lesões cariomegálicas na régua:** `Patch.REFERENCE_MATURITY = ("intermediaria", "superficial")` agrupava **299 células superficiais normais** (núcleo picnótico condensado de mediana **`30,20 µm²`**) com **227 intermediárias normais** (núcleo vesicular de **`45,75 µm²`**), além de deixar entrar **95 células de lesão** (`57 LSIL` e `35 ASC-US` com citoplasma amplo e $N/C \le 0{,}08$, mas núcleos de `91–118 µm²`).
3. **Saturação de $I_0$ pelo percentil 99 (`estimate_i0`):** `np.percentile(intensity, 99)` atingiu **`≥ 254` em 71,5% (286/400)** das imagens do CRIC por capturar pixels especulares/ruído no topo do sensor em vez da transmitância real do vidro limpo (`mediana = 246`), deslocando todas as densidades ópticas e comprimindo razões delicadas como halo e fundo sujo (`P9`).
4. **Vulnerabilidade oposta de $I_0$ em campos densos:** nos **24 campos** do CRIC quase inteiramente cobertos por células, muco ou hemácias (`fração de vidro limpo < 5%`), um estimador puramente local mede citoplasma/muco como se fosse fundo branco.

---

## 3. Fundamentação Científica e Arquitetura de `calibration.py`

O módulo [`calibration.py`](../../calibration.py) resolve esses problemas em **duas passadas** (`SlideCalibrator.fit(patches)` $\to$ `SlideCalibration`), apoiado na literatura de citometria quantitativa e patologia digital:

1. **Isolamento físico de vidro limpo (`measure_patch_background`)** — inspirado em *Macenko et al.* (ISBI 2009) e *Anghel et al.* (*Front. Med.* 2019):
   - Exclui máscaras celulares anotadas e pixels saturados (`RGB == 255`);
   - Normaliza o ponto branco pelos percentis `99,5` não saturados de cada canal antes de medir cromaticidade ($\le 0{,}12$), tornando o detector invariante a lâmpadas halógenas amareladas sem *white-balance*, mas rejeitando eosina, Orange G e hematoxilina;
   - Exige suavidade espacial ($\sigma_{5\times 5} \le 4{,}0$) para barrar muco, neutrófilos, hemácias e linhas de refração de Becke, retendo apenas pixels com $OD_{\text{prelim}} \le 0{,}08$.
2. **$I_0$ Hierárquico *Empirical Bayes* (`i0_mode="auto"`)** — *Morris* (*JASA* 1983) e consenso ESACP (*Haroske et al.*, *Anal. Cell. Pathol.* 1998):
   - Estima automaticamente a dispersão entre campos da lâmina ($\tau_{\text{slide}}$, via MAD robusto) e a incerteza amostral do vidro limpo em cada campo ($\nu_k^2 = \sigma_0^2 / (f_{\text{vidro},k} / f_{\text{ref}})$):
     $$w_k = \frac{\tau_{\text{slide}}^2}{\tau_{\text{slide}}^2 + \nu_k^2}, \qquad I_0^{(k)} = w_k\,\hat{I}_0^{(k)} + (1 - w_k)\,I_0^{\text{slide}}$$
   - **Scanner WSI de exposição travada** ($\tau_{\text{slide}} \approx 0$): $w_k \to 0$, estabilizando todos os tiles (inclusive os 100% tumorais/hemorrágicos) em $I_0^{\text{slide}}$.
   - **Câmera de microscópio com auto-exposição por campo** (caso do CRIC, $\tau_{\text{slide}} = 5{,}93$): campos limpos mantêm $w_k \approx 0{,}97$, enquanto campos densos/encobertos encolhem automaticamente para $I_0^{\text{slide}}$.
3. **Régua da "Célula Média" Escamosa Intermediária (`SlideCalibrator` + `LabPrior`)** — *The Bethesda System* (*Nayar & Wilbur*, 2015) e consenso ESACP (*Böcking et al.*, 1995; *Haroske et al.*, 1998):
   - Seleciona estritamente células mononucleadas, `high_conf`, `solidity ≥ 0,92` e maturidade **`intermediaria`** (excluindo superficiais picnóticas da régua de área), com guarda fisiológica configurável (`18–68 µm²` quando `mpp > 0`) **e** filtro sem escala **log-MAD** (`3·MAD`, ativo inclusive com `mpp = 0`).
   - Calcula mediana robusta, IC 95% por *bootstrap*, CV populacional e **CV de precisão da mediana** contra os critérios ESACP ($n \ge 30$ e erro relativo $\le 5\text{–}6\%$).
   - Quando $n < 30$, aplica encolhimento *Empirical Bayes* em escala logarítmica em direção ao `LabPrior` (aprendido de lâminas anteriores do laboratório via `LabPrior.from_calibrations(...)` ou prior normativo de Bethesda).

---

## 4. Resultados Comparativos no CRIC (`S0` vs. `S1`, `S2`, `S3`)

### 4.1 Intensidade de Fundo $I_0$ (`M4`)

![Comparação de I0 entre p99 atual e vidro limpo nas 400 imagens do CRIC](../../resultados_testes/calibracao_wsi/plots/fig1_i0_fundo_comparacao.png)

- No código atual (`estimate_i0`), **286 de 400 imagens (71,5%)** ficam presas no teto `254–255`.
- O isolamento de vidro limpo recupera uma distribuição física contínua (`mediana = 246,0`, faixa `p5..p95 = 232,9..254,0`), removendo um viés médio de **`-6,54` níveis de cinza** e protegendo automaticamente os **24 campos densos** (`fração de vidro < 5%`).

### 4.2 Pureza Biológica das Células de Referência (`M3`)

| Método de seleção de referência | Total selecionado (CRIC) | Células `Normal` (GT) | Lesões infiltradas | Pureza (`% Normal`) |
|---|---:|---:|---:|---:|
| `S0`: `Patch.estimate_reference()` (`P2` atual) | 621 | 526 *(299 superficiais picnóticas!)* | **95** *(57 LSIL, 35 ASC-US, 3 Ca)* | 84,70% |
| `S0`: `Patch.to_json()` (`is_reference_candidate` atual) | 445 | 367 | **78** *(39 LSIL, 32 ASC-US, 7 Ca)* | 82,47% |
| **Novo `SlideCalibrator` (inliers da régua WSI)** | **200** | **187** *(100% intermediárias)* | **13** | **93,50%** |
| **Novo `Patch.to_json(..., calibration=cal)`** | **150** | **143** *(100% intermediárias)* | **7** | **95,33%** |

### 4.3 Cobertura e Resgate de Hipercromasia / Cariomegalia / HCG (`M1` e `M5`)

![Resgate da hipercromasia H_rel nos 326 patches sem referência local](../../resultados_testes/calibracao_wsi/plots/fig3_resgate_h_rel_patches_lesao.png)

| Cenário | Cobertura `OD_ref` dos dados | `H_rel` AUC (Alto Grau vs. Normal) | `H_rel` Kruskal-Wallis $H$ | `A_rel` AUC (Baixo Grau vs. Normal) | `A_rel` mediano `ASC-US` (ref. `2,5–3,0×`) | `% HSIL` com `H_rel ≥ 1,45` (nos 86 patches s/ Normal) | Grupos `HCG` (`P7`) em Alto Grau |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`S0`: Código Atual (por patch)** | 18,5% | **0,4918** | 24,0 | 0,9436 | 3,53× | **3,8%** (`med = 1,00×`) | **2** |
| **`S1a`: 1 Campo + `LabPrior` (10-fold CV)** | 48,0% *(100% c/ prior)* | **0,7442** | **1.113,2** | **0,9721** | **2,60×** | **58,5%** (`med = 1,53×`) | **51** |
| **`S2 (k=10)`: Pseudo-WSI 10 campos (s/ prior lab)** | **100,0%** | **0,6916** | 829,3 | 0,9681 | **2,79×** | **59,3%** (`med = 1,58×`) | **56** |
| **`S2 (k=20)`: Pseudo-WSI 20 campos (s/ prior lab)** | **100,0%** | **0,7090** | 913,0 | **0,9733** | **2,71×** | **67,5%** (`med = 1,67×`) | **66** |
| **`S1b`: WSI Fold Completo (~40 campos, 10-fold CV)** | **100,0%** | **0,7250** | **991,9** | **0,9737** | **2,60×** | **53,4%** (`med = 1,50×`) | **51** |

**Destaques clínicos:**
- **Mesmo quando o usuário possui apenas 1 campo isolado (`S1a`)**, fornecer um `LabPrior` pré-calibrado do scanner/laboratório (validado por *cross-fitting* 10-fold sem vazamento) já eleva a AUC de `H_rel` de `0,492` para **`0,744`** (superando até a `OD` bruta `0,729`!).
- **Sem nenhum `LabPrior` prévio (`S2`)**, agrupar apenas `10` a `20` campos da mesma lâmina atinge **100% de cobertura** de `OD_ref`, coloca `ASC-US` em **`2,71–2,79×`** (centro exato do critério Bethesda `2,5–3,0×`) e eleva a AUC de `A_rel` para baixo grau de `0,944` para **`0,973`**.

### 4.4 Curva de Convergência em Pseudo-WSIs (`M2`)

![Curva de convergência de cobertura, erro MAPE e CV da régua WSI](../../resultados_testes/calibracao_wsi/plots/fig2_convergencia_regua_wsi.png)

| Campos por lâmina ($k$) | Células segmentadas / lâmina | Cobertura `A_ref` dos dados | Cobertura `OD_ref` dos dados | Mediana `A_ref` ($\mu\text{m}^2$, GT=`44,21`) | MAPE `A_ref` vs. GT | CV de precisão de `A_ref` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | 8,1 | 40,3% | 21,0% | 36,00 *(encolhido p/ prior)* | 16,0% | 17,6% |
| `3` | 24,2 | 79,4% | 73,6% | 39,35 | 13,3% | 13,7% |
| `5` | 40,4 | 92,6% | 93,4% | 41,74 | 12,5% | 12,6% |
| `10` | 80,8 | **99,8%** | **100,0%** | **45,00** | 11,9% | 11,0% |
| `20` | 161,7 | **100,0%** | **100,0%** | **45,90** | 9,5% | 8,4% |
| `40` | 323,3 | **100,0%** | **100,0%** | **46,87** | **8,4%** | **6,9%** |

> [!NOTE]
> **Por que $n \ge 30$ (critério ESACP) exige mais de 40 campos no CRIC, mas apenas ~2–5 campos em uma WSI real?** No CRIC, apenas ~28% das células presentes nos campos foram contornadas manualmente (`3.233` de `11.534` células classificadas, resultando em `0,5` intermediária normal segmentada por imagem). Em uma WSI real com segmentação automática (`5.000` a `12.000` células escamosas por esfregaço), o limiar ESACP de **30 intermediárias normais** é atingido rapidamente e leva o erro padrão da mediana para $\le 5\%$.

### 4.5 Invariância sob Mudança de Scanner/Coloração (`S3` / `M6`)

Nas 40 imagens estratificadas (`1.131` células pareadas em 5 pseudo-lâminas), aplicaram-se perturbações físicas severas nos pixels RGB segundo Beer-Lambert: ganho de exposição $\alpha \in [0{,}82,\, 1{,}02]$, desbalanço térmico de lâmpada halógena $(1{,}00,\, 0{,}89,\, 0{,}75)$, até `3%` de *glare* saturado em `255` e variação de concentração de corante $\gamma \in [0{,}72,\, 1{,}32]$:

![Estabilidade antes vs. depois de perturbações ópticas e de coloração](../../resultados_testes/calibracao_wsi/plots/fig4_invariancia_dominio_s3.png)

| Métrica / Método | Deriva MAPE (%) | Concordância de Lin (`CCC`) | Spearman $r$ (antes × depois) | AUC Alto Grau **Antes** | AUC Alto Grau **Depois** | Queda $\Delta\text{AUC}$ |
|---|---:|---:|---:|---:|---:|---:|
| `OD` bruta (sem normalizar) | 24,57% | 0,8311 | 0,8440 | 0,8123 | 0,7211 | **−0,0911** |
| `H_rel` — Código Atual (`S0`) | 2,24% | 0,9903 | 0,9958 | *0,5541* | *0,5499* | −0,0042 *(já colapsado!)* |
| **`H_rel` — Calibração WSI** | **2,95%** | **0,9955** | **0,9985** | **0,7959** | **0,7955** | **−0,0004** |
| `A_rel` — Calibração WSI | **0,00%** | **1,0000** | **1,0000** | 0,7711 | 0,7711 | **0,0000** |

Enquanto a `OD` bruta perde **9,1 pontos de AUC** quando diferentes lâminas têm intensidades de coloração distintas e o `H_rel` do código atual permanece inoperante (`AUC = 0,55`), o `H_rel` calibrado por WSI mantém **AUC `0,796` inalterada (`ΔAUC = -0,0004`)** e concordância **`CCC = 0,9955`**.

### 4.6 Integridade de Contrato `T1`–`T4` e Efeito Downstream no `motor_xai` (`M8`)

- **Invariantes técnicos (`T1`–`T4`):** `0` erros de schema Pydantic (`SlideInputData`), `0` exceções no `motor_xai`, `0` densidades ópticas negativas e `0` valores `NaN`/`Inf` inesperados (tanto nas imagens originais quanto nas perturbadas).
- **Efeito nas regras do `motor_xai`:**
  1. **Resgate de lesões escamosas falso-negativas:** campos antes classificados como `NILM` passaram a `ASC-US` (`9d0f43b29d78`), `LSIL` (`4b474d44ad6d`) e `ASC-US → LSIL` (`be340ee72689`) graças à recuperação de `H_rel` e `A_rel`.
  2. **Ativação legítima de grupos `HCG` (`P7`) e alerta para ajuste de regras glandulares:** no código legado, `is_hyperchromatic_crowded_group` quase nunca disparava porque `H_rel` colapsava em `1,00`. Com `H_rel` calibrado, aglomerados tridimensionais densos de `HSIL`/`CEC` passam a sinalizar `HCG = True`, fazendo o `motor_xai` emitir também hipóteses glandulares (`AGC`/`AIS` — diagnóstico diferencial clássico de HCGs no Bethesda). Caso se deseje maior especificidade glandular no motor externo, recomenda-se condicionar `AGC`/`AIS` no `motor_xai` a descritores arquiteturais adicionais (`feathering`/`rosettes`).

---

## 5. Datasets Públicos Mapeados para Etapa 2 (WSI Nativa e Flat-Field)

Como o CRIC Cervix não publica o identificador de lâmina das 118 pacientes de origem, os seguintes datasets públicos foram mapeados para a **Etapa 2** (validação em WSI nativa e correção espacial de iluminação *flat-field* estilo BaSiC/CIDRE):

| Dataset | Escala e Estrutura de Lâmina | Preparo / Scanner | Acesso Público | Adequação para Etapa 2 |
|---|---|---|---|---|
| **ComparisonDetector (CDetector)** | `7.410` recortes extraídos de WSIs com mapeamento de origem e `48.587` instâncias em 11 classes Bethesda | Meio líquido (**ThinPrep**), scanner **3DHISTECH Pannoramic MIDI II** | GitHub (`CVIU-CSU/ComparisonDetector`) | **Alta** — scanner WSI comercial real em meio líquido |
| **HiCervix** (*IEEE TMI* 2024) | `40.229` células extraídas de **`4.496` WSIs** multi-centro (29 classes hierárquicas) | Multi-centro / múltiplos scanners WSI | GitHub / Zenodo (projeto *HierSwin* / *HiCervix*) | **Muito alta** — ideal para testar `LabPrior` e *domain shift* real entre centros |
| **APCData** | `425` campos de alta resolução provenientes de **`73` esfregaços** (6 classes Bethesda) | Meio líquido, 40× | Mendeley Data (*APCData cervical cytology*) | **Boa** — escala próxima ao CRIC em meio líquido |
| **SIPaKMeD** | `966` imagens de campos/clusters (`4.049` células anotadas em 5 tipos citológicos, incluindo superficial-intermediária e parabasal) | Convencional (Papanicolaou), câmera CCD Olympus | Univ. Ioannina / Kaggle | **Boa** — excelente para validar separação de maturidade e fundo |
| **CERVIX93** | `93` pilhas reais multifocais (*EDF*) com `> 2.700` núcleos (`NILM`, `LSIL`, `HSIL`) | Meio líquido, 40× | GitHub (`parham-ap/cytology_dataset`) | **Complementar** — útil para foco/nitidez (`P10`) e fundo |
