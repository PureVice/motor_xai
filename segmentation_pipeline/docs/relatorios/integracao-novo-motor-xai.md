# Relatório de Integração: Calibração WSI (Fase 2) no Novo `motor_xai` (`678b317`)

Este relatório documenta:
1. A execução lado a lado do extrator legado (`S0`, `calibrate=False`) contra o pipeline calibrado da **Fase 2** (`calibration.py` + `extract.py`, incluindo **Fase 2A** e **Fase 2B**) diretamente dentro do novo [`motor_xai`](../../motor_xai/README.md) (`origin/main` **`678b317`**, `thresholds.yaml v2.2.0`).
2. A auditoria completa do contrato (*handshake*) entre [`calibration.py`](../../calibration.py) e [`rules_engine.py`](../../motor_xai/engine/rules_engine.py) em **400 imagens reais do CRIC Cervix** (**3.224 células** pareadas 1-para-1 ao *ground truth*), **10 Pseudo-WSIs** (validação cruzada estratificada sem vazamento), perturbação óptica **S3 + vinhetamento radial 25% + glare + black-level `z=12`**, e **simulação de troca de laboratório** ($\text{OD}_{\text{ref}} \approx 0{,}27 / 0{,}48 / 0{,}87$).
3. A **lista estruturada de reclamações, incompatibilidades e pontos de melhoria** encontrados no `motor_xai` (`678b317`) com localização exata por arquivo/linha e recomendações de correção — sem alteração manual do submódulo `motor_xai/`.

> [!NOTE]
> **Integridade do motor avaliado:** o repositório [`motor_xai/`](../../motor_xai) foi atualizado via `git pull --ff-only origin main` para `678b317` e rodou **sem nenhuma modificação local**, passando **38/38** testes próprios em [`test_rules_engine.py`](../../motor_xai/tests/test_rules_engine.py).

---

## Sumário

1. [Implementação Validada na Fase 2](#1-implementação-validada-na-fase-2)
2. [Resultados Lado a Lado no CRIC (400 Imagens / 3.224 Células)](#2-resultados-lado-a-lado-no-cric-400-imagens--3224-células)
3. [Auditoria de Handshake: O que o `motor_xai` Fez com Nossa Calibração](#3-auditoria-de-handshake-o-que-o-motor_xai-fez-com-nossa-calibração)
4. [Estabilidade sob Domínio S3 + Vinhetamento 25% + Glare (`z=12`)](#4-estabilidade-sob-domínio-s3--vinhetamento-25--glare-z12)
5. [Teste Cross-Lab: O Custo da Âncora Fixa do CRIC (`OD_ref = 0,49`)](#5-teste-cross-lab-o-custo-da-âncora-fixa-do-cric-od_ref--049)
6. [Lista de Reclamações e Melhorias para o Time do `motor_xai`](#6-lista-de-reclamações-e-melhorias-para-o-time-do-motor_xai)
7. [Como Reproduzir](#7-como-reproduzir)

---

## 1. Implementação Validada na Fase 2

Antes do benchmark no `motor_xai`, toda a Fase 2 foi implementada em [`calibration.py`](../../calibration.py) e [`extract.py`](../../extract.py) mantendo retrocompatibilidade integral quando `calibrate=False` / `calibration=None`:

- **Fase 2A (Física, `mpp = 0` e Contrato):**
  - Entropia da cromatina (`Cel.chromatin_entropy` e `chromatin_relative_heterogeneity`) normalizada pela transmitância relativa $T = I / I_0 \in [0, 1)$ antes da quantização de níveis (eliminando deriva de exposição/ganho).
  - *Clamp* físico `I <= I0` e `OD >= 0` em `optical_density`, `cv_od` e `perinuclear_halo`.
  - Blindagem em 4 camadas quando `mpp = 0`: *flag* explícita `no_mpp_scale_uncalibrated`, âncora cruzada com células superficiais normais (`[0.55 * a_sup_med, 2.35 * a_sup_med]`) com rejeição explícita se incompatível (`mpp0_superficial_mismatch_rejected`), estimação modal via *Half-Sample Mode* (`_half_sample_mode`) e recorte assimétrico da cauda direita hipertrófica (`mpp0_heavy_right_tail_trimmed`).
  - Calibração dos critérios `P9` (`_dirty_background`: limiar escalado por `255 / I0` e piso de ruído/OD de vidro limpo) e `P10` (`_quality`: `sharpness_var` normalizada por `(255 / I0)^2` e escala suave em `mpp`).
  - Consistência entre `is_reference_candidate` e `exclude_halo`, emissão de `microns_per_pixel` em JSONs calibrados com `mpp > 0`, e anotação segura de `cell_type_annotation = "parabasal"` apenas quando benigna (`an <= 1.45 * a_ref`).
- **Fase 2B (*Flat-Field* 2D e *Black-Level* / Veiling Glare):**
  - Estimação espacial de campo plano $v(x, y)$ (polinômio quadrático 2D ajustado sobre grade $16 \times 16$ do vidro liso neutro em `measure_patch_background()`, incluindo regiões com vinhetamento até $0{,}50 \cdot I_{\text{top}}$).
  - Compensação unificada $I_{\text{corr}}(x, y) = \operatorname{clip}\!\big((I(x, y) - z) / v(x, y),\ 1{,}0,\ 255{,}0\big)$ em `SlideCalibration.correct_intensity()` e `LabPrior` com propagação de `black_level`.
  - Correção identificada e eliminada durante a validação real em `S3`: a versão inicial subtraía `z_off` uma segunda vez em `fit_summaries()` após `summarize_patch()` já ter construído células em `inten_net`; com `z_off_applied` rastreado por resumo, o erro de `od_ref` sob `gamma=1.32` + `z=12` caiu de `+10%` (`mape_h = 21,29%` em amostra inicial) para `-1,83%` (`mape_h = 1,26%` na lâmina 0; `3,61%` nos 40 patches S3).

Todos os testes unitários passaram após a edição final: [`tests/test_calibration.py`](../../tests/test_calibration.py) (6/6 blocos), [`tests/test_synthetic_extract.py`](../../tests/test_synthetic_extract.py) (4/4 blocos) e [`motor_xai/tests/test_rules_engine.py`](../../motor_xai/tests/test_rules_engine.py) (**38/38**).

---

## 2. Resultados Lado a Lado no CRIC (400 Imagens / 3.224 Células)

Fonte completa: [`resultados_testes/motor_xai_integracao/resumo_benchmark_motor_xai.json`](../../resultados_testes/motor_xai_integracao/resumo_benchmark_motor_xai.json) (tempo total de execução: `1245,5s`).

### 2.1 Comparação Global nos 5 Regimes (`CRIC` 400 imagens, `3.224` células pareadas)

| Regime | Slide Acc | Slide QWK | Slide Macro-F1 | Cell S3 Acc | Cell S3 QWK | Cell S3 Macro-F1 | HSIL Sens (`>=HSIL`) | HSIL Spec (`>=HSIL`) | Alertas `AGC`/`AIS` | `Atrofia` |
|---|---|---|---|---|---|---|---|---|---|---|
| **1. `S0_Legado` -> `Motor_678b317 (As-Is)`** | **72,50%** | **0,8864** | **74,23%** | **72,64%** | **0,8819** | **66,56%** | **70,64%** | 95,83% | **4** | 0 |
| **2. `W1a` (1 campo + Prior) -> `Motor As-Is`** | 72,25% | 0,8853 | 73,61% | 71,99% | 0,8766 | 65,68% | 68,64% | **95,92%** | **36** | 1 |
| **3. `W1b` (Fold WSI) -> `Motor As-Is`** | 72,25% | 0,8853 | 73,61% | 71,99% | 0,8784 | 65,82% | 69,27% | 95,87% | **33** | 1 |
| **4. `W1b` -> `Preservando_WSI + Regras_Bethesda_Pur`** | 29,25% | 0,5284 | 26,93% | 43,36% | 0,5773 | 25,88% | 21,44% | **100,00%** | **46** | 0 |
| **5. `W1b` -> `Preservando_WSI + Regras_CRIC_678b317`** | **72,50%** | 0,8856 | 73,62% | 71,06% | 0,8720 | 65,18% | 68,22% | 95,87% | **33** | 1 |

### 2.2 Métricas por Classe Bethesda (Nível Celular Stage 3 — 3.224 Células)

| Classe | `S0 -> As-Is` (Rec / Prec / F1) | `W1b -> As-Is` (Rec / Prec / F1) | `W1b -> Pres_WSI + CRIC` (Rec / Prec / F1) | `W1b -> Pres_WSI + Bethesda Puro` (Rec / Prec / F1) |
|---|---|---|---|---|
| **NILM** | 92,58% / 84,89% / 88,57% | 92,46% / 84,79% / 88,46% | **94,55%** / 78,67% / 85,88% | 98,38% / 43,20% / 60,04% |
| **ASC-US** | 53,15% / 42,82% / 47,43% | 53,50% / 41,58% / 46,79% | 52,10% / **43,70%** / **47,53%** | 8,74% / 19,08% / 11,99% |
| **LSIL** | **59,93%** / 72,51% / **65,62%** | 58,42% / 72,44% / 64,68% | 50,00% / **76,74%** / 60,55% | 1,18% / 77,78% / 2,32% |
| **ASC-H** | 72,34% / 57,42% / 64,02% | 72,52% / 56,48% / 63,50% | **75,33%** / 55,97% / **64,22%** | 60,75% / 35,40% / 44,74% |
| **HSIL** | **70,99%** / 84,45% / **77,13%** | 69,61% / 84,31% / 76,26% | 68,35% / 84,30% / 75,49% | 22,13% / 99,48% / 36,21% |
| **CEC** | 40,00% / **96,77%** / 56,60% | 38,67% / 96,67% / 55,24% | **41,33%** / 93,94% / **57,41%** | 0,00% / 0,00% / 0,00% |

### 2.3 Pseudo-WSIs Agregadas (`10 folds`)

| Fold | GT Lâmina | `S0 -> As-Is` | `W1b -> As-Is` | `motor OD_ref` vs `nosso OD_ref` | `W1b -> Pres_WSI (Bethesda Puro)` |
|---|---|---|---|---|---|
| 0 | `CEC` | `HSIL` | `HSIL;AGC (NOS)` | `0,47` vs `0,539` | `LSIL;ASC-H;AGC (NOS)` |
| 1 | `CEC` | `HSIL;AGC (NOS)` | `HSIL;AIS` | `0,47` vs `0,441` | `LSIL;ASC-H;AIS` |
| 2 | `CEC` | `HSIL;AIS` | `HSIL;AIS` | `0,52` vs `0,483` | **`CEC`**`;AIS` |
| 3 | `CEC` | `HSIL` | `HSIL;AGC (NOS)` | `0,47` vs `0,472` | **`CEC`**`;AGC (NOS)` |
| 4 | `CEC` | `HSIL` | `HSIL;AGC (NOS)` | `0,46` vs `0,357` | `HSIL c/ susp. invasão;AGC (NOS)` |
| 5 | `CEC` | `HSIL;AGC (NOS)` | `HSIL;AIS` | `0,48` vs `0,485` | **`CEC`**`;AIS` |
| 6 | `CEC` | `HSIL` | `HSIL;AIS` | `0,46` vs `0,464` | **`CEC`**`;AIS` |
| 7 | `HSIL` | `HSIL;AGC (NOS)` | `HSIL;AGC (NOS)` | `0,52` vs `0,533` | `HSIL;AGC (NOS)` |
| 8 | `CEC` | `HSIL` | `HSIL;AIS` | `0,55` vs `0,539` | **`CEC`**`;AIS` |
| 9 | `HSIL` | `HSIL` | `HSIL;AGC (NOS)` | `0,51` vs `0,488` | `CEC;AGC (NOS)` |

> [!IMPORTANT]
> Nos 10 folds agregados, `Motor As-Is` **não detectou `CEC` em 0/8 folds verdadeiros de CEC** (todos ficaram em `HSIL`) e produziu falso-positivo glandular (`AGC` ou `AIS`) em **10/10 folds (`100%`)** com a calibração de hiperchromasia ativada (`W1b`), contra `4/10` no legado `S0`.

---

## 3. Auditoria de Handshake: O que o `motor_xai` Fez com Nossa Calibração

Ao enviar os JSONs calibrados de `W1b` para `engine.evaluate_slide(...)`:

- **Patches cujo `A_ref` foi sobrescrito pelo `motor_xai` ($\Delta > 1{,}0\ \mu\text{m}^2$):** **400 / 400 (`100%`)**, desvio médio absoluto $= \mathbf{9{,}29\ \mu\text{m}^2}$ (`nosso A_ref ~ 45,9–50,9 µm²` vs `motor A_ref = 38,99 µm²`).
- **Patches cujo `OD_ref` foi sobrescrito ($\Delta > 0{,}02$):** **275 / 400 (`68,8%`)**, desvio médio absoluto $= \mathbf{0{,}0463}$ (ex.: patch `02c7fb946ad5`: `nosso OD_ref = 0,357` -> `motor = 0,49`).
- **Desvio médio em `E_ref`:** `0,1526`; **distorção média de `ratio_od_normalized` (`H_rel`) por célula:** `0,0972`.
- **Métodos efetivamente executados pelo Estágio 1 interno do `motor_xai` nos 400 patches:**
  - `cohort_calibrated_reference_cric_um2`: **171 / 400** (`42,8%`) — descartou a calibração WSI e resetou para `A_ref = 38,99`, `OD_ref = 0,49`, `E_ref = 3,35`.
  - `hybrid_internal_cohort_reference_cric_um2`: **213 / 400** (`53,2%`) — recalculou 1 patch isolado e aplicou *shrinkage* de 50%–70% em direção à constante do CRIC (`0,49`).
  - `strict_internal_intermediate_reference`: **16 / 400** (`4,0%`) — ainda assim ignorou o `SlideCalibration` externo e recalculou usando apenas o patch individual.
- **Células com `cellular_maturity` sobrescrita pelo motor:** **2.783 / 3.224 (`86,3%`)**.

Por isso `S0`, `W1a` e `W1b` empatam em ~72% no `Motor_As-Is` quando avaliados dentro do próprio CRIC: **o Estágio 1 do `motor_xai` sobrescreve os rácios `ratio_*_normalized` vindos do `extract.py` e puxa tudo de volta para os parâmetros médios do CRIC**. O verdadeiro ganho da Fase 2 só aparece quando:
1. O domínio óptico diverge do CRIC (Seções 4 e 5 abaixo), ou
2. O sinal calibrado alimenta variáveis que o motor **não** sobrescreve — como `is_hyperchromatic_crowded_group` nos clusters, o que inadvertidamente expôs um bug severo no Ramo 2B do motor (`AGC/AIS: 4 -> 36`).

---

## 4. Estabilidade sob Domínio S3 + Vinhetamento 25% + Glare (`z=12`)

Nas **40 imagens estratificadas** submetidas simultaneamente a alteração de ganho ($\alpha \in [0{,}82;\ 1{,}02]$), intensidade de corante Beer-Lambert ($\gamma \in [0{,}72;\ 1{,}32]$), desbalanço de lâmpada (`wb_cast`), vinhetamento radial ($18\%\text{–}28\%$), *glare* especular saturado (`255`) no vidro limpo (`0,5%–3,0%`) e *black-level / stray light* ($z \in [8;\ 14]$):

| Métrica | Erro Médio Absoluto (`MAPE %`) | Concordância (`CCC`) | AUC HG vs. NILM (Antes) | AUC HG vs. NILM (Depois) |
|---|---|---|---|---|
| **OD bruta (`S0`)** | 20,31% | 0,8485 | 0,8123 | 0,7286 *(queda)* |
| **`H_rel` (`S0` Legado)** | 4,39% | 0,9672 | 0,5541 *(quase aleatório)* | 0,5602 |
| **`H_rel` (Fase 2 WSI + Flat-Field/Glare)** | **3,61%** | **0,9970** | **0,7942** | **0,7975** |
| **`E_rel` (`S0` Legado)** | 5,11% | 0,9312 | 0,5717 | 0,5519 |
| **`E_rel` (Fase 2 Normalizada por $I_0$)** | 8,45% | 0,9189 | **0,3477** *(ver Reclamação #5)* | 0,3342 |

- **Qualidade de Fundo (`P9 dirty_background` MAE antes vs. depois de S3):** caiu de **`0,0734`** (`S0`) para **`0,0227`** (`Fase 2` — **redução de 3,2×** no erro absoluto).
- **Nitidez (`P10 sharpness_var`):** no `S0` caiu/variou com `alpha`/`gamma` (mediana relativa `+14,35%` com contraste alterado por $\gamma=1{,}32$ nos núcleos); na `Fase 2` compensou o ganho $\alpha$ (`+44,35%` refletindo a acentuação real de contraste imposta pelo corante $\gamma=1{,}32$).
- **Estabilidade diagnóstica no `motor_xai` (40 patches antes vs. depois da perturbação `S3`):**
  - `S0 -> Motor_678b317 (As-Is)`: **6 / 40 flips (15,0%)**
  - `Fase 2 -> Motor_678b317 (As-Is)`: **4 / 40 flips (10,0%)**
  - **`Fase 2 -> Motor_Preservando_WSI`**: **1 / 40 flip (2,5%) — redução de 6× em flips diagnósticos!**

---

## 5. Teste Cross-Lab: O Custo da Âncora Fixa do CRIC (`OD_ref = 0,49`)

Quando as mesmas **3.224 células** do CRIC são escaladas por um fator multiplicativo de coloração (simulando um laboratório com hematoxilina fraca $\text{OD}_{\text{ref}} \approx 0{,}27$ e outro com hematoxilina concentrada $\text{OD}_{\text{ref}} \approx 0{,}87$, mantendo **100% preservados** os rácios biológicos verdadeiros $H_{\text{rel}} = \text{OD}_n / \text{OD}_{\text{ref}}$ já calibrados pela Fase 2):

| Laboratório Simulado | Distorção Média $\lvert\Delta H_{\text{rel}}\rvert$ (`As-Is`) | `Motor As-Is` Acc / QWK | `Motor As-Is` HSIL Sens / Spec | `Preservando_WSI + Regras_CRIC` Acc / QWK | `Preservando_WSI` HSIL Sens / Spec |
|---|---|---|---|---|---|
| **Lab Claro (`OD_ref ≈ 0,27`)** | **0,481** | 54,06% / 0,8078 | **12,99%** / 99,96% | **71,06% / 0,8720** | **68,22%** / 95,87% |
| **Lab CRIC (`OD_ref ≈ 0,48`)** | 0,097 | 71,99% / 0,8784 | 69,27% / 95,87% | **71,06% / 0,8720** | **68,22%** / 95,87% |
| **Lab Escuro (`OD_ref ≈ 0,87`)** | **0,723** | 72,05% / 0,8846 | 82,79% / **88,67%** | **71,06% / 0,8720** | **68,22%** / **95,87%** |

> [!CAUTION]
> Em qualquer laboratório ou scanner fora do CRIC com coloração mais clara ($\text{OD}_{\text{ref}} \approx 0{,}27$), o `motor_xai` (`678b317`) **desaba a sensibilidade de HSIL de `69,27%` para `12,99%`** porque a âncora fixa `0,49` esmaga `H_rel` para metade do valor biológico real. Preservando o `SlideCalibration` da Fase 2, o desempenho permanece **estritamente invariante**.

---

## 6. Lista de Reclamações e Melhorias para o Time do `motor_xai`

### Reclamação #1 (Crítica) — Sobrescrita silenciosa de calibração WSI e dependência da âncora CRIC (`0,49`)
- **Onde:** [`rules_engine.py#L710-L800`](../../motor_xai/engine/rules_engine.py#L710-L800), [`thresholds.yaml#L141-L154`](../../motor_xai/config/thresholds.yaml#L141-L154) e [`models.py#L533-L670`](../../motor_xai/schemas/models.py#L533-L670).
- **Problema observado:** `SlideInputData` não possui campos para receber calibração pré-computada a nível WSI (`a_ref`, `od_ref`, `e_ref`, `i0_slide`, `calibration_source`, `qc_flags`). Mesmo quando `extract.py` já envia `ratio_area_normalized`, `ratio_od_normalized` e `ratio_entropy_normalized` calculados via WSI + *LabPrior*, o Estágio 1 do `motor_xai` recalcula sobre o patch único e aplica *shrinkage* (`50%–100%`) em direção às constantes do CRIC (`38,99 µm²`, `OD = 0,49`, `E = 3,35`).
- **Evidência:** **400/400** `A_ref` e **275/400** `OD_ref` sobrescritos no CRIC (`mean |ΔH_rel| = 0,0972`); colapso da sensibilidade de HSIL para **`12,99%`** em laboratório claro (`OD_ref ~ 0,27`).
- **Sugestão de correção:** Adicionar ao `SlideInputData` metadados opcionais de calibração (`calibration_source`, `reference_a_um2`, `reference_od`, `reference_entropy`, `calibration_qc_flags`). Quando `calibration_source == "external_wsi"` e válido, o Estágio 1 deve **preservar** os rácios recebidos e evitar qualquer *shrinkage* para constantes do CRIC.

### Reclamação #2 (Crítica / Clínica) — Falso-positivos de `AGC` e `AIS` no Ramo 2B assim que `HCG` é calibrado corretamente
- **Onde:** [`rules_engine.py#L552-L564`](../../motor_xai/engine/rules_engine.py#L552-L564) e [`rules_engine.py#L1981-L2067`](../../motor_xai/engine/rules_engine.py#L1981-L2067).
- **Problema observado:** No `S0` legado, clusters densos de HSIL/CEC permaneciam com `is_hyperchromatic_crowded_group = False` por auto-contaminação de `OD_ref`. Assim que a calibração da Fase 2 fornece o `OD_ref` real das células normais (~0,48), clusters HSIL legítimos passam a ter `OD_cluster / OD_ref ~ 1,7 >= 1,3` e recebem corretamente `is_hyperchromatic_crowded_group = True` (ex.: `19bdf3c429c892641865a1bd2b143fea_K2`, `67` células, `od=0,8381`, `overlapping_ratio=0,0354`, `loss_of_honeycomb=False`, `has_rosettes=False`, `has_feathering=False`). Porém, no Ramo 2B do `motor_xai`:
  1. Se o cluster escamoso alongado tiver `has_palisading = True` e `nuclear_elongation_ratio >= 1,8`, cai direto em **`AIS`** sem exigir `loss_of_honeycomb`, `has_rosettes`, `has_feathering` ou sobreposição 3D real.
  2. Qualquer outro cluster com `is_hyperchromatic_crowded_group = True` e `num_cells >= 4` cai automaticamente no ramo **`else: AGC_NOS`** (`linha 2024`) sem validar arquitetura glandular!
- **Evidência:** Disparos falsos de `AGC/AIS` saltaram de **`4/400` (`S0`)** para **`33–36/400` (`W1a/W1b`)**, atingindo **10/10 (`100%`) dos Pseudo-WSIs**.
- **Sugestão de correção:** No Ramo 2B, distinguir explicitamente **HCG escamoso (sincício de HSIL)** de **aglomerado glandular (`AGC`/`AIS`)**: exigir `is_3d_overlapping` (ou `nuclear_overlapping_ratio >= min`) **E** pelo menos um critério arquitetural glandular (`loss_of_honeycomb`, `has_rosettes`, `has_feathering`, não apenas `has_palisading` isolado gerado por células fusiformes ou alinhadas), antes de entrar no `else: AGC_NOS`.

### Reclamação #3 (Alta) — Acoplamento frágil entre unidades (`µm²` vs `px²`), ID de instância e perfil de limiares
- **Onde:** [`rules_engine.py#L495-L539`](../../motor_xai/engine/rules_engine.py#L495-L539) e [`thresholds.yaml#L158-L215`](../../motor_xai/config/thresholds.yaml#L158-L215).
- **Problema observado:** O motor detecta o pipeline upstream procurando os prefixos `f"{patch_id}_C"` / `f"{patch_id}_ORPHAN_N"` em `instance_id` ou checando se todas as áreas são números inteiros $\ge 150$. Além disso:
  1. Mesmo quando `microns_per_pixel` é fornecido (`0,228`), o motor converte limiares usando uma constante interna fixa `cric_mpp = 0,228` (`line 538`).
  2. Os limiares normativos padrão (`squamous_isolated`: `Slide Acc = 29,25%`, `HSIL Sens = 21,44%`, `CEC Rec = 0,00%`) divergem drasticamente dos limiares `upstream_pipeline_pixel_calibration` (`Slide Acc = 72,50%`, `HSIL Sens = 69,27%`).
- **Sugestão de correção:** Substituir a detecção heurística por `instance_id`/paridade inteira por um campo explícito de schema (`measurement_unit: "um2" | "px2"` + `rule_profile`), e consolidar a diferença entre os limiares normativos de N/C (`0,50`) e o comportamento real em citologia segmentada sem depender de `cric_mpp = 0,228` hardcoded.

### Reclamação #4 (Média) — Sobrescrita de `cellular_maturity` e fragilidade da detecção de Atrofia por substring
- **Onde:** [`rules_engine.py#L135-L171`](../../motor_xai/engine/rules_engine.py#L135-L171), [`L775-L800`](../../motor_xai/engine/rules_engine.py#L775-L800) e [`L2162-L2236`](../../motor_xai/engine/rules_engine.py#L2162-L2236).
- **Problema observado:** O `motor_xai` reescreve `cellular_maturity` em **2.783 / 3.224 células** com base em `rel_ac < 7,0 -> "basal/parabasal"`, e `_is_slide_atrophic` usa busca por substring `"parabasal"`/`"basal"` em `cell_type_annotation` (`>= 5` células e `>= 50%`) para bloquear confirmação populacional de `HSIL`. Na citologia real do CRIC, células `ASC-US` e `LSIL` grandes podem apresentar `N/C` ~0,12–0,20 com núcleos de 90–125 µm².
- **Sugestão de correção:** Não usar substring livre para inferir atrofia sem validar simultaneamente tamanho nuclear normal/pequeno (`A_n <= 1,45 * A_ref`) ou baixa atividade proliferativa, nem sobrescrever `cellular_maturity` pré-classificada sem preservação de metadados. Na nossa Fase 2 (`extract.py:to_json`), adicionamos guarda estrita `an <= 1,45 * a_ref` antes de emitir `"parabasal"`, zerando falsos bloqueios de HSIL por atrofia (`0/400` bloqueios falsos; apenas 1 lâmina `ASC-US` genuinamente rica em parabasais pequenas sinalizada).

### Reclamação #5 (Média) — Direção de `ratio_entropy_normalized` (`E_rel >= 1,08 / 1,20`) inversa ao observado em HSIL no CRIC
- **Onde:** [`rules_engine.py#L1286`](../../motor_xai/engine/rules_engine.py#L1286) e [`thresholds.yaml#L212-L230`](../../motor_xai/config/thresholds.yaml#L212-L230).
- **Problema observado:** O motor exige `E_rel >= 1,08` (LSIL) / `1,20` (HSIL) assumindo que hipercromasia eleva a entropia de Shannon. Na prática, no CRIC, núcleos de alto grau muito escuros comprimem as intensidades em poucas caixas escuras do histograma de transmitância, reduzindo `chromatin_entropy` em relação a núcleos intermediários abertos (`AUC(E_rel HG vs NILM) = 0,3477 < 0,50`, ex.: célula HSIL em `de81ced6` com `E_rel = 0,806` apesar de `H_rel = 1,595`).
- **Sugestão de correção:** Usar `cv_od` / `chromatin_relative_heterogeneity` (heterogeneidade relativa baseada em `OD` e não em níveis brutos de transmitância escura) para detectar cromatina grosseira, ou reavaliar a direção/peso de `E_rel` nas regras de Estágio 2.

### Reclamação #6 (Baixa / Operacional) — Sensibilidade baixa a `CEC` isolado e falta de ingestão de `qc_flags` de calibração
- **Onde:** [`rules_engine.py#L1421-L1517`](../../motor_xai/engine/rules_engine.py#L1421-L1517) e `AuditLog` (`Stage 0`).
- **Problema observado:** Mesmo com *ground truth* perfeito de polígonos do CRIC, `CEC Recall` no Estágio 3 ficou em **`40,00%`** (`S0`) e **`38,67%–41,33%`** (`W1b`) nos patches individuais, e **`0/8` folds de CEC** nos Pseudo-WSIs sob `Motor As-Is` (contra **`5/8`** quando preservada a escala WSI com limiares normativos). Além disso, alertas críticos como `no_mpp_scale_uncalibrated`, `low_background` ou `mpp0_superficial_mismatch_rejected` não possuem campo dedicado de auditoria em `SlideInputData`/`AuditLog`.

---

## 7. Como Reproduzir

```powershell
$env:PYTHONIOENCODING="utf-8"

# 1. Testes unitários do módulo de calibração, extração e motor_xai
python tests/test_calibration.py
python tests/test_synthetic_extract.py
python motor_xai/tests/test_rules_engine.py

# 2. Benchmark completo integrado (400 imagens CRIC + 10 Pseudo-WSIs + S3 + Cross-Lab)
python -u scripts/avaliar_novo_motor_xai.py --n-images 400
# (use --recompute para regenerar _json_cache_400.pkl do zero)
```
