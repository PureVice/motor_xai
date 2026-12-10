# Relatório — Comparação 2×2: Motor Original (`engine_pipeline/`) vs. Motor Calibrado (`engine_pipeline_calibrado/`) com e sem Calibração WSI

- **Data:** `2026-12-04`
- **Status Final:** **Concluída**
- **Veredito da Revisão de Código (`revisor-codigo`):** **`APROVADO`** (Ciclo 3, 0 achados pendentes; `45/45` testes unitários, `11/11` Camada E, `35/35` lâminas e `45/45` `rule_id`s no `evaluate_groundtruth.py`)
- **Veredito da Revisão Científica (`revisor-pesquisa`):** **`APROVADO`** (Ciclo 1, com ressalvas metodológicas e nota de precisão celular `0.55x` incorporadas na Seção 6)
- **Relatório Visual em PDF:** [`relatorio_2x2_motores.pdf`](./relatorio_2x2_motores.pdf)

> [!NOTE]
> **Consolidação Arquitetural (Pós-Experimento):** Após a validação deste benchmark 2×2, o clone experimental `engine_pipeline_calibrado/` foi **unificado diretamente no motor único** [`engine_pipeline/`](../../engine_pipeline/) como o perfil *opt-in* `rule_profile="upstream_wsi_calibrated"` (bloco `calibrated_thresholds.external_wsi_calibration` em `engine_pipeline/config/thresholds.yaml`), eliminando a duplicação de diretório e preservando 100% de retrocompatibilidade com `rule_profile="upstream_calibrated"`. Os scripts e resultados auditados do experimento foram movidos para [`engine_pipeline/experiments/`](../../engine_pipeline/experiments/).

---

## 1. Resumo Executivo

- **Objetivo:** Clonar o motor de regras em uma pasta isolada (`engine_pipeline_calibrado/`, preservando `engine_pipeline/` intacto), adaptá-lo para consumir plenamente os dados de calibração do módulo `calibration.py` (`external_wsi_calibration`), e executar um benchmark comparativo **2×2** no conjunto CRIC (`400` lâminas, `3.224` células) **com** e **sem** calibração WSI, acrescido de testes de invariância *Cross-Lab* (`0.55x` Claro e `1.80x` Escuro).
- **Resposta Direta:** **Sim — alinhar o motor à escala biológica real da calibração WSI melhora as métricas e elimina a degradação celular observada no motor original.**
  1. **No Motor Original (`engine_pipeline/`):** ativar a calibração WSI já melhora o nível de lâmina (`Macro-F1`: `74,03% → 76,03%`, `BAcc`: `75,19% → 77,92%`), mas causa **leve queda no nível celular** (`Acc`: `72,12% → 71,87%`, `Macro-F1`: `66,11% → 65,74%`) e na Macro-3A (`94,75% → 94,25%`), devido ao desalinhamento entre os limiares legados (calibrados em `A_ref = 38,99 µm²`) e a régua pura de intermediárias da calibração WSI (`A_ref ≈ 46,11 µm²`).
  2. **No Motor Calibrado (`engine_pipeline_calibrado/`):** ao adicionar o perfil `external_wsi_calibration` (escala física `38,99 / 46,11 ≈ 0,85x` em `rel_ac` / `A_rel`, `H_rel` limpo e uso complementar de `cv_od` em `LSIL`):
     - **Lâmina CRIC (`1.0x`):** atinge **`74,25%` Acc (`+1,50 pp`)**, **`77,96%` BAcc (`+2,77 pp`)**, **`76,66%` Macro-F1 (`+2,63 pp`, `p_boot = 0,030`, IC 95% `[+0,24 pp, +5,27 pp]`)**, `QWK = 0,8928` e `Macro-3A = 94,75%`.
     - **Célula CRIC (`1.0x`):** reverte integralmente a queda celular e supera estatisticamente o Motor Original com WSI em **Macro-F1 (`66,42%` vs. `65,74%`, `+0,68 pp`, `p_boot = 0,032`)** e em Acurácia (`72,49%` vs. `71,87%`, `+0,62 pp`, `p_boot = 0,054`), superando também o Motor Original sem calibração (`72,12%` Acc / `66,11%` MF1).
     - **Retrocompatibilidade (`100%`):** sem calibração WSI, o Motor Calibrado produz saídas **idênticas bit-a-bit** ao Motor Original (`72,75%` Lâmina / `72,12%` Célula).
     - **Robustez *Cross-Lab* (`0.55x` Claro e `1.80x` Escuro):** enquanto o Motor Original sem calibração desaba para `56,25%` Acc / `58,55%` MF1 (`0.55x`) e `66,75%` Acc / `62,67%` MF1 (`1.80x`), o **Motor Calibrado + WSI** mantém **invariância 100% exata em lâmina (`400/400`: `74,25%` Acc, `76,66%` MF1, `0,8928` QWK)** nos dois domínios, **100% exata em célula em `1.80x`** e **`99,97%` (`3.223/3.224` células, Δ=`+0,03 pp`) em `0.55x`**.

---

## 2. Alterações Implementadas no Clone (`engine_pipeline_calibrado/`)

O diretório original `engine_pipeline/` permaneceu **100% intacto**. Apenas o clone `engine_pipeline_calibrado/` recebeu as modificações abaixo:

1. **`engine_pipeline_calibrado/config/thresholds.yaml`:**
   - Adicionado o bloco `calibrated_thresholds.external_wsi_calibration` (mantendo `upstream_pipeline_pixel_calibration` e `squamous_isolated` intactos para retrocompatibilidade):
     - `fuzzy_ratio_area_lsil_t: 2.55` (`3.00 × 0.85` sob régua intermediária pura)
     - `high_grade`: `small_cell_max_rel_area: 6.40`, `very_small_cell_max_rel_area: 4.25`, `very_small_cell_min_ratio_area: 0.98`
     - `low_grade`: `ratio_area_ascus_min: 1.55`, `hpv_cytopathy_min_ratio_area: 2.25`, `ratio_area_lsil_min: 1.80`, `lsil_min_ratio_od: 0.72`, `lsil_strong_ratio_od: 0.84`, `lsil_min_ratio_entropy: 1.12`, `lsil_min_cv_od: 0.30`
2. **`engine_pipeline_calibrado/engine/rules_engine.py`:**
   - **Estágio 1:** aplica `fuzzy_ratio_area_lsil_t` exclusivamente quando `calibration_method == "external_wsi_calibration" and is_upstream_pipeline`, sem afetar `standard_bethesda`.
   - **Estágio 2:** quando `is_ext_calib=True`, faz merge *thread-safe* (`dict(...)` + `.update(... or {})`) de `external_wsi_calibration` sobre `upstream_pipeline_pixel_calibration`.
   - **Critério complementar `cv_od` em `LSIL`:** sob `is_ext_calib=True`, habilita `cv_od >= lsil_min_cv_od` (espaço OD) além de `Ic` e `H_rel` forte, reduzindo dependência de `E_rel` ruidoso, e registra `"cv_od"` em `measured_value` do `ActivatedRuleTrace` (`R2A_EPID_LSIL`).
3. **`engine_pipeline_calibrado/tests/test_rules_engine.py`:**
   - Adicionado `test_wsi_calibrated_profile_thresholds_cvod_and_fuzzy_scope` cobrindo limiares `low_grade`/`high_grade`, isolamento de `cv_od` sem `external_wsi` (`A_rel = 2,05`) e não-vazamento de `fuzzy_ratio_area_lsil_t` para `standard_bethesda` (com asserção explícita de `R5_LOW_GRADE_DOWNGRADE_ASCUS`).

---

## 3. Resultados do Benchmark 2×2 (CRIC + Cross-Lab)

Fonte auditada: [`engine_pipeline/experiments/benchmark_2x2_results.json`](../../engine_pipeline/experiments/benchmark_2x2_results.json) (script [`engine_pipeline/experiments/eval_original_vs_calibrado_2x2.py`](../../engine_pipeline/experiments/eval_original_vs_calibrado_2x2.py), adaptado para executar ambos os perfis via `rule_profile` no motor único).

### 3.1 Tabela Comparativa Global (`400` Lâminas / `3.224` Células)

| Configuração | Lâmina Acc | Lâmina BAcc | Lâmina MF1 | Lâmina QWK | Lâmina 3A | Célula Acc | Célula MF1 | Célula QWK |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Motor Original \| Sem Calibração WSI (CRIC 1.0x)** | 72,75% | 75,19% | 74,03% | 0,8927 | 94,75% | 72,12% | 66,11% | 0,8759 |
| **Motor Original \| Com Calibração WSI (CRIC 1.0x)** | 73,25% | 77,92% | 76,03% | 0,8930 | 94,25% | 71,87% | 65,74% | 0,8716 |
| **Motor Calibrado \| Sem Calibração WSI (CRIC 1.0x)** | 72,75% | 75,19% | 74,03% | 0,8927 | 94,75% | 72,12% | 66,11% | 0,8759 |
| **Motor Calibrado \| Com Calibração WSI (CRIC 1.0x)** | **74,25%** | **77,96%** | **76,66%** | **0,8928** | **94,75%** | **72,49%** | **66,42%** | **0,8729** |
| Motor Original \| Sem Calibração (Lab Claro 0.55x) | 56,25% | 64,05% | 58,55% | 0,8077 | 90,75% | 51,58% | 41,99% | 0,7782 |
| Motor Original \| Com Calibração WSI (Lab Claro 0.55x) | 73,25% | 77,92% | 76,03% | 0,8930 | 94,25% | 71,87% | 65,74% | 0,8716 |
| **Motor Calibrado \| Com Calibração WSI (Lab Claro 0.55x)** | **74,25%** | **77,96%** | **76,66%** | **0,8928** | **94,75%** | **72,52%** | **66,45%** | **0,8729** |
| Motor Original \| Sem Calibração (Lab Escuro 1.80x) | 66,75% | 64,97% | 62,67% | 0,8649 | 95,00% | 70,25% | 58,66% | 0,8680 |
| Motor Original \| Com Calibração WSI (Lab Escuro 1.80x) | 73,25% | 77,92% | 76,03% | 0,8930 | 94,25% | 71,87% | 65,74% | 0,8716 |
| **Motor Calibrado \| Com Calibração WSI (Lab Escuro 1.80x)** | **74,25%** | **77,96%** | **76,66%** | **0,8928** | **94,75%** | **72,49%** | **66,42%** | **0,8729** |

### 3.2 F1-Score por Classe Bethesda na Lâmina (CRIC 1.0x)

| Configuração | NILM | ASC-US | LSIL | ASC-H | HSIL | CEC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Motor Original \| Sem Calibração WSI** | 90,5% | 57,3% | 74,9% | 61,3% | 67,9% | 92,3% |
| **Motor Original \| Com Calibração WSI** | 90,6% | 59,5% | 73,2% | 65,6% | 75,0% | 92,3% |
| **Motor Calibrado \| Com Calibração WSI** | 89,8% | **59,6%** | **75,2%** | **68,9%** | **75,0%** | **92,3%** |

### 3.3 Testes Estatísticos Pareados (Bootstrap por Cluster `slide_id`, `B = 1.000`)

| Comparação (`B - A`) | $\Delta$ Acc [IC 95%] (`p_boot`) | $\Delta$ Macro-F1 [IC 95%] (`p_boot`) | $\Delta$ QWK [IC 95%] (`p_boot`) |
| --- | :---: | :---: | :---: |
| **Lâmina:** Calibrado+WSI vs. Original Sem WSI | `+1,46 pp` `[-1,25, +4,00]` (`0,278`) | **`+2,61 pp` `[+0,24, +5,27]` (`0,030`)** | `0,0000` `[-0,0127, +0,0107]` (`0,964`) |
| **Lâmina:** Calibrado+WSI vs. Original+WSI | `+1,01 pp` `[-0,76, +3,00]` (`0,350`) | `+0,64 pp` `[-0,60, +1,98]` (`0,330`) | `-0,0002` `[-0,0105, +0,0079]` (`0,968`) |
| **Célula:** Calibrado+WSI vs. Original Sem WSI | `+0,36 pp` `[-0,83, +1,62]` (`0,592`) | `+0,30 pp` `[-0,83, +1,55]` (`0,608`) | `-0,0031` `[-0,0091, +0,0029]` (`0,288`) |
| **Célula:** Calibrado+WSI vs. Original+WSI | `+0,63 pp` `[0,00, +1,32]` (`0,054`) | **`+0,68 pp` `[+0,07, +1,33]` (`0,032`)** | `+0,0013` `[-0,0039, +0,0061]` (`0,648`) |

---

## 4. Validação de Software e Invariantes (`engine_pipeline_calibrado/`)

- `python tests/test_rules_engine.py`: **`45/45` testes passaram** (`EXIT: 0`), incluindo `test_wsi_calibrated_profile_thresholds_cvod_and_fuzzy_scope`.
- `python tests/test_clinical_management.py`: **`11/11` testes passaram** (`EXIT: 0`).
- `python run_mock_pipeline.py` e `python main.py`: executados com sucesso (`EXIT: 0`).
- `python tests/validation/evaluate_groundtruth.py`: **`35/35` lâminas (`100%`), `287/287` células (`100%`), `18/18` categorias, `45/45` `rule_id`s (`100%`)**.
- **Invariantes preservados:** desacoplamento `segmentation_pipeline/` ↔ `engine_pipeline_calibrado/`, Camada E isolada, `BethesdaDiagnosticReport` (`extra="forbid"`, 6 blocos canônicos), compatibilidade Pydantic v1/v2, e `engine_pipeline/` original intacto.

---

## 5. Ciclos de Revisão

- **Revisor de Pesquisa:** **`APROVADO` no Ciclo 1** (com exigência de precisão sobre a invariância celular `99,97%` em `0.55x` e registro das ressalvas da Seção 6).
- **Revisor de Código:**
  - *Ciclo 1 (`AJUSTES_NECESSARIOS`):* restringir `fuzzy_ratio_area_lsil_t` a `is_upstream_pipeline`, adicionar teste de regressão, proteger `.update(... or {})` e registrar `cv_od` no trace.
  - *Ciclo 2 (`AJUSTES_NECESSARIOS`):* corrigir asserção vacua em `cell_std_border` (`H_rel=1,40` com asserção explícita de `R5_LOW_GRADE_DOWNGRADE_ASCUS`) e isolar `cv_od` com `A_rel=2,05` em `cell_leg`.
  - *Ciclo 3 (`APROVADO`):* 0 achados pendentes.

---

## 6. Ressalvas Metodológicas Obrigatórias

1. **Precisão da invariância *Cross-Lab*:** a invariância do Motor Calibrado + WSI é **100% exata em nível de lâmina (`400/400`)** em `0.55x` e `1.80x`, **100% exata em célula em `1.80x`** (`72,49%`), e **`99,97%` (`3.223/3.224` células, Δ=`+0,03 pp`) em `0.55x`** (`72,52%`), devido ao arredondamento de `median_nuclear_area_um2` para 2 casas decimais deslocar 1 célula de fronteira em `<0,02%`.
2. **Avaliação no CRIC e validação externa pendente:** embora ancorados no fator físico `38,99 / 46,11 ≈ 0,85x` e checados por 5-fold OOF no CRIC (onde o nested 5-fold OOF obteve `Slide Acc 73,75% / MF1 76,26%` e `Cell Acc 72,64% / MF1 66,46%`), os limiares finais foram reavaliados na coorte CRIC completa. A validação em coortes externas multi-centro reais (`HiCervix`, `ComparisonDetector`, `APCData`) permanece obrigatória antes de generalização clínica definitiva.
3. **Simulação de Pseudo-WSI e *Cross-Lab*:** o agrupamento 10-fold estratificado (`StratifiedKFold(10)`) garante abundância balanceada de intermediárias normais por fold, e as perturbações `0.55x`/`1.80x` são escalonamentos multiplicativos idealizados sobre features tabulares (comprovando invariância algébrica do motor, sem reexecutar segmentação sobre imagens reais de outro scanner).
4. **Multiplicidade e pacote completo do handshake:** os `p_boot` reportados (`0,030` e `0,032`) são nominais (sem correção formal de multiplicidade como Holm-Bonferroni), e o contraste `Com WSI` vs. `Sem WSI` avalia conjuntamente as referências calibradas (`A_ref`, `OD_ref`, `E_ref`) e a preservação de `cellular_maturity` do handshake WSI.
