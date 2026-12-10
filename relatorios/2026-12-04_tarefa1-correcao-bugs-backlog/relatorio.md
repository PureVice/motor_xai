# Relatório da Tarefa 1 — Correção de Bugs Documentados no Backlog (`P0.1–P0.4` e `P1.1–P1.5`)

- **Data:** `2026-12-04`
- **Projeto:** `motor_xai` (`segmentation_pipeline/` e `engine_pipeline/`)
- **Status Final:** **Concluída**

---

## 1. Resumo Executivo

- **Objetivo:** Corrigir os bugs críticos (`P0.1–P0.4`) e ajustes prioritários de engenharia e avaliação (`P1.1–P1.5`) previamente documentados em `BACKLOG_TECNICO_AGENTE.md`, preservando integralmente os invariantes arquiteturais do projeto `motor_xai`.
- **Status Final:** **Concluída**.
- **Resultado Geral:** Todas as 9 frentes de correção (`P0.1–P0.4` e `P1.1–P1.5`) foram implementadas em 3 fatias paralelas disjuntas, receberam veredito `APROVADO` dos respectivos Revisores de Código e obtiveram veredito `TESTES_PASSARAM` na validação final unificada conduzida pelo Testador (`fc9348bd`), sem reprovações técnicas ou regressões. O único ponto não executado sobre dados brutos refere-se à suíte `test_scientific_validation_cric.py`, corretamente marcada como `SKIPPED` por ausência da base CRIC bruta no repositório local.

---

## 2. Plano e Subtarefas

Para evitar conflitos de edição e acelerar a entrega mantendo isolamento de escopo, o Orquestrador dividiu a Tarefa 1 em **3 fatias disjuntas** executadas em paralelo por três instâncias de `squad-desenvolvedor`, seguidas por revisões independentes (`squad-revisor-codigo`) e uma bateria de validação unificada (`squad-testador`):

| Fatia | Escopo (`BACKLOG_TECNICO_AGENTE.md`) | Arquivos / Módulos Principais | Desenvolvedor | Revisor de Código |
| --- | --- | --- | --- | --- |
| **Fatia 1A** | `P0.2`, `P0.3`, `P0.4`, `P1.4`, `P1.5` | `engine_pipeline/schemas/models.py`, `segmentation_pipeline/extract.py`, `engine_pipeline/engine/rules_engine.py`, `engine_pipeline/mappings/inca_mapping.py`, `engine_pipeline/config/thresholds.yaml`, exports e testes correspondentes | `e9972cbf` → retomada limpa em `609892c0` | `782bfde3` (`APROVADO`) |
| **Fatia 1B** | `P0.1`, `P1.1` | `engine_pipeline/guidelines/clinical_management.py`, `engine_pipeline/tests/test_clinical_management.py`, `engine_pipeline/web_gui/app.js`, `engine_pipeline/web_gui/index.html` | `8e36c2dd` | `bc952d58` (`APROVADO`) |
| **Fatia 1C** | `P1.2`, `P1.3` | `generate_and_run_notebook.py`, `cric_evaluation_notebook.ipynb`, `evaluate_cric_csv_benchmark.py`, `test_scientific_validation_cric.py`, `validation/evaluate_groundtruth.py`, `validation/generate_stratified_mock_dataset.py` | `c48df17b` | `f5183615` (`APROVADO`) |

**Fluxo executado:**
`3× squad-desenvolvedor` (em paralelo, arquivos disjuntos) → `3× squad-revisor-codigo` (`APROVADO` nas 3 fatias) → `squad-testador` (`fc9348bd`, Validação Final Unificada: `TESTES_PASSARAM`) → `squad-redator` (emissão deste relatório).

---

## 3. Frente Científica

**Não aplicável.** A Tarefa 1 constituiu uma demanda puramente de engenharia voltada à resolução de bugs e inconsistências já especificadas e documentadas em `BACKLOG_TECNICO_AGENTE.md`, não introduzindo novos critérios clínicos ou hipóteses científicas não validadas.

---

## 4. Frente de Engenharia

### 4.1 Fatia 1A — Núcleo do Motor, Contratos, Handshake WSI e Ajustes Normativos

- **Desenvolvedor:** `609892c0` (retomada após `e9972cbf`)
- **Revisor de Código:** `782bfde3` — **Veredito:** `APROVADO` (0 apontamentos críticos ou moderados)

#### Itens implementados

1. **`P0.2` — Handshake WSI e Invariância Cross-Lab:**
   - `engine_pipeline/schemas/models.py`: adicionados 8 campos opcionais em `SlideInputData` e o campo `qc_flags` em `InternalCalibrationSummary`, mantendo retrocompatibilidade para payloads legados (`calibrate=False` e ausência dos campos novos).
   - `segmentation_pipeline/extract.py`: implementação de `_build_calibration_handshake_fields`, emissão dos campos de handshake em `Patch.to_json()` e `patches_to_json()`, além da validação contratual em `validate_slide_input_payload()`.
   - `engine_pipeline/engine/rules_engine.py`:
     - QC flags anexadas a `R_STAGE0_MORPHOMETRY_INGESTION` / `R_STAGE1_CALIBRATION` sem criar `rule_id` órfão (preservando a cobertura ontológica);
     - `_resolve_scale_and_profile()` atualizado para priorizar `measurement_unit` / `rule_profile` e `microns_per_pixel` real;
     - Preservação de `a_ref`, `od_ref` e `e_ref` sem shrinkage quando `calibration_source == "external_wsi"`, bem como preservação de `cellular_maturity` válida.
   - **Testes:** `test_p02_external_wsi_handshake_and_cross_lab_invariance` (cobrindo fatores `0.55x`, `1.0x` e `1.80x`) e `segmentation_pipeline/tests/test_calibration.py` (blocos 3 e 7).

2. **`P0.3` — Ramo 2B (HCG Escamoso vs. Glandular):**
   - `engine_pipeline/engine/rules_engine.py`: introdução de `has_positive_glandular_architecture`, remoção de `has_hcg` isolado do gate glandular, e exigência de arquitetura glandular positiva para `AIS`.
   - `segmentation_pipeline/extract.py`: refinamento da detecção de paliçamento nuclear via `has_palisading = bool(len(idx) >= 3 and elong >= 1.50 and cluster_coherence >= 0.65)`.
   - **Teste:** `test_p03_squamous_hcg_does_not_trigger_agc_or_ais` (HCG escamoso do CRIC resulta em `glandular_findings == []`, preservando a detecção de `13/13` clusters glandulares verdadeiros).

3. **`P0.4` — Nota INCA para Células Endometriais em Pacientes $\ge 45$ anos:**
   - `engine_pipeline/mappings/inca_mapping.py`: atualização de `format_endometrial_cell_note_inca(patient_age, is_benign=True)` para distinguir o contexto benigno do atípico sem gerar contradição diagnóstica.
   - `engine_pipeline/engine/rules_engine.py`: Estágio 6 atualizado para repassar explicitamente o parâmetro `is_benign`.
   - **Teste:** `test_p04_endometrial_atypical_inca_note_no_contradiction`.

4. **`P1.4` — Imutabilidade de Entrada e Thread-Safety:**
   - `engine_pipeline/engine/rules_engine.py`: aplicação de deep copy (`model_copy(deep=True)` / `copy(deep=True)`) em `evaluate_slide()` e remoção total de atributos mutáveis de instância `self._last_*`.
   - **Testes:** `test_p14_evaluate_slide_does_not_mutate_input` e `test_p14_thread_pool_concurrent_determinism` (validação concorrente com `ThreadPoolExecutor(max_workers=8)`).

5. **`P1.5` — Ajustes Finos e Alinhamento Normativo:**
   - Regra R4 corrigida para `elif active_lineages_count >= 2:`;
   - Limiar `min_mu_area_lsil_without_cytopathy` passado a ser lido de `engine_pipeline/config/thresholds.yaml`;
   - Fronteira `N/C = 0.50` unificada;
   - `_is_slide_atrophic` atualizado para rejeitar `ratio_area_normalized > 1.45`;
   - Inclusão de `cv_od` opcional em `CellInstance` (`models.py`) e emissão correspondente em `segmentation_pipeline/extract.py`;
   - Registro de notas empíricas sobre `E_rel` (`AUC = 0.348`);
   - Atualização de exports em `__init__.py` (`SpecimenPreparation`, `OtherMalignantBethesdaCategory`, `format_endometrial_cell_note_inca`);
   - Documentação das chaves em `engine_pipeline/config/thresholds.yaml` e regeneração de `output/laudo_canonico_output.json`.
   - **Teste:** `test_p15_normative_refinements_r4_nc_atrophy_cvod_and_exports`.

- **Sugestão opcional registrada pelo Revisor (`782bfde3`):** simplificação futura de subcondição redundante em `engine_pipeline/engine/rules_engine.py:2064-2072`.

---

### 4.2 Fatia 1B — Camada E (`clinical_management.py`) e Interface Web (`web_gui`)

- **Desenvolvedor:** `8e36c2dd`
- **Revisor de Código:** `bc952d58` — **Veredito:** `APROVADO` (0 apontamentos críticos ou moderados)

#### Itens implementados

1. **`P0.1` — Camada E (`engine_pipeline/guidelines/clinical_management.py`):**
   - Tratamento prioritário de `AdequacyStatus.REJECTED` antes das categorias que demandam conduta imediata;
   - Cobertura parametrizada de todas as `18` categorias Bethesda canônicas e variantes, respeitando a precedência clínica `URGENT > HIGH_RISK > GLANDULAR > LSIL > ASC_US > NILM`;
   - Incorporação explícita de `previous_abnormal_history` e `patient_age` na definição de conduta;
   - Fail-safe explícito com `ValueError` para entradas não reconhecidas, impedindo queda silenciosa para `NILM`;
   - Criação da suíte standalone `engine_pipeline/tests/test_clinical_management.py` (`11` testes `unittest`, incluindo checagem via AST de desacoplamento entre a Camada E e `rules_engine.py` / `gui_server.py`).

2. **`P1.1` — Web GUI (`engine_pipeline/web_gui/app.js` e `index.html`):**
   - Tabela de células atualizada para exibir `ratio_area_normalized`, `Ic (D4)`, `ratio_od_normalized`, `ratio_entropy_normalized`, `isAtypical` e núcleos órfãos representados como `"—"`;
   - Tabela de clusters atualizada para consumir as chaves reais de `ClusterInstance`;
   - Timeline de raciocínio ajustada para os `7` estágios (`0..6`);
   - Exibição dinâmica de unidade (`px²` / `µm²`) e limiares de celularidade (`8.000` para Convencional / `5.000` para CML);
   - Proteção contra XSS via `escapeHtml` e renderização explícita de `other_malignant_findings` e `post_hysterectomy_glandular_finding`;
   - Badges e textos atualizados para `v2.2.0` e `LSIL + ASC-H`.

- **Sugestão opcional registrada pelo Revisor (`bc952d58`):** adicionar coerção explícita `Number(...)` em `engine_pipeline/web_gui/app.js:405,419`.

---

### 4.3 Fatia 1C — Notebook CRIC, Métricas QWK e Suítes de Benchmark

- **Desenvolvedor:** `c48df17b`
- **Revisor de Código:** `f5183615` — **Veredito:** `APROVADO` (0 apontamentos críticos ou moderados)

#### Itens implementados

1. **`P1.2` — Notebook CRIC e Cálculo de QWK Ordinal:**
   - `generate_and_run_notebook.py` e `cric_evaluation_notebook.ipynb`: correção do cálculo de Kappa Quadrático Ponderado utilizando `cohen_kappa_score(..., labels=CANONICAL_CLASSES, weights="quadratic")`, corrigindo o QWK de lâmina de `0.5638` para `0.8934` (`0.893354`) e o QWK de célula de `0.6039` para `0.8749` (`0.874891`);
   - Inclusão de fallback nativo com `json` para geração do notebook quando `nbformat` estiver ausente no ambiente;
   - Célula 13 atualizada para o Motor `v2.2.0`; arquivo `.ipynb` validado como JSON com `13` células.

2. **`P1.3` — Suítes de Benchmark e Validação Ground Truth:**
   - `evaluate_cric_csv_benchmark.py`: implementação de `is_glandular_category`, `normalize_squamous_category`, `separate_squamous_and_glandular`, e rastreamento explícito de `glandular_false_positives_count` e `glandular_false_positive_slides`;
   - `test_scientific_validation_cric.py`: ajuste para reportar explicitamente `SKIPPED: base CRIC ausente` quando não houver dados em `engine_pipeline/data/cric_morfometry/`, evitando falso positivo (`PASSOU` sobre 0 arquivos);
   - `validation/evaluate_groundtruth.py`: inclusão de `"Outras neoplasias malignas": 5` em `SLIDE_ORDINAL_SEVERITY` e atualização dos textos/contagens de referência para `35` lâminas, `287` células e `7` estratos;
   - `validation/generate_stratified_mock_dataset.py`: correção do import de `Tuple` em `typing`.

- **Sugestões opcionais registradas pelo Revisor (`f5183615`):**
  1. Manter os nomes legados `*_30_*.json` por retrocompatibilidade;
  2. Reaproveitar futuramente o helper `separate_squamous_and_glandular` na Célula 6 de `generate_and_run_notebook.py`.

---

## 5. Validação Final

A validação final unificada foi executada pelo agente Testador (`fc9348bd`) sobre o código integrado das três fatias, em ambiente Windows PowerShell 5.1 com Python `3.14.0`, obtendo o veredito **`TESTES_PASSARAM`**.

### 5.1 Comandos / Scripts Executados e Resultados Reais

| Alvo / Comando Executado | Exit Code | Resultado Observado |
| --- | --- | --- |
| `engine_pipeline/tests/test_rules_engine.py` | `0` | `44/44` testes passaram |
| `engine_pipeline/tests/test_clinical_management.py` | `0` | `11/11` testes passaram em `0.139s` |
| `engine_pipeline/run_mock_pipeline.py` | `0` | `MOCK_SLIDE_15` classificado como `['LSIL', 'ASC-H']`, `12` regras acionadas, JSON exportado |
| `engine_pipeline/main.py` | `0` | Caso 1 (`24` regras) e Caso 2 (`7` regras) executados com sucesso |
| `engine_pipeline/tests/validation/evaluate_groundtruth.py` | `0` | `287/287` células (`100%`, `QWK=1.0000`), `13/13` clusters (`100%`), `35/35` lâminas (`100%`), `18/18` categorias, `3/3` adequabilidades, `3/3` categorizações, `45/45` `rule_id`s (`100%`) |
| `engine_pipeline/tests/test_scientific_validation_cric.py` | `0` | `SKIPPED: base CRIC ausente (0 arquivos em engine_pipeline/data/cric_morfometry)` |
| `segmentation_pipeline/tests/test_synthetic_extract.py` | `0` | Todos os `4` blocos passaram |
| `segmentation_pipeline/tests/test_calibration.py` | `0` | Todos os `7` blocos passaram (incluindo Bloco 7 cobrindo `P0.2` e `P0.3`) |
| `node --check engine_pipeline/web_gui/app.js` | `0` | Sintaxe JavaScript válida sem erros |
| `gui_server.py` (validação HTTP E2E) | `0` | `GET /`, `GET /api/presets`, `POST /api/evaluate` (`mock_complete` e `MOCK_SLIDE_26.json`) retornaram HTTP `200`, com encerramento limpo do servidor |

### 5.2 Confirmação dos 5 Invariantes Arquiteturais

O Testador confirmou a integridade dos 5 invariantes arquiteturais após a integração final:
1. **Desacoplamento entre pipelines:** zero `import` obrigatório entre `segmentation_pipeline/` e `engine_pipeline/`;
2. **Desacoplamento da Camada E:** `clinical_management.py` isolado, não importado por `rules_engine.py` nem por `gui_server.py`;
3. **Retrocompatibilidade e contrato canônico:** `BethesdaDiagnosticReport` mantém `extra="forbid"`, os `6` blocos canônicos intactos e compatibilidade com payloads legados (`calibrate=False`);
4. **Cobertura ontológica:** `45/45` (`100%`) dos `rule_id`s em `rules_engine.py` cobertos por `evaluate_groundtruth.py`;
5. **Compatibilidade Pydantic v1/v2:** preservada via flag `PYDANTIC_V2` em `engine_pipeline/schemas/models.py`.

---

## 6. Ciclos de Reprovação e Como Foram Resolvidos

- **Reprovações de código ou de testes:** **Nenhuma.** Todas as 3 fatias (1A, 1B e 1C) receberam `APROVADO` na primeira revisão técnica após conclusão e a validação unificada concluiu com `TESTES_PASSARAM`.
- **Ocorrências operacionais (provisionamento/cota):**
  - Na onda inicial, os agentes declarados diretamente no plugin (entre eles `d0fec5da` para Fatia 1A, `4f3d70a7` para Fatia 1B e `5de94fc9` para Fatia 1C) foram carregados sem ferramentas de escrita/execução (`write_file`/`edit_file`/`run_command`), levando à substituição por perfis espelhos operacionais com ferramentas habilitadas (`squad-desenvolvedor`, `squad-revisor-codigo`, `squad-testador`, `squad-redator`).
  - Posteriormente, interrupções operacionais de sessão/cota exigiram retomada limpa da **Fatia 1A** na sessão `609892c0` (após `e9972cbf`) e da **Revisão de Código da Fatia 1C** na sessão `f5183615`, ambas concluídas integralmente com verificação completa dos arquivos e testes.

---

## 7. Pendências, Riscos e Próximos Passos

1. **Itens remanescentes no `BACKLOG_TECNICO_AGENTE.md`:** Os itens de documentação e evolução científica **`P2.1`, `P2.2`, `P2.3` e `P2.4`** permanecem abertos no backlog e não faziam parte do escopo da Tarefa 1.
2. **Validação com a base CRIC bruta (`engine_pipeline/data/cric_morfometry/`):** Como o diretório da base bruta encontra-se ausente no ambiente atual (0 arquivos), `test_scientific_validation_cric.py` permaneceu em estado `SKIPPED`. Recomenda-se executá-lo assim que a base completa estiver montada no ambiente alvo.
3. **Sugestões opcionais dos Revisores de Código (melhoria contínua sem caráter bloqueante):**
   - Avaliar simplificação futura da subcondição redundante em `engine_pipeline/engine/rules_engine.py:2064-2072` (Fatia 1A);
   - Avaliar coerção explícita `Number(...)` em `engine_pipeline/web_gui/app.js:405,419` (Fatia 1B);
   - Avaliar reutilização do helper `separate_squamous_and_glandular` na Célula 6 de `generate_and_run_notebook.py` e manter atenção aos nomes legados `*_30_*.json` preservados por retrocompatibilidade (Fatia 1C).

---

## 8. Referências aos Logs

- Log consolidado de orquestração: `.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md`
