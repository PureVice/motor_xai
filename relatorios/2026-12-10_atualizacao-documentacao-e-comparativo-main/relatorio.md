# Relatório Consolidado — Atualização da Documentação e Comparativo `Gabriel` vs. `origin/main` (GitHub)

- **Data:** `2026-12-10`
- **Projeto:** `motor_xai`
- **Repositório remoto:** `https://github.com/PureVice/motor_xai.git`
- **Branch local analisada:** `Gabriel` (`origin/Gabriel` no commit `21311d8` + working tree documental de `2026-12-10` + 7 caminhos *untracked*)
- **Branch remota comparada:** `origin/main` (commit `73827a6`)
- **Ancestral comum (`merge-base`):** `7a7bfce` (`refactor: split repository into independent engine_pipeline and segmentation_pipeline`, mesma revisão da branch local `main`)
- **Status Final:** **Concluída**

---

## 1. Resumo Executivo

Este relatório consolida duas entregas realizadas em `2026-12-10` pela equipe `motor-xai-squad`:

1. **Atualização completa da documentação do repositório** (Frente de Engenharia dividida em três fatias paralelas disjuntas: **Doc-A**, **Doc-B** e **Doc-C**), alinhando os READMEs, o backlog técnico, os guias e a referência de API de `segmentation_pipeline/` e o artigo LaTeX/BibTeX de `engine_pipeline/docs/latex/` ao estado real do código (`P0.1`–`P1.5` e `P2.1`–`P2.3`).
   - Todas as 3 fatias receberam veredito **`APROVADO`** dos revisores de código (`0` apontamentos críticos e `0` moderados na aprovação final; Doc-A passou por 2 ciclos após 1 apontamento moderado no Ciclo 1).
   - A validação final executada pelo `squad-testador` recebeu veredito **`TESTES_PASSARAM`**, com `44/44` testes do motor, `11/11` testes da conduta clínica, `35/35` lâminas (`45/45` `rule_id`s) no ground truth, `4/4` blocos em `test_synthetic_extract.py`, `7/7` blocos em `test_calibration.py` e **`5/5` invariantes arquiteturais conformes**. (`test_scientific_validation_cric.py` foi explicitamente marcado como **`SKIPPED`** por ausência de `engine_pipeline/data/cric_morfometry`.)
2. **Auditoria comparativa Git completa entre a branch `Gabriel` e a `origin/main` do GitHub**, revelando que ambas divergiram independentemente a partir de `7a7bfce`:
   - `Gabriel` (`21311d8` + working tree atual) concentra as correções críticas/prioritárias `P0.1`–`P1.5` (incluindo *thread-safety* sem `self._last_*` e contrato WSI canônico integrado ao `segmentation_pipeline/extract.py`), os estudos comparativos das Tarefas 1–5 e a atualização documental de `2026-12-10`.
   - `origin/main` (`73827a6`, `"new test fold added"`) avançou com a suíte de Validação Cruzada 5-Fold OOF sem *data leakage* na base CRIC, alteração de `cohort_anchor_weight_full` (`0.50 → 0.0`), `tadpole_bypass_irregularity_cell: 0.22` e uma implementação própria de calibração WSI externa (`PASSO 1B` / `external_wsi_preserved`) com nomenclatura distinta de campos em `SlideInputData` e ainda dependente de `self._last_*`.
   - Uma simulação de merge (`git merge-tree --write-tree --name-only origin/main HEAD`) identificou **3 conflitos textuais diretos** e **2 alertas semânticos silenciosos** (com destaque de alto risco em `rules_engine.py`, onde o auto-merge combinaria dois caminhos WSI concorrentes e reintroduziria estado mutável `self._last_*`).

---

## 2. Plano e Subtarefas

Como a demanda tratou exclusivamente de documentação baseada em código e relatórios já aprovados e de auditoria comparativa Git, a **Frente Científica** não foi aplicável. A **Frente de Engenharia** foi particionada em fatias disjuntas para execução paralela sem conflito de edição:

| Subtarefa | Escopo | Agente / Conversa | Veredito Final |
| --- | --- | --- | --- |
| **Fatia Doc-A** | `README.md` (raiz), `BACKLOG_TECNICO_AGENTE.md`, `engine_pipeline/README.md` | Dev `492ce172` → Rev `ffcb0b6a` | **`APROVADO`** (Ciclo 2) |
| **Fatia Doc-B (`P2.1` + `P2.2`)** | `engine_pipeline/docs/latex/referencias.bib`, `main.tex`, `README.md` | Dev `668f8a34` → Rev `192da175` | **`APROVADO`** (Ciclo 1) |
| **Fatia Doc-C (`P2.3` + Guias)** | `segmentation_pipeline/README.md`, `docs/referencia-api.md`, `docs/guia-de-uso.md`, `docs/arquitetura-e-funcionamento.md` | Dev `ce4992bd` → Rev `8549a523` | **`APROVADO`** (Ciclo 1) |
| **Validação Final** | Bateria completa de testes (`engine_pipeline` + `segmentation_pipeline`) e 5 invariantes arquiteturais | `squad-testador` (`12bae384`) | **`TESTES_PASSARAM`** |
| **Auditoria Git e Relatório** | Topologia `Gabriel` vs. `origin/main`, simulação de merge, *untracked* e consolidação em `relatorio.md` | Orquestrador + Redator | **Concluída** |

---

## 3. Comparativo Completo: Branch `Gabriel` vs. `origin/main` (GitHub)

### 3.1 Topologia Git e Resumo Numérico

- **Ancestral comum (`git merge-base origin/main HEAD`):** `7a7bfcea922335b5a94acf25fcfc12990655a49b` (`refactor: split repository into independent engine_pipeline and segmentation_pipeline`, idêntico à branch local `main`).
- **Branch `Gabriel` (`origin/Gabriel`):** commit `21311d8` (`atualizações`, autor `Gabrielpsr1`, `2026-12-04 03:17 -0300`), acrescido no working tree atual pelos **10 arquivos documentais** atualizados em `2026-12-10` (ainda não commitados) e por **7 caminhos locais *untracked* (`??`)**.
- **Branch `origin/main` (GitHub):** commit `73827a6` (`new test fold added`, autor `PureVice`, `2026-12-04 12:14 -0300`).

| Comparação Git | Arquivos Alterados | Inserções / Remoções | Observação |
| --- | :---: | :---: | --- |
| `7a7bfce..21311d8` (`Gabriel` commitada vs. base) | `31` | `+7.242 / -325` | Correções `P0.1`–`P1.5`, estudos Tarefas 1–5 e relatórios |
| Working tree atual em `Gabriel` (`2026-12-10`) | `10` | `+1.027 / -357` | Documentação `.md`/`.tex`/`.bib` (não commitada) |
| `7a7bfce..73827a6` (`origin/main` vs. base) | `15` | `+21.194 / -1.459` | Suíte CRIC 5-Fold CV OOF, `thresholds.yaml`, WSI `PASSO 1B` |
| Diff direto `origin/main..HEAD` (commits) | `41` | `+8.649 / -21.467` | "Remoções" aparentes correspondem aos arquivos adicionados só em `origin/main` |

---

### 3.2 Mudanças Exclusivas da Branch `Gabriel`

#### A. Correções Críticas e Prioritárias (`P0.1`–`P0.4` e `P1.1`–`P1.5`, commit `21311d8`)

- **`P0.1` — Segurança clínica da Camada E (`engine_pipeline/guidelines/clinical_management.py` + `tests/test_clinical_management.py`):**
  - Tratamento prioritário de `AdequacyStatus.REJECTED`.
  - Cobertura explícita de todas as **18 categorias Bethesda canônicas**.
  - Suporte a `previous_abnormal_history` e `patient_age`.
  - *Fail-safe* explícito via `ValueError` para entradas desconhecidas/inválidas (zero queda silenciosa para `NILM`).
  - Nova suíte com `11` testes `unittest`, incluindo checagem AST de desacoplamento da Camada E.
- **`P0.2` — Handshake WSI oficial e invariância Cross-Lab (`engine_pipeline/schemas/models.py`, `segmentation_pipeline/extract.py`, `engine_pipeline/engine/rules_engine.py`, `segmentation_pipeline/tests/test_calibration.py`):**
  - Adição de **8 campos opcionais** em `SlideInputData`: `measurement_unit`, `rule_profile`, `calibration_source`, `reference_a_um2`, `reference_od`, `reference_entropy`, `reference_cells_count` e `calibration_qc_flags`.
  - Adição de `qc_flags` em `InternalCalibrationSummary`.
  - Preservação das referências externas WSI sem *shrinkage* (`external_wsi_calibration`), uso real de `microns_per_pixel` e validação de invariância *Cross-Lab* sob fatores `0.55x`, `1.0x` e `1.80x`.
- **`P0.3` — Redução de falsos positivos glandulares (`AGC`/`AIS`) em HCG escamoso (`rules_engine.py`, `segmentation_pipeline/extract.py`):**
  - Exigência de `has_positive_glandular_architecture` no Ramo 2B.
  - Condicionamento de `has_palisading` a `len(idx) >= 3`, `elong >= 1.50` e `cluster_coherence >= 0.65`.
- **`P0.4` — Nota INCA para células endometriais (`engine_pipeline/mappings/inca_mapping.py`, `rules_engine.py`):**
  - Introdução de `format_endometrial_cell_note_inca(patient_age, is_benign=True)`, eliminando contradição em células endometriais atípicas ($\ge 45$ anos).
- **`P1.1` — Interface Web (`engine_pipeline/web_gui/app.js`, `index.html`):**
  - Correção das tabelas de células (`Ic (D4)`, núcleos órfãos exibidos como `"—"`) e clusters.
  - Timeline com **7 estágios (`0..6`)**, proteção contra XSS via `escapeHtml`, limiares dinâmicos de celularidade (CPS `8.000` / CML `5.000`) e badge `v2.2.0`.
- **`P1.2` — Cálculo ordinal de QWK (`generate_and_run_notebook.py`, `cric_evaluation_notebook.ipynb`):**
  - Correção da passagem de `labels=CANONICAL_CLASSES` no cálculo de QWK (lâmina: `0.5638 → 0.8934`; célula: `0.6039 → 0.8749`) e fallback JSON sem dependência obrigatória de `nbformat`.
- **`P1.3` — Métricas e integridade de validação (`evaluate_cric_csv_benchmark.py`, `test_scientific_validation_cric.py`, `validation/evaluate_groundtruth.py`, `generate_stratified_mock_dataset.py`):**
  - Rastreio explícito de falsos positivos glandulares (`glandular_false_positives_count` / `glandular_false_positives_slides`).
  - Emissão explícita de `SKIPPED` quando a base CRIC está ausente.
  - Inclusão de `"Outras neoplasias malignas"` em `SLIDE_ORDINAL_SEVERITY` e correção de import `Tuple`.
- **`P1.4` — *Thread-safety* e imutabilidade (`rules_engine.py`, `test_rules_engine.py`):**
  - `deep copy` da entrada em `evaluate_slide()`, remoção total de estado mutável `self._last_*` e adição de teste concorrente em `ThreadPoolExecutor(max_workers=8)`.
- **`P1.5` — Refinamentos de regras e exports (`rules_engine.py`, `thresholds.yaml`, `models.py`, `extract.py`, `schemas/__init__.py`, `mappings/__init__.py`, `output/laudo_canonico_output.json`):**
  - Regra R4 (`active_lineages_count >= 2`), leitura de `min_mu_area_lsil_without_cytopathy` do YAML, fronteira `N/C >= 0.50`, proteção `_is_slide_atrophic` (`ratio_area_normalized > 1.45`), emissão opcional de `cv_od`, nota documental sobre `E_rel` (`AUC = 0.348`) e exports faltantes em `__init__.py`.

#### B. Estudos Científicos e Relatórios das Tarefas 1–5 (commit `21311d8`)

- Scripts de avaliação adicionados em `engine_pipeline/tests/`: `eval_3_vs_6_classes.py` (`+1.677` linhas) e `eval_tabular_vs_rules_engine.py` (`+1.650` linhas).
- Documentação de governança e resultados: atualização de `BACKLOG_TECNICO_AGENTE.md`, `.gitignore` (`+3` linhas), `relatorios/.gitkeep` e os 5 relatórios das Tarefas 1–5 em `relatorios/2026-12-04_tarefa{1..5}-*/relatorio.md`.

#### C. Atualização Documental Completa (`2026-12-10`, working tree atual — 10 arquivos, `+1.027 / -357`)

- `README.md` (raiz criado do zero — antes vazio com `0` bytes; `228` linhas), `BACKLOG_TECNICO_AGENTE.md`, `engine_pipeline/README.md`.
- `engine_pipeline/docs/latex/referencias.bib` (`P2.1`), `main.tex` (`P2.2`), `README.md`.
- `segmentation_pipeline/README.md`, `docs/referencia-api.md` (`P2.3`), `docs/guia-de-uso.md`, `docs/arquitetura-e-funcionamento.md`.

---

### 3.3 Mudanças Exclusivas da `origin/main` (GitHub — commit `73827a6`)

O commit `73827a6` (`"new test fold added"`, `15` arquivos, `+21.194 / -1.459`) introduziu:

1. **Nova suíte de Validação Cruzada 5-Fold sem *Data Leakage* na base CRIC (`400` lâminas / `3.224` células):**
   - **Novos arquivos em `engine_pipeline/tests/cric_csv_evaluation/`:**
     - `cric_cv_evaluation_notebook.ipynb` (`+1.904`) e `generate_and_run_cv_notebook.py` (`+469`)
     - `results/cric_5fold_split.csv` (`+401`)
     - `results/cric_cv_evaluation_report.json` (`+15.220`) e `results/cric_cv_evaluation_report.md` (`+134`)
     - `results/cric_cv_oof_slides_summary.csv` (`+401`)
   - **Arquivos atualizados:** `evaluate_cric_csv_benchmark.py` (`+967 / -28`) e artefatos em `results/` (`cric_csv_evaluation_report.md/.json`, `cric_400_slides_summary.csv`, `cric_filtered_morphometry_cells.csv`), adicionando aviso metodológico de *data leakage* no relatório estático e reportando o protocolo 5-Fold OOF sem vazamento (`11` limiares monotônicos aprendidos apenas no treino + âncoras não-supervisionadas):
     - **Lâmina (OOF):** Acurácia `70.00%`, QWK `0.8743`, Macro-F1 `70.66%`
     - **Célula S3 (OOF):** Acurácia `70.56%`, QWK `0.8723`, Macro-F1 `63.89%`
     - **Zero-Shot Normativo:** Lâmina Acc `46.25%`, QWK `0.6250`
2. **Alterações de motor, schema, thresholds e testes na `origin/main`:**
   - `engine_pipeline/config/thresholds.yaml`: `cohort_anchor_weight_full` alterado de `0.50` para **`0.0`** (eliminando *shrinkage* em direção à coorte CRIC quando há referência interna completa) e adição de `tadpole_bypass_irregularity_cell: 0.22`.
   - `engine_pipeline/schemas/models.py`: adição de **5 campos WSI** em `SlideInputData` com nomenclatura diferente da `Gabriel`: `calibration_source`, **`reference_nuclear_area`**, **`reference_optical_density`**, **`reference_chromatin_entropy`** e `reference_cells_count`.
   - `engine_pipeline/engine/rules_engine.py`: adição do `PASSO 1B` (`calibration_method = "external_wsi_preserved"`) consumindo os campos acima, com escrita em atributos mutáveis `self._last_*`, e leitura de `tadpole_bypass_irregularity_cell` do YAML.
   - `engine_pipeline/tests/test_rules_engine.py`: adição de 3 novos testes (`test_external_wsi_calibration_preserves_ratios_and_cross_lab_invariance`, `test_full_internal_reference_does_not_shrink_to_cric_anchor`, `test_cric_cv_split_is_disjoint_stratified_and_unsupervised_anchors_leak_free`).

---

### 3.4 Mapa dos 5 Conflitos e Riscos de Merge

A execução de `git merge-tree --write-tree --name-only origin/main HEAD` identificou **5 arquivos** alterados simultaneamente em `Gabriel` e em `origin/main`:

| # | Arquivo | Tipo no Git | Risco | Causa e Impacto |
| :-: | --- | --- | :-: | --- |
| 1 | `engine_pipeline/schemas/models.py` | **CONFLITO TEXTUAL DIRETO** (`CONFLICT (content)`) | **Alto** | Contrato WSI divergente em `SlideInputData`: `Gabriel` (`P0.2`) usa `reference_a_um2`, `reference_od`, `reference_entropy`, `measurement_unit`, `rule_profile`, `calibration_qc_flags` (+ `cv_od` e `qc_flags`); `origin/main` usa `reference_nuclear_area`, `reference_optical_density`, `reference_chromatin_entropy`. |
| 2 | `engine_pipeline/tests/cric_csv_evaluation/evaluate_cric_csv_benchmark.py` | **CONFLITO TEXTUAL DIRETO** (`CONFLICT (content)`) | **Médio** | `Gabriel` adicionou rastreio explícito de FPs glandulares (`P1.3`); `origin/main` expandiu o script em `+967` linhas para o pipeline 5-fold CV OOF. |
| 3 | `engine_pipeline/tests/test_rules_engine.py` | **CONFLITO TEXTUAL DIRETO** (`CONFLICT (content)`) | **Médio** | Ambas as branches adicionaram testes no fim do arquivo e no `__main__` (`6` testes `P0.2–P1.5` em `Gabriel` vs. `3` testes em `origin/main`). |
| 4 | `engine_pipeline/engine/rules_engine.py` | **ALERTA SEMÂNTICO SILENCIOSO** (auto-merge sem erro textual) | **Crítico** | O `PASSO 1B` da `origin/main` encaixa em posição diferente do bloco `P0.2`/`P1.4` da `Gabriel`. O merge automático produziria **dois caminhos WSI concorrentes** (`external_wsi_preserved` vs. `external_wsi_calibration`) e **reintroduziria `self._last_*`**, quebrando o *thread-safety* (`P1.4`). |
| 5 | `engine_pipeline/config/thresholds.yaml` | **ALERTA SEMÂNTICO SILENCIOSO** (auto-merge sem erro textual) | **Médio** | `origin/main` muda `cohort_anchor_weight_full: 0.50 → 0.0` (alterando calibração interna completa e reduzindo levemente a acurácia estática CRIC de `73,00%` para `72,75%`, mas removendo viés *cross-lab* sem WSI) e adiciona `tadpole_bypass_irregularity_cell: 0.22`. Requer alinhamento explícito com os testes. |

---

### 3.5 Inventário de Arquivos *Untracked* (`??`) no Workspace

Existem **7 caminhos locais não rastreados** no workspace (ausentes tanto de `Gabriel` quanto de `origin/main`):

| # | Caminho Local (`??`) | Natureza / Conteúdo | Situação Recomendada |
| :-: | --- | --- | --- |
| 1 | `engine_pipeline_calibrado/` | Clone experimental do motor adaptado à escala biológica WSI (benchmark 2×2) | Decidir separadamente (manter fora da `main` ou em branch/diretório experimental) |
| 2 | `engine_pipeline/tests/eval_calibration_ab.py` | Script de benchmark A/B de calibração | Avaliar se deve ser versionado ou arquivado |
| 3 | `engine_pipeline/tests/generate_calibration_pdf.py` | Gerador do relatório PDF da comparação A/B | Avaliar junto ao script A/B |
| 4 | `engine_pipeline/tests/calibration_ab_results.csv` | Saída CSV do benchmark A/B | Artefato derivado; avaliar versionamento |
| 5 | `relatorios/2026-12-04_comparacao-calibracao-motor-regras/` | Contém `relatorio_calibracao.pdf` | Opcional versionar junto aos relatórios |
| 6 | `relatorios/2026-12-04_comparacao-motor-original-vs-motor-calibrado/` | Contém `relatorio.md` e `relatorio_2x2_motores.pdf` | Opcional versionar junto aos relatórios |
| 7 | `relatorios/2026-12-04_resumo-executivo-5-tarefas/` | Contém `relatorio.md` e imagens referenciadas por links relativos em `README.md` e `engine_pipeline/README.md` | **Versionar obrigatoriamente** junto ao commit documental para evitar links quebrados |

---

### 3.6 Plano de Reconciliação Recomendado

Para integrar `Gabriel` e `origin/main` sem regressões:

1. **Unificar o contrato WSI em `models.py` e `rules_engine.py`:** manter o contrato canônico completo da `Gabriel` (`P0.2`), que já está integrado a `segmentation_pipeline/extract.py` (`reference_a_um2`, `reference_od`, `reference_entropy`, `measurement_unit`, `rule_profile`, `calibration_qc_flags`), removendo o `PASSO 1B` paralelo da `origin/main`. Caso seja necessário manter retrocompatibilidade com payloads gerados na `origin/main`, aceitar `reference_nuclear_area`, `reference_optical_density` e `reference_chromatin_entropy` apenas como aliases opcionais normalizados na entrada — **nunca** reintroduzindo `self._last_*`.
2. **Integrar a suíte 5-Fold CV OOF da `origin/main` preservando `P1.3`:** mesclar `evaluate_cric_csv_benchmark.py` e os arquivos de `results/` da `origin/main` mantendo as métricas e contadores de falsos positivos glandulares (`glandular_false_positives_count` / `slides`) da `Gabriel`.
3. **Unificar `test_rules_engine.py`:** incluir tanto os `6` novos testes `P0.2–P1.5` da `Gabriel` quanto os `3` testes da `origin/main` (adaptando o teste WSI da `origin/main` ao contrato unificado).
4. **Decisão consciente sobre `thresholds.yaml`:** validar em equipe o valor desejado para `cohort_anchor_weight_full` (`0.50` vs. `0.0`) e incorporar `tadpole_bypass_irregularity_cell: 0.22`, atualizando os testes e relatórios dependentes de acordo com a escolha.

---

## 4. Atualização da Documentação (Frente de Engenharia — Fatias Doc-A, Doc-B, Doc-C)

### 4.1 Fatia Doc-A — Documentação Raiz, Backlog e Motor (`README.md`, `BACKLOG_TECNICO_AGENTE.md`, `engine_pipeline/README.md`)

- **Implementação (`492ce172`) e Revisão (`ffcb0b6a`):**
  - Criação do `README.md` na raiz do repositório (antes vazio, `0` bytes; passou a `228` linhas) cobrindo visão geral, arquitetura desacoplada dos dois pipelines, resultados consolidados (Tarefas 1–5 e ground truth), instruções de execução e mapa de documentos.
  - Atualização do `BACKLOG_TECNICO_AGENTE.md` refletindo a conclusão de `P0.1`–`P1.5`, a entrega de `P2.1`–`P2.3`, e o registro de `tests/test_clinical_management.py` na Seção 6.
  - Atualização do `engine_pipeline/README.md` com os fluxos atuais, schema WSI (`P0.2`), segurança da Camada E (`P0.1`/`P0.4`), GUI Web (`P1.1`) e links para relatórios.
  - Remoção de menção ao símbolo inexistente `PatchSummary`, substituído pelos símbolos reais de `segmentation_pipeline/calibration.py`.
  - Verificação automática de **`60/60` links relativos válidos**.

### 4.2 Fatia Doc-B — Artigo LaTeX e Referências (`P2.1` + `P2.2`) (`engine_pipeline/docs/latex/`)

- **Implementação (`668f8a34`) e Revisão (`192da175`):**
  - **`referencias.bib` (`P2.1`):** correção de **`8/12` referências corrompidas** diretamente contra os **`11` PDFs locais** presentes em `engine_pipeline/docs/` (incluindo `schmidt2008visual` com DOI `10.1002/cncr.23798`, `chen2022tdcc`, `lin2021dualpath`, `vaickus2019automating`, `levy2023large`, `zhu2021hybrid` com 34 autores, `tutac2008knowledge` como `@inproceedings` BMEI 2008 e `nayar2015bethesda` com ISBN `978-3-319-11073-8` sem DOI fabricado), além da adição citada de `jiang2023systematic`, alcançando **`13/13` bijeção `\cite == BibTeX`**.
  - **`main.tex` (`P2.2`) e `README.md`:**
    - Correção do diagrama TikZ para `fill=accentamber!10` (eliminando erro fatal `amber!10`).
    - Eliminação de *backticks* e *underscores* soltos fora de modo matemático/código.
    - Alinhamento do Estágio 5 (`< 8.000` CPS / `< 5.000` CML), dos **7 estágios (0–6)**, dos Casos Clínicos 1–3 e da regra R5 ao código vigente.
    - Reformulação da Proposição 1 para **determinismo funcional e imutabilidade** (removendo notação $\mathcal{R}(\mathcal{R}(\mathcal{S}))$).
    - Atualização da Seção 6 com os resultados verificados (`44/44`, `11/11`, `35/35` lâminas / `45/45` regras, CRIC `400` lâminas com `73,00%`, `QWK = 0,8934`, Corte 3 `98,67%`/`97,85%`, VPN `99,69%`) e registro das correções `P0.1`–`P1.5`.
    - *Observação:* `pdflatex` e `bibtex` não estão instalados neste ambiente Windows; a validação estática completa foi executada com `0` erros e os 11 PDFs originais permaneceram intactos.

### 4.3 Fatia Doc-C — Documentação do Pipeline de Segmentação (`P2.3` + Guias) (`segmentation_pipeline/`)

- **Implementação (`ce4992bd`) e Revisão (`8549a523`):**
  - Atualização de `segmentation_pipeline/README.md`, `docs/referencia-api.md` (`P2.3`), `docs/guia-de-uso.md` e `docs/arquitetura-e-funcionamento.md`.
  - Conferência **100% fiel** às assinaturas e símbolos reais de `extract.py` e `calibration.py`: `validate_slide_input_payload`, `resolve_motor_xai_dir`, parâmetro `i0` na entropia, handshake WSI em `to_json()` e `patches_to_json()`, emissão de `cv_od`, `has_palisading` condicionado a `len >= 3` e `coherence >= 0.65`, classes `LabPrior`, `PatchBackgroundStats`, `ReferenceMetricEstimate`, `SlideCalibration`, `SlideCalibrator`, funções `measure_patch_background` e `summarize_patch`, além do catálogo completo das `10` `qc_flags` (e confirmação da inexistência de `PatchSummary`).
  - Verificação de **`68/68` links e âncoras GFM válidos** (`24/24` links + `44/44` âncoras).

---

## 5. Validação Final e Invariantes

Executada pelo `squad-testador` (`12bae384`) após a conclusão e aprovação de todas as fatias documentais (`$env:PYTHONIOENCODING="utf-8"`):

| Script / Verificação | Resultado | Saída Observada |
| --- | :---: | --- |
| `engine_pipeline/tests/test_rules_engine.py` | **Exit `0`** | `44/44` testes passaram |
| `engine_pipeline/tests/test_clinical_management.py` | **Exit `0`** | `11/11` testes passaram (`0.065s`) |
| `engine_pipeline/run_mock_pipeline.py` | **Exit `0`** | `MOCK_SLIDE_15` (`['LSIL', 'ASC-H']`, 12 regras, 6 blocos canônicos) |
| `engine_pipeline/main.py` | **Exit `0`** | Caso 1: `['LSIL', 'ASC-H']` (24 regras); Caso 2: `INSATISFATÓRIA` (7 regras) |
| `engine_pipeline/tests/validation/evaluate_groundtruth.py` | **Exit `0`** | `35/35` lâminas, `287/287` células, `13/13` clusters, `18/18` categorias, `3/3` adequabilidades, `3/3` categorizações, `45/45` `rule_id`s, `QWK=1.0000`, `MCC=1.0000` |
| `engine_pipeline/tests/test_scientific_validation_cric.py` | **`SKIPPED`** | `engine_pipeline/data/cric_morfometry` ausente (`0` arquivos) |
| `segmentation_pipeline/tests/test_synthetic_extract.py` | **Exit `0`** | `4/4` blocos passaram |
| `segmentation_pipeline/tests/test_calibration.py` | **Exit `0`** | `7/7` blocos passaram |
| **Invariantes arquiteturais (`BACKLOG_TECNICO_AGENTE.md`, Seção 0)** | **Conformes** | **`5/5` invariantes** preservados (desacoplamento entre pipelines, desacoplamento da Camada E, retrocompatibilidade, cobertura ontológica `45/45` e suporte Pydantic v1/v2) |

*Nota de limpeza:* `engine_pipeline/output/laudo_canonico_output.json` teve apenas o campo `execution_timestamp` atualizado automaticamente durante a execução de `run_mock_pipeline.py` e foi restaurado via `git checkout --`, mantendo o working tree 100% restrito aos 10 arquivos documentais.

---

## 6. Ciclos de Revisão e Resoluções

| Fatia | Ciclo | Veredito | Achados e Resoluções |
| --- | :-: | --- | --- |
| **Doc-A** | 1 | `AJUSTES_NECESSARIOS` | **1 Moderado:** corrigir rótulo estatístico de `F1 binário` indevidamente listado como `Macro-F1` na Tabela 4.3 do `README.md`; **Sugestão:** incluir `test_clinical_management.py` na Seção 6 do `BACKLOG_TECNICO_AGENTE.md`; **Ajuste adicional:** remover referência ao símbolo inexistente `PatchSummary`, usando os símbolos reais de `calibration.py`. |
| **Doc-A** | 2 | **`APROVADO`** | `0` Críticos, `0` Moderados; `60/60` links relativos validados. |
| **Doc-B** | 1 | **`APROVADO`** | `0` Críticos, `0` Moderados; `13/13` chaves BibTeX conferidas contra os `11` PDFs locais e o código-fonte. |
| **Doc-C** | 1 | **`APROVADO`** | `0` Críticos, `0` Moderados; assinaturas 100% conferidas contra `extract.py` e `calibration.py`; `68/68` links e âncoras GFM válidos. |

---

## 7. Pendências, Riscos e Próximos Passos

1. **Reconciliação antes de merge/PR `Gabriel` → `main`:**
   - Unificar `models.py` e `rules_engine.py` mantendo o contrato WSI canônico da `Gabriel` (`P0.2`) integrado a `segmentation_pipeline/extract.py` (com eventuais aliases opcionais para campos legados da `origin/main`, sem `self._last_*`).
   - Incorporar o pipeline 5-Fold CV OOF da `origin/main` preservando o rastreio de FPs glandulares (`P1.3`) e mesclar as duas listas de testes em `test_rules_engine.py`.
   - Definir explicitamente `cohort_anchor_weight_full` (`0.50` vs. `0.0`) e `tadpole_bypass_irregularity_cell: 0.22` em `thresholds.yaml`.
2. **Commit documental e *untracked*:**
   - Versionar os `10` arquivos documentais atualizados hoje juntamente com `relatorios/2026-12-04_resumo-executivo-5-tarefas/` (referenciado por links relativos em `README.md` e `engine_pipeline/README.md`).
   - Decidir separadamente o destino dos artefatos experimentais *untracked* (`engine_pipeline_calibrado/`, `eval_calibration_ab.py`, `generate_calibration_pdf.py`, `calibration_ab_results.csv`, além dos dois relatórios de comparação de calibração em `relatorios/`).
3. **Compilação PDF do LaTeX:** compilar `engine_pipeline/docs/latex/main.tex` com `pdflatex` + `bibtex` em ambiente com TeX Live/MiKTeX ou Overleaf (ferramentas ausentes neste host Windows).
4. **Itens futuros de backlog e base CRIC bruta:** permanecem como etapas futuras o subitem opcional de performance `Patch.to_json(collected=None)` (`P2.3`), os itens de evolução da Etapa 2 (`P2.4`) e a execução completa de `test_scientific_validation_cric.py` quando `engine_pipeline/data/cric_morfometry/` estiver montada localmente.

---

## 8. Referências aos Logs e Artefatos

- **Log de orquestração desta tarefa:** `.agents/plugins/motor-xai-squad/logs/2026-12-10_atualizacao-documentacao-e-comparativo-main.log.md`
- **Relatórios relacionados da equipe em `relatorios/`:**
  - `relatorios/2026-12-04_resumo-executivo-5-tarefas/relatorio.md`
  - `relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md` (e `2026-12-04_tarefa{2..5}-*/relatorio.md`)
- **Fonte de verdade arquitetural:** `BACKLOG_TECNICO_AGENTE.md`
