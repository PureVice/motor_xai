# `motor_xai` — Pipeline Neurossimbólico de Citopatologia Cervical (Sistema Bethesda / INCA)

Repositório unificado do **Grupo 1 (Projeto XAI Citopatologia Cervical)**, composto por **duas pipelines independentes e desacopladas** para triagem e classificação citopatológica cervical (exame de Papanicolau) em conformidade com o **Sistema Bethesda (TBS 2014 / Nayar & Wilbur 2015)** e a **Nomenclatura Brasileira para Laudos Citopatológicos Cervicais (INCA 2012 / 2016)**:

1. **[`segmentation_pipeline/`](segmentation_pipeline/README.md)** — Extração morfométrica, fotométrica, textural e espacial (`extract.py`) a partir de imagens RGB e polígonos YOLO-seg, com calibração opcional em nível de lâmina inteira / WSI (`calibration.py`, modelo hierárquico *Empirical Bayes* para fundo limpo $I_0$ e célula intermediária de referência $P_2$).
2. **[`engine_pipeline/`](engine_pipeline/README.md)** — Motor de regras determinístico Bethesda (`BethesdaDeterministicRuleEngine`, `thresholds.yaml` `v2.2.0`) em **7 estágios sequenciais (Estágios 0 a 6)**, **módulo paralelo diferenciável em PyTorch** (`BethesdaDifferentiableRuleEngine` + `differentiable_trainer.py` para otimização contínua via `loss.backward()` e validação *Nested 5-Fold OOF*), tradução determinística para a Nomenclatura Brasileira do INCA (`mappings/inca_mapping.py`), interface web interativa (`gui_server.py` + `web_gui/`) e módulo de conduta clínica **estritamente desacoplado** (`guidelines/clinical_management.py` — Camada E).

A integração entre as duas pipelines ocorre **exclusivamente via contrato JSON tipado (`SlideInputData`)**, sem qualquer `import` obrigatório entre `segmentation_pipeline/` e `engine_pipeline/`.

---

## 1. Arquitetura Geral

```mermaid
flowchart LR
    IMG["Imagens RGB + Polígonos YOLO-seg<br/>(Citoplasma / Núcleo)"] --> SEG["segmentation_pipeline/<br/>extract.py + calibration.py<br/>M1–M8, D1–D10, P1–P10 + WSI Calib"]
    SEG -->|"Contrato JSON exclusivo<br/>(SlideInputData + Handshake WSI opcional)"| ENG["engine_pipeline/<br/>BethesdaDeterministicRuleEngine<br/>7 Estágios Determinísticos (0–6)"]
    ENG --> REP["BethesdaDiagnosticReport<br/>6 Blocos Canônicos + INCA + audit_log (XAI)"]
    ENG -.->|"HTTP / JSON"| GUI["Web GUI Interativa<br/>gui_server.py + web_gui/"]
    REP -.->|"Consumo externo desacoplado"| CAM_E["Camada E (Opcional / Isolada)<br/>guidelines/clinical_management.py<br/>Conduta INCA 2016 / ASCCP 2019"]
```

### Invariantes Arquiteturais do Projeto (Obrigatórios)

Conforme [`BACKLOG_TECNICO_AGENTE.md`](BACKLOG_TECNICO_AGENTE.md) (Seção 0), o repositório mantém **6 invariantes arquiteturais**:

1. **Desacoplamento entre pipelines:** `segmentation_pipeline/` e `engine_pipeline/` **não podem** possuir `import` obrigatório entre si. Toda integração acontece exclusivamente via contrato JSON (`SlideInputData`).
2. **Desacoplamento da Camada E:** `engine_pipeline/guidelines/clinical_management.py` **nunca** deve ser importado por `engine_pipeline/engine/rules_engine.py` nem por `engine_pipeline/gui_server.py`. O motor encerra sua responsabilidade no laudo terminológico determinístico.
3. **Retrocompatibilidade e 6 blocos canônicos:** payloads legados (`calibrate=False`, sem os campos opcionais de calibração WSI) continuam 100% válidos. `BethesdaDiagnosticReport` utiliza `extra="forbid"` e preserva intactos os **6 blocos canônicos** do Sistema Bethesda (Tipo de Amostra, Adequabilidade, Categorização Geral, Interpretação/Resultado, Testes Auxiliares/Revisão Automatizada e Notas Educacionais) mais `audit_log`.
4. **Cobertura ontológica (`45/45`):** `engine_pipeline/tests/validation/evaluate_groundtruth.py` verifica via regex todos os `rule_id="..."` declarados em `engine_pipeline/engine/rules_engine.py`, exigindo cobertura ontológica verificada (`45/45` = `100%`).
5. **Compatibilidade Pydantic v1 e v2:** `engine_pipeline/schemas/models.py` suporta ambas as gerações do Pydantic via flag `PYDANTIC_V2`.
6. **Ambiente Windows PowerShell 5.1:** comandos encadeados devem usar `;` (em vez de `&&`) e definir `$env:PYTHONIOENCODING = "utf-8"` ao executar scripts Python com saída Unicode.

---

## 2. Estrutura do Repositório

```text
projeto_unido/
├── README.md                                   # Visão geral unificada do projeto (este arquivo)
├── BACKLOG_TECNICO_AGENTE.md                   # Invariantes arquiteturais, bateria de validação e backlog priorizado
│
├── segmentation_pipeline/                      # Pipeline 1: Extração Morfométrica/Fotométrica e Calibração WSI
│   ├── README.md                               # Documentação da pipeline de segmentação/extração
│   ├── requirements.txt                        # Dependências Python da pipeline de extração
│   ├── extract.py                              # Patch, Cel, P1–P10, to_json(), patches_to_json(), validate_slide_input_payload()
│   ├── calibration.py                          # SlideCalibrator, SlideCalibration, LabPrior, PatchBackgroundStats, ReferenceMetricEstimate (I0 e P2)
│   ├── data/                                   # Amostras leves de segmentação YOLO para testes rápidos
│   ├── docs/                                   # Guia de uso, arquitetura, referência da API e relatórios CRIC/WSI
│   ├── scripts/                                # Utilitários CLI (export_jsons, visualizar_interativo, boxplots, calibração)
│   ├── resultados_testes/                      # Artefatos estatísticos e relatórios de execuções anteriores
│   └── tests/
│       ├── test_synthetic_extract.py           # 4 blocos sintéticos analíticos (entropia, OD, halo, novas features)
│       ├── test_calibration.py                 # 7 blocos de calibração WSI, handshake P0.2, P0.3 e retrocompatibilidade
│       └── test_extract_cric.py                # Validação determinística no dataset CRIC (T1–T5; requer base local)
│
├── engine_pipeline/                            # Pipeline 2: Motor de Regras Determinístico Bethesda (v2.2.0)
│   ├── README.md                               # Documentação detalhada do motor de regras
│   ├── requirements.txt                        # Dependências mínimas (pydantic>=1.10.0, pyyaml>=6.0.0)
│   ├── main.py                                 # Demonstração dos Casos Clínicos 1 e 2
│   ├── run_mock_pipeline.py                    # Execução sobre data/mock_morfometria_input.json -> output/laudo_canonico_output.json
│   ├── gui_server.py                           # Servidor HTTP local da Web GUI (porta 8080 padrão)
│   ├── config/
│   │   └── thresholds.yaml                     # Versão 2.2.0, perfis CPS/CML, calibração CRIC, external_wsi_calibration e fuzzy
│   ├── schemas/
│   │   └── models.py                           # SlideInputData (handshake WSI + rule_profile opt-in), CellInstance (cv_od), 6 blocos
│   ├── engine/
│   │   ├── rules_engine.py                     # BethesdaDeterministicRuleEngine (7 estágios: 0–6, deep copy e thread-safe)
│   │   ├── differentiable_rules_engine.py      # BethesdaDifferentiableRuleEngine (PyTorch nn.Module, 24 predicados fuzzy contínuos)
│   │   └── differentiable_trainer.py           # Loop de treino (Adam/SGD, CE/BCE/Ordinal) e protocolo Nested 5-Fold OOF sem leakage
│   ├── mappings/
│   │   └── inca_mapping.py                     # Tradução Bethesda -> INCA (Tabela 10) e nota endometrial >= 45 anos
│   ├── guidelines/
│   │   └── clinical_management.py              # Camada E (desacoplada): conduta INCA 2016 / ASCCP 2019 (18 categorias + REJECTED)
│   ├── web_gui/                                # Interface web interativa (index.html, app.js com escapeHtml/XSS, style.css)
│   ├── data/
│   │   ├── mocked_jsons/                       # 35 JSONs estratificados (MOCK_SLIDE_01 a MOCK_SLIDE_35)
│   │   └── mock_morfometria_input.json         # Entrada de demonstração (MOCK_SLIDE_15: LSIL + ASC-H)
│   ├── output/
│   │   └── laudo_canonico_output.json          # Saída JSON gerada por run_mock_pipeline.py
│   ├── docs/
│   │   ├── motor_regras.drawio.xml             # Diagrama arquitetural do motor
│   │   └── latex/                              # Artigo científico em LaTeX (main.tex, referencias.bib, README.md)
│   ├── experiments/                            # Scripts experimentais e benchmarks comparativos (ver experiments/README.md)
│   │   ├── README.md                           # Catálogo organizado de todos os experimentos (CRIC GT, CRIC Pred, APCDATA, Transfer)
│   │   ├── benchmarks/                         # Suíte modular desacoplada para benchmarks externos (APCDATA LBC + CRIC Pred Cx22)
│   │   │   ├── common.py                       # Loader SlideInputData, métricas 6c/3G/cortes e Stratified Group K-Fold
│   │   │   ├── exp1_deterministic_factorial.py # Exp 1: fatorial 2x2 (A1/A2/B1/B2) x 3 perfis + auditoria FPs glandulares
│   │   │   ├── exp2_3_vs_6_classes.py          # Exp 2: 3 macro-classes vs 6 classes e impacto de FPs de segmentação
│   │   │   ├── exp3_differentiable_and_ml_oof.py # Exp 3: Diferenciável PyTorch vs Linear/MLP (Nested 5-Fold OOF) + Transfer Cross-Dataset
│   │   │   └── run_all_benchmarks.py           # Orquestrador único (JSONs, CSV, 4 figuras PNG, relatorio.md e PDF)
│   │   ├── eval_3_vs_6_classes.py              # Avaliação comparativa 3 macro-classes vs. 6 classes Bethesda e híbrido 3->6 (CRIC GT)
│   │   ├── eval_tabular_vs_rules_engine.py     # Benchmark comparativo ML tabular (OOF) vs. Motor de Regras no CRIC GT
│   │   ├── eval_calibration_ab.py              # Benchmark A/B de calibração interna e WSI (CRIC GT)
│   │   ├── eval_original_vs_calibrado_2x2.py   # Benchmark 2x2 no motor unificado (upstream_calibrated vs. upstream_wsi_calibrated)
│   │   ├── train_differentiable_rules_demo.py  # Demo executável do motor diferenciável PyTorch (estratificado + Nested 5-Fold CRIC GT)
│   │   ├── generate_and_run_differentiable_notebook.py # Gerador/executor do notebook visual do motor diferenciável
│   │   ├── differentiable_rules_visual_results.ipynb   # Notebook executado com mapas de calor, curvas e matrizes 6x6
│   │   ├── generate_calibration_pdf.py         # Gerador de PDF da comparação A/B de calibração
│   │   ├── generate_2x2_report_pdf.py          # Gerador de PDF da comparação 2x2 de perfis WSI
│   │   └── generate_differentiable_report_pdf.py # Gerador de PDF do relatório do motor diferenciável PyTorch
│   └── tests/
│       ├── test_rules_engine.py                # 50 testes unitários (morfometria, WSI cross-lab, perfil opt-in WSI, anti-leakage 5-fold, XAI CEC, regex NOS, thread-safety)
│       ├── test_clinical_management.py         # 11 testes standalone da Camada E (18 categorias, 3 adequabilidades, fail-safe, AST)
│       ├── test_differentiable_rules_engine.py # 10 testes PyTorch (gradientes, identidades fuzzy, gate pré-analítico/vazio, R3/R5, Nested 5-Fold sem leakage)
│       ├── test_external_benchmarks_contract.py # 4 testes de contrato, handshake WSI e bloqueio vazio em APCDATA e CRIC_pred (SKIPPED se ausentes)
│       ├── test_scientific_validation_cric.py  # Validação formal/metamórfica CRIC (reporta SKIPPED se base ausente)
│       ├── validation/                         # Benchmark estratificado (35 JSONs, 287 células, 13 clusters, 45/45 regras)
│       └── cric_csv_evaluation/                # Benchmark 5-Fold OOF CV sem leakage + histórico CRIC (400 JSONs / 3.224 células) e notebooks
│
├── docs_agente/                                # Documentações de auditoria técnica e registros de correções por versão
└── relatorios/                                 # Relatórios técnicos e executivos consolidados das tarefas de engenharia e pesquisa
    ├── 2026-12-04_comparacao-calibracao-motor-regras/
    ├── 2026-12-04_comparacao-motor-original-vs-motor-calibrado/
    ├── 2026-12-04_resumo-executivo-5-tarefas/
    ├── 2026-12-04_tarefa1-correcao-bugs-backlog/
    ├── 2026-12-04_tarefa2-caracteristicas-classes-bethesda/
    ├── 2026-12-04_tarefa3-classificacao-3-vs-6-classes-hierarquica/
    ├── 2026-12-04_tarefa4-metodologias-extracao-regras-artigos/
    ├── 2026-12-04_tarefa5-classificador-tabular-vs-motor-regras/
    ├── 2026-12-10_atualizacao-documentacao-e-comparativo-main/
    ├── 2026-12-11_motor-regras-diferenciavel-pytorch/ # Relatório PDF do motor diferenciável PyTorch (Nested 5-Fold OOF CRIC GT)
    └── 2026-12-16_benchmarks-apcdata-e-cric-pred/     # Benchmarks externos APCDATA (LBC) + CRIC Pred (Cx22): MD, PDF, JSON/CSV e 4 figuras
```

> [!NOTE]
> As bases brutas do dataset **CRIC Cervix** (`engine_pipeline/data/cric_morfometry/`, `engine_pipeline/data/cric_original_files/` e `segmentation_pipeline/cric-export/`) são ignoradas pelo Git e não acompanham o repositório por padrão. Os scripts que dependem da base local detectam sua ausência e emitem `SKIPPED` explicitamente, sem gerar falsos positivos.

---

## 3. Instalação, Execução Rápida e Bateria de Validação

### Pré-requisitos

- **Python:** 3.10+ recomendado (3.9+ mínimo para `engine_pipeline/`).
- Instalar dependências por pipeline:

```powershell
# Dependências mínimas do motor de regras (pydantic, pyyaml)
pip install -r engine_pipeline/requirements.txt

# Dependências da pipeline de extração morfométrica e calibração WSI
pip install -r segmentation_pipeline/requirements.txt
```

### Interface Web Interativa (Web GUI)

```powershell
# Windows PowerShell 5.1
$env:PYTHONIOENCODING = "utf-8"; Push-Location engine_pipeline; python gui_server.py 8080; Pop-Location
```

```bash
# Linux / macOS (bash)
cd engine_pipeline && python3 gui_server.py 8080
```

Acesse `http://localhost:8080` no navegador para inspecionar presets clínicos, enviar arquivos JSON via *drag & drop*, visualizar os 6 blocos canônicos do laudo Bethesda/INCA, inspecionar células (`M1–M8`, `D1–D10`, `Ic (D4)`) e aglomerados (`P6–P8`), e auditar a timeline completa dos **7 estágios (0–6)**.

### Bateria de Validação Completa — Windows PowerShell 5.1

```powershell
# 1. Validação completa do motor de regras (engine_pipeline/)
$env:PYTHONIOENCODING = "utf-8"
Push-Location engine_pipeline
python tests/test_rules_engine.py
python tests/test_clinical_management.py
python -m unittest tests/test_differentiable_rules_engine.py
python run_mock_pipeline.py
python main.py
python tests/validation/evaluate_groundtruth.py
Pop-Location

# 2. Validação completa da extração e calibração WSI (segmentation_pipeline/)
$env:PYTHONIOENCODING = "utf-8"
Push-Location segmentation_pipeline
python tests/test_synthetic_extract.py
python tests/test_calibration.py
Pop-Location
```

### Bateria de Validação Completa — Linux / macOS (bash)

```bash
# 1. Validação completa do motor de regras (engine_pipeline/)
(
  cd engine_pipeline && \
  PYTHONIOENCODING=utf-8 python3 tests/test_rules_engine.py && \
  PYTHONIOENCODING=utf-8 python3 tests/test_clinical_management.py && \
  PYTHONIOENCODING=utf-8 python3 -m unittest tests/test_differentiable_rules_engine.py && \
  PYTHONIOENCODING=utf-8 python3 run_mock_pipeline.py && \
  PYTHONIOENCODING=utf-8 python3 main.py && \
  PYTHONIOENCODING=utf-8 python3 tests/validation/evaluate_groundtruth.py
)

# 2. Validação completa da extração e calibração WSI (segmentation_pipeline/)
(
  cd segmentation_pipeline && \
  PYTHONIOENCODING=utf-8 python3 tests/test_synthetic_extract.py && \
  PYTHONIOENCODING=utf-8 python3 tests/test_calibration.py
)
```

---

## 4. Resumo Factual dos Benchmarks e Validações Atuais

Todos os números abaixo refletem resultados verificados nos testes e relatórios do repositório (`thresholds.yaml` `v2.2.0`):

### 4.1 Testes Unitários e de Regressão

| Suíte / Componente | Arquivo | Cobertura / Resultado Verificado |
| --- | --- | --- |
| Motor de Regras Determinístico | [`engine_pipeline/tests/test_rules_engine.py`](engine_pipeline/tests/test_rules_engine.py) | **`50/50`** testes passando (inclui invariância *cross-lab* `0,55x`/`1,0x`/`1,75x`/`1,80x`, perfil opt-in `upstream_wsi_calibrated`, anti-*shrinkage* `cohort_anchor_weight_full=0.0`, split 5-Fold CRIC sem *leakage*, HCG escamoso, nota endometrial INCA, fidelidade XAI CEC sem diátese, fronteira `\bnos\b` glandular, imutabilidade, concorrência 8 threads, R4, `N/C >= 0,50`, atrofia e `cv_od`) |
| Camada E (Conduta Clínica Desacoplada) | [`engine_pipeline/tests/test_clinical_management.py`](engine_pipeline/tests/test_clinical_management.py) | **`11/11`** testes passando (todas as 18 categorias canônicas, 3 estados de adequabilidade incluindo `REJECTED`, `patient_age`, `previous_abnormal_history`, *fail-safe* `ValueError` e verificação AST de desacoplamento) |
| Motor Diferenciável PyTorch (`nn.Module`) | [`engine_pipeline/tests/test_differentiable_rules_engine.py`](engine_pipeline/tests/test_differentiable_rules_engine.py) | **`10/10`** testes passando (fluxo de gradientes `loss.backward()`, identidades fuzzy, congelamento seletivo, bloqueio pré-analítico/vazio sem falso `NILM`, loops Adam/SGD/CE/BCE, agregação R3/R5, 6 classes prototípicas e Nested 5-Fold CRIC sem *leakage*) |
| Fórmulas Morfométricas Sintéticas | [`segmentation_pipeline/tests/test_synthetic_extract.py`](segmentation_pipeline/tests/test_synthetic_extract.py) | **`4/4`** blocos analíticos passando (entropia, OD, halo perinuclear, novas features) |
| Calibração WSI e Handshake JSON | [`segmentation_pipeline/tests/test_calibration.py`](segmentation_pipeline/tests/test_calibration.py) | **`7/7`** blocos passando (fundo limpo $I_0$, *Empirical Bayes*, resgate HSIL, clamping, `mpp=0`, flat-field/black-level, coerência de orientação em paliçada e handshake WSI `P0.2`/`P0.3`) |

### 4.2 Verificação Sintética Estratificada (Completude Ontológica e Não-Regressão — `N = 35` Lâminas)

Executada via [`engine_pipeline/tests/validation/evaluate_groundtruth.py`](engine_pipeline/tests/validation/evaluate_groundtruth.py) sobre `MOCK_SLIDE_01` a `MOCK_SLIDE_35`. **Nota metodológica:** por se tratar de um conjunto sintético de autoria própria derivado da especificação TBS 2014, este benchmark verifica **conformidade normativa, completude taxonômica e não-regressão de software** (não constituindo validação clínica externa):

- **Lâminas:** `35/35` (`100,00%`, `MCC = 1,0000`, `QWK = 1,0000`)
- **Células individuais:** `287/287` (`100,00%`, `QWK = 1,0000`)
- **Aglomerados glandulares 3D:** `13/13` (`100,00%`)
- **Completude taxonômica:** `18/18` categorias Bethesda canônicas (`100%`), `3/3` estados de adequabilidade (`100%`), `3/3` categorizações gerais (`100%`)
- **Cobertura ontológica de regras:** `45/45` `rule_id`s exercitados (`100%`)

### 4.3 Benchmark Empírico na Base Real CRIC Cervix (`N = 400` Lâminas / `3.224` Células)

Extraído de [`engine_pipeline/tests/cric_csv_evaluation/results/cric_cv_evaluation_report.md`](engine_pipeline/tests/cric_csv_evaluation/results/cric_cv_evaluation_report.md) (**validação principal sem *data leakage***) e [`engine_pipeline/tests/cric_csv_evaluation/results/cric_csv_evaluation_report.md`](engine_pipeline/tests/cric_csv_evaluation/results/cric_csv_evaluation_report.md) (**ressubstituição *in-sample*** com os limiares estáticos de `thresholds.yaml` avaliados sobre as mesmas 400 imagens):

| Visão / Recorte (Base CRIC) | Regime | Acurácia | QWK | Macro-F1 | Destaques Clínicos / Ressalvas |
| --- | :---: | :---: | :---: | :---: | --- |
| **Determinístico Calibrado — 5-Fold OOF (`N = 400` / `3.224`)** | **OOF (Sem Leakage)** | **`70,00%`** (lâm.) / **`70,56%`** (cél.) | **`0,8743`** / **`0,8723`** | **`70,66%`** / **`63,89%`** | **Métrica principal sem vazamento:** 11 limiares monotônicos intra-fold; `HSIL Sens = 65,46%` |
| **Determinístico Zero-Shot Normativo (`N = 400` / `3.224`)** | **Zero-Shot (Sem Leakage)** | `46,25%` (lâm.) / `47,15%` (cél.) | `0,6250` / `0,6074` | `40,01%` / `32,56%` | `0` parâmetros calibrados no CRIC (`HSIL Sens = 22,39%`) |
| **Diferenciável PyTorch — Nested 5-Fold OOF (`N = 400` / `3.224`)** | **Nested OOF (Sem Leakage)** | **`68,25%`** (lâm.) / **`70,81%`** (cél.) | **`0,8213`** / **`0,8718`** | **`63,85%`** / **`62,82%`** | Parte de inicialização `standard_bethesda` (`58,22%` cél. / `42,56%` MF1; priores TBS + heurísticos sem treino nos folds): **`+20,26 pp` Macro-F1** com 24 predicados XAI |
| **Estático `thresholds.yaml` — Lâmina 6 classes (`N = 400`)** | *In-Sample (Ressubst.)* | `72,75%` (`291/400`) | `0,8920` | `74,09%` | **Ressubstituição (*in-sample*):** Adj. (±1) `97,50%`; `MCC = 0,6297`; `CEC F1 = 92,31%` (`n=21`, usa proxy de obscurecimento no perfil legado CRIC) |
| **Estático `thresholds.yaml` — Corte 1 (`>= ASC-US` vs. `NILM`)** | *In-Sample (Ressubst.)* | — | — | — | Sensibilidade `97,35%` · Especificidade `91,67%` · VPP `98,51%` · F1 binário `97,93%` (`MCC = +0,8670`) |
| **Estático `thresholds.yaml` — Corte 3 (`>= ASC-H` vs. `< ASC-H`)** | *In-Sample (Ressubst.)* | — | — | — | Sensibilidade `98,67%` · Especificidade `98,15%` · VPN `99,69%` · F1 binário `95,48%` (`MCC = +0,9448`) |
| **Estático `thresholds.yaml` — Célula pós-R5 (`N = 3.224`)** | *In-Sample (Ressubst.)* | `72,15%` (`2.326/3.224`) | `0,8749` | `66,11%` | Estágio 2: `71,81%` (`QWK = 0,8748`); Esquema 3A por lâmina: `95,00%` (`QWK = 0,9288`) |

---

## 5. Mapa de Navegação da Documentação

| Área / Finalidade | Documento | Descrição |
| --- | --- | --- |
| **Motor de Regras (Pipeline 2)** | [`engine_pipeline/README.md`](engine_pipeline/README.md) | Arquitetura dos 7 estágios (0–6), morfometria `M1–M8`/`D1–D10`/`P1–P10`, garantias `P0.1–P1.5`, benchmarks e execução |
| **Artigo Científico LaTeX** | [`engine_pipeline/docs/latex/README.md`](engine_pipeline/docs/latex/README.md) | Instruções de compilação do artigo IEEE em [`main.tex`](engine_pipeline/docs/latex/main.tex) e [`referencias.bib`](engine_pipeline/docs/latex/referencias.bib) |
| **Extração & Calibração (Pipeline 1)** | [`segmentation_pipeline/README.md`](segmentation_pipeline/README.md) | Visão geral de `extract.py`, `calibration.py` e comandos CLI |
| **Guia de Uso (Extração)** | [`segmentation_pipeline/docs/guia-de-uso.md`](segmentation_pipeline/docs/guia-de-uso.md) | Instalação, formato YOLO-seg, uso da API Python e visualização interativa |
| **Arquitetura Interna (Extração)** | [`segmentation_pipeline/docs/arquitetura-e-funcionamento.md`](segmentation_pipeline/docs/arquitetura-e-funcionamento.md) | Fluxo interno, pareamento núcleo ↔ citoplasma em 2 passadas, fórmulas e limitações |
| **Referência da API & Contrato JSON** | [`segmentation_pipeline/docs/referencia-api.md`](segmentation_pipeline/docs/referencia-api.md) | Assinaturas de `Patch`, `Cel`, `calibration.py`, handshake WSI e schema `SlideInputData` |
| **Relatórios da Pipeline 1** | [`validacao-cric.md`](segmentation_pipeline/docs/relatorios/validacao-cric.md) · [`analise-bethesda-e-parametros.md`](segmentation_pipeline/docs/relatorios/analise-bethesda-e-parametros.md) · [`calibracao-wsi.md`](segmentation_pipeline/docs/relatorios/calibracao-wsi.md) · [`integracao-novo-motor-xai.md`](segmentation_pipeline/docs/relatorios/integracao-novo-motor-xai.md) | Validação `T1–T5` no CRIC, estudo de canais/GLCM/halo, calibração WSI *Empirical Bayes* e auditoria de integração |
| **Backlog Técnico & Invariantes** | [`BACKLOG_TECNICO_AGENTE.md`](BACKLOG_TECNICO_AGENTE.md) | Invariantes arquiteturais, status consolidado de `P0.1–P2.4` e bateria de validação contínua |
| **Documentação de Correções do Agente** | [`docs_agente/correcoes_v2.2.0_2026-12-16.md`](docs_agente/correcoes_v2.2.0_2026-12-16.md) | Auditoria técnica e registro completo de correções aplicadas e achados metodológicos da versão `v2.2.0` |
| **Benchmark CRIC Detalhado** | [`cric_cv_evaluation_report.md`](engine_pipeline/tests/cric_csv_evaluation/results/cric_cv_evaluation_report.md) · [`cric_csv_evaluation_report.md`](engine_pipeline/tests/cric_csv_evaluation/results/cric_csv_evaluation_report.md) | Avaliação 5-Fold OOF CV sem *data leakage* (principal) e relatório histórico *in-sample* com matrizes de confusão 6×6 e rastreio de FPs glandulares |
| **Relatórios Consolidados (`relatorios/`)** | [`Resumo Executivo (5 Tarefas)`](relatorios/2026-12-04_resumo-executivo-5-tarefas/relatorio.md) · [`Tarefa 1 (Bugs P0–P1)`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) · [`Tarefa 2 (Perfis CRIC)`](relatorios/2026-12-04_tarefa2-caracteristicas-classes-bethesda/relatorio.md) · [`Tarefa 3 (3 vs. 6 Classes)`](relatorios/2026-12-04_tarefa3-classificacao-3-vs-6-classes-hierarquica/relatorio.md) · [`Tarefa 4 (NeSyFOLD/VisionLogic)`](relatorios/2026-12-04_tarefa4-metodologias-extracao-regras-artigos/relatorio.md) · [`Tarefa 5 (ML vs. Motor)`](relatorios/2026-12-04_tarefa5-classificador-tabular-vs-motor-regras/relatorio.md) · [`Benchmark 2×2 WSI`](relatorios/2026-12-04_comparacao-motor-original-vs-motor-calibrado/relatorio.md) · [`Motor Diferenciável PyTorch (PDF)`](relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf) · [`Benchmarks APCDATA & CRIC Pred (MD)`](relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/relatorio.md) ([`PDF`](relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/relatorio_apcdata_cric_pred.pdf)) | Síntese executiva com gráficos e relatórios técnicos completos das investigações de engenharia, CRIC GT, CRIC Pred e APCDATA |
| **Catálogo de Experimentos** | [`engine_pipeline/experiments/README.md`](engine_pipeline/experiments/README.md) | Organização centralizada dos scripts experimentais, suíte modular `benchmarks/` e convenções de resultados |
