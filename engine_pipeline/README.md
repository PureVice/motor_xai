# Motor de Regras Determinístico Bethesda (Grupo 1 — Projeto XAI Citopatologia Cervical)

Módulo determinístico, auditável e formalmente tipado do **Sistema Bethesda para Citopatologia Cervical (TBS 2014 / Nayar & Wilbur 2015)**, desenvolvido para integração no pipeline multiagente de Inteligência Artificial Explicável (XAI) do Grupo 1 e conexão com os classificadores e redator de laudos do Grupo 2.

Nesta versão (`config/thresholds.yaml` `v2.2.0`), a ingestão é **centrada na morfometria computacional da imagem**, integrando o **Subconjunto Mínimo de Parâmetros Morfométricos para Citopatologia Cervical (Papanicolau)** juntamente com o conjunto mínimo de metadados pré-analíticos e clínicos exigidos pelas regras numéricas do Bethesda (tipo de preparo CPS/CML, integridade/identificação, idade $\ge 45$ anos para células endometriais, fase menstrual, histórico de pós-histerectomia e testes auxiliares opcionais) e suporte oficial ao **handshake de calibração externa WSI** (`calibration_source="external_wsi"`), mantendo a **conduta clínica (Camada E)** estritamente desacoplada.

> [!NOTE]
> Este diretório (`engine_pipeline/`) é independente da pipeline de extração morfométrica ([`../segmentation_pipeline/`](../segmentation_pipeline/README.md)): não há `import` obrigatório entre ambas. A integração ocorre exclusivamente via contrato JSON (`SlideInputData`).

---

## 1. Visão Geral da Arquitetura Multiagente

No fluxo do projeto:
1. **Grupo 1:**
   - *Agente Segmentador de Instâncias:* extrai máscaras celulares/aglomerados via `Cellpose cyto3` / YOLO-seg a partir de patches da lâmina inteira (WSI).
   - *Agente de Morfometria e Calibração WSI (`../segmentation_pipeline/`):* calcula métricas primitivas, derivadas e de patch (`extract.py`) e calibração opcional em nível de lâmina (`calibration.py`), gravando o contrato JSON `SlideInputData`.
   - **Agente do Motor de Regras Determinístico (ESTE MÓDULO):** consome as medidas morfométricas (`M1–M8`, `D1–D10`, `P1–P10`), metadados opcionais de calibração externa WSI e a configuração versionada (`config/thresholds.yaml`), avalia a taxonomia Bethesda em **7 estágios sequenciais (Estágios 0 a 6)** e emite o laudo diagnóstico estruturado nos **6 blocos canônicos** com rastro formal de regras ativadas (`audit_log`).
   - *Agente Agregador do Objeto de Evidências:* consolida a saída deste motor com os mapas Grad-CAM e probabilidades Softmax da CNN/ViT do Grupo 2.
2. **Grupo 2:**
   - Classificador de patches/células, RAG documental e LLM redator de laudo canônico.

---

## 2. O Subconjunto Mínimo de Morfometria Papanicolau Implementado

O motor opera em conformidade com a especificação neurossimbólica revisada (`schemas/models.py`):

### 2.1. Parâmetros Primitivos Mínimos (por Célula)
- **M1. Área Nuclear ($A_n$):** em $\mu\text{m}^2$ ($N_{\text{pix}} \times \text{mpp}^2$) ou $\text{px}^2$ (indicado via `measurement_unit`).
- **M2. Solidez Nuclear ($S_n$):** $S_n = A_n / A_{\text{conv}}$ (queda indica reentrâncias e sulcos).
- **M3. Densidade Óptica Nuclear ($OD_n$):** média na máscara nuclear ($-\log_{10}(I/I_0)$).
- **M4. Entropia da Cromatina ($E_n$) e $CV_{OD}$ complementar:** textura GLCM/histograma (`chromatin_entropy`) e coeficiente de variação da densidade óptica nuclear opcional (`cv_od = sigma_OD / ODn` em `CellInstance`).
- **M5. Área Celular Total ($A_c$):** em $\mu\text{m}^2$ (incluindo o núcleo).
- **M6. Número de Núcleos ($n_n$):** contagem de núcleos ($n_n > 1$ indica multinucleação, critério de LSIL).
- **M7. Excentricidade Celular ($e_c$):** opcional.
- **M8. Solidez Celular ($S_c$):** $S_c = A_c / A_{\text{conv}, c}$ (descritor de forma citoplasmática).

### 2.2. Parâmetros Derivados Úteis para Uso Neurossimbólico
- **D1. Tamanho Nuclear Relativo ($A_{\text{rel}}$):** $A_{\text{rel}} = A_n / A_{\text{ref}}$ (invariante intra-lâmina).
- **D2. Razão Núcleo/Célula ($N/C$):** $N/C = \sum A_n / A_c$ (convenção $3\text{--}5\%$ para intermediárias normais; `None` preservado para núcleos órfãos sem citoplasma).
- **D3. Hipercromasia Relativa ($H_{\text{rel}}$):** $H_{\text{rel}} = OD_n / OD_{\text{ref}}$.
- **D4. Irregularidade de Contorno Nuclear ($I_c$):** $I_c = 1 - S_n$; circularidade $C = 4\pi A / P^2$; razão de eixos.
- **D5. Heterogeneidade da Cromatina ($E_{\text{rel}}$):** $E_{\text{rel}} = E_n / E_{\text{ref}}$.
- **D6. Maturidade Celular ($M_c$):** `basal`, `parabasal`, `intermediária`, `superficial`.
- **D7. Halo Perinuclear ($Hal$):** razão $OD_{\text{anel}} / OD_{\text{cito}}$ (apoio a LSIL/HPV).
- **D8. Proxy de Massa Óptica ($IOD_p$):** $IOD_p = A_n \times OD_n$.
- **D9. Graus de Pertinência Fuzzy ($\mu_k(x)$):** $\mu_k(x) = 1 / (1 + \exp(-(x - t_k)/s_k))$ para predicados contínuos.
- **D10. Irregularidade do Contorno Celular ($I_{\text{cel}}$):** $I_{\text{cel}} = 1 - S_c$.

### 2.3. Parâmetros de Patch e Aglomerados (P1 a P10)
- **P1. Densidade Celular:** $\rho = N_{\text{cel}} / A_{\text{patch}}$.
- **P2. Referência Intra-Lâmina/Patch:** $A_{\text{ref}}, OD_{\text{ref}}, E_{\text{ref}}$.
- **P6. Sobreposição Nuclear:** $O = \sum \text{área de interseção} / \sum A_n$.
- **P7. Grupo Hipercromático Aglomerado (HCG):** cluster com $n \ge n_{\text{min}}$ e $H_{\text{rel}}$ elevado.
- **P8. Arquitetura Glandular:** rosetas, *feathering*, paliçada e perda de favo de mel.
- **P9. Diátese Tumoral / Fundo Sujo:** pista para invasão neoplásica (CEC / AIS / Adenocarcinoma).
- **P10. Qualidade e Confiança:** nitidez e escore de segmentação.

---

## 3. Estrutura do Módulo

```text
engine_pipeline/
├── config/
│   └── thresholds.yaml                    # Versão 2.2.0, perfis CPS/CML, calibração CRIC, parâmetros fuzzy e limiares
├── schemas/
│   ├── __init__.py                        # Exporta todos os modelos e enums (incl. SpecimenPreparation, OtherMalignantBethesdaCategory)
│   └── models.py                          # Modelos Pydantic v1/v2 (SlideInputData c/ handshake WSI, CellInstance c/ cv_od, 6 blocos canônicos)
├── engine/
│   ├── __init__.py
│   ├── rules_engine.py                    # BethesdaDeterministicRuleEngine (7 estágios sequenciais: 0 a 6, deep copy e thread-safe)
│   ├── differentiable_rules_engine.py     # BethesdaDifferentiableRuleEngine (PyTorch nn.Module: 24 predicados fuzzy contínuos)
│   └── differentiable_trainer.py          # Loop de treino (Adam/SGD, CE/BCE/Ordinal) e Nested 5-Fold OOF sem leakage
├── mappings/
│   ├── __init__.py                        # Exporta tradutores INCA e format_endometrial_cell_note_inca
│   └── inca_mapping.py                    # Dicionário determinístico Bethesda -> Nomenclatura INCA (Tabela 10) e nota endometrial >= 45 anos
├── guidelines/
│   ├── __init__.py
│   └── clinical_management.py             # Camada E (desacoplada): conduta clínica INCA 2016 / ASCCP 2019 (18 categorias + REJECTED)
├── data/
│   ├── mocked_jsons/                      # 35 JSONs estratificados (MOCK_SLIDE_01 a MOCK_SLIDE_35) cobrindo 100% do Bethesda
│   ├── cric_morfometry/                   # [Ignorado no Git] 400 JSONs de morfometria extraídos da base real CRIC Cervix
│   ├── cric_original_files/               # [Ignorado no Git] Anotações originais CRIC (classifications.csv, classifications.json)
│   └── mock_morfometria_input.json        # Entrada de demonstração (MOCK_SLIDE_15: LSIL + ASC-H)
├── output/
│   └── laudo_canonico_output.json         # Saída JSON gerada pelo script run_mock_pipeline.py
├── web_gui/                               # Interface web interativa (7 estágios 0–6, XSS escape, CPS 8.000 vs CML 5.000, tabela de clusters)
│   ├── index.html
│   ├── app.js
│   └── style.css
├── experiments/                           # Scripts experimentais e estudos comparativos (ver experiments/README.md)
│   ├── README.md                          # Catálogo organizado de experimentos (CRIC GT, CRIC Pred, APCDATA e Transfer)
│   ├── benchmarks/                        # Suíte modular desacoplada para benchmarks externos (APCDATA LBC + CRIC Pred Cx22)
│   │   ├── common.py
│   │   ├── exp1_deterministic_factorial.py
│   │   ├── exp2_3_vs_6_classes.py
│   │   ├── exp3_differentiable_and_ml_oof.py
│   │   └── run_all_benchmarks.py
│   ├── eval_3_vs_6_classes.py             # Avaliação comparativa 3 macro-classes vs. 6 classes Bethesda e híbrido 3->6 (OOF)
│   ├── eval_tabular_vs_rules_engine.py    # Benchmark comparativo ML tabular (OOF) vs. Motor de Regras no CRIC
│   ├── eval_calibration_ab.py             # Benchmark A/B de calibração interna e WSI
│   ├── eval_original_vs_calibrado_2x2.py  # Benchmark 2x2 no motor unificado (upstream_calibrated vs. upstream_wsi_calibrated)
│   ├── train_differentiable_rules_demo.py # Demo do motor diferenciável PyTorch (estratificado + Nested 5-Fold CRIC)
│   ├── generate_and_run_differentiable_notebook.py # Gerador/executor do notebook visual do motor diferenciável
│   ├── differentiable_rules_visual_results.ipynb   # Notebook executado (mapas de calor, curvas de treino, matrizes 6x6)
│   ├── generate_calibration_pdf.py        # Gerador de PDF da comparação A/B de calibração
│   ├── generate_2x2_report_pdf.py         # Gerador de PDF da comparação 2x2 de perfis WSI
│   └── generate_differentiable_report_pdf.py # Gerador de PDF do relatório do motor diferenciável PyTorch
├── tests/
│   ├── __init__.py
│   ├── test_rules_engine.py               # 50 testes unitários (morfometria, WSI cross-lab, perfil opt-in WSI, anti-leakage 5-fold, XAI CEC, regex NOS, thread-safety)
│   ├── test_clinical_management.py        # 11 testes standalone da Camada E (18 categorias, 3 adequabilidades, fail-safe e check AST)
│   ├── test_differentiable_rules_engine.py # 10 testes PyTorch (gradientes, identidades fuzzy, gate pré-analítico/vazio, R3/R5, Nested 5-Fold sem leakage)
│   ├── test_external_benchmarks_contract.py # 4 testes de contrato e handshake WSI em APCDATA e CRIC_pred (SKIPPED se ausentes)
│   ├── test_scientific_validation_cric.py # Validação formal/metamórfica CRIC (emite SKIPPED quando data/cric_morfometry/ está ausente)
│   ├── validation/                        # Suíte de validação científica e completude taxonômica (18/18 classes e 45/45 regras)
│   │   ├── generate_stratified_mock_dataset.py
│   │   ├── mocked_30_ground_truth.json
│   │   ├── validation_30_evaluation_report.json
│   │   ├── cric_stratified_40_ground_truth.json
│   │   └── evaluate_groundtruth.py
│   └── cric_csv_evaluation/               # Benchmark 5-Fold OOF CV sem leakage + histórico CRIC (400 JSONs / 3.224 células)
│       ├── evaluate_cric_csv_benchmark.py
│       ├── generate_and_run_cv_notebook.py
│       ├── cric_cv_evaluation_notebook.ipynb
│       ├── generate_and_run_notebook.py
│       ├── cric_evaluation_notebook.ipynb
│       └── results/
├── docs/
│   ├── motor_regras.drawio.xml            # Diagrama arquitetural do motor de regras
│   └── latex/                             # Artigo científico em LaTeX (main.tex, referencias.bib, README.md)
├── gui_server.py                          # Servidor HTTP local da Web GUI (porta 8080 padrão)
├── main.py                                # Script de demonstração executando os Casos Clínicos 1 e 2
├── run_mock_pipeline.py                   # Executa o motor sobre data/mock_morfometria_input.json e salva em output/
├── requirements.txt                       # Dependências mínimas (pydantic>=1.10.0, pyyaml>=6.0.0)
└── README.md
```

---

## 4. O Pipeline Sequencial em 7 Estágios (Estágios 0 a 6)

O `BethesdaDeterministicRuleEngine` executa exatamente **7 estágios sequenciais** (`stage = 0..6` em `ActivatedRuleTrace`):

- **Estágio 0 — Portão Pré-Analítico, Integridade e Ingestão Morfométrica:** verifica integridade física e identificação da lâmina (`is_broken`, `has_patient_identification`, `is_rejected`), bloqueando imediatamente amostras rejeitadas (`AdequacyStatus.REJECTED`, `general_categorization=None`, sem processamento morfológico). Seleciona o perfil de limiares por tipo de preparo (`CONVENTIONAL` vs. `LIQUID_BASED`, com política explícita para preparo não especificado), valida o pacote morfométrico e registra eventuais alertas de qualidade de calibração externa (`calibration_qc_flags`) no rastro `R_STAGE0_MORPHOMETRY_INGESTION`.
- **Estágio 1 — Calibração Intra-Lâmina e Handshake WSI Externo:** resolve de forma pura unidade espacial (`measurement_unit`), perfil (`rule_profile`) e escala (`microns_per_pixel` real quando fornecido), pré-deriva `D2 (N/C)`, `D4 (Ic)`, `D7 (Hal)`, `D8 (IOD)` e `D10 (Icel)`, e calcula $A_{\text{ref}}$, $OD_{\text{ref}}$ e $E_{\text{ref}}$ a partir de células escamosas intermediárias normais da própria lâmina. Quando o payload informa `calibration_source == "external_wsi"` com referências válidas (`reference_a_um2`, `reference_od`, `reference_entropy > 0`), **preserva integralmente a calibração externa WSI sem aplicar *shrinkage* às constantes do CRIC** (`calibration_method = "external_wsi_calibration"`, `is_fallback_used = False`), mantendo `cellular_maturity` válida e propagando `qc_flags` para `InternalCalibrationSummary`. Em seguida, normaliza todas as instâncias em $A_{\text{rel}}$, $H_{\text{rel}}$, $E_{\text{rel}}$ e graus fuzzy $\mu_k$ (`D9`).
- **Estágio 2 — Morfometria Operacionalizável (Camada C):**
  - *Ramo 2A (Células Isoladas — Linhagem Escamosa):* separa o eixo epidérmico/baixo grau ($A_{\text{rel}}$ 2,5–3,0x para `ASC-US`; $\ge 3,0\text{x}$ para `LSIL` com halo/multinucleação ou `min_mu_area_lsil_without_cytopathy` lido do YAML) do eixo basal/alto grau (**fronteira unificada `N/C >= 0,50`**, contorno irregular $I_c \ge 0,12$ / solidez $\le 0,88$, hipercromasia para `HSIL`/`ASC-H`, diátese tumoral para `HSIL com características suspeitas de invasão`, e pleomorfismo/macronucléolo para `CEC`).
  - *Ramo 2B (Aglomerados — Linhagem Glandular):* exige **arquitetura glandular positiva** (`has_positive_glandular_architecture`: sobreposição 3D combinada a perda de favo de mel, rosetas, *feathering* ou paliçada, ou `glandular_origin` explícita) ou atipia nuclear marcante/macronucléolo para enquadrar `AGC` (NOS/endocervical/endometrial/favorecendo neoplasia), `AIS` e `Adenocarcinoma` (com especificação anatômica). HCGs puramente escamosos (sincícios de HSIL) sem arquitetura glandular positiva **não** disparam falsos positivos de `AGC` ou `AIS`.
- **Estágio 3 — Incerteza, Contagem Celular (Regra R5) e Diagnóstico Diferencial:** avalia se candidatas a alto grau somam $\ge 10$ células (ou possuem confirmação inequívoca) para confirmar `HSIL`, ou se ficam entre 1 e 9 células (rebaixamento determinístico para `ASC-H`). Aplica proteções de diagnóstico diferencial para atrofia (`_is_slide_atrophic` rejeita células com cariomegalia franca `ratio_area_normalized > 1,45` para evitar falsos bloqueios de HSIL), metaplasia atípica, dessecamento e incerteza/abstenção do classificador.
- **Estágio 4 — Agregação de Lâmina e Hierarquia de Gravidade (Camada B — Regras R1 a R4):** aplica **R1** (gravidade máxima), **R2** (supressão intra-linhagem), **R3** (exceção legítima de coexistência `LSIL + ASC-H` na linhagem escamosa) e **R4** (independência inter-linhagem estrita: `active_lineages_count >= 2` entre Escamosa, Glandular e Outras Neoplasias Malignas).
- **Estágio 5 — Adequabilidade Dinâmica (Camada A) e Qualificadores (Camada D):**
  - *Camada A:* qualquer atipia epitelial ou neoplasia revoga insatisfatoriedade por baixa celularidade ou obscurecimento (precedência crítica). Em `NILM`, aplica limiares dinâmicos de celularidade (**`8.000`** células para Citologia Convencional/CPS; **`5.000`** células para Citologia em Meio Líquido/CML ou fallback) e obscurecimento (`50%–75%` parcial; `> 75%` insatisfatório). Avalia o componente da Zona de Transformação (`>= 10` células).
  - *Camada D:* anexa organismos microbiológicos, alterações reativas, células glandulares benignas pós-histerectomia e a regra numérica de células endometriais em mulheres com idade $\ge 45$ anos (distinguindo fase menstrual fisiológica, benignidade confirmada, benignidade não confirmada e atipia endometrial).
- **Estágio 6 — Formatação Canônica, Mapeamento INCA e Desacoplamento:** empacota os **6 blocos canônicos** do `BethesdaDiagnosticReport` (`extra="forbid"`), traduz categorias e qualificadores para a Nomenclatura Brasileira do INCA (incluindo nota endometrial diferenciada para contexto benigno vs. atípico) e mantém a Camada E (`guidelines/clinical_management.py`) estritamente desacoplada.

---

## 5. Garantias de Segurança Clínica, Integração WSI e Engenharia (`P0.1–P1.5`)

As melhorias consolidadas na Tarefa 1 (ver [`../relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](../relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md)) estabeleceram as seguintes garantias verificadas por testes automatizados:

- **Camada E segura e completa (`P0.1` — `guidelines/clinical_management.py`):** trata `AdequacyStatus.REJECTED` antes de qualquer categoria (conduta imediata de nova coleta/regularização pré-analítica), cobre todas as **18 categorias Bethesda canônicas** e variantes com precedência `URGENT > HIGH_RISK > GLANDULAR > LSIL > ASC_US > NILM`, considera `hpv_dna_positive`, `previous_abnormal_history` e `patient_age`, e aplica *fail-safe* com `ValueError` para laudos satisfatórios sem categorias ou categorias não reconhecidas (impedindo queda silenciosa em `NILM`). Permanecendo 100% desacoplada do motor e da GUI (validado por teste AST).
- **Handshake oficial de calibração WSI, perfil opt-in e invariância *cross-lab* (`P0.2`):** `SlideInputData` aceita opcionalmente `measurement_unit`, `rule_profile` (`'standard_bethesda'`, `'upstream_calibrated'` ou opt-in `'upstream_wsi_calibrated'` para o bloco `external_wsi_calibration`), `calibration_source`, `reference_a_um2`, `reference_od`, `reference_entropy`, `reference_cells_count` e `calibration_qc_flags` (mantendo aliases retrocompatíveis `reference_nuclear_area`, `reference_optical_density`, `reference_chromatin_entropy` para a suíte 5-Fold CV); `InternalCalibrationSummary` expõe `qc_flags`. Sob `calibration_source="external_wsi"`, a referência externa é usada diretamente sem *shrinkage* para o CRIC (`cohort_anchor_weight_full: 0.0`) — mantendo classificação idêntica e mesmo $H_{\text{rel}}$ em variações simuladas de coloração (`0,55x`, `1,0x`, `1,75x` e `1,80x`), com 100% de retrocompatibilidade para payloads legados (`calibrate=False`).
- **Eliminação de FPs glandulares em HCG escamoso (`P0.3`):** Ramo 2B exige `has_positive_glandular_architecture` (sobreposição 3D + sinal glandular genuíno ou `glandular_origin` explícita) para `AGC`/`AIS`, evitando falsos positivos sobre sincícios escamosos de HSIL e preservando `13/13` clusters glandulares verdadeiros.
- **Nota endometrial INCA sem contradição (`P0.4`):** `format_endometrial_cell_note_inca(patient_age, is_benign=...)` diferencia células endometriais benignas, atípicas (`is_benign=False`, enquadradas como AGC endometrial) e sem confirmação explícita (`is_benign=None`).
- **Imutabilidade de entrada e *thread-safety* (`P1.4`):** `evaluate_slide()` cria cópia profunda (`model_copy(deep=True)` / `copy(deep=True)`) da entrada e não armazena estado mutável por lâmina em `self`, garantindo determinismo idêntico sob execução concorrente (`ThreadPoolExecutor` com 8 threads).
- **Refinamentos normativos e `cv_od` (`P1.5`):** Regra R4 restrita a `active_lineages_count >= 2`, fronteira unificada `N/C >= 0,50`, limiar `min_mu_area_lsil_without_cytopathy` carregado de `thresholds.yaml`, proteção em `_is_slide_atrophic` para `ratio_area_normalized > 1,45`, e suporte opcional a `cv_od` em `CellInstance` (com nota empírica em `thresholds.yaml` sobre o comportamento inverso de `E_rel` em HSIL, `AUC = 0,348`).
- **Web GUI auditável e protegida contra XSS (`P1.1` — `web_gui/`):** escapamento HTML via `escapeHtml(...)` em todos os campos dinâmicos, timeline com os **7 estágios (0–6)**, limiar dinâmico de celularidade (**`8.000`** para CPS vs. **`5.000`** para CML), unidade dinâmica (`µm²` / `px²`), tabela de células corrigida (`ratio_*_normalized`, `Ic (D4)`, núcleos órfãos exibidos como `"—"`), tabela de aglomerados corrigida (`num_cells`, `nuclear_overlapping_ratio`, `loss_of_honeycomb`, `has_rosettes`, `has_feathering`, `has_palisading`) e badge dinâmico `v2.2.0`.

---

## 6. Como Executar

### Pré-requisitos
- Python 3.9+ (3.10+ recomendado)
- `pydantic>=1.10.0` e `pyyaml>=6.0.0` (`pip install -r requirements.txt`)
- *(Opcional — apenas para o módulo diferenciável em PyTorch e scripts experimentais)*: `torch` (e `matplotlib`/`scikit-learn` para geração de gráficos/PDFs).

### Executando a Demonstração e o Pipeline Mockado

```powershell
# Windows PowerShell 5.1 (dentro de engine_pipeline/)
$env:PYTHONIOENCODING = "utf-8"
python main.py
python run_mock_pipeline.py
```

```bash
# Linux / macOS (bash, dentro de engine_pipeline/)
python3 main.py
python3 run_mock_pipeline.py
```

### Executando a Interface Gráfica Interativa (Web GUI)

```powershell
# Inicia o servidor HTTP da GUI (porta 8080 padrão)
$env:PYTHONIOENCODING = "utf-8"
python gui_server.py 8080
```

Em seguida, abra o navegador em `http://localhost:8080`.

### Executando a Bateria de Testes Unitários e a Validação Científica

```powershell
# Windows PowerShell 5.1 (dentro de engine_pipeline/)
$env:PYTHONIOENCODING = "utf-8"

# 1. Testes unitários do motor de regras (50/50 testes)
python tests/test_rules_engine.py

# 2. Testes unitários standalone da Camada E — conduta clínica desacoplada (11/11 testes)
python tests/test_clinical_management.py

# 3. Testes do motor diferenciável PyTorch — requer PyTorch (10/10 testes)
python -m unittest tests/test_differentiable_rules_engine.py

# 4. Benchmark estratificado de completude ontológica (35 JSONs, 287 células, 13 clusters, 45/45 regras)
python tests/validation/evaluate_groundtruth.py

# 5. (Opcional — requer PyTorch e data/cric_morfometry/) Demo Nested 5-Fold OOF do motor diferenciável
python experiments/train_differentiable_rules_demo.py

# 6. (Opcional — requer data/cric_morfometry/ local; emite SKIPPED se ausente)
python tests/test_scientific_validation_cric.py
python tests/cric_csv_evaluation/evaluate_cric_csv_benchmark.py
```

```bash
# Linux / macOS (bash, dentro de engine_pipeline/)
python3 tests/test_rules_engine.py
python3 tests/test_clinical_management.py
python3 -m unittest tests/test_differentiable_rules_engine.py
python3 tests/validation/evaluate_groundtruth.py
```

---

## 7. Benchmarks de Validação (Sintético Estratificado e Base Real CRIC)

### 7.1. Verificação Sintética Estratificada (`N = 35` JSONs — Completude Ontológica e Não-Regressão)

O diretório `data/mocked_jsons/` e a suíte `tests/validation/` contêm **35 lâminas sintéticas estratificadas** (`287` células individuais e `13` clusters glandulares 3D) projetadas por **Particionamento de Equivalência e Teorema de Dilworth**. **Nota metodológica:** por serem casos sintéticos construídos sobre a própria especificação normativa do TBS 2014, o `100%` obtido aqui caracteriza **verificação formal de conformidade, completude ontológica e não-regressão de software** (e não validação clínica externa):
- **Estratos E1 a E6 (`MOCK_SLIDE_01` a `MOCK_SLIDE_30`, 5 lâminas/estrato):** cobrem adequabilidade/rejeição (`E1`), baixo grau `ASC-US`/`LSIL` e revogação (`E2`), `ASC-H` e coexistência `LSIL + ASC-H` da Regra R3 (`E3`), `HSIL` populacional $\ge 10$, inequívoco e suspeita de invasão (`E4`), `CEC` queratinizante e não-queratinizante (`E5`), e lesões glandulares/sincrônicas `AGC`, `AIS` e `Adenocarcinoma endocervical` da Regra R4 (`E6`).
- **Estrato E7 de Completude Taxonômica Mínima (`MOCK_SLIDE_31` a `MOCK_SLIDE_35`, $\Delta N_{\min} = 5$ lâminas):** cobre a cadeia estrita das subcategorias glandulares restantes e `Outras neoplasias malignas`, atingindo:
  - **18/18 (`100,0%`)** das Categorias Canônicas do Sistema Bethesda;
  - **3/3 (`100,0%`)** dos Estados de Adequabilidade e **3/3 (`100,0%`)** das Categorizações Gerais;
  - **45/45 (`100,0%`)** das Regras Formais (`rule_id`) do motor;
  - **`100,00%`** de Acurácia, Sensibilidade, Especificidade, F1-Score, `MCC = 1,0000` e `QWK = 1,0000` por célula (`287/287`), por cluster (`13/13`) e por lâmina (`35/35`).

Dados de referência e relatório completo em [`tests/validation/mocked_30_ground_truth.json`](tests/validation/mocked_30_ground_truth.json) e [`tests/validation/validation_30_evaluation_report.json`](tests/validation/validation_30_evaluation_report.json).

### 7.2. Benchmark Empírico na Base Real CRIC Cervix (`N = 400` Lâminas / `3.224` Células)

Avaliação estatística restrita às `3.224` células pareadas entre os `400` JSONs de morfometria e o CSV original do CRIC:

- **Avaliação Principal — 5-Fold Out-of-Fold CV sem *Data Leakage* (`N = 400` / `3.224`, [`cric_cv_evaluation_report.md`](tests/cric_csv_evaluation/results/cric_cv_evaluation_report.md)):**
  - *Motor Determinístico Calibrado (11 limiares monotônicos intra-fold, âncoras não-supervisionadas):* Acurácia **`70,00%`** (`280/400`) por lâmina (**`QWK = 0,8743`**, **`Macro-F1 = 70,66%`**) e **`70,56%`** por célula pós-R5 (**`QWK = 0,8723`**, **`Macro-F1 = 63,89%`**, `HSIL Sens = 65,46%`).
  - *Zero-Shot Normativo (`0` parâmetros ajustados no CRIC):* Acurácia `46,25%` por lâmina (`QWK = 0,6250`) e `47,15%` por célula (`QWK = 0,6074`).
- **Avaliação Histórica em Ressubstituição (*In-Sample*, [`cric_csv_evaluation_report.md`](tests/cric_csv_evaluation/results/cric_csv_evaluation_report.md)):** *(limiares estáticos de `thresholds.yaml` avaliados sobre as mesmas 400 imagens usadas na calibração — sujeita a otimismo *in-sample*; no perfil legado CRIC, as regras de CEC sobre `n = 21` lâminas utilizam `obscuration_percentage` como proxy empírico de fundo sujo)*:
  - *Por Lâmina — 6 classes Bethesda (`N = 400`):* Acurácia `72,75%` (`291/400`), `QWK = 0,8920`, `Macro-F1 = 74,09%`, `MCC = 0,6297`, Acurácia Adjacente (±1 nível) `97,50%`, `CEC F1 = 92,31%`.
  - *Cortes Clínicos Binários (Lâmina, `N = 400`, in-sample):* Corte 1 (`>= ASC-US` vs. `NILM`): Sensibilidade `97,35%`, Especificidade `91,67%`, VPP `98,51%` (`MCC = +0,8670`); Corte 3 (`>= ASC-H` vs. `< ASC-H`): Sensibilidade `98,67%`, Especificidade `98,15%`, VPN `99,69%`, F1 `95,48%` (`MCC = +0,9448`).
  - *Por Célula (`N = 3.224`, in-sample):* Acurácia `71,81%` no Estágio 2 (`QWK = 0,8748`) e `72,15%` pós-Regra R5 (`QWK = 0,8749`, `Macro-F1 = 66,11%`).

---

## 8. Motor de Regras Diferenciável Bethesda (`PyTorch nn.Module`)

Em paralelo ao `BethesdaDeterministicRuleEngine` (que permanece **100% intacto** para emissão de laudos clínicos completos), o módulo [`engine/differentiable_rules_engine.py`](engine/differentiable_rules_engine.py) e o treinador [`engine/differentiable_trainer.py`](engine/differentiable_trainer.py) implementam uma **camada neurossimbólica diferenciável** das regras escamosas Bethesda (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`):

- **Arquitetura Contínua (`BethesdaDifferentiableRuleEngine`):**
  - Consome **`19` atributos morfométricos celulares** (`CELL_FEATURE_NAMES`). A área celular relativa `rel_cell_area` (`Ac / A_ref`) utiliza a mediana nuclear intra-lâmina `A_ref` (conforme TBS 2014 Seção 6.1 / Apêndice A.5 e `external_wsi_calibration`), divergindo intencionalmente da âncora fixa `750 px²` mantida apenas no caminho legado CRIC do motor determinístico.
  - Avalia **`24` predicados fuzzy contínuos nomeados** (`PREDICATE_NAMES`) via $\sigma((a - t)/T)$, combinados por **t-norma produto algébrico** ($A \cdot B$), **t-conorma soma probabilística** ($A + B - A \cdot B$), **negação padrão** ($1 - A$) e **pesos de potência** $w = 2\cdot\sigma(\theta) \in (0, 2)$ (`0 -> 0`, `1 -> 1`, preservando a dualidade de De Morgan).
  - **Segurança clínica pré-analítica (`evaluate_slide_differentiable`):** executa o portão do Estágio 0 antes da inferência contínua — lâminas rejeitadas (`is_rejected`, `is_broken`, sem identificação) ou vazias (`cells=[]`) **nunca** retornam `NILM` (`predicted_class=None`, `adequacy_status=REJECTED` ou `UNSATISFACTORY`).
  - Implementa em PyTorch o **Estágio 2A celular**, o **Estágio 3 (Regra R5 contínua)** e a **agregação em nível de lâmina (Regras R1–R3)**, compatível com `CrossEntropyLoss`, perda ordinal esperada alinhada ao QWK e `BCEWithLogitsLoss` multirrótulo (preservando a coexistência legítima `LSIL + ASC-H` em `MOCK_SLIDE_15`).
- **Protocolo Nested 5-Fold OOF sem *Data Leakage* (`N = 400` lâminas / `3.224` células CRIC):**
  - Partindo do perfil inicial `standard_bethesda` — que combina referenciais da literatura TBS 2014 (`2,5x`, `3,0x`, `N/C 0,50`, `10` células) e priores heurísticos operacionais para predicados contínuos sem valor numérico fechado no TBS 2014, **sem treinamento supervisionado prévio nos folds de avaliação** — e com âncoras $(A_{\text{ref}}, OD_{\text{ref}}, E_{\text{ref}})$ estimadas exclusivamente nos 3 folds de treino (1 fold `dev` interno para *Early Stopping* + 1 fold `test` trancado), o motor diferenciável elevou o desempenho celular pós-R5 de **`58,22%` (`Macro-F1 = 42,56%`, `QWK = 0,6942`)** para **`70,81%` (`Macro-F1 = 62,82%`, `QWK = 0,8718`)** (`+20,26 pp` em `Macro-F1`), e por lâmina de **`53,25%` (`QWK = 0,7272`)** para **`68,25%` (`Macro-F1 = 63,85%`, `QWK = 0,8213`)** — ver [`../relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf`](../relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf).
- **Verificação (`10/10` testes):** [`tests/test_differentiable_rules_engine.py`](tests/test_differentiable_rules_engine.py) valida fluxo de gradientes (`loss.backward()`), identidades fuzzy, congelamento seletivo, bloqueio pré-analítico/vazio sem falso `NILM`, loops Adam/SGD (CE/BCE), agregação R3/R5, 6 classes prototípicas, cegueira a rótulos nas âncoras do CRIC e preservação dos invariantes arquiteturais.

### Documentação Relacionada

- **Artigo científico em LaTeX:** [`docs/latex/README.md`](docs/latex/README.md) ([`docs/latex/main.tex`](docs/latex/main.tex) e [`docs/latex/referencias.bib`](docs/latex/referencias.bib))
- **Catálogo de experimentos:** [`experiments/README.md`](experiments/README.md)
- **Benchmarks Externos APCDATA & CRIC Pred:** [`../relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/relatorio.md`](../relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/relatorio.md) ([`PDF`](../relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/relatorio_apcdata_cric_pred.pdf))
- **Relatório do Motor Diferenciável (PDF):** [`../relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf`](../relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf)
- **Pipeline de extração e calibração WSI:** [`../segmentation_pipeline/README.md`](../segmentation_pipeline/README.md)
- **Visão geral unificada e backlog:** [`../README.md`](../README.md) · [`../BACKLOG_TECNICO_AGENTE.md`](../BACKLOG_TECNICO_AGENTE.md)
