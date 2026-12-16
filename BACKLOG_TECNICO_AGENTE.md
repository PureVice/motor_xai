# Backlog Técnico Priorizado — Guia de Execução para Agente de Código (`motor_xai`)

Este documento contém orientações técnicas cirúrgicas para um agente de engenharia executar, validar e entregar o backlog priorizado de bugs, integração e documentação do repositório `motor_xai` (baseado originalmente no commit `7a7bfce` e atualizado em `2026-12-16`).

---

## Quadro-Resumo de Status do Backlog

| Item | Descrição Resumida | Status | Referência / Observação |
| :--- | :--- | :--- | :--- |
| **P0.1** | Segurança clínica na Camada E (`clinical_management.py`) | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P0.2** | Handshake oficial de calibração WSI (`segmentation_pipeline` ↔ `engine_pipeline`) | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P0.3** | Falsos positivos `AGC`/`AIS` no Ramo 2B (HCG escamoso vs. glandular) | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P0.4** | Nota INCA contraditória para células endometriais atípicas ($\ge 45$ anos) | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P1.1** | Web GUI (`app.js` / `index.html`): tabelas, 7 estágios (0–6), XSS e limiares | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P1.2** | Cálculo ordinal de QWK e conclusões atualizadas no Notebook CRIC | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P1.3** | Mascaramento de FPs glandulares e lacunas nas suítes de benchmark | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P1.4** | Eliminação de estado mutável e mutação *in-place* (*thread-safety*) | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P1.5** | Precisão normativa (`R4`, `N/C >= 0,50`, atrofia, `cv_od`, exports e YAML) | **[CONCLUÍDO]** | Tarefa 1 (`2026-12-04`) — [`relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) |
| **P2.1** | Correção das referências em `engine_pipeline/docs/latex/referencias.bib` | **[CONCLUÍDO — 2026-12-10]** | Sprint documental (verificado diretamente nos PDFs locais) |
| **P2.2** | Correção e atualização científica de `engine_pipeline/docs/latex/main.tex` | **[CONCLUÍDO — 2026-12-10]** | Sprint documental (TikZ, Proposição 1, §4.4, Seção 6 CRIC/WSI) |
| **P2.3** | Documentação de API em `segmentation_pipeline/docs/referencia-api.md` | **[CONCLUÍDO — 2026-12-10]** *(parte documental)* | Subitem opcional de performance `Patch.to_json(collected=None)` em `extract.py` mantido como melhoria pendente (sprint estritamente documental) |
| **P2.4** | Evolução científica (Etapa 2: Cellpose/YOLO por instância, WSI multicêntrica, extratores de clusters, Agregador) | **[ABERTO — Etapa 2 / Escopo Futuro]** | Aguardando dados externos / solicitação explícita do usuário |

---

## 0. Contexto Rápido e Regras Invioláveis para o Agente

O repositório está dividido em duas pipelines independentes na raiz:
- `segmentation_pipeline/` — Extração morfométrica (`extract.py`), calibração óptica/WSI (`calibration.py`), scripts de benchmark e testes.
- `engine_pipeline/` — Motor de regras determinístico Bethesda/INCA (`engine/rules_engine.py`, `schemas/models.py`, `config/thresholds.yaml`), módulo paralelo diferenciável em PyTorch (`engine/differentiable_rules_engine.py`, `engine/differentiable_trainer.py`), mapeamento INCA (`mappings/inca_mapping.py`), diretrizes clínicas (`guidelines/clinical_management.py`), Web GUI (`gui_server.py`, `web_gui/`), documentação LaTeX e testes.

### Invariantes Arquiteturais (NÃO QUEBRAR)
1. **Desacoplamento entre pipelines:** `segmentation_pipeline/` e `engine_pipeline/` **não podem** passar a ter `import` obrigatório entre si. A integração ocorre exclusivamente via contrato JSON (`SlideInputData`).
2. **Desacoplamento da Camada E:** `engine_pipeline/guidelines/clinical_management.py` **nunca** deve ser importado por `engine/rules_engine.py` nem por `gui_server.py`.
3. **Retrocompatibilidade total:**
   - Payloads legados (`calibrate=False`, sem campos novos de calibração WSI) devem continuar funcionando sem erro de validação Pydantic.
   - `BethesdaDiagnosticReport` usa `extra="forbid"`; qualquer alteração no schema de saída deve manter todos os 6 blocos canônicos intactos.
4. **Atenção especial à cobertura de `rule_id`s em `evaluate_groundtruth.py`:**
   - `engine_pipeline/tests/validation/evaluate_groundtruth.py` faz varredura via regex em `engine/rules_engine.py` por ocorrências de `rule_id="..."` para medir cobertura ontológica (`45/45`). Se você criar novos `rule_id`s no motor, **ou** exercite-os no conjunto estratificado / testes, **ou** verifique o impacto no relatório de cobertura.
5. **Compatibilidade Pydantic v1 e v2:** `engine_pipeline/schemas/models.py` suporta ambos via flag `PYDANTIC_V2`. Mantenha esse padrão ao adicionar campos ou validadores.
6. **Ambiente Windows PowerShell 5.1:** execute comandos com `;` (não `&&`) e force `$env:PYTHONIOENCODING="utf-8"` quando rodar scripts com saída Unicode.

### Fluxo de Trabalho Obrigatório por Tarefa
Para **cada** item (`P0.x`, `P1.x`, `P2.x`):
1. Leia os arquivos-alvo completos (ou as seções indicadas) antes de editar.
2. Implemente a correção de forma mínima, limpa e bem testada.
3. Escreva ou atualize testes unitários de regressão específicos para o bug corrigido.
4. Execute a bateria de regressão aplicável (Seção 1).
5. Somente avance para a próxima tarefa após todos os testes estarem verdes.

---

## 1. Bateria de Validação Contínua (Comandos de Referência)

Execute sempre que alterar `engine_pipeline/`:
```powershell
$env:PYTHONIOENCODING = "utf-8"
Push-Location engine_pipeline
python tests/test_rules_engine.py          # 50/50 testes unitários
python tests/test_clinical_management.py   # 11/11 testes da Camada E (desacoplada)
python -m unittest tests/test_differentiable_rules_engine.py  # 10/10 testes do motor diferenciável PyTorch
python run_mock_pipeline.py                # MOCK_SLIDE_15 -> output/laudo_canonico_output.json
python main.py                             # Casos Clínicos 1 e 2
python tests/validation/evaluate_groundtruth.py  # 35/35 lâminas, 287/287 células, 13/13 clusters, 18/18 categorias, 45/45 regras
Pop-Location
```

Execute sempre que alterar `segmentation_pipeline/`:
```powershell
$env:PYTHONIOENCODING = "utf-8"
Push-Location segmentation_pipeline
python tests/test_synthetic_extract.py     # 4/4 blocos sintéticos analíticos
python tests/test_calibration.py           # 7/7 blocos de calibração WSI, handshake P0.2 e P0.3
Pop-Location
```

> **Nota sobre a base CRIC:** Os diretórios `engine_pipeline/data/cric_morfometry/` e `engine_pipeline/data/cric_original_files/` estão no `.gitignore` e não vêm clonados por padrão. Só execute `evaluate_cric_csv_benchmark.py`, `test_scientific_validation_cric.py` ou `avaliar_novo_motor_xai.py` se o ambiente possuir a base CRIC (ex.: `$env:CRIC_DIR` configurado). Nunca confie em um `PASSOU` vazio quando houver 0 arquivos.

---

## 2. Prioridade 0 — Bugs Críticos de Segurança Clínica e Integração

Execute **primeiro e nesta ordem** (`P0.1 → P0.2 → P0.3 → P0.4`).

---

### [P0.1] [CONCLUÍDO] Corrigir falhas silenciosas de segurança clínica na Camada E (`clinical_management.py`)

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) (`11/11` testes em `engine_pipeline/tests/test_clinical_management.py`).

- **Arquivos-alvo:**
  - `engine_pipeline/guidelines/clinical_management.py` (`L17-L104`)
  - Novo arquivo de teste: `engine_pipeline/tests/test_clinical_management.py` (ou incluir bloco dedicado em `tests/test_rules_engine.py`)
- **Diagnóstico exato:**
  1. `L33`: checa apenas `report.adequacy.status == AdequacyStatus.UNSATISFACTORY`, omitindo `AdequacyStatus.REJECTED`. Uma amostra rejeitada pré-analiticamente (`bethesda_categories == []`) atravessa todos os `if`s e cai em `L99`, retornando **"Seguimento trienal de rotina (3 anos — NILM)"**.
  2. `L44`: `any(c in ["CEC", "Adenocarcinoma", "AIS"] for c in categories)` usa comparação exata e **perde 6 diagnósticos graves canônicos**:
     - `"Adenocarcinoma endocervical"`
     - `"Adenocarcinoma endometrial"`
     - `"Adenocarcinoma extrauterino"`
     - `"Adenocarcinoma (sem outra especificação / NOS)"`
     - `"HSIL com características suspeitas de invasão"`
     - `"Outras neoplasias malignas"` (incluindo variante com sufixo `": ..."`)
     Todos caem silenciosamente no retorno `NILM (3 anos)` em `L99`!
  3. `L20`: o parâmetro `previous_abnormal_history: bool = False` é aceito na assinatura, mas nunca usado; tampouco existe suporte opcional a `patient_age: Optional[int] = None` para diferenciar faixas etárias em `LSIL` / `ASC-US` / `AGC` de forma determinística.
- **O que implementar:**
  1. Tratar `AdequacyStatus.REJECTED` antes de qualquer categoria, retornando conduta imediata de **nova coleta / regularização pré-analítica** (sem atribuir seguimento de 3 anos).
  2. Refatorar os testes de categoria para cobrir **todas as 18 categorias canônicas** definidas em `schemas/models.py` (usando enums ou normalização robusta por prefixo/conjunto completo):
     - **Urgente (Colposcopia/Biópsia/Oncologia):** `CEC`, `AIS`, qualquer variante de `Adenocarcinoma*`, `HSIL com características suspeitas de invasão`, e `Outras neoplasias malignas*`.
     - **Alto Risco (Colposcopia ≤ 30 dias):** `HSIL`, `ASC-H`, `AGC favorecendo neoplasia`.
     - **Glandular (Colposcopia + avaliação endocervical/endometrial ≤ 30 dias):** qualquer `AGC*` restante.
     - **Baixo Grau (`LSIL`):** aplicar `previous_abnormal_history` (ex.: se histórico prévio alterado ou persistência, escalonar para colposcopia conforme INCA 2016) e opcionalmente `patient_age` (`< 25` vs `>= 25`).
     - **Incerteza (`ASC-US`):** considerar `hpv_dna_positive`, `previous_abnormal_history` e `patient_age` opcional (`25–29` vs `>= 30`).
     - **Fail-safe:** se `categories` não for `["NILM"]` e nenhuma regra casar, **jamais** cair silenciosamente em NILM — lançar `ValueError` ou retornar encaminhamento para revisão especializada.
  3. Manter `guidelines/clinical_management.py` desacoplado do motor.
- **Critérios de aceitação:**
  - Teste parametrizado cobrindo **todas as 18 categorias canônicas**, **os 3 `AdequacyStatus`** (`SATISFACTORY`, `UNSATISFACTORY`, `REJECTED`), e combinações de `hpv_dna_positive` e `previous_abnormal_history`.
  - Zero casos em que uma amostra rejeitada ou com neoplasia invasora/suspeita de invasão retorne conduta de NILM.

---

### [P0.2] [CONCLUÍDO] Implementar Handshake Oficial de Calibração WSI (`segmentation_pipeline` ↔ `engine_pipeline`)

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md) (`44/44` testes em `test_rules_engine.py`, `35/35` em `evaluate_groundtruth.py`, `7/7` blocos em `test_calibration.py`).

- **Referência obrigatória:** ler `segmentation_pipeline/docs/relatorios/integracao-novo-motor-xai.md` (Seções 3, 5 e 6 — Reclamações #1, #3 e #6).
- **Arquivos-alvo:**
  - `engine_pipeline/schemas/models.py` (`SlideInputData` `L520-L628`, `InternalCalibrationSummary` `L653-L671`)
  - `engine_pipeline/engine/rules_engine.py` (Estágio 0 `L274-L391` e Estágio 1 `L465-L852`)
  - `segmentation_pipeline/extract.py` (`Patch.to_json()` `L999-L1020`, `patches_to_json()` `L1961-L1982`, `validate_slide_input_payload()` `L1731-L1818`)
  - Testes em ambos os lados: `engine_pipeline/tests/test_rules_engine.py` e `segmentation_pipeline/tests/test_calibration.py`
- **Diagnóstico exato:**
  - Atualmente `SlideInputData` não tem campos para metadados de calibração WSI externa.
  - Em `rules_engine.py:495-540`, o motor detecta o upstream por heurística frágil (`instance_id.startswith(f"{patch_id}_C")` ou áreas inteiras `>= 150`) e usa constante hardcoded `cric_mpp = 0.228`.
  - Em `rules_engine.py:710-762`, o Estágio 1 **sobrescreve 100% dos `A_ref` e 68,8% dos `OD_ref`** da `calibration.py`, aplicando *shrinkage* para a âncora fixa do CRIC (`A_ref = 38.99 µm²`, `OD_ref = 0.49`, `E_ref = 3.35`). Em laboratórios mais claros (`OD_ref ≈ 0.27`), isso derruba a sensibilidade HSIL de **69,27% para 12,99%**.
- **Contrato a implementar (campos opcionais com default `None`/vazio para 100% de retrocompatibilidade):**
  1. Em `SlideInputData` (`engine_pipeline/schemas/models.py`):
     ```python
     measurement_unit: Optional[str] = Field(default=None, description="'um2' ou 'px2'")
     rule_profile: Optional[str] = Field(default=None, description="Ex.: 'standard_bethesda' ou 'upstream_calibrated'")
     calibration_source: Optional[str] = Field(default=None, description="Ex.: 'external_wsi', 'external_patch', None")
     reference_a_um2: Optional[float] = Field(default=None, gt=0, description="A_ref pré-calibrado (na unidade de measurement_unit)")
     reference_od: Optional[float] = Field(default=None, gt=0, description="OD_ref pré-calibrado (canal vermelho)")
     reference_entropy: Optional[float] = Field(default=None, gt=0, description="E_ref pré-calibrado")
     reference_cells_count: Optional[int] = Field(default=None, ge=0, description="Número de células intermediárias usadas na calibração externa")
     calibration_qc_flags: List[str] = Field(default_factory=list, description="Alertas QC de calibração externa (ex.: no_mpp_scale_uncalibrated, low_background)")
     ```
  2. Em `InternalCalibrationSummary` (`models.py:653-671`):
     - Adicionar campo opcional `qc_flags: List[str] = Field(default_factory=list)` (mantendo compatibilidade com todos os consumidores existentes).
  3. Em `segmentation_pipeline/extract.py` (`Patch.to_json()` e `patches_to_json()`):
     - Quando `calibration is not None`: emitir explicitamente `calibration_source="external_wsi"`, `measurement_unit=("um2" if self.mpp and self.mpp > 0 else "px2")`, `reference_a_um2` (quando finito e `> 0`), `reference_od`, `reference_entropy`, `reference_cells_count` e `calibration_qc_flags` (extraídos de `calibration`).
     - Atualizar `validate_slide_input_payload()` para validar esses campos opcionais quando presentes (finitos e `> 0`, `calibration_qc_flags` sendo lista de strings).
  4. Em `engine_pipeline/engine/rules_engine.py`:
     - **Estágio 0:** se `data.calibration_qc_flags` não for vazio, registrar um `ActivatedRuleTrace` informativo (ou anexar no `R_STAGE0_MORPHOMETRY_INGESTION` / `R_STAGE1_CALIBRATION` para não criar `rule_id` órfão em `evaluate_groundtruth.py` — verifique a cobertura!).
     - **Estágio 1:**
       - Priorizar `data.measurement_unit` explícito sobre a heurística de áreas inteiras; priorizar `data.rule_profile` explícito antes da heurística de prefixo `_C`/`_ORPHAN_N` (mantendo a heurística apenas como fallback legado quando os novos campos estiverem ausentes).
       - Quando `data.calibration_source == "external_wsi"` e `reference_a_um2`, `reference_od`, `reference_entropy` forem válidos (`> 0`):
         - Usar diretamente `a_ref = data.reference_a_um2`, `od_ref = data.reference_od`, `e_ref = data.reference_entropy` **sem qualquer shrinkage para constantes do CRIC (`0.49`)**.
         - Calcular `ratio_area_normalized = an / a_ref`, `ratio_od_normalized = od / od_ref`, `ratio_entropy_normalized = ent / e_ref` (ou preservar se consistentes) e `calibration_method = "external_wsi_calibration"`, `is_fallback_used = False`.
         - Não sobrescrever `cell.cellular_maturity` quando já vier preenchida e válida (`superficial`, `intermediária`, `parabasal`, `basal`) sob `external_wsi`, exceto quando `"indefinido"` ou vazia.
       - Usar `data.microns_per_pixel` real quando fornecido, em vez de `cric_mpp = 0.228` hardcoded.
- **Critérios de aceitação:**
  - **Teste de Invariância Cross-Lab (obrigatório em `test_rules_engine.py`):** pegar um conjunto de células calibradas com `calibration_source="external_wsi"` e escalar simultaneamente `optical_density_mean` e `reference_od` por `0.55x` (Lab Claro) e `1.80x` (Lab Escuro). O motor **deve** produzir exatamente a mesma classificação Bethesda, o mesmo `H_rel` e a mesma sensibilidade HSIL nos 3 domínios.
  - **Teste end-to-end JSON (`segmentation_pipeline/tests/test_calibration.py`):** gerar payload via `patches_to_json(..., calibrate=True)` e confirmar presença e validade de `calibration_source == "external_wsi"`, `reference_*`, `measurement_unit` e `calibration_qc_flags`.
  - **Regressão:** 38/38 testes unitários + 35/35 `evaluate_groundtruth.py` + 6/6 `test_calibration.py` passando.

---

### [P0.3] [CONCLUÍDO] Corrigir Falsos Positivos de `AGC` / `AIS` no Ramo 2B (HCG Escamoso vs. Glandular)

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Referência obrigatória:** `segmentation_pipeline/docs/relatorios/integracao-novo-motor-xai.md` (Seção 2.3 e Seção 6 — Reclamação #2).
- **Arquivos-alvo:**
  - `engine_pipeline/engine/rules_engine.py` (`L1800-L2067`)
  - `segmentation_pipeline/extract.py` (`L972-L995`, especialmente `has_palisading` em `L983`)
  - `engine_pipeline/tests/test_rules_engine.py`
- **Diagnóstico exato:**
  1. Em `rules_engine.py:1843`: `if has_architectural_atypia or has_hcg or has_marked_atypia:` permite que qualquer HCG (`is_hyperchromatic_crowded_group=True`) entre no bloco glandular.
  2. Em `L1925`: um sincício escamoso alongado de HSIL sem `loss_of_honeycomb`, sem `has_rosettes`, sem `has_feathering` e sem sobreposição 3D real (`overlapping_ratio = 0.035`) entra em **`AIS`** apenas por `nuclear_elongation_ratio >= 1.80`.
  3. Em `L2024`: qualquer outro HCG escamoso que não bate em Adeno/AIS/AGC-FN cai no `else:` e é classificado automaticamente como **`AGC_NOS`**, gerando `33–36/400` falsos positivos no CRIC e `10/10` (100%) nas Pseudo-WSIs.
  4. Em `segmentation_pipeline/extract.py:983`: `has_palisading: bool(elong >= 1.50)` usa apenas razão de eixos isolada sem checar coerência de orientação ($P_8$, `orientation_coherence`).
- **O que implementar:**
  1. Em `rules_engine.py` (Ramo 2B):
     - Definir explicitamente `has_positive_glandular_architecture`: exigir sobreposição 3D (`is_3d_overlapping` ou `nuclear_overlapping_ratio >= overlapping_ratio_min`) **E** ao menos um sinal glandular genuíno (`loss_of_honeycomb`, `has_rosettes`, `has_feathering`, `has_palisading`), **OU** `glandular_origin` explicitamente preenchida (`endocervical`/`endometrial`/`extrauterino`).
     - Um cluster que possui **apenas** `is_hyperchromatic_crowded_group=True` (sem arquitetura glandular positiva, sem `glandular_origin` e sem `has_macronucleoli`/`has_marked_nuclear_atypia`) é um **HCG inespecífico/escamoso** (sincício de HSIL) e **não deve** disparar `AIS` nem `AGC_NOS`!
     - Para `AIS` (`L1925`): exigir que `has_positive_glandular_architecture` (ou `has_mitoses`/`has_apoptotic_bodies` com sobreposição 3D + perda de favo/rosetas/feathering) seja verdadeira — nunca classificar `AIS` apenas por `nuclear_elongation_ratio >= 1.80` em cluster sem arquitetura glandular.
  2. Em `segmentation_pipeline/extract.py:983`:
     - Condicionar `has_palisading` a um critério menos ruidoso (ex.: `elong >= 1.50` **e** coerência de orientação $R \ge 0.65$ do `P8` sobre o cluster, além de `len(idx) >= 3`).
  3. **Verificação crítica contra regressão:** rodar `engine_pipeline/tests/validation/evaluate_groundtruth.py` e confirmar que todos os **13/13 clusters glandulares** dos 35 mocks continuam com **100% de acerto** (verifique quais campos cada mock glandular preenche em `generate_stratified_mock_dataset.py` antes de fechar a condição!).
- **Critérios de aceitação:**
  - Novo teste unitário reproduzindo exatamente o cluster HCG escamoso real do CRIC (`num_cells=67, od=0.838, overlapping_ratio=0.035, is_3d_overlapping=False, is_hyperchromatic_crowded_group=True, loss_of_honeycomb=False, has_rosettes=False, has_feathering=False, nuclear_elongation_ratio=1.90`): deve retornar `glandular_findings == []` (zero falso-positivo `AGC`/`AIS`).
  - `13/13` clusters em `evaluate_groundtruth.py` + `38/38` testes unitários passando.

---

### [P0.4] [CONCLUÍDO] Corrigir Nota INCA Contraditória para Células Endometriais Atípicas ($\ge 45$ anos)

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Arquivos-alvo:**
  - `engine_pipeline/engine/rules_engine.py` (`L3187-L3192`)
  - `engine_pipeline/mappings/inca_mapping.py` (`L110-L120`)
  - `engine_pipeline/tests/test_rules_engine.py`
- **Diagnóstico exato:**
  - Quando `patient_age >= 45` e `is_endometrial_cytologically_benign is False` (ex.: `MOCK_SLIDE_32`), o Estágio 5 define `endometrial_finding_text` corretamente como *"Presença de células endometriais atípicas..."*, porém o Estágio 6 (`rules_engine.py:3189`) chama incondicionalmente `format_endometrial_cell_note_inca(data.patient_age)`, que sempre devolve *"Presença de células endometriais **citologicamente normais** em mulher com X anos..."*.
- **O que implementar:**
  1. Atualizar `format_endometrial_cell_note_inca(patient_age: int, is_benign: Optional[bool] = True) -> str` em `inca_mapping.py`:
     - Se `is_benign is False`: retornar texto clínico consistente com atipia endometrial (ex.: *"Nota clínica obrigatória: Presença de células endometriais atípicas em mulher com {patient_age} anos (enquadrada como AGC de origem endometrial). Recomenda-se investigação endometrial direcionada."*).
     - Se `is_benign is None`: evitar afirmar "citologicamente normais" sem confirmação, ou indicar *"células endometriais (sem confirmação explícita de benignidade)"*.
     - Se `is_benign is True`: manter o texto atual idêntico (retrocompatível).
  2. Passar `is_benign=data.is_endometrial_cytologically_benign` na chamada em `rules_engine.py:3189`.
- **Critérios de aceitação:**
  - Teste unitário confirmando que, para `patient_age=52` e `is_endometrial_cytologically_benign=False`, nenhum item de `report.interpretation.inca_classification` contém `"citologicamente normais"`.
  - Regressão: 38/38 + 35/35 passando.

---

## 3. Prioridade 1 — Bugs Funcionais em Web GUI, Benchmarks, Concorrência e Regras

---

### [P1.1] [CONCLUÍDO] Corrigir `web_gui/app.js` e `web_gui/index.html` (Tabelas Quebradas, Timeline, XSS e Thresholds)

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Arquivos-alvo:**
  - `engine_pipeline/web_gui/app.js` (`L367-L606`)
  - `engine_pipeline/web_gui/index.html` (`L27`, `L49`, `L127`, `L206`, `L305-L347`)
- **Lista exata de bugs a corrigir:**
  1. **Tabela de células (`app.js:513-525`):**
     - Trocar `cell.area_relative` → `cell.ratio_area_normalized ?? (m1 / A_ref)`
     - Trocar `d4` (`cell.hyperchromasia_index` / fórmula inválida `od * std / OD_ref`) → `cell.irregularity_contour ?? Math.max(0, 1 - m2)` (a coluna do HTML em `index.html:315` é `Ic (D4)`!)
     - Trocar `cell.optical_density_relative` → `cell.ratio_od_normalized ?? ((cell.optical_density_mean ?? 1.0) / OD_ref)`
     - Trocar `cell.chromatin_entropy_relative` → `cell.ratio_entropy_normalized ?? ((cell.chromatin_entropy ?? 2.45) / E_ref)`
     - Ajustar `isAtypical`: `d1 >= 2.5 || d2 >= 0.5 || d4 >= 0.12`.
     - Tratar núcleos órfãos (`cell.nc_ratio === null && !cell.area_cell`) exibindo `"—"` em `N/C` em vez de `0.0%`.
  2. **Tabela de clusters (`app.js:550-561`):**
     - `cl.cell_count` → `cl.num_cells ?? 0`
     - `cl.overlapping_ratio` → `cl.nuclear_overlapping_ratio ?? 0`
     - `cl.honeycomb_loss_detected` → `cl.loss_of_honeycomb`
     - `cl.rosettes_detected` → `cl.has_rosettes`
     - `cl.feathering_detected` → `cl.has_feathering`
     - `cl.palisading_detected` → `cl.has_palisading`
  3. **Timeline XAI (`app.js:582-589`):** corrigir o mapa para os **7 estágios reais (`0..6`)**:
     - `0`: `"Estágio 0: Gate Pré-Analítico"`
     - `1`: `"Estágio 1: Calibração Interna"`
     - `2`: `"Estágio 2: Morfometria (2A/2B)"`
     - `3`: `"Estágio 3: Incerteza (R5) & Diferencial"`
     - `4`: `"Estágio 4: Agregação (R1–R4)"`
     - `5`: `"Estágio 5: Adequabilidade & Qualificadores"`
     - `6`: `"Estágio 6: Laudo Canônico & INCA"`
  4. **Unidade de `A_ref` e limiar dinâmico de celularidade (`app.js:369, 376-382`):**
     - Ler `calib.calibration_unit === "px2" ? "px²" : "µm²"`.
     - Determinar limiar de celularidade conforme `report.specimen_type`: `8000` se `"Convencional"`, senão `5000`.
  5. **Segurança XSS (`app.js:438, 444, 450, 468, 473, 479`):** usar `escapeHtml(...)` ou `textContent` nos valores dinâmicos inseridos em `innerHTML` (também exibir `other_malignant_findings` e `post_hysterectomy_glandular_finding` se presentes).
  6. **Textos desatualizados em `index.html`:**
     - `L27`: atualizar versão dinamicamente via `report.audit_log.engine_version` ou badge inicial `v2.2.0`.
     - `L49`: atualizar rótulo do preset 1 para condizer com `data/mock_morfometria_input.json` (`MOCK_SLIDE_15` = `LSIL + ASC-H`) ou ajustar o preset.
     - `L127`: `"Executando os 7 Estágios Determinísticos (0–6) do Bethesda..."`.
- **Critérios de aceitação:**
  - Subir `python engine_pipeline/gui_server.py`, testar `GET /api/presets` e `POST /api/evaluate` nos 4 presets + um payload com clusters glandulares (ex.: `MOCK_SLIDE_26.json`), confirmando que `Ic (D4)`, tabela de clusters, barra de celularidade CPS (`8.000`) e badges de estágio `0..6` renderizam corretamente sem erros de console.

---

### [P1.2] [CONCLUÍDO] Corrigir Bug do Cálculo de QWK e Conclusões Obsoletas no Notebook CRIC

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Arquivos-alvo:**
  - `engine_pipeline/tests/cric_csv_evaluation/generate_and_run_notebook.py` (`L252`, `L338`, `L362-L365`)
  - `engine_pipeline/tests/cric_csv_evaluation/cric_evaluation_notebook.ipynb`
- **Diagnóstico exato:**
  - Em `L252` e `L338`, `cohen_kappa_score(y_slide, y_hat_slide, weights="quadratic")` é chamado sobre strings sem `labels=CANONICAL_CLASSES`. O `scikit-learn` ordena as strings **alfabeticamente** (`ASC-H, ASC-US, CEC, HSIL, LSIL, NILM`), destruindo a ordem clínica e gerando `QWK = 0.5638` (lâmina) e `0.6039` (célula) em vez dos valores ordinais reais (`0.8934` e `0.8749`).
  - Em `L362-L365`, a Célula 13 ainda tem markdown antigo citando `"20,50%"` / `"31,39%"` / `"QWK = 0.4657"`.
- **O que implementar:**
  1. Em `generate_and_run_notebook.py`, trocar `L252` e `L338` para:
     ```python
     qwk_slide = cohen_kappa_score(y_slide, y_hat_slide, labels=CANONICAL_CLASSES, weights="quadratic")
     # e
     qwk_cell = cohen_kappa_score(y_cell, y_hat_cell, labels=CANONICAL_CLASSES, weights="quadratic")
     ```
  2. Atualizar o markdown da Célula 13 para gerar/referenciar dinamicamente os números reais ou refletir os resultados v2.2.0 (`73.00%` lâmina / `QWK 0.8934`, `71.81%–72.15%` célula / `QWK 0.8749`, Corte 3 Sens `98.67%` / Spec `97.85%`).
  3. Rodar `generate_and_run_notebook.py` para regenerar `cric_evaluation_notebook.ipynb` (ou editar o `.ipynb` diretamente mantendo células consistentes se `nbformat` não estiver instalado).
- **Critérios de aceitação:**
  - Teste rápido validando que `cohen_kappa_score(y, y_hat, labels=CANONICAL_CLASSES, weights="quadratic")` coincide com `cohen_kappa_score(y.map(ORDINAL_MAP), y_hat.map(ORDINAL_MAP), weights="quadratic")`.

---

### [P1.3] [CONCLUÍDO] Corrigir Mascaramento de FPs Glandulares e Lacunas nas Suítes de Benchmark

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Arquivos-alvo:**
  - `engine_pipeline/tests/cric_csv_evaluation/evaluate_cric_csv_benchmark.py` (`L60-L66`)
  - `engine_pipeline/tests/test_scientific_validation_cric.py`
  - `engine_pipeline/tests/validation/evaluate_groundtruth.py` (`L47-L65`)
  - `engine_pipeline/tests/validation/generate_stratified_mock_dataset.py` (`Tuple` import)
- **O que implementar:**
  1. Em `evaluate_cric_csv_benchmark.py`: não silenciar categorias glandulares como `"NILM"` sem rastreio — manter a normalização escamosa separada **e** contabilizar explicitamente `glandular_false_positives_count` e `glandular_false_positive_slides` no relatório JSON/MD.
  2. Em `test_scientific_validation_cric.py`: se `data/cric_morfometry/` não existir ou tiver `0` JSONs, falhar explicitamente (ou pular com `pytest.skip` / mensagem explícita `SKIPPED: base CRIC ausente`), **nunca** imprimir `PASSOU` sobre loops vazios.
  3. Em `evaluate_groundtruth.py`: incluir `"Outras neoplasias malignas"` em `SLIDE_ORDINAL_SEVERITY` (e revisar referências textuais antigas a `"30 lâminas"` onde já existem `35`).
  4. Em `generate_stratified_mock_dataset.py`: importar `Tuple` em `from typing import ...` para não depender apenas de `from __future__ import annotations`.

---

### [P1.4] [CONCLUÍDO] Eliminar Estado Mutável e Mutação In-Place em `BethesdaDeterministicRuleEngine`

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Arquivos-alvo:**
  - `engine_pipeline/engine/rules_engine.py` (`L114-L116`, `L187-L268`, `L540`, `L712`, `L850-L851` e demais leituras de `self._last_*`)
  - `engine_pipeline/tests/test_rules_engine.py`
- **Diagnóstico exato:**
  - `evaluate_slide()` recebe um `SlideInputData` e muta `data.cells` in-place durante o Estágio 1 (`L547-L588`, `L775-L810`).
  - O motor guarda estado por lâmina na própria instância (`self._last_calibration_summary`, `self._last_calibrated_slide_id`, `self._last_px_anchor_area`, `self._last_is_upstream_pipeline`), o que não é *thread-safe* quando compartilhado globalmente em `gui_server.py` (ou em `ThreadPoolExecutor`).
- **O que implementar:**
  1. Em `evaluate_slide()`, quando `slide_input` já for `SlideInputData`, fazer cópia profunda (`slide_input.model_copy(deep=True)` em Pydantic v2 ou `slide_input.copy(deep=True)` em v1) antes do Estágio 0.
  2. Passar o contexto de calibração (`calibration_summary` / `is_upstream_pipeline` / `px_anchor_area`) explicitamente entre os métodos `_stage_1` → `_stage_2` em vez de armazenar estado mutável em `self._last_*` (ou manter atributos somente se estritamente necessário, nunca lendo estado de `self` no meio do pipeline).
- **Critérios de aceitação:**
  - Novo teste unitário confirmando que passar um `SlideInputData` para `evaluate_slide()` **não** muta os campos do objeto original.
  - Novo teste de concorrência (`ThreadPoolExecutor` com 8 threads avaliando lâminas heterogêneas CPS/CML/upstream simultaneamente) confirmando determinismo 100% idêntico à execução sequencial.

---

### [P1.5] [CONCLUÍDO] Precisão Normativa, Regras de Borda e Limpeza de Contrato (`rules_engine.py` / `thresholds.yaml`)

> **Status:** **[CONCLUÍDO]** na Tarefa 1 (`2026-12-04`) — ver [`relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md`](relatorios/2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md).

- **Arquivos-alvo:**
  - `engine_pipeline/engine/rules_engine.py` (`L135-L171`, `L955`, `L1286`, `L1412`, `L1668`, `L2734`)
  - `engine_pipeline/config/thresholds.yaml`
  - `engine_pipeline/schemas/__init__.py` e `engine_pipeline/mappings/__init__.py`
- **O que implementar:**
  1. **Regra R4 (`rules_engine.py:2734`):** trocar `elif active_lineages_count >= 2 or len(final_bethesda_categories) >= 2:` para `elif active_lineages_count >= 2:`. Motivo: `["LSIL", "ASC-H"]` é coexistência **intra-linhagem** regida por **R3**, não independência inter-linhagem (**R4**). *(Verificar se algum teste ou `laudo_canonico_output.json` espera R4 nesse caso e atualizar `output/laudo_canonico_output.json` via `run_mock_pipeline.py`.)*
  2. **Limiar hardcoded (`rules_engine.py:1668`):** ler `min_mu_area_lsil_without_cytopathy` de `self.universal_constants.get("low_grade_count", {})` em vez de `0.55` fixo.
  3. **Fronteira `N/C = 0.50` (`rules_engine.py:1412`):** alinhar explicitamente código e documentação (`README.md` diz `>= 0.50`, código usa `> 0.50`); conferir impacto em `test_rules_engine.py` e `evaluate_groundtruth.py` antes de alterar o operador.
  4. **Atrofia (`rules_engine.py:135-L171`, Reclamação #4):** em `_is_slide_atrophic`, além da substring `"parabasal"`/`"basal"`, verificar que o núcleo da célula não seja francamente aumentado (`ratio_area_normalized <= 1.45` quando disponível) para evitar falsos bloqueios de HSIL.
  5. **Direção de `E_rel` (Reclamação #5):** investigar/documentar em `thresholds.yaml` e `rules_engine.py` o comportamento inverso de `chromatin_entropy` em HSIL (`AUC = 0.348`), adicionando suporte opcional a `cv_od` em `CellInstance` (`schemas/models.py`) e emissão de `cv_od` em `segmentation_pipeline/extract.py:to_json()` para uso futuro sem quebrar limiares vigentes.
  6. **Exports faltantes:** exportar `SpecimenPreparation` e `OtherMalignantBethesdaCategory` em `engine_pipeline/schemas/__init__.py`, e `format_endometrial_cell_note_inca` em `engine_pipeline/mappings/__init__.py`.
  7. **Parâmetros mortos em `thresholds.yaml`:** documentar claramente (ou remover/conectar) chaves atualmente não lidas (`allow_morphometric_unequivocal_single_cell`, `circularity_high_grade_max`, `hcg_hyperchromasia_ratio_min`, etc.).

---

## 4. Prioridade 2 — Documentação Científica, Bibliografia e Evolução de Pesquisa

---

### [P2.1] [CONCLUÍDO — 2026-12-10] Corrigir 8/12 Referências Corrompidas em `engine_pipeline/docs/latex/referencias.bib`

> **Status:** **[CONCLUÍDO — 2026-12-10]** (sprint de atualização documental; referências auditadas diretamente nos PDFs locais em `engine_pipeline/docs/`).

- **Arquivos-alvo:**
  - `engine_pipeline/docs/latex/referencias.bib`
- **Fonte de verdade (conferir diretamente nos PDFs locais em `engine_pipeline/docs/`):**
  1. `schmidt2008visual` ← `Cancer Cytopathology - 2008 - Schmidt - Visual estimates of nucleus‐to‐nucleus ratios.pdf`:
     - Autores corretos: **Jared L. Schmidt, Henriksen, McKeon, Savik, Gulbahce, Pambuccian** (não Robert L. Schmidt / Factor / Hall); vol `114`, nº `5`, pp. `287--293`, DOI `10.1002/cncr.23797`.
  2. `lin2021dualpath` ← `1-s2.0-S1361841521000013-main.pdf`:
     - Autores corretos: **Huangjing Lin, Hao Chen, Xi Wang, Qiong Wang, Liansheng Wang, Pheng-Ann Heng**; título com `evidence driven risk stratification for whole slide cervical image analysis`.
  3. `chen2022tdcc` ← `A_Task_Decomposing_and_Cell_Comparing_Method_for_Cervical_Lesion_Cell_Detection.pdf`:
     - Autores corretos: **Tingting Chen, Wenhao Zheng, Haochao Ying, Xiangyu Tan, Kexin Li, Xiaoping Li, Danny Z. Chen, Jian Wu** (conferir volume/páginas/DOI exatos na página 1 do PDF).
  4. `vaickus2019automating` ← `Cancer Cytopathology - 2019 - Vaickus - ...pdf`:
     - Autores corretos: **Louis J. Vaickus, Arief A. Suriawinata, Jason W. Wei, Xiaoying Liu**; conferir número/páginas (Feb 2019, início p. 98) e DOI na página 1 do PDF.
  5. `levy2023large` ← `Cancer Cytopathology - 2023 - Levy - ...pdf`:
     - Autores corretos: **Joshua J. Levy, Natt Chan, Marotti, Kerr, Gutmann, Glass, Dodge, Suriawinata, Christensen, Liu, Vaickus**; DOI `10.1002/cncy.22732`; conferir ano/volume/páginas na página 1 do PDF.
  6. `zhu2021hybrid` ← `s41467-021-23913-3.pdf`:
     - Conferir lista exata de autores (**Xiaohui Zhu, Xiaoming Li, Kokhaur Ong, ...**) e título oficial na página 1 do PDF.
  7. `tutac2008knowledge` ← `Knowledge-Guided_Semantic_Indexing_of_Breast_Cancer_Histopathology_Images.pdf`:
     - Autores corretos: **Adina Eunice Tutac, Daniel Racoceanu, Thomas Putti, Wei Xiong, Wee-Kheng Leow, Vladimir Cretu**; conferir venue/conferência (artigo de 6 páginas, não IEEE TITB).
  8. `nayar2015bethesda`: conferir ISBN (`978-3-319-11073-8` conforme `Material_Regras_Bethesda-1.pdf` p. 15) e opcionalmente adicionar citação para `A_systematic_review_of_deep_learning-based_cervica.pdf` (Jiang et al., 2023, *AI Review*, DOI `10.1007/s10462-023-10588-z`) e remover o PDF duplicado `...-1.pdf` de Vaickus se autorizado.

---

### [P2.2] [CONCLUÍDO — 2026-12-10] Corrigir e Atualizar `engine_pipeline/docs/latex/main.tex`

> **Status:** **[CONCLUÍDO — 2026-12-10]** (sprint de atualização documental).

- **Arquivos-alvo:**
  - `engine_pipeline/docs/latex/main.tex`
- **Correções obrigatórias:**
  1. **Erro de compilação TikZ (`L200`):** substituir `fill=amber!10` por `fill=accentamber!10`.
  2. **Estágio 5 no diagrama TikZ (`L221`):** incluir ambos os limiares (`< 8.000` CPS / `< 5.000` CML), não apenas `< 5.000`.
  3. **Proposição 1 (Determinismo):** corrigir a fórmula mal tipada $\mathcal{R}(\mathcal{R}(\mathcal{S})) = \mathcal{R}(\mathcal{S})$ (já que $\mathcal{R}: \mathcal{I} \to \mathcal{O}$) para $\forall \mathcal{S} \in \mathcal{I},\ \mathcal{R}(\mathcal{S}) = \mathcal{R}(\mathcal{S})$ (igualdade funcional desconsiderando `execution_timestamp`).
  4. **Alinhar §4.4 (Regra R5) e Caso Clínico 1 com o código real:** documentar exatamente quando `is_unequivocal_high_grade` ativa HSIL com 1 célula e corrigir discrepâncias de obscurecimento/contagem com `main.py` e `test_rules_engine.py`.
  5. **Atualizar Seção 6 (Validação):** incluir os resultados do benchmark sintético estratificado (`35/35`, `287/287`, `18/18` categorias, `45/45` regras) e do benchmark empírico CRIC (`400` lâminas / `3.224` células: Acc `73.00%`, QWK `0.8934`, Corte 1 Sens `97.35%`/Spec `95.00%`, Corte 3 Sens `98.67%`/Spec `97.85%`, NPV `99.69%`), bem como documentar o suporte à calibração WSI externa (`P0.2`).

---

### [P2.3] [CONCLUÍDO — 2026-12-10 (Parte Documental)] Atualizar Documentação de API e Performance em `segmentation_pipeline/`

> **Status:** **[CONCLUÍDO — 2026-12-10]** na **parte documental** (`segmentation_pipeline/docs/referencia-api.md` e documentação relacionada). O subitem opcional de otimização de performance (`2. Patch.to_json(collected=None)` em `segmentation_pipeline/extract.py`) permanece **pendente como melhoria de performance futura**, por esta sprint ser estritamente documental (sem alterações em código Python).

- **Arquivos-alvo:**
  - `segmentation_pipeline/docs/referencia-api.md`
  - `segmentation_pipeline/extract.py`
- **O que implementar:**
  1. Documentar em `referencia-api.md`: `validate_slide_input_payload`, `resolve_motor_xai_dir`, parâmetro `i0` em `chromatin_entropy` / `chromatin_relative_heterogeneity`, novos campos do handshake WSI em `to_json()` / `patches_to_json()`, e a API pública de `calibration.py` (`SlideCalibrator`, `SlideCalibration`, `LabPrior`, `PatchBackgroundStats`, `ReferenceMetricEstimate`, `measure_patch_background`, `SlideCalibrator.summarize_patch` — retornando `Dict[str, Any]`).
  2. Em `Patch.to_json()` (`extract.py`): aceitar parâmetro opcional `collected=None` (ou reutilizar resultado de `collect()`) para evitar duplicar o cálculo morfológico em fluxos em lote como `test_extract_cric.py`.

---

### [P2.4] [ABERTO — Etapa 2 / Escopo Futuro] Evolução Científica (NÃO Misturar no Sprint de Correção)

Estes itens exigem dados externos ou integração com outros membros do Grupo 1/2 e **só devem ser iniciados mediante solicitação explícita do usuário**:
- Integrar segmentador automático (**Cellpose `cyto3` / YOLO-seg**) com confiança **por instância** (substituindo o escalar único por patch em `extract.py`).
- Validar `calibration.py` em WSI nativa multi-centro (**HiCervix**, **ComparisonDetector**, **APCData**) + estimador automático opcional de `black_level` ($z$).
- Desenvolver extratores geométricos reais para substituir placeholders `False` de clusters (`has_feathering`, `has_rosettes`, `has_mitoses`, `has_apoptotic_bodies`), criar um **detector dedicado de diátese tumoral/necrose** (eliminando a dependência do proxy de obscurecimento `obscuration_percentage` nos subtipos de CEC calibrados sobre `n=21` lâminas no perfil legado CRIC, onde `has_tumor_diathesis` ocorre em `21/21` CEC e `34/60` NILM) e revisar textura cromatínica no espaço de OD.
- Implementar o **Módulo Agregador do Objeto de Evidências** integrando Grupo 1 (`motor_xai`) e Grupo 2 (CNN/ViT + Grad-CAM + RAG + LLM local).

---

## 5. Mapa de Dependências e Ordem Recomendada

```text
[P0.1 clinical_management] ─────────────────────────────────────────────┐
[P0.4 nota endometrial INCA] ───────────────────────────────────────────┤
[P0.2 handshake WSI (models + extract + rules_engine)] ──► [P0.3 Ramo 2B AGC/AIS] ──► [P1.4 thread-safety] ──► [P1.5 ajustes finos]
[P1.1 Web GUI app.js + index.html] (depende de P0.2 apenas se exibir qc_flags)
[P1.2 QWK notebook] & [P1.3 benchmarks] (independentes)
[P2.1 referencias.bib] ──► [P2.2 main.tex]
[P2.3 referencia-api.md + otimização to_json] (após P0.2)
```

---

## 6. Checklist de Entrega Esperada do Agente

Ao concluir a execução (total ou parcial), o agente deve reportar:
1. Lista de itens concluídos (`P0.x`, `P1.x`, `P2.x`) com arquivos modificados.
2. Novos testes de regressão adicionados (especialmente: 18 categorias na Camada E, invariância Cross-Lab `0.55x`/`1.80x`, HCG escamoso sem falso-positivo `AGC`/`AIS`, endometriais atípicas $\ge 45$ anos, não-mutação/thread-safety).
3. Resultado bruto de execução de todos os comandos da Seção 1 (`test_rules_engine.py`, `test_clinical_management.py`, `evaluate_groundtruth.py`, `test_synthetic_extract.py`, `test_calibration.py`, `run_mock_pipeline.py`, `main.py`).
4. Quaisquer divergências remanescentes ou itens dependentes da base CRIC / Etapa 2.
