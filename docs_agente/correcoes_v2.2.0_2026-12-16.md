# Relatório de Auditoria e Correções — Motor de Regras Bethesda `v2.2.0` (`2026-12-16`)

> **Pasta dedicada a documentações de agente:** `docs_agente/`
> **Escopo:** Triagem técnica, verificação empírica e correção cirúrgica dos 9 apontamentos recebidos (6 principais + 3 menores em `Bugs confirmados reproduzidos.txt`), tomando como referência normativa obrigatória [`engine_pipeline/docs/Material_Regras_Bethesda-1.pdf`](../engine_pipeline/docs/Material_Regras_Bethesda-1.pdf) (Sistema Bethesda TBS 2014 / Nayar & Wilbur 2015, Apêndice A) e os 6 invariantes arquiteturais de [`BACKLOG_TECNICO_AGENTE.md`](../BACKLOG_TECNICO_AGENTE.md).

---

## 1. Resumo Executivo da Triagem

| # | Apontamento Avaliado | Veredito | Ação Aplicada |
| :---: | :--- | :---: | :--- |
| **1** | Motor diferenciável devolve `NILM` para lâmina rejeitada/quebrada ou vazia (`cells=[]`) | **Bug real (Crítico P0)** | **Corrigido em código + teste de regressão** |
| **2** | `rel_cell_area` usa âncora diferente da do motor determinístico (`A_ref` intra-lâmina vs. `750 px²`) | **Divergência intencional pró-TBS 2014 + ajuste menor no trainer/docstring** | **Mantido `A_ref` intra-lâmina; alinhado `px_anchor` parcial no trainer + docstrings corrigidas** |
| **3** | Métricas *in-sample* apresentadas como validação + divergência `73,00%` vs. `72,75%` | **Problema real de rigor científico e números desatualizados** | **Corrigido em toda a documentação (`README.md`, `engine_pipeline/README.md`, `main.tex`, `docs/latex/README.md`)** |
| **4** | Alegação `"100% Zero-Shot Normativo TBS 2014 (0 parâmetros no CRIC)"` em `standard_bethesda` | **Problema real de rigor científico / procedência** | **Docstrings, scripts e relatórios corrigidos para explicitar procedência real das constantes** |
| **5** | Validação sintética de 35 lâminas é circular (teste de regressão, não validade clínica) | **Enquadramento científico (não é bug de código)** | **Código mantido intacto; enquadramento explicitado em `main.tex` e `README`s** |
| **6** | Regra de CEC no perfil legado CRIC depende de `obscuration_percentage` (`n=21`) | **Limitação empírica de domínio (não remover sem substituto)** | **Código mantido intacto; risco de atalho documentado em `thresholds.yaml`, `main.tex` e `BACKLOG_TECNICO_AGENTE.md` (P2.4)** |
| **7** | Rastro XAI trocado: CEC `bizarre`/`basaloid` sem diátese emite `R2A_BASAL_CEC_DIATHESIS` | **Bug real de auditoria XAI** | **Corrigido em código (sem quebrar cobertura `45/45`) + teste de regressão** |
| **8** | Variável morta `hyperchromasia_hsil_min` (`rules_engine.py:1111`) não marcada no YAML | **Bug menor real (código morto)** | **Removida atribuição morta + anotação explícita em `thresholds.yaml`** |
| **9** | Substring frágil `"nos" in origin` (`rules_engine.py:2079`) casa com `"diagnóstico"` / `"mucinoso"` | **Bug menor real** | **Corrigido com regex `\bnos\b` + teste de regressão** |

---

## 2. Detalhamento Técnico por Item

### Item 1 — Motor diferenciável devolvendo `NILM` para lâmina rejeitada, quebrada ou vazia (**CORRIGIDO**)
- **Evidência reproduzida:** Ao chamar `BethesdaDifferentiableRuleEngine.evaluate_slide_differentiable()` com `SlideInputData(slide_id="TEST-REJ", squamous_cellularity_count=0, is_rejected=True, is_broken=True, cells=[])`, `slide_to_cell_tensor()` devolvia um tensor vazio `(0, 19)`, que caía no ramo `max_cells == 0` de `aggregate_slide_rule_degrees()` atribuindo grau `1.0` a `NILM` (`predicted_class="NILM"`, `prob=0.988`).
- **Fundamento normativo (`Material_Regras_Bethesda-1.pdf`):** Tabela 4 (p. 7) e Tabela A.1 (p. 17) estabelecem que problemas pré-analíticos (lâmina quebrada, sem identificação ou rejeitada) resultam em **amostra REJEITADA, sem processamento**, e amostras sem celularidade são **INSATISFATÓRIAS** e **não podem ser interpretadas como NILM** (p. 6). Mesma classe de risco clínico do item `P0.1` corrigido anteriormente na Camada E.
- **Correção aplicada:**
  - Em [`engine_pipeline/engine/differentiable_rules_engine.py`](../engine_pipeline/engine/differentiable_rules_engine.py): `evaluate_slide_differentiable()` agora executa o Estágio 0 (`_stage_0_preanalytic_gate`) sobre cópia profunda da entrada antes de qualquer inferência tensorial:
    - Se `is_rejected == True`: bloqueia imediatamente e retorna `predicted_class=None`, `adequacy_status=AdequacyStatus.REJECTED.value`, `is_rejected=True`, `rejection_reasons=[...]`, `logits=None` e vetores zerados (`probabilities`, `slide_rule_degrees`).
    - Se `len(data.cells) == 0` (não rejeitada): bloqueia interpretação negativa e retorna `predicted_class=None`, `adequacy_status=AdequacyStatus.UNSATISFACTORY.value`, `is_unsatisfactory_empty=True`, `logits=None` e vetores zerados.
    - Para lâminas válidas com células: preserva todas as chaves existentes e adiciona `adequacy_status="AVALIADA"`, `is_rejected=False`, `is_unsatisfactory_empty=False`, `rejection_reasons=[]`.
  - Novo teste de regressão: `test_rejected_broken_unidentified_and_empty_slides_never_return_nilm` em [`engine_pipeline/tests/test_differentiable_rules_engine.py`](../engine_pipeline/tests/test_differentiable_rules_engine.py) cobrindo `is_rejected=True`, `is_broken=True`, `has_patient_identification=False` e `cells=[]`.

---

### Item 2 — Divergência de âncora em `rel_cell_area` (`A_ref` intra-lâmina vs. `750 px²` fixo) (**DESIGN MANTIDO + COERÊNCIA E DOCSTRINGS CORRIGIDAS**)
- **Evidência reproduzida:** Nos primeiros 40 JSONs do CRIC (`34/311` células no caminho `strict_internal_intermediate_reference`), a razão `rel_cell_area_diff / rel_cell_area_det` variou entre `1,044` e `1,979`, porque:
  - O motor determinístico (`rules_engine.py`, caminho legado CRIC com `is_ext_calib=False`) divide `Ac` pela âncora fixa de coorte `default_px_anchor = 750 px²`.
  - O motor diferenciável (`slide_to_cell_tensor` + `cell_to_feature_vector`) divide `Ac` pela mediana intra-lâmina `a_ref` (`calib_summary.median_nuclear_area_um2`).
- **Fundamento normativo (`Material_Regras_Bethesda-1.pdf`):** Seção 6.1 (p. 9), Seção 11 item 3 (p. 14) e Apêndice A.5 (p. 18) determinam que **todas as métricas de tamanho devem ser expressas como múltiplos da mediana nuclear das células intermediárias normais da própria lâmina**, nunca em valores absolutos fixos. Assim, usar `A_ref` intra-lâmina na pilha diferenciável (alinhado ao caminho padrão Bethesda e ao `external_wsi_calibration`) é **correto** do ponto de vista normativo — não deve ser revertido para a constante fixa `750 px²`, tampouco se alterou a constante legada em `rules_engine.py` para preservar retrocompatibilidade da calibração legada CRIC.
- **Correções cirúrgicas aplicadas:**
  - Corrigidas a docstring de `cell_to_feature_vector()` e o comentário interno de `compute_cell_rule_degrees()` em [`engine_pipeline/engine/differentiable_rules_engine.py`](../engine_pipeline/engine/differentiable_rules_engine.py) para explicitar a divergência intencional frente ao caminho legado CRIC do determinístico.
  - Corrigida pequena inconsistência interna em [`engine_pipeline/engine/differentiable_trainer.py`](../engine_pipeline/engine/differentiable_trainer.py) (`_calibrate_single_raw_slide_with_anchors`, regime parcial `1 <= len(ref_cands) < min_ref_cells`), passando `px_anchor = max(a_ref, 1.0)` em vez de `max(anchor_an, 1.0)`, garantindo 100% de coerência entre o treinador e `slide_to_cell_tensor()`.

---

### Item 3 — Métricas *in-sample* apresentadas como validação e reconciliação `73,00%` vs. `72,75%` (**CORRIGIDO NA DOCUMENTAÇÃO**)
- **Diagnóstico verificado (via `git log` do commit `73827a6`):**
  - Os valores `73,00%` (`292/400`), `QWK = 0,8934`, `Macro-F1 = 74,26%`, `Corte 1 Spec = 95,00%` eram anteriores ao commit `73827a6` (quando `cohort_anchor_weight_full` foi reduzido de `0.40` para `0.0` para eliminar *shrinkage* indevido).
  - Os valores atuais em [`engine_pipeline/tests/cric_csv_evaluation/results/cric_csv_evaluation_report.md`](../engine_pipeline/tests/cric_csv_evaluation/results/cric_csv_evaluation_report.md) (avaliação estática de **ressubstituição *in-sample***) são: **`72,75%` (`291/400`)**, **`QWK = 0,8920`**, **`Macro-F1 = 74,09%`**, **`MCC = 0,6297`**, Corte 1 `Sens = 97,35% / Spec = 91,67% / VPP = 98,51%`, Corte 3 `Sens = 98,67% / Spec = 98,15% / VPN = 99,69% / F1 = 95,48%`, e por célula pós-R5 `72,15%` (`QWK = 0,8749`, `Macro-F1 = 66,11%`).
  - Os valores honestos **sem *data leakage*** em [`engine_pipeline/tests/cric_csv_evaluation/results/cric_cv_evaluation_report.md`](../engine_pipeline/tests/cric_csv_evaluation/results/cric_cv_evaluation_report.md) são: **5-Fold OOF `70,00%` (`280/400`) / `QWK = 0,8743` / `Macro-F1 = 70,66%`** por lâmina, **`70,56%` / `QWK = 0,8723` / `HSIL Sens = 65,46%`** por célula pós-R5, e ***Zero-Shot* determinístico `46,25%` (`QWK = 0,6250`)**.
- **Correção aplicada:** Atualizados [`README.md`](../README.md), [`engine_pipeline/README.md`](../engine_pipeline/README.md), [`engine_pipeline/docs/latex/main.tex`](../engine_pipeline/docs/latex/main.tex) (abstract, Tabela 1 e Seção 6) e [`engine_pipeline/docs/latex/README.md`](../engine_pipeline/docs/latex/README.md) para colocar **5-Fold OOF sem *leakage*** em primeiro plano, rotular explicitamente o benchmark estático como **ressubstituição *in-sample*** e reconciliar todos os números para `72,75%` / `0,8920`.

---

### Item 4 — Alegação `"zero parâmetros ajustados no CRIC"` para `standard_bethesda` (**CORRIGIDO EM DOCSTRINGS E DOCUMENTOS**)
- **Diagnóstico verificado:** Em `differentiable_rules_engine.py` (`_extract_initial_thresholds_and_scales`, ramo `standard_bethesda`), além dos referenciais da literatura TBS 2014 (`area_ascus=2.50`, `area_lsil=3.00`, `nc_high=0.50`, `r5=10` células), existem constantes heurísticas sem origem numérica fechada no TBS 2014, algumas idênticas ao perfil `upstream_pipeline_pixel_calibration` (`nc_hsil_primary=0.56`, `irreg_cell_cec=0.20`, `low_circ_cec=0.55`, `obscuration_cec=35.0`, além de `nc_small_cell=0.42`, `very_small_area_rel_min=1.25`, `hyper_hsil_primary=1.30`, `irreg_lsil=0.06`). Como destaca `Material_Regras_Bethesda-1.pdf` (Seção 11.2, p. 14 e Apêndice A.1, p. 16), apenas celularidade, obscurecimento (`50%`/`75%`) e idade (`>= 45`) são critérios numericamente fechados do TBS.
- **Correção aplicada:** Removida a afirmação absoluta `"100% Zero-Shot Normativo TBS 2014 puro (0 parâmetros do CRIC)"` em [`engine_pipeline/engine/differentiable_rules_engine.py`](../engine_pipeline/engine/differentiable_rules_engine.py), [`engine_pipeline/experiments/train_differentiable_rules_demo.py`](../engine_pipeline/experiments/train_differentiable_rules_demo.py), [`engine_pipeline/experiments/generate_differentiable_report_pdf.py`](../engine_pipeline/experiments/generate_differentiable_report_pdf.py), [`README.md`](../README.md), [`engine_pipeline/README.md`](../engine_pipeline/README.md) e [`engine_pipeline/docs/latex/main.tex`](../engine_pipeline/docs/latex/main.tex), documentando explicitamente a procedência mista (**âncoras TBS 2014 + priores heurísticos operacionais iniciais sem treinamento supervisionado nos folds**). Os valores numéricos iniciais foram preservados para manter reprodutibilidade dos experimentos já executados.

---

### Item 5 — Circularidade da validação sintética de 35 lâminas (**ENQUADRAMENTO CORRIGIDO; CÓDIGO MANTIDO**)
- **Diagnóstico:** Os 35 JSONs estratificados foram construídos sobre a especificação do TBS 2014 pela própria equipe. Não é bug de código — a suíte é essencial para garantir cobertura `18/18` categorias, `3/3` adequabilidades, `45/45` regras e ausência de regressões.
- **Ação aplicada:** Código preservado intacto; [`README.md`](../README.md), [`engine_pipeline/README.md`](../engine_pipeline/README.md) e [`engine_pipeline/docs/latex/main.tex`](../engine_pipeline/docs/latex/main.tex) passam a enquadrar explicitamente o conjunto de 35 lâminas como **verificação formal de conformidade normativa, completude ontológica e não-regressão de software** (e não validação clínica externa).

---

### Item 6 — Dependência de `obscuration_percentage` nas regras de CEC no perfil legado CRIC (`n=21`) (**CÓDIGO MANTIDO; RISCO DOCUMENTADO**)
- **Evidência reproduzida nos 400 JSONs CRIC:**
  - `CEC (n=21)`: `obscuration_percentage` média `47,0%` (mediana `45,0%`), `has_tumor_diathesis = 21/21`.
  - `NILM (n=60)`: `obscuration_percentage` média `19,3%` (mediana `16,4%`), `has_tumor_diathesis = 34/60`.
- **Fundamento normativo (`Material_Regras_Bethesda-1.pdf`):** Obscurecimento pertence à Camada A (adequação, Tabela 4 / A.1), não à morfologia de CEC (Tabela 7 / A.3). No caminho normativo padrão (`standard_bethesda` em `rules_engine.py`), `obscuration_percentage` **não** é usado para CEC. No perfil empírico legado `upstream_pipeline_pixel_calibration`, ele atua como proxy temporário de fundo sujo porque o extrator atual ainda não possui detector específico de necrose/diátese tumoral.
- **Ação aplicada:** Código deixado intacto (remover o proxy agora sem detector substituto provocaria falsos positivos massivos no CRIC); risco de atalho de domínio explicitamente documentado em [`engine_pipeline/config/thresholds.yaml`](../engine_pipeline/config/thresholds.yaml), [`engine_pipeline/docs/latex/main.tex`](../engine_pipeline/docs/latex/main.tex) (subseção *Limitações Metodológicas e Riscos de Domínio*) e [`BACKLOG_TECNICO_AGENTE.md`](../BACKLOG_TECNICO_AGENTE.md) (item `P2.4` — Etapa 2).

---

### Item 7 (Menor 1) — Rastro XAI trocado em CEC `bizarre` / `basaloid` sem diátese (**CORRIGIDO**)
- **Evidência verificada:** Em `rules_engine.py:1249`, `cec_rule_id = "R2A_BASAL_CEC_KERATINIZING" if cond_tadpole else "R2A_BASAL_CEC_DIATHESIS"` emitia `R2A_BASAL_CEC_DIATHESIS` para CEC bizarro/pleomórfico e basaloide mesmo com `slide_has_tumor_diathesis=False`, violando a rastreabilidade exigida em `Material_Regras_Bethesda-1.pdf` (Apêndice A.1).
- **Correção aplicada (preservando Invariante 4 — `45/45` `rule_id`s):**
  - Em [`engine_pipeline/engine/rules_engine.py`](../engine_pipeline/engine/rules_engine.py), separou-se explicitamente `cond_bizarre_pleo` de `cond_diathesis_macronuc`, registrando a lista `cec_pathways` (`tadpole_keratinizing`, `bizarre_pleomorphic`, `diathesis_macronucleolus`, `basaloid_compact`) e `slide_has_tumor_diathesis` em `measured_value` e `description`.
  - `R2A_BASAL_CEC_DIATHESIS` só é emitido quando há efetiva diátese tumoral (`cond_diathesis_macronuc` ou `slide_has_tumor_diathesis=True` na via basaloide); vias morfológicas pleomórficas/queratinizantes/basaloides sem diátese emitem `R2A_BASAL_CEC_KERATINIZING` com `rule_name` e `cec_pathways` fiéis ao critério disparado.
  - Novo teste de regressão: `test_upstream_cec_xai_trace_does_not_emit_diathesis_without_diathesis` em [`engine_pipeline/tests/test_rules_engine.py`](../engine_pipeline/tests/test_rules_engine.py).

---

### Item 8 (Menor 2) — Variável morta `hyperchromasia_hsil_min` (**CORRIGIDO**)
- **Evidência verificada:** `hyperchromasia_hsil_min` era lida na linha 1111 de `rules_engine.py` e nunca referenciada. Em `thresholds.yaml`, `hyperchromasia_ratio_hsil_min` não estava marcada como não consumida pelo motor determinístico (embora seja usada como prior `hyper_hsil_strong` em `differentiable_rules_engine.py`).
- **Correção aplicada:** Removida a variável morta em [`engine_pipeline/engine/rules_engine.py`](../engine_pipeline/engine/rules_engine.py) e adicionadas anotações claras em [`engine_pipeline/config/thresholds.yaml`](../engine_pipeline/config/thresholds.yaml) (`conventional`, `liquid_based` e `calibrated_thresholds.squamous_isolated`).

---

### Item 9 (Menor 3) — Substring frágil `"nos" in origin` (**CORRIGIDO**)
- **Evidência verificada:** Em `rules_engine.py:2079`, `"nos" in origin` produzia falso positivo para strings como `"diagnóstico"` (`diag`**`nos`**`tico`) ou `"mucinoso"` (`muci`**`nos`**`o`), enquadrando-as indevidamente como `ADENOCARCINOMA_NOS`.
- **Correção aplicada:** Importado `re` em [`engine_pipeline/engine/rules_engine.py`](../engine_pipeline/engine/rules_engine.py) e substituída a checagem por `bool(re.search(r"\bnos\b", origin)) or "sem outra" in origin`.
- **Novo teste de regressão:** `test_glandular_origin_nos_word_boundary_no_false_substring_match` em [`engine_pipeline/tests/test_rules_engine.py`](../engine_pipeline/tests/test_rules_engine.py).

---

## 3. Verificação Final Pós-Correções

Todos os comandos da bateria de regressão executados após todas as edições em `2026-12-16`:

| Suíte / Script | Resultado | Observação |
| :--- | :---: | :--- |
| `engine_pipeline/tests/test_rules_engine.py` | **`50/50` OK** | +2 novos testes (fidelidade XAI CEC e regex `\bnos\b`) |
| `engine_pipeline/tests/test_clinical_management.py` | **`11/11` OK** | Desacoplamento AST da Camada E preservado |
| `engine_pipeline/tests/test_differentiable_rules_engine.py` | **`10/10` OK** | +1 novo teste (bloqueio `REJECTED` / quebrada / sem ID / `cells=[]`) |
| `engine_pipeline/tests/validation/evaluate_groundtruth.py` | **`35/35` OK** | `287/287` células, `13/13` clusters, `18/18` categorias, **`45/45` `rule_id`s** |
| `engine_pipeline/main.py` & `run_mock_pipeline.py` | **OK (exit 0)** | Casos Clínicos 1 e 2 e saída JSON canônica preservados |
