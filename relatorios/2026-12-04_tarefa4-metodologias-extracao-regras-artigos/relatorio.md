# Relatório — Tarefa 4: Investigação de Metodologias para Extração Direta de Regras (NeSyFOLD e VisionLogic) no `motor_xai`

- **Data:** `2026-12-04`
- **Tarefa:** Tarefa 4 — Investigação científica e arquitetural dos artigos **NeSyFOLD** (`arXiv:2301.12667v3`) e **VisionLogic** (`arXiv:2503.10547v3`) aplicados ao `motor_xai`
- **Responsáveis:** Orquestrador (`c4520901`), Pesquisador (`20dcbbb4`), Revisor de Pesquisa (`40fbca8e`), Redator (`squad-redator`)

---

## 1. Resumo Executivo

- **Objetivo:** Investigar as metodologias propostas nos artigos anexados na conversa — **NeSyFOLD** (`arXiv:2301.12667v3`) e **VisionLogic** (`arXiv:2503.10547v3`) — para extração direta de regras a partir de modelos/dados, avaliando quais ideias são tecnicamente viáveis, benéficas e compatíveis com os invariantes arquiteturais do projeto `motor_xai`.
- **Status final:** **Concluída**
- **Síntese da entrega:** O estudo científico foi aprovado no Ciclo 2 pelo Revisor de Pesquisa (`VEREDITO: APROVADO`) após 1 ciclo de revisão com ajustes (`AJUSTES_NECESSARIOS`). Não houve edição de código ou execução de suítes automatizadas de software por se tratar de tarefa estritamente científica e arquitetural. O parecer consolidado estabelece um roadmap realista em **3 fases** (FOLD-SE-M tabular offline nas 6 classes escamosas do CRIC; adaptação de NeSyFOLD-EBP e VisionLogic com quantis robustos e preenchimento neutro no Grupo 2/`extract.py`/`calibration.py`; e firewall causal + particionamento pós-motor no Módulo Agregador `P2.4` via contrato externo `AggregatorEvidenceEnvelope`), além de listar explicitamente práticas que **não** devem ser adotadas às cegas.

---

## 2. Plano e Subtarefas

A Tarefa 4 foi conduzida pelo pipeline `pesquisador` (`20dcbbb4`, somente leitura) $\leftrightarrow$ `revisor-pesquisa` (`40fbca8e`, somente leitura) $\to$ `squad-redator`, estruturada nas seguintes subtarefas:

1. **Subtarefa 4.1 — Levantamento do precedente e gargalos atuais do `motor_xai`:** mapear o legado neuro-simbólico (`segmentation_pipeline/scripts/legacy/neurosymbolic.py`), a arquitetura vigente do `BethesdaDeterministicRuleEngine` e os gargalos quantitativos e estruturais documentados no repositório.
2. **Subtarefa 4.2 — Análise e comparação metodológica (NeSyFOLD vs. VisionLogic):** sintetizar mecanismos, complexidade algorítmica, grounding visual/semântico, métricas reportadas nos respectivos artigos e limitações conhecidas.
3. **Subtarefa 4.3 — Especificação aplicável ao `motor_xai` em 3 fases e restrições:** derivar oportunidades compatíveis com os 6 invariantes arquiteturais do repositório (desacoplamento entre pipelines, desacoplamento da Camada E, retrocompatibilidade de `BethesdaDiagnosticReport` `extra="forbid"`, cobertura ontológica de `rule_id`, suporte `PYDANTIC_V2` e ambiente PowerShell 5.1), definindo métricas de aceite, critérios de parada e antipadrões a evitar.
4. **Subtarefa 4.4 — Revisão científica e compilação do relatório:** submeter o documento ao Revisor de Pesquisa (`40fbca8e`), corrigir eventuais lacunas e consolidar o relatório final em português.

---

## 3. Frente Científica

- **Veredito final do Revisor de Pesquisa (`40fbca8e`):** **`APROVADO`** (obtido no Ciclo 2, após `AJUSTES_NECESSARIOS` no Ciclo 1).
- **Fontes analisadas:**
  - Artigos anexados: **NeSyFOLD** (`arXiv:2301.12667v3`) e **VisionLogic** (`arXiv:2503.10547v3`).
  - Artefatos e código do repositório (leitura): `segmentation_pipeline/scripts/legacy/neurosymbolic.py`, `segmentation_pipeline/extract.py`, `segmentation_pipeline/calibration.py`, `engine_pipeline/engine/rules_engine.py`, `engine_pipeline/schemas/models.py`, `engine_pipeline/config/thresholds.yaml`, `evaluate_cric_csv_benchmark.py`, `integracao-novo-motor-xai.md`.

### 3.1 Precedente e Estado Atual no `motor_xai` (`Evidência consolidada`)

- `segmentation_pipeline/scripts/legacy/neurosymbolic.py` (`L25-55, 165-181, 256-329, 335-456, 461-495`) implementava pertinências fuzzy `D9` + `P1..P10` + `R1..R7`. Esse desenho evoluiu para `BethesdaDeterministicRuleEngine` em **7 estágios (`0..6`)**, com **45 `rule_id`s**, operando ainda sobre limiares manuais (`thresholds.yaml` v2.2.0).
- Gargalos documentados (`integracao-novo-motor-xai.md`, `evaluate_cric_csv_benchmark.py:50-57`, `extract.py`, `models.py`):
  - **Base CRIC:** 400 imagens / 3.224 células escamosas e **`0` casos glandulares positivos rotulados** (`evaluate_cric_csv_benchmark.py:50-57`).
  - **Desempenho no CRIC:** acurácia por lâmina de `72,25%–72,50%` (`QWK 0,885–0,886`), acurácia celular S3 de `71,06%–72,64%` (`QWK 0,872–0,882`) e recall celular de `CEC` em `38,67%–41,33%` (`0/8` folds CEC).
  - **Feature invertida (`E_rel` vs `cv_od`):** `E_rel` apresenta comportamento invertido (`AUC=0,3477`), problema físico já endereçado por `cv_od` calculado em `extract.py:336` (ainda sem emissão em `to_json()`).
  - **Falsos positivos de HCG escamoso:** aumento de `4 -> 33–36/400` (`10/10` Pseudo-WSIs).
  - **Placeholders estruturais em agrupamentos:** `ClusterInstance` (`extract.py:981-989`) mantém placeholders `False` (`has_feathering`, `has_rosettes`, `has_mitoses`, `has_apoptotic_bodies`) sem máscaras anotadas correspondentes.
  - **Esquema:** ausência atual de `RuleProfile` em `models.py`.

### 3.2 Comparação Metodológica: NeSyFOLD vs. VisionLogic (`Evidência consolidada`)

| Dimensão | NeSyFOLD (`arXiv:2301.12667v3`) | VisionLogic (`arXiv:2503.10547v3`) |
| --- | --- | --- |
| **Paradigma / Pipeline** | Extração simbólica via ASP estratificado (**FOLD-SE-M**) + `s(CASP)` sobre ativações binarizadas de CNN, com variante de treino **Elite BackProp (`NF-E`)**. | Método **post-hoc sem retreino** em 3 estágios sobre representações de camada linear/cabeça classificadora (ViT / ResNet). |
| **Extração de Regras e Limiares** | Binarização por filtro: $\theta_k = \alpha \cdot \text{mean} + \gamma \cdot \text{std}$; geração de regras default/exceções (`abN`). | Estágio 1: prefixo mínimo suficiente $P(x)$ (`1–7` features medianas). Estágio 2: limiares por classe $T_{c,(j,+)} = \min$ e $T_{c,(j,-)} = \max$ sobre $D_c^{\text{src}}$, distinguindo ativos $A_c$, selecionados $Q_c$ e interseção $J_c = A_c \cap Q_c$. |
| **Complexidade** | Dependente da indução FOLD-SE-M e tamanho do programa ASP (`Pred` / `Size`). | Ordenação $O(d \log d)$ e acumulação $O(Cd)$ no cálculo de $P(x)$. |
| **Grounding Visual / Semântico** | **Algoritmo 1:** rotulagem semântica por IoU entre mapas binarizados e máscaras segmentadas (`ADE20k`, aderência EBP `0.87–0.91`). | Estágio 3: Grad-CAM neurônio-específico ($s \cdot z_j$) com fallback para Score-CAM e ablação por **blur gaussiano $G_{20}$** ($p(x)=1 \land p(x \setminus B)=0$, caso contrário `NOREGION`). |
| **Métricas Reportadas nos Artigos** | Média MS — `NF-E`: `Fid 0.80, Acc 0.78, Pred 20, Size 36` vs. `NF`: `0.78 / 0.75 / 63 / 120` vs. `ERIC`: `0.70 / 0.72 / 71 / 211`. | `p(257,+)` ViT: `78.1%` ativo vs. `10.0%` selecionado; held-out `97.4–98.9%`. Fallback `Grad→Score`: `274/276 = 99.3%` ViT (`24.0%` ocupação mediana) e `116/129 = 89.9%` ResNet (`46.3%`). Avaliação humana (`n=465`): superou ACE/CRAFT em 2/3 cenários (viés e estratégias não óbvias); Cenário 3 sem significância (`p=0.0579`). |
| **Limitações / Riscos Principais** | Queda severa com aumento de cardinalidade de classes (`Places-10`: `Acc 0.44 / Fid 0.49` vs. `0.70` da CNN); explosão de exceções `abN` sem EBP (`P5` Vanilla: ~9 target + ~50 `ab`); Algoritmo 1 exige máscaras reais dos conceitos. | Pressupõe camada aditiva/linear para $P(x)$; extremos `min`/`max` são sensíveis a outliers; blur $G_{20}$ pode induzir *distribution shift* de textura/cromatina em citopatologia; `NOREGION` exige contenção arquitetural fora do contrato padrão se usado em pipelines híbridos. |

### 3.3 Oportunidades e Especificação em 3 Fases (`Recomendação` / `Hipótese`)

#### Fase 1 — Curto Prazo: FOLD-SE-M Tabular Offline no CRIC
- **Escopo estrito:** executar offline exclusivamente nas **6 classes escamosas** formuladas em **4 Cortes Clínicos ordinais** (`>=ASC-US`, `>=LSIL`, `>=ASC-H`, `>=HSIL`) acrescidos de detector `CEC vs HSIL+`, preservando a agregação normativa (`R1–R4` e regra `R3` `LSIL + ASC-H`) no `rules_engine.py`.
- **Auditoria e bloqueio de escopo:** realizar auditoria de **especificidade** em HCG escamoso (`33–36/400` FPs) e **bloquear** qualquer treino/validação de `HCG vs glandular` até existir base externa anotada com positivos glandulares.
- **Contenção e validação sem vazamento:** impor contenção de complexidade simbólica (`abN <= 2`, `tail >= 10`) e validar com `StratifiedGroupKFold` agrupado por `slide_id`/paciente.
- **Metas de aceite:** `Cell QWK >= 0.88`, `Slide QWK >= 0.89`, `CEC Recall > 50%`, `Spec Corte 3 >= 95%`, `<= 30` cláusulas traduzíveis para `thresholds.yaml`, e zero regressões.

#### Fase 2 — Médio Prazo: Grupo 2 + `extract.py` / `calibration.py`
- **Pré-requisito obrigatório:** normalização fotométrica prévia via `calibration.py` para mitigar viés de domínio e variação tintorial.
- **NeSyFOLD-EBP + Algoritmo 1:** restringir a tarefas binárias ou de baixa cardinalidade que já disponham de máscaras reais (`cell_mask`, `nuc_masks`, `ring_mask` — observando que `overlap` e `dirty` são hoje locais) para auditoria anatômica. **Nunca** executar o Algoritmo 1 sem anotação prévia sobre os 4 placeholders `False` de `ClusterInstance` (`has_feathering`, `has_rosettes`, `has_mitoses`, `has_apoptotic_bodies`).
  - *Critério de parada:* abortar `NF-E` se houver queda superior a `5 p.p.` frente à CNN de referência.
- **VisionLogic adaptado ao Grupo 2:** aplicar $P(x)$ e seleção de limiares estritamente à cabeça neural do Grupo 2 (não ao `rules_engine.py`), substituindo extremos `min`/`max` por **quantis robustos** ($q_{0.05}/q_{0.95}$ + MAD) para conter outliers. Na etapa de ablação causal, substituir/comparar o blur gaussiano $G_{20}$ com preenchimento neutro de vidro limpo (`i0_slide`) ou mediana citoplasmática, evitando *distribution shift* de cromatina.
  - *Critérios de aceite:* `NOREGION < 10%`, ocupação `<= 40%`, `>= 70%` sobre máscaras celulares e taxa de flips sob `S3 <= 2,5%`.

#### Fase 3 — Longo Prazo: Módulo Agregador Pós-Motor (`P2.4`)
- **Contrato externo preservado:** definir schema externo `AggregatorEvidenceEnvelope` (compatível com `PYDANTIC_V2`) mantendo `BethesdaDiagnosticReport` (`extra="forbid"`, 6 blocos canônicos) e `SlideInputData` intactos.
- **Firewall causal sobre evidência neural (Grupo 2):** atuar **exclusivamente** na evidência neural do Grupo 2 (`neural_evidence_abstained=True` se `NOREGION` ou `cell_mask_overlap_ratio < 0.30`), sem alterar `classifier_uncertainty` nem `is_abstained` em `SlideInputData`.
- **Particionamento pós-motor de traces:** particionar heuristicamente `audit_log.rules_fired` em `causal_decision_traces` vs. `suppressed_or_supporting_traces` para consumo na Web GUI/LLM.
  - *Metas de aceite:* redução `>= 50%` no volume de traces exibidos e detecção `>= 90%` em testes de vieses sintéticos.

### 3.4 O que NÃO Adotar às Cegas (`Evidência consolidada` / `Recomendação`)

1. **Substituição de regras normativas TBS/INCA** por regras extraídas puramente de dados.
2. **NeSyFOLD aplicado diretamente às 18 classes Bethesda**, dado o colapso de acurácia/fidelidade observado em alta cardinalidade (`Places-10`).
3. **Binarização única ($\theta_k$)** de variáveis contínuas multi-corte fundamentais ao escalonamento ordinal (ex.: `nc_ratio`, `H_rel`).
4. **Blur gaussiano $G_{20}$ cru** sem adaptação citopatológica, por risco de simular perda/borramento de cromatina e induzir *distribution shift*.
5. **Injeção de falhas/abstenção da CNN em `classifier_uncertainty`/`is_abstained` de `SlideInputData`**, pois no `rules_engine.py` esses campos apenas rebaixam `HSIL->ASC-H`, `LSIL->ASC-US` e `Adeno/AIS->AGC_FAVOR_NEOPLASIA`, sem suprimir `CEC`, `ASC-US` ou `AGC_NOS`.

---

## 4. Frente de Engenharia

- **Não aplicável:** esta tarefa teve caráter estritamente científico e arquitetural. Nenhum arquivo de código da aplicação ou de testes foi criado ou modificado.

---

## 5. Validação Final

- **Validação automatizada de software:** não aplicável (não houve alteração em `engine_pipeline/` nem em `segmentation_pipeline/`).
- **Verificação científica e documental:** todas as afirmações sobre o estado atual do código, métricas do CRIC, formulações dos artigos e compatibilidade arquitetural foram verificadas por auditoria documental e leitura real de arquivos conduzida pelo Revisor de Pesquisa (`40fbca8e`) nos Ciclos 1 e 2.

---

## 6. Ciclos de Reprovação e Como Foram Resolvidos

### Ciclo 1 — `VEREDITO: AJUSTES_NECESSARIOS` (`40fbca8e`)
O Revisor de Pesquisa reprovou a primeira versão da entrega apontando **6 lacunas objetivas**:

1. **Fidelidade literal às estatísticas dos resumos dos artigos:** exigida transcrição fiel de métricas e complexidades (`ERIC Pred=71, Size=211`; ordenação $O(d \log d)$ e acumulação $O(Cd)$; fallback `Grad→Score` `274/276 = 99.3%` com `24.0%` de ocupação mediana no ViT e `116/129 = 89.9%` com `46.3%` na ResNet).
2. **Inviabilidade de treino/validação de `HCG vs glandular` só no CRIC:** apontado que a base CRIC possui `0` casos glandulares positivos rotulados (`evaluate_cric_csv_benchmark.py:50-57`), exigindo restrição da Fase 1 às 6 classes escamosas e auditoria de especificidade em HCG escamoso.
3. **Erro arquitetural no tratamento de `NOREGION`:** a proposta inicial sugeria setar `classifier_uncertainty=1.0` / `is_abstained=True` em `SlideInputData` para `NOREGION`. O Revisor apontou que o Agregador (`P2.4`) é pós-motor e que, no `rules_engine.py`, esses campos apenas rebaixam `HSIL->ASC-H`, `LSIL->ASC-US` e `Adeno/AIS->AGC_FAVOR_NEOPLASIA`, sem suprimir `CEC`, `ASC-US` ou `AGC_NOS`.
4. **Aplicabilidade de $P(x)$, natureza de `E_rel` e robustez a outliers:** `rules_engine.py` não é uma camada linear aditiva para aplicar $P(x)$ diretamente (restrito ao Grupo 2); `E_rel` (`AUC=0,3477`) constitui inversão física já endereçada por `cv_od` (`P1.5`) e não polissemantia; e extremos `min`/`max` do VisionLogic são vulneráveis a outliers.
5. **Circularidade do Algoritmo 1 sobre placeholders `False`:** uso do Algoritmo 1 de IoU sobre `has_feathering`, `has_rosettes`, `has_mitoses` e `has_apoptotic_bodies` em `ClusterInstance` (`extract.py:981-989`) era circular por inexistirem máscaras anotadas desses alvos.
6. **Lacunas metodológicas e contratuais:** ausência de tratamento explícito de ordinalidade (`QWK`, 4 Cortes Clínicos, regra `R3` `LSIL + ASC-H`), contenção de `abN`, vieses de domínio, validação agrupada sem data leakage e demarcação do contrato externo do Agregador fora de `BethesdaDiagnosticReport`.

### Ciclo 2 — `VEREDITO: APROVADO` (`40fbca8e`)
- **Resolução:** o Pesquisador (`20dcbbb4`) incorporou integralmente os 6 ajustes: restaurou os números literais dos artigos; restringiu a Fase 1 às 6 classes escamosas em 4 Cortes Clínicos ordinais com `StratifiedGroupKFold`, contenção `abN <= 2` / `tail >= 10` e bloqueio de `HCG vs glandular` sem base externa; reposicionou o firewall causal exclusivamente para a evidência neural do Grupo 2 no Módulo Agregador pós-motor (`P2.4`) sob contrato externo `AggregatorEvidenceEnvelope` (`PYDANTIC_V2`); restringiu $P(x)$ ao Grupo 2 com quantis robustos ($q_{0.05}/q_{0.95}$ + MAD) e preenchimento neutro (`i0_slide`/mediana citoplasmática); reclassificou `E_rel` corretamente; e restringiu o Algoritmo 1 às máscaras reais existentes (`cell_mask`, `nuc_masks`, `ring_mask`).
- **Desfecho:** aprovado sem ressalvas no Ciclo 2.

---

## 7. Pendências, Riscos e Próximos Passos

### Pendências e Lacunas de Dados
- **Zero positivos glandulares no CRIC:** impede qualquer treino ou validação de `HCG vs glandular` dentro do CRIC.
- **Ausência de máscaras anotadas de agrupamentos/eventos raros:** `has_feathering`, `has_rosettes`, `has_mitoses` e `has_apoptotic_bodies` permanecem `False` em `ClusterInstance`.
- **Pendências de infraestrutura de features/schema (tratadas fora da Tarefa 4):** `cv_od` calculado em `extract.py:336` sem emissão em `to_json()` e ausência de `RuleProfile` em `models.py`.
- **Experimentos das Fases 1–3 não executados:** as metas de aceite listadas na Seção 3.3 são especificações técnicas para execução futura, ainda sem resultados experimentais gerados nesta tarefa.

### Riscos Mapeados
- **Viés de domínio e variação de corante:** sem normalização fotométrica prévia (`calibration.py`), extrações simbólicas e limiares neurais sofrem *domain shift*.
- **Explosão simbólica / perda de performance:** NeSyFOLD sem contenção de `abN` ou aplicado em alta cardinalidade degrada rapidamente acurácia e fidelidade.
- **Sensibilidade a outliers e artefatos de ablação:** uso de `min`/`max` puros ou blur $G_{20}$ cru pode gerar limiares espúrios ou distorções de cromatina.
- **Ruptura de invariantes arquiteturais:** acoplar saídas de falha de CNN a `SlideInputData` ou alterar `BethesdaDiagnosticReport` (`extra="forbid"`) comprometeria a retrocompatibilidade e a lógica normativa do motor determinístico.

### Próximos Passos
1. Executar prototipagem offline da **Fase 1** (FOLD-SE-M tabular nas 6 classes escamosas do CRIC com 4 Cortes Clínicos ordinais e `StratifiedGroupKFold`), verificando as metas quantitativas (`Cell QWK >= 0.88`, `Slide QWK >= 0.89`, `CEC Recall > 50%`, `Spec Corte 3 >= 95%`, `<= 30` cláusulas).
2. Condicionar qualquer frente glandular (`HCG vs glandular`) ou rotulagem semântica de agrupamentos (`ClusterInstance`) à obtenção de base externa anotada.
3. Avançar para a **Fase 2** após consolidação de `calibration.py` e emissão de `cv_od`, e posteriormente implementar a **Fase 3** no Módulo Agregador `P2.4` usando `AggregatorEvidenceEnvelope`.

---

## 8. Referências aos Logs

- Log consolidado de orquestração (delegações, ocorrências e histórico dos Ciclos 1 e 2 da Tarefa 4):
  - `.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md`
