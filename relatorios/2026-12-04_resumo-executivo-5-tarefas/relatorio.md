# Resumo Executivo Consolidado — Resultados das 5 Tarefas (`motor_xai`)

- **Data:** `2026-12-04`
- **Projeto:** `motor_xai` (triagem e classificação citopatológica cervical pelo Sistema Bethesda)
- **Propósito deste documento:** Reunir, em linguagem direta e leitura rápida (~5 minutos), o que foi feito, descoberto e decidido nas 5 tarefas aprovadas pela equipe — com gráficos visuais para facilitar a interpretação.

---

## Painel Geral ("Em 1 minuto")

| Tarefa | Pergunta / Objetivo | Resposta Curta / Resultado Principal | Status |
| :--- | :--- | :--- | :--- |
| **1. Correção de Bugs** | Corrigir falhas críticas de conduta clínica, calibração, interface e testes (`P0.1`–`P1.5`). | **Tudo corrigido e validado** sem regressões (`44/44` testes do motor, `35/35` lâminas de referência, `100%` das regras cobertas). | **Concluída** |
| **2. Perfis Bethesda** | Quais medidas celulares realmente diferenciam cada classe escamosa na base CRIC? | **`nc_ratio`** ($\epsilon^2=0,8145$) e **área celular** ($\epsilon^2=0,7132$) dominam; reveladas 3 surpresas críticas (textura invertida em alto grau, sobreposição `ASC-US`/`LSIL` e trava em `CEC`). | **Concluída** |
| **3. 3 vs. 6 Classes e Híbrido** | É melhor classificar em 3 níveis de risco, 6 classes Bethesda ou usar arquitetura 3→6? | **Manter 6 classes + mostrar 3 níveis de risco (3A) por cima:** o motor já acerta **95,00%** em 3 níveis na lâmina, e o motor `R5` vence os híbridos em 6 classes (**73,00%**). | **Concluída** |
| **4. NeSyFOLD e VisionLogic** | O que vale aproveitar desses dois artigos de extração de regras sem quebrar o motor? | **Aproveitar ideias pontuais em 3 fases** (regras offline nas 6 escamosas, checagem visual robusta e filtro pós-motor), sem substituir regras médicas nem usar blur bruto. | **Concluída** |
| **5. ML Tabular vs. Motor** | Random Forest, XGBoost ou Gradient Boosting superam o Motor de Regras? | **Não na lâmina:** o Motor vence em **QWK (`0,8934` vs `0,8442`)** e **Macro-F1 (`74,26%` vs `66,19%`)**, usando ~11 regras auditáveis contra até 169 mil nós de árvores. | **Concluída** |

> [!NOTE]
> **Mini-glossário rápido para ler os números abaixo:**
> - **QWK:** concordância de `0` a `1` que pune mais forte erros clinicamente distantes (confundir normal com alto grau pesa muito mais do que confundir graus vizinhos).
> - **Macro-F1:** média equilibrada entre classes raras e comuns (impede que o acerto em classes frequentes esconda falhas em classes raras como `CEC`).
> - **OOF (*Out-of-Fold*):** teste em lâminas nunca vistas no treino, garantindo que o modelo não "decorou" lâminas parecidas.
> - **CRIC:** base real usada nos estudos, com **400 imagens/lâminas** e **3.224 células escamosas** filtradas (ou **3.233 núcleos** na extração bruta).

---

## Tarefa 1 — Correções Críticas de Segurança, Calibração e Interface (`P0.1`–`P1.5`)

### O que precisávamos resolver
Corrigir 9 falhas prioritárias registradas no backlog técnico (`P0.1–P0.4` e `P1.1–P1.5`) que afetavam a segurança da conduta clínica, a consistência entre laboratórios, os falsos alarmes glandulares, a interface Web e o cálculo real das métricas de avaliação.

### O que fizemos (em benefícios concretos)
- **Segurança clínica na conduta (`P0.1` e `P0.4`):** amostras rejeitadas agora têm prioridade absoluta e entradas desconhecidas geram erro explícito (`ValueError`) — impedindo que amostras inválidas ou cânceres raros caiam silenciosamente em retorno de rotina (`NILM`). Todas as **18 categorias Bethesda** foram cobertas, e a nota do INCA para células endometriais ($\ge 45$ anos) passou a distinguir contexto benigno de atípico sem contradição.
- **Calibração entre laboratórios preservada (`P0.2`):** o motor passou a priorizar a escala física real (`µm/pixel`) e referências externas de lâmina inteira (WSI), mantendo o comportamento estável em testes com variação simulada de microscópio (`0,55x`, `1,0x` e `1,80x`) sem quebrar payloads antigos.
- **Fim dos falsos alarmes glandulares em lesões escamosas (`P0.3`):** agrupamentos densos escamosos (HCG) deixaram de disparar falso diagnóstico glandular (`AGC`/`AIS`), exigindo arquitetura glandular positiva e preservando **13/13** detecções glandulares verdadeiras.
- **Interface Web corrigida e protegida (`P1.1`):** a interface passou a exibir todas as métricas reais e os **7 estágios (0–6)**, diferenciar limiares de celularidade (convencional `8.000` vs. meio líquido `5.000`) e incluir **proteção contra XSS** (*escape* de HTML).
- **Motor seguro para rodar em paralelo e métricas corrigidas (`P1.2`–`P1.5`):** o motor passou a copiar os dados de entrada antes de avaliar (validado em paralelo com **8 threads**), e corrigimos o cálculo ordinal do QWK no notebook CRIC (que antes subestimava o QWK de lâmina como `0,5638`, quando o valor real é **`0,8934`**, e o de célula como `0,6039`, quando o real é **`0,8749`**).

![Painel de validação unificada e correção do cálculo de QWK na Tarefa 1](imagens/t1_cobertura_validacao.png)

> [!IMPORTANT]
> **Conclusão prática:** Todas as 9 frentes foram aprovadas sem reprovações de código: **44/44** testes do motor, **11/11** da conduta clínica, **35/35** lâminas e **287/287** células de referência (**100%**, `QWK = 1,0000`), com **45/45** regras cobertas e **5/5** invariantes arquiteturais preservados. O sistema está estável e seguro para uso e validação externa.

### Limitações importantes para ter em mente
- A base bruta de imagens CRIC (`engine_pipeline/data/cric_morfometry/`) não estava disponível localmente; por isso, a suíte sobre dados brutos foi corretamente marcada como ignorada (`SKIPPED`), sem gerar falso positivo de aprovação.
- Os itens evolutivos de médio/longo prazo (`P2.1` a `P2.4`) continuam abertos no backlog para os próximos ciclos.

---

## Tarefa 2 — O que Realmente Caracteriza Cada Classe Bethesda (Células Escamosas)

### O que precisávamos responder
Identificar, nos dados reais do CRIC (`3.233` núcleos / `3.224` células em `400` imagens), quais medidas diferenciam de fato cada classe escamosa — e onde as regras atuais do motor estão alinhadas ou em conflito com os dados.

### Guia rápido das 6 classes escamosas (CRIC)

| Classe | Amostras (CRIC) | O que mais caracteriza na prática | Números-chave (medianas) |
| :--- | :--- | :--- | :--- |
| **NILM** *(Normal)* | `862` núcleos (`314` img) | Citoplasma amplo e núcleo pequeno, regular e estável | Razão N/C **0,026**; célula **1.407,6 µm²**; núcleo **39,0 µm²** |
| **ASC-US** *(Atipia indet.)* | `286` núcleos (`137` img) | Núcleo aumentado (~3x o normal), mas **mais pálido** que o normal | Núcleo **123,5 µm²** (`3,191x`); `od` **0,306** (`0,634x`); N/C **0,129** |
| **LSIL** *(Baixo grau)* | `598` núcleos (`165` img) | Núcleo grande como ASC-US, porém **mais escuro, texturizado e com mais halo** | Núcleo **123,7 µm²** (`3,213x`); entropia **3,658**; halo em **25,8%** |
| **ASC-H** *(Atipia alto grau)* | `536` núcleos (`33` img) | Salto brusco da razão N/C em célula menor (separa de LSIL com **AUC = 0,994**) | Razão N/C **0,530**; célula **140,5 µm²**; `34,89%` sem halo medido |
| **HSIL** *(Alto grau)* | `874` núcleos (`41` img) | Citoplasma mínimo, razão N/C máxima e núcleo bem escuro (hipercromasia) | Razão N/C **0,646**; célula **110,8 µm²**; `od` **0,768** (`1,538x`) |
| **CEC** *(Carcinoma)* | `77` núcleos (`21` img) | **Forma alongada/bizarra e contorno irregular**, com razão N/C menor que HSIL | Razão N/C **0,341**; irregularidade nuc. **0,079**; along. **1,786** |

![Poder de separação global das features, trajetória da razão N/C e surpresas nas fronteiras clínicas](imagens/t2_features_bethesda.png)

### O que descobrimos — As 3 grandes surpresas dos dados
1. **Entropia e variação de densidade óptica (`cv_od`) CAEM no alto grau:** ao contrário da intuição clássica, em `HSIL` a entropia cai para **2,972** (vs. **3,658** em `LSIL`) e o `cv_od` cai para **0,227** (vs. **0,295**). Ambos invertem de direção (**AUC = 0,323** e **0,349** em `NILM vs >=HSIL`), ou seja, usar essas variáveis como "quanto maior, mais grave" derrubaria o desempenho em `HSIL`.
2. **`ASC-US` e `LSIL` se sobrepõem fortemente em tamanho:** os dois grupos têm praticamente o mesmo tamanho nuclear (**123,5** vs. **123,7 µm²**; `ratio_area_normalized` tem **AUC = 0,514**, quase um cara ou coroa). O que ajuda a separá-los é a densidade óptica (**AUC = 0,674**), a textura (`entropy`, **0,642**) e o halo perinuclear (**25,8%** vs. **15,7%**). Já a fronteira **`LSIL vs ASC-H`** é a mais limpa de todo o banco (**AUC = 0,994** pela razão N/C).
3. **`CEC` queratinizante tem razão N/C menor que `HSIL` e sofre bloqueio no motor padrão:** por conservar citoplasma alongado/queratinizado, a mediana de `nc_ratio` no `CEC` cai para **0,341**. Porém, no modo `standard_bethesda` do motor, a regra de `CEC` queratinizante está presa dentro do filtro `nc_ratio >= 0,50`, bloqueando parte desses casos quando seus sinais reais são **irregularidade nuclear (`AUC = 0,754`), densidade óptica (`AUC = 0,752`), alongamento (`1,786`) e irregularidade celular (`Q75 = 0,283`)**.

- **Nota sobre classes glandulares e outras malignidades:** há **`0` amostras positivas** de `AGC`, `AIS`, `Adenocarcinoma` e `Outras neoplasias malignas` no CRIC. Todas as regras glandulares vigentes no motor seguem estritamente os consensos clínicos (TBS 2014 / INCA 2012).

> [!IMPORTANT]
> **Conclusão prática:** Não devemos ativar regras baseadas em entropia (`E_rel`) para `HSIL`, e o próximo ajuste clínico prioritário no motor é **liberar a regra de `CEC` queratinizante da trava `nc_ratio >= 0,50`**, apoiando-a em irregularidade e densidade óptica (validando rigorosamente contra falsos positivos em `LSIL` e `NILM`).

### Limitações importantes para ter em mente
- Não existem casos glandulares rotulados no CRIC para testar ou calibrar o Ramo 2B empiricamente.
- A falta de medição de `halo` em alto grau (`69,34%` ausente em `HSIL` vs. `0%` em `ASC-US`/`LSIL`) decorre do desaparecimento real do citoplasma — logo, ausência de halo nunca deve ser preenchida ingenuamente nem usada para descartar gravidade.

---

## Tarefa 3 — 3 Macro-Classes (Baixa / Média / Alta) ou 6 Classes Bethesda? E o Híbrido 3→6?

### O que precisávamos responder
Descobrir se vale a pena trocar as **6 classes Bethesda** por **3 macro-classes de risco** — e se um sistema hierárquico em 2 etapas (**3→6**) supera o motor plano atual na célula e na lâmina.

### Resposta direta e o que descobrimos
- **3 classes ou 6 classes? Depende do agrupamento — no Esquema 3A, o ganho é enorme:**
  - Quando agrupamos por risco clínico real (**Esquema 3A**: `Baixa = {NILM}`, `Média = {ASC-US, LSIL}`, `Alta = {ASC-H, HSIL, CEC}`), o motor atual salta de **73,00%** de acurácia em 6 classes (`QWK = 0,8934`) para **95,00% de acurácia em 3 níveis na lâmina** (`QWK = 0,9288`, `Macro-F1 = 93,83%`), com apenas **1/75 (1,33%)** falso negativo de alto grau e **zero erros extremos** (`Alta → Baixa` ou `Baixa → Alta`). Na célula, sobe de **72,15%** para **91,16%**.
  - **Por que o salto é tão grande?** Porque **81,48% dos erros do motor na lâmina (`88/108`)** — e **68,26% na célula (`613/898`)** — acontecem **dentro do mesmo nível de risco** (como confundir `ASC-US` com `LSIL` ou `ASC-H` com `HSIL`).
- **Por que o Esquema 3B falhou:** ao tentar juntar `ASC-US` com `NILM` e `ASC-H` com `LSIL` (`Baixa = {NILM, ASC-US}`, `Média = {LSIL, ASC-H}`, `Alta = {HSIL, CEC}`), a acurácia na lâmina desabou para **76,25%** (`QWK = 0,7247`), porque **87,96% dos erros (`95/108`)** passaram a cruzar entre grupos, rompendo a fronteira biológica natural entre `LSIL` e `ASC-H`.
- **E o modelo hierárquico (`3A → 6`)?**
  - **Na célula (OOF):** o hierárquico reduz falsos negativos de alto grau (de **5,51%** no motor para **2,3%–2,9%**) e ajuda modelos simples (`69,91%` vs. `67,83%` em árvore rasa), chegando a **74,60%** com `Random Forest` usando 21 variáveis (`H3-RF`). Contudo, frente a modelos planos de 6 classes (`Flat6`), a diferença prática é mínima (~`0,2–0,7 pp`).
  - **Na lâmina (`N=400`, que define a conduta médica):** **o Motor Atual de 6 classes (`R5`) continua sendo o melhor em tudo** (`73,00%` acurácia, `74,26%` Macro-F1, `QWK = 0,8934`, `CEC F1 = 92,31%` e `1/75` falso negativo de alto grau). O melhor híbrido OOF na lâmina (`H2b-RF`) ficou em **72,50%** (`QWK = 0,8796`), e variantes puras de ML em 3 classes deixaram passar até **5/75 (6,67%)** casos de alto grau.

![Comparação de desempenho 6 classes vs 3A vs 3B na lâmina e decomposição dos 108 erros do motor](imagens/t3_3vs6_decomposicao.png)

```mermaid
flowchart LR
    A["Células da Lâmina"] --> B["Motor de Regras (6 classes Bethesda)"]
    B --> C["Laudo Oficial: 6 Classes (73,0% acerto | QWK 0,893)"]
    C --> D["Resumo Visual 3A: Baixa / Média / Alta (95,0% acerto | 1/75 FN Alta)"]
```

> [!TIP]
> **Conclusão prática ("o melhor dos mundos"):** **Manter as 6 classes Bethesda** como saída oficial do motor e **exibir por cima um painel-resumo com os 3 níveis de risco do Esquema 3A (`Baixa / Média / Alta`)**. Assim preservamos o laudo clínico exigido e entregamos **95,00% de acurácia** e **98,67% de sensibilidade para `>=ASC-H`** na triagem imediata.

### Limitações importantes para ter em mente
- Os limiares do motor foram ajustados conhecendo a base CRIC (*in-sample*), enquanto os modelos de ML foram avaliados em lâminas não vistas (OOF); além disso, o CRIC tem apenas **15,0% de lâminas normais (`60/400`)**, muito distante dos **>90%** do rastreamento real.
- Nos CSVs pré-computados avaliados antes da atualização final da Tarefa 1, havia **4/400 (`1,00%`)** menções glandulares falso-positivas sobre lesões escamosas graves.

---

## Tarefa 4 — O que Aproveitar de NeSyFOLD e VisionLogic

### O que precisávamos responder
Investigar se as técnicas de extração de regras dos artigos **NeSyFOLD** e **VisionLogic** podem melhorar o `motor_xai` sem perder explicabilidade clínica nem quebrar a arquitetura atual.

### Em português simples, o que são os dois métodos
- **NeSyFOLD (`arXiv:2301.12667v3`):** lê os filtros internos de uma rede neural de imagem e os transforma em regras lógicas ("se-então" com exceções), dando significado visual às regras ao comparar mapas de ativação com máscaras reais de células e núcleos.
- **VisionLogic (`arXiv:2503.10547v3`):** analisa uma rede neural já pronta para descobrir quais poucas variáveis realmente bastam para cada decisão (**1 a 7** em média nos testes do artigo), calcula faixas numéricas por classe e verifica se a região apontada na imagem é mesmo causal borrando-a para testar se a decisão muda.

### O que vale aproveitar no projeto (3 ideias práticas)
1. **Extrator tabular offline nas 6 classes escamosas (Fase 1):** usar a indução lógica do NeSyFOLD (`FOLD-SE-M`) apenas em ambiente offline sobre as 6 classes escamosas organizadas em 4 degraus clínicos (`>=ASC-US`, `>=LSIL`, `>=ASC-H`, `>=HSIL` + `CEC`), limitando o tamanho a **<= 30 cláusulas** (com no máximo 2 exceções por regra) para descobrir limiares que elevem o recall celular de `CEC` para **> 50%** (frente aos `38,67%–41,33%` no CSV legado).
2. **Explicabilidade visual resistente a extremos no Grupo 2 (Fase 2):** depois de calibrar cor e iluminação da lâmina (`calibration.py`), adaptar as faixas do VisionLogic usando **quantis robustos (`5%` e `95%`)** no lugar de mínimo/máximo puro e testar relevância visual preenchendo a região com **fundo limpo neutro** (vidro ou citoplasma médio), restringindo a ancoragem visual a máscaras que já existem (`cell_mask`, `nuc_masks`, `ring_mask`).
3. **Filtro de segurança ("firewall") e enxugamento do rastro pós-motor (Fase 3):** no futuro Módulo Agregador (`P2.4`), via contrato externo separado do laudo oficial, descartar sinais de rede neural que não foquem em células reais (`< 30%` de sobreposição ou sem região válida) e separar regras decisivas das auxiliares na interface (meta: reduzir em **>= 50%** o volume de regras exibido).

### O que NÃO devemos adotar (3 armadilhas claras)
1. **Não substituir regras médicas oficiais (Bethesda/INCA) nem aplicar NeSyFOLD nas 18 classes:** quando o número de classes sobe, a acurácia do NeSyFOLD despenca (no próprio artigo, cai para **0,44** no `Places-10` contra **0,70** da rede original).
2. **Não usar borramento gaussiano bruto (`G20`) nem cortar variáveis contínuas em um único "sim/não":** borrar citologia simula perda de textura da cromatina e engana o classificador; binarizar métricas contínuas como `nc_ratio` destruiria a escala gradual entre `NILM`, `ASC-US`, `LSIL`, `ASC-H` e `HSIL`.
3. **Não jogar falhas da rede neural para dentro do laudo nem rotular eventos raros sem máscaras:** enviar abstenção da rede para `is_abstained` do motor dispararia rebaixamentos errados (`HSIL→ASC-H`, `LSIL→ASC-US`), e tentar mapear `feathering`, `rosettes` ou mitoses antes de anotar máscaras seria circular (são hoje campos fixos `False`).

```mermaid
flowchart LR
    CRIC["Dados CRIC (6 classes escamosas)"] -->|"Fase 1 (offline)"| FOLD["FOLD-SE-M (4 cortes clínicos, ≤ 30 cláusulas)"]
    FOLD -->|"Sugere ajustes de limiar"| CFG["thresholds.yaml / Motor de Regras"]
    SEG["segmentation_pipeline (extract.py / calibration.py)"] -->|"Fase 2 (calibração prévia)"| G2["Grupo 2: NeSyFOLD-EBP + VisionLogic (quantis e fundo neutro)"]
    SEG -->|"JSON SlideInputData (desacoplado)"| CFG
    CFG -->|"Laudo canônico intacto"| AGG["Fase 3: Módulo Agregador Pós-Motor P2.4"]
    G2 -->|"Firewall causal (evidência visual)"| AGG
    AGG -->|"Explicação enxuta (≥ 50% menos traces)"| GUI["Interface Clínica / Web GUI"]
```

> [!IMPORTANT]
> **Conclusão prática:** Ambos os métodos trazem boas peças de apoio — principalmente para **descobrir limiares melhores no eixo escamoso** e **filtrar explicações visuais espúrias fora do motor** —, mas nunca como substitutos diretos das regras determinísticas de Bethesda/INCA.

### Limitações importantes para ter em mente
- Trata-se de especificação científica aprovada (na 2ª revisão, após correção de 6 riscos arquiteturais); nenhuma das 3 fases foi implementada ou testada em código ainda.
- Qualquer treino ou auditoria automática da frente glandular continua bloqueado enquanto não houver casos glandulares positivos anotados.

---

## Tarefa 5 — Machine Learning Tabular Bate o Motor de Regras?

### O que precisávamos responder
Comparar de forma justa e estatística 5 famílias de Machine Learning tabular (`XGBoost`, `HistGradientBoosting`, `GradientBoosting`, `Random Forest` e `Decision Tree`) contra o **Motor de Regras Determinístico** na base CRIC — medindo acertos, equilíbrio entre classes raras, velocidade e explicabilidade.

### Resposta direta: **Não na lâmina (onde o diagnóstico é fechado).**
Na célula com as mesmas 9 variáveis, há empate técnico em acurácia e QWK — com vantagem estatística do Motor no equilíbrio entre classes (`Macro-F1`). Na lâmina, **o Motor vence significativamente**. O ML só alcança vantagem numérica na célula quando recebe **17 variáveis extras** da segmentação.

| Cenário avaliado | Motor de Regras | Melhor ML (OOF sem vazamento) | Resultado / Quem vence |
| :--- | :--- | :--- | :--- |
| **Célula — 9 variáveis** (`N = 3.224`) | Acc **72,15%** · Macro-F1 **66,14%** · QWK **0,8750** | Acc **72,27%** (`XGBoost`) · Macro-F1 **61,53%** (`RF_Bal`) · QWK **0,8802** (`RF`) | **Empate** em Acc/QWK (`p>0,60`); **Motor vence em Macro-F1** (`p=0,004`), melhor em `ASC-US` e `CEC`. |
| **Lâmina — 9 variáveis** (`N = 400`) | Acc **73,00%** · Macro-F1 **74,26%** · QWK **0,8934** | Acc **69,25%** · Macro-F1 **66,19%** · QWK **0,8442** (`RF + R5_Pop10_P85`) | **Motor vence claramente** em QWK (`p=0,0200`) e Macro-F1 (`p=0,0040`), com `CEC F1 = 92,31%`. |
| **Célula — 17 variáveis** (`N = 3.233`) | *(Não usa as 8 variáveis extras neste contrato)* | Acc **75,41%** (`RF`) · Macro-F1 **66,18%** (`RF_Bal`) · QWK **0,8944** (`RF_Bal`) | **Variáveis extras ajudam o ML** (`+2,46` a `+3,76 pp` em Acc e `+3,07` a `+5,16 pp` em Macro-F1). |

![Comparação de desempenho Macro-F1, QWK e complexidade estrutural entre Motor de Regras e modelos ML](imagens/t5_ml_vs_motor.png)

### Comparativo simples de Explicabilidade e Cobertura

| Critério | Motor de Regras Determinístico | Modelos de ML (Ensembles) |
| :--- | :--- | :--- |
| **Tamanho da lógica** | **~11 regras por lâmina** (`11,25` em média; `43` regras declaradas e `129` parâmetros no YAML) | **16.672 a 169.052 nós** espalhados em **200 a 720 árvores** por modelo |
| **Cobertura clínica** | **18 categorias Bethesda** (escamosas, glandulares, outras malignidades, adequabilidade e idade $\ge 45$) | **Somente as 6 classes escamosas** presentes no conjunto de treino CRIC |
| **Transparência** | Exata e direta: mostra regra, valor medido, operador e limiar (`0,83 ms/lâmina`) | Aproximada (*post-hoc* por perturbação); soma opaca de centenas de árvores |
| **Troca de laboratório** | Invariante por calibração interna na própria lâmina (`A_ref` / `OD_ref`) | Exige recalibração ou novo treino se mudar microscópio/corante |

> [!TIP]
> **Conclusão prática:** Substituir o Motor de Regras por modelos de árvore pura seria um **retrocesso na lâmina e na explicabilidade**. O caminho vencedor é **manter o Motor determinístico no centro** e enriquecê-lo com as novas variáveis morfológicas descobertas no cenário de 17 features (como `od`, `nuc_perim`, `iod`, `nuc_irregularity` e `axis_ratio`).

### Limitações importantes para ter em mente
- Os limiares do Motor foram ajustados conhecendo a coorte CRIC, enquanto o ML foi testado estritamente fora da amostra (OOF); além disso, a base CRIC tem só **15% de lâminas `NILM`**, exigindo confirmação externa.
- Os pacotes `lightgbm`, `catboost` e `shap` não estavam disponíveis no ambiente Python `3.14.0` (a explicabilidade local foi auditada por oclusão OOF e árvore de profundidade 5).

---

## Próximos Passos Recomendados (Top 4 Ações Concretas)

1. **Executar validação externa independente (fora da base CRIC):** testar o sistema em uma coorte multicêntrica real (>90% `NILM`) que contenha **casos glandulares positivos (`AGC`/`AIS`/`Adenocarcinoma`)**, eliminando o viés do CRIC e validando o Ramo 2B na prática.
2. **Exibir a camada de risco 3A (`Baixa / Média / Alta`) sobre o laudo canônico de 6 classes:** sem alterar o contrato do laudo Bethesda oficial, expor esse resumo no retorno/interface para aproveitar os **95,00% de acurácia** e **98,67% de sensibilidade para alto grau** na triagem.
3. **Destravar `CEC` queratinizante e levar novas variáveis da segmentação para o motor:** retirar a regra de `CEC` queratinizante de dentro do filtro `nc_ratio >= 0,50` (apoiando-a em irregularidade e densidade óptica, com trava rígida contra falsos positivos em `LSIL`/`NILM`) e passar a emitir/aproveitar `cv_od`, `iod` e irregularidade nuclear no fluxo do motor.
4. **Prototipar as melhorias modulares da Tarefa 4 (Fase 1 e Agregador `P2.4`):** focar a descoberta offline de regras no corte `CEC` e nos erros dentro do mesmo grupo (`ASC-US ↔ LSIL` e `ASC-H ↔ HSIL`, que concentram **81,48%** dos erros em lâmina) e evoluir o filtro pós-motor sem alterar as regras clínicas oficiais.

---

## Relatórios Técnicos Completos e Log (Referências)

Para consultar tabelas completas, matrizes de confusão, testes estatísticos e detalhes de auditoria de código/pesquisa:

- **Tarefa 1 (Engenharia — `P0.1`–`P1.5`):** [relatorio.md](../2026-12-04_tarefa1-correcao-bugs-backlog/relatorio.md)
- **Tarefa 2 (Características por Classe Bethesda):** [relatorio.md](../2026-12-04_tarefa2-caracteristicas-classes-bethesda/relatorio.md)
- **Tarefa 3 (3 vs. 6 Classes e Arquitetura 3→6):** [relatorio.md](../2026-12-04_tarefa3-classificacao-3-vs-6-classes-hierarquica/relatorio.md)
- **Tarefa 4 (NeSyFOLD e VisionLogic no `motor_xai`):** [relatorio.md](../2026-12-04_tarefa4-metodologias-extracao-regras-artigos/relatorio.md)
- **Tarefa 5 (ML Tabular vs. Motor de Regras):** [relatorio.md](../2026-12-04_tarefa5-classificador-tabular-vs-motor-regras/relatorio.md)
- **Log Consolidado de Orquestração:** [2026-12-04_orquestracao-5-tarefas.log.md](../../.agents/plugins/motor-xai-squad/logs/2026-12-04_orquestracao-5-tarefas.log.md)
