# Motor de Regras Determinístico Bethesda (Grupo 1 — Projeto XAI Citopatologia Cervical)

Módulo determinístico, auditável e formalmente tipado do **Sistema Bethesda para Citopatologia Cervical (TBS 2014 / Nayar & Wilbur 2015)**, desenvolvido para integração no pipeline multiagente de Inteligência Artificial Explicável (XAI) do Grupo 1 e conexão com os classificadores e redator de laudos do Grupo 2.

Nesta versão, a ingestão é **estritamente focada na morfometria computacional da imagem**, integrando o **Subconjunto Mínimo de Parâmetros Morfométricos para Citopatologia Cervical (Papanicolau)** e desacoplando metadados clínicos externos e do exame.

---

## 1. Visão Geral da Arquitetura Multiagente

No fluxo do projeto:
1. **Grupo 1:**
   - *Agente Segmentador de Instâncias:* extrai máscaras celulares/aglomerados via `Cellpose cyto3` a partir de patches da lâmina inteira (WSI).
   - *Agente de Morfometria:* calcula métricas primitivas e de patch, gravando em `.json`.
   - **Agente do Motor de Regras Determinístico (ESTE MÓDULO):** consome as medidas morfométricas (M1–M8, D1–D10, P1–P10) e a configuração versionada (`thresholds.yaml`), avalia a taxonomia Bethesda e emite o laudo diagnóstico estruturado com rastro formal de regras ativadas.
   - *Agente Agregador do Objeto de Evidências:* consolida a saída deste motor com os mapas Grad-CAM e probabilidades Softmax da CNN/ViT do Grupo 2.
2. **Grupo 2:**
   - Classificador de patches/células, RAG documental e LLM redator de laudo canônico.

---

## 2. O Subconjunto Mínimo de Morfometria Papanicolau Implementado

O motor opera em total conformidade com a especificação neurossimbólica revisada:

### 2.1. Parâmetros Primitivos Mínimos (por Célula)
- **M1. Área Nuclear ($A_n$):** em $\mu\text{m}^2$ ($N_{\text{pix}} \times \text{mpp}^2$).
- **M2. Solidez Nuclear ($S_n$):** $S_n = A_n / A_{\text{conv}}$ (queda indica reentrâncias e sulcos).
- **M3. Densidade Óptica Nuclear ($OD_n$):** média na máscara nuclear ($-\log_{10}(I/I_0)$).
- **M4. Entropia da Cromatina ($E_n$):** textura GLCM ou $CV_{OD} = \sigma_{OD} / OD_n$.
- **M5. Área Celular Total ($A_c$):** em $\mu\text{m}^2$ (incluindo o núcleo).
- **M6. Número de Núcleos ($n_n$):** contagem de núcleos ($n_n > 1$ indica multinucleação, critério de LSIL).
- **M7. Excentricidade Celular ($e_c$):** opcional.
- **M8. Solidez Celular ($S_c$):** $S_c = A_c / A_{\text{conv}, c}$ (descritor de forma citoplasmática).

### 2.2. Parâmetros Derivados Úteis para Uso Neurossimbólico
- **D1. Tamanho Nuclear Relativo ($A_{\text{rel}}$):** $A_{\text{rel}} = A_n / A_{\text{ref}}$ (invariante intra-lâmina).
- **D2. Razão Núcleo/Célula ($N/C$):** $N/C = \sum A_n / A_c$ (convenção $3\text{--}5\%$ para intermediárias normais).
- **D3. Hipercromasia Relativa ($H_{\text{rel}}$):** $H_{\text{rel}} = OD_n / OD_{\text{ref}}$.
- **D4. Irregularidade de Contorno Nuclear ($I_c$):** $I_c = 1 - S_n$; circularidade $C = 4\pi A / P^2$; razão de eixos.
- **D5. Heterogeneidade da Cromatina ($E_{\text{rel}}$):** $E_{\text{rel}} = E_n / E_{\text{ref}}$.
- **D6. Maturidade Celular ($M_c$):** basal, parabasal, intermediária, superficial.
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
- **P9. Diátese Tumoral / Fundo Sujo:** pista para invasão neoplásica (CEC / AIS).
- **P10. Qualidade e Confiança:** nitidez e escore de segmentação.

---

## 3. Estrutura do Repositório

```text
motor_xai/
├── config/
│   └── thresholds.yaml         # Metadados de versão, constantes universais e limiares neurossimbólicos calibrados
├── schemas/
│   ├── __init__.py
│   └── models.py               # Modelos Pydantic (v1/v2) estritamente tipados com M1–M8, D1–D10 e P1–P10
├── engine/
│   ├── __init__.py
│   └── rules_engine.py         # BethesdaDeterministicRuleEngine (Pipeline sequencial em 6 estágios)
├── mappings/
│   ├── __init__.py
│   └── inca_mapping.py         # Dicionário determinístico de tradução Bethesda -> Nomenclatura INCA (Tabela 10)
├── guidelines/
│   ├── __init__.py
│   └── clinical_management.py  # Camada E: Conduta Clínica (ASCCP/INCA) desacoplada
├── tests/
│   ├── __init__.py
│   └── test_rules_engine.py    # Testes unitários automatizados cobrindo morfometria e regras
├── docs/
│   └── motor_regras.drawio.xml # Diagrama arquitetural atualizado (sem metadados clínicos externos)
├── main.py                     # Script de demonstração executando os Casos Clínicos 1 e 2
└── README.md
```

---

## 4. O Pipeline Sequencial em 6 Estágios

- **Estágio 0 (Portão de Ingestão Morfométrica):** valida o pacote estruturado de células e aglomerados.
- **Estágio 1 (Calibração Intra-Lâmina):** filtra células intermediárias normais, calcula $A_{\text{ref}}$, $OD_{\text{ref}}$ e $E_{\text{ref}}$, e normaliza as medidas de todas as instâncias em $A_{\text{rel}}$, $H_{\text{rel}}$, $E_{\text{rel}}$ e graus fuzzy $\mu_k$.
- **Estágio 2 (Morfometria Operacionalizável - Camada C):**
  - *Ramo 2A (Células Isoladas - Escamosa):* avalia eixo epidérmico/baixo grau ($A_{\text{rel}}$ 2.5-3x para ASC-US; > 3x para LSIL com multinucleação/halo) vs. eixo basal/alto grau ($N/C > 0{,}5 / \ge 0{,}7$ + contorno irregular $I_c$ para HSIL/ASC-H; macronucléolo/pleomorfismo para CEC).
  - *Ramo 2B (Aglomerados - Glandular):* avalia critérios arquiteturais em clusters 3D (sobreposição P6, perda de favo de mel, *feathering*, rosetas, paliçada para AGC/AIS).
- **Estágio 3 (Incerteza, Contagem Celular e Abstenção - Regra R5):** avalia se candidatas a alto grau somam $\ge 10$ células (confirma `HSIL`) ou entre 1 e 9 células (rebaixa deterministicamente para `ASC-H`).
- **Estágio 4 (Agregação de Lâmina e Hierarquia de Gravidade - Camada B):** executa as regras R1 (máximo), R2 (exclusão intra-linhagem), R3 (exceção legítima de coexistência `LSIL + ASC-H`) e R4 (independência escamosa e glandular).
- **Estágio 5 (Qualificadores - Camada D e Adequação Revogável - Camada A):**
  - *Camada A:* se houver atipia epitelial, define status como `SATISFATÓRIA` (revoga baixa celularidade). Se NILM, aplica limiares numéricos de celularidade mínima (5.000 células) e obscurecimento (> 75%).
  - *Camada D:* anexa organismos microbiológicos e alterações celulares reativas.
- **Estágio 6 (Formatação Canônica, Mapeamento INCA e Desacoplamento):** formata o laudo nos blocos canônicos do Bethesda, traduz para a Nomenclatura Brasileira do INCA e mantém a conduta clínica (Camada E) desacoplada.

---

## 5. Como Executar

### Pré-requisitos
- Python 3.9+
- `pydantic`
- `pyyaml`

### Executando a Demonstração dos Casos Clínicos Sintéticos
```bash
python3 main.py
```

### Executando a Interface Gráfica Interativa (Web GUI)
O sistema possui uma interface web moderna e intuitiva com suporte a arrastar e soltar (drag & drop), editor JSON em tempo real, presets de casos clínicos e inspeção visual estruturada dos laudos e rastro auditável XAI:

```bash
# Inicia o servidor HTTP da GUI (porta 8080 padrão)
python3 gui_server.py 8080
```
Em seguida, abra o navegador em `http://localhost:8080`.

### Executando o Pipeline com Entrada Mockada
```bash
python3 run_mock_pipeline.py
```

### Executando a Bateria de Testes
```bash
python3 tests/test_rules_engine.py
```

