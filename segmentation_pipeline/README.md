# Módulo de Extração Morfométrica e Fotométrica — Citologia Cervical

Módulo Python (`extract.py`) para extração de atributos morfométricos, fotométricos, texturais e espaciais a partir de imagens de citopatologia cervical (exame de Papanicolaou) e segmentações de citoplasma e núcleo. Projetado com convenções alinhadas ao **Sistema Bethesda** e validado no dataset público **CRIC Cervix** (400 imagens, 3.233 células, calibração oficial de $0{,}228\ \mu\text{m/pixel}$).

> [!NOTE]
> **Escopo deste repositório:** esta documentação cobre exclusivamente o **módulo de extração** (`extract.py`), seus scripts auxiliares, visualizadores e relatórios de validação. O motor de regras simbólicas (`motor_xai/`) é um componente externo e independente; aqui ele aparece apenas na definição do **contrato de saída JSON** (`SlideInputData`) produzido por `Patch.to_json()`.

---

## Mapa da Documentação

A documentação está organizada por objetivo para evitar duplicação e facilitar a consulta:

| Se você quer... | Documento | O que você encontra |
|---|---|---|
| **Começar a usar o módulo** | [Guia de Uso](docs/guia-de-uso.md) | Instalação, formato de entrada (YOLO-seg), uso da API Python, opções de calibração/qualidade, visualização, exportação JSON e comandos CLI |
| **Entender como funciona por dentro** | [Arquitetura e Funcionamento](docs/arquitetura-e-funcionamento.md) | Fluxo interno do pipeline, pareamento núcleo ↔ citoplasma em 2 passadas, fórmulas e decisões de projeto ($M_1$–$M_8$, $D_1$–$D_{10}$, $P_1$–$P_{10}$), otimizações e limitações |
| **Consultar assinaturas e campos** | [Referência da API e Contrato JSON](docs/referencia-api.md) | Assinaturas, parâmetros, padrões e retornos de `Patch`, `Cel`, `collect()`, `patch_metrics()`, funções auxiliares e schema `SlideInputData` |
| **Ver a validação técnica e biológica** | [Relatório de Validação (CRIC e Sintéticos)](docs/relatorios/validacao-cric.md) | Testes sintéticos analíticos e baterias `T1`–`T5` nas 400 imagens do CRIC (`mpp = 0,228 µm/px`), boxplots por classe e histórico de otimizações |
| **Ver estudos de parâmetros e Bethesda** | [Análise Morfométrica e Estudo de Parâmetros](docs/relatorios/analise-bethesda-e-parametros.md) | Comparação das métricas extraídas com referências Bethesda, sensibilidade à régua $A_{\text{ref}}$, avaliação empírica de canais (R/G/B/gray), GLCM e raio do halo |
| **Ver a calibração em nível de WSI** | [Relatório de Calibração WSI vs. Código Atual](docs/relatorios/calibracao-wsi.md) | Modelo hierárquico *Empirical Bayes* de fundo limpo ($I_0$) e célula média ($P_2$), comparação S0 vs. S1–S3 nas 400 imagens do CRIC e datasets WSI públicos |

---

## Instalação e Início Rápido

**Requisitos:** Python 3.10+.

```bash
pip install -r requirements.txt
```

### Exemplo mínimo em Python

```python
from extract import Patch

# 1. Carrega a imagem RGB e os polígonos YOLO-seg (0 = citoplasma, 1 = núcleo)
patch = Patch(
    image_path="caminho/da/imagem.png",
    label_path="caminho/das/labels.txt",
    coords=(0, 0),
    mpp=0.228,             # resolução espacial em µm/pixel
    quality_checks=True,   # ativa flags geométricos por célula (border, overlap, assignment)
)

# 2. Estima intensidade de fundo I0 e a régua interna de células maduras normais (P2)
i0 = patch.estimate_i0()
ref = patch.estimate_reference(i0=i0)

# 3. Extrai todas as medidas celulares (M1..M8 e D1..D10)
cells, orphans, cyto_rows, nuc_rows = patch.collect(
    i0=i0,
    a_ref=ref["a_ref"],
    od_ref=ref["od_ref"],
    e_ref=ref["e_ref"],
)

# 4. Agrega métricas espaciais do patch (P1..P10) e exporta o contrato JSON (SlideInputData)
metricas_patch = patch.patch_metrics(
    i0=i0, cells=cells, orphans=orphans, cyto_rows=cyto_rows, nuc_rows=nuc_rows, ref=ref
)
payload = patch.to_json(save_path="saida/patch_morfometria.json", i0=i0)
```

Para exemplos completos (DataFrames, visualização interativa, múltiplos patches por lâmina e solução de problemas), consulte o [Guia de Uso](docs/guia-de-uso.md).

---

## Principais Comandos (CLI)

```bash
# 1. Verificação matemática sintética das fórmulas e da calibração WSI
python tests/test_synthetic_extract.py
python tests/test_calibration.py

# 2. Visualização interativa com Plotly (zoom, pan e hover com métricas)
python scripts/visualizar_interativo.py
python scripts/visualizar_interativo.py --dataset cric --image 008df697 --mpp 0.228

# 3. Exportação de JSONs (SlideInputData) a partir do dataset CRIC
python scripts/export_jsons.py --n-images 40 --mpp 0.228 --out jsons_exportados

# 4. Validação no dataset CRIC Cervix (baterias T1 a T5, padrão mpp=0.228)
python tests/test_extract_cric.py             # amostra estratificada (40 imagens)
python tests/test_extract_cric.py --all       # dataset completo (400 imagens / 3.233 células)

# 5. Boxplots e análises estatísticas a partir de uma execução salva (padrão: completo_mpp0228)
python scripts/generate_boxplots.py
python scripts/comparar_bethesda.py
python scripts/avaliar_canais_e_parametros.py --mpp 0.228

# 6. Avaliação comparativa da calibração em nível de WSI vs. código atual (400 imagens CRIC)
python scripts/avaliar_calibracao_wsi.py
```

---

## Estrutura do Repositório

```text
projeto/
├── README.md                                  # Visão geral e índice da documentação
├── requirements.txt                           # Dependências Python
├── .gitignore                                 # Filtros de datasets e saídas pesadas
├── extract.py                                 # Módulo central de extração (Patch, Cel, P1..P10, to_json)
├── calibration.py                             # Calibração opcional em nível de WSI (SlideCalibrator, I0 e célula média)
│
├── docs/                                      # Documentação organizada do módulo de extração
│   ├── guia-de-uso.md                         # Guia prático de uso (API e CLI)
│   ├── arquitetura-e-funcionamento.md         # Funcionamento interno, algoritmos e decisões de projeto
│   ├── referencia-api.md                      # Referência técnica de classes, métodos e JSON
│   ├── assets/                                # Figuras explicativas do pipeline e do dataset
│   ├── referencias/                           # Material técnico de referência (PDF)
│   └── relatorios/
│       ├── validacao-cric.md                  # Relatório de validação (sintéticos + CRIC calibrado)
│       ├── analise-bethesda-e-parametros.md   # Comparação Bethesda e estudo de canais/GLCM/halo
│       └── calibracao-wsi.md                  # Calibração WSI (fundo + célula média) vs. código atual
│
├── tests/                                     # Suítes de verificação e validação
│   ├── test_synthetic_extract.py              # Testes analíticos sintéticos das fórmulas
│   ├── test_calibration.py                    # Testes sintéticos da calibração WSI e retrocompatibilidade
│   └── test_extract_cric.py                   # Suíte determinística de validação no CRIC (T1–T5)
│
├── scripts/                                   # Utilitários CLI e análises (independentes dos testes e do motor_xai)
│   ├── cric_io.py                             # Leitura/conversão compartilhada do dataset CRIC
│   ├── visualizar_interativo.py               # Visualizador interativo em Plotly
│   ├── export_jsons.py                        # Exportação em lote de payloads SlideInputData (CRIC)
│   ├── generate_boxplots.py                   # Geração de boxplots PNG por classe Bethesda
│   ├── comparar_bethesda.py                   # Cruzamento estatístico com referências Bethesda
│   ├── avaliar_canais_e_parametros.py         # Estudo empírico de canais, entropia e raio do halo
│   └── legacy/                                # Protótipos anteriores arquivados
│
├── data/                                      # Amostras leves de segmentação YOLO para testes rápidos
├── resultados_testes/                         # Artefatos gerados (CSVs, JSONs de resumo e plots)
│   ├── sanidade_40_mpp0228/                   # Validação calibrada (40 imagens, 1.136 células)
│   ├── completo_mpp0228/                      # Validação calibrada completa (400 imagens, 3.233 células)
│   ├── sanidade_40/                           # Execução anterior sem calibração (mpp=0, preservada)
│   └── completo/                              # Execução anterior sem calibração (mpp=0, preservada)
│
├── cric-export/                               # Dataset CRIC Cervix (ignorado pelo git)
└── motor_xai/                                 # Motor externo consumidor do JSON (ignorado pelo git)
```
