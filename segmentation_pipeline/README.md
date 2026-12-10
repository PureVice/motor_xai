# Módulo de Extração Morfométrica e Fotométrica — Citologia Cervical

Módulo Python (`extract.py` + `calibration.py`) para extração de atributos morfométricos, fotométricos, texturais e espaciais a partir de imagens de citopatologia cervical (exame de Papanicolaou) e segmentações de citoplasma e núcleo. Projetado com convenções alinhadas ao **Sistema Bethesda** e validado no dataset público **CRIC Cervix** (400 imagens, 3.233 células, calibração oficial de $0{,}228\ \mu\text{m/pixel}$).

> [!NOTE]
> **Escopo e desacoplamento no repositório unificado:** este diretório (`segmentation_pipeline/`) cobre exclusivamente o **pipeline de extração e calibração WSI** (`extract.py`, `calibration.py`), seus testes, scripts auxiliares, visualizadores e relatórios de validação. No repositório unificado, ele convive lado a lado com o diretório irmão `../engine_pipeline/` (motor determinístico de regras Bethesda/INCA), mantendo **desacoplamento estrito**: não há `import` obrigatório entre os dois pipelines — a integração ocorre exclusivamente via **contrato JSON (`SlideInputData`)** produzido por `Patch.to_json()` / `patches_to_json()` e validável localmente por `validate_slide_input_payload()`.

---

## Mapa da Documentação

A documentação está organizada por objetivo para evitar duplicação e facilitar a consulta:

| Se você quer... | Documento | O que você encontra |
|---|---|---|
| **Começar a usar o módulo** | [Guia de Uso](docs/guia-de-uso.md) | Instalação, formato de entrada (YOLO-seg), uso da API Python, calibração WSI, visualização, exportação/validação JSON e comandos CLI |
| **Entender como funciona por dentro** | [Arquitetura e Funcionamento](docs/arquitetura-e-funcionamento.md) | Fluxo interno do pipeline, pareamento núcleo ↔ citoplasma em 2 passadas, fórmulas e decisões de projeto ($M_1$–$M_8$, $D_1$–$D_{10}$, $P_1$–$P_{10}$), otimizações e limitações |
| **Consultar assinaturas e campos** | [Referência da API e Contrato JSON](docs/referencia-api.md) | Assinaturas exatas, parâmetros, padrões e retornos de `extract.py` (`Patch`, `Cel`, `patches_to_json`, `validate_slide_input_payload`, `resolve_motor_xai_dir`), `calibration.py` (`SlideCalibrator`, `SlideCalibration`, `LabPrior`, `measure_patch_background`) e schema `SlideInputData` |
| **Ver a validação técnica e biológica** | [Relatório de Validação (CRIC e Sintéticos)](docs/relatorios/validacao-cric.md) | Testes sintéticos analíticos e baterias `T1`–`T5` nas 400 imagens do CRIC (`mpp = 0,228 µm/px`), boxplots por classe e histórico de otimizações |
| **Ver estudos de parâmetros e Bethesda** | [Análise Morfométrica e Estudo de Parâmetros](docs/relatorios/analise-bethesda-e-parametros.md) | Comparação das métricas extraídas com referências Bethesda, sensibilidade à régua $A_{\text{ref}}$, avaliação empírica de canais (R/G/B/gray), GLCM e raio do halo |
| **Ver a calibração em nível de WSI** | [Relatório de Calibração WSI vs. Código Atual](docs/relatorios/calibracao-wsi.md) | Modelo hierárquico *Empirical Bayes* de fundo limpo ($I_0$) e célula média ($P_2$), comparação S0 vs. S1–S3 nas 400 imagens do CRIC e datasets WSI públicos |
| **Ver a auditoria de integração WSI ↔ motor** | [Relatório de Integração no Novo `motor_xai`](docs/relatorios/integracao-novo-motor-xai.md) | Benchmark lado a lado no CRIC (400 imagens / 3.224 células), validação da Fase 2 (*flat-field*, *black-level*, entropia normalizada, `mpp=0`) e auditoria histórica do handshake com o motor |

---

## Atualizações Recentes do Contrato JSON (`SlideInputData`)

Mantendo retrocompatibilidade integral para payloads legados (`calibrate=False` / `calibration=None`), o contrato produzido por `Patch.to_json()` e `patches_to_json()` incorpora:

- **Handshake explícito de calibração WSI (`P0.2`):** quando `calibration` é fornecida (ou `calibrate=True` em `patches_to_json`), o payload raiz emite `calibration_source="external_wsi"`, `measurement_unit` (`"um2"` se `mpp > 0`, `"px2"` se `mpp == 0`), `rule_profile="upstream_calibrated"`, `microns_per_pixel` (quando `mpp > 0`), `reference_a_um2`, `reference_od`, `reference_entropy`, `reference_cells_count` e `calibration_qc_flags` — todos verificáveis localmente com `validate_slide_input_payload(payload)`.
- **Critério direcional de paliçada em clusters (`P0.3`):** `has_palisading` em cada `ClusterInstance` exige simultaneamente `len(idx) >= 3` núcleos no cluster, mediana da razão de eixos `nuclear_elongation_ratio >= 1.50` e coerência de orientação $R = \left|\frac{1}{N}\sum e^{i 2\theta_k}\right| \ge 0{,}65$.
- **Heterogeneidade óptica por célula (`P1.5`):** emissão de `cv_od` ($\sigma(OD)/\mu(OD)$) em cada `CellInstance` (células nucleadas e núcleos órfãos), complementando `chromatin_entropy` em núcleos pequenos.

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

Execute os comandos dentro de `segmentation_pipeline/` (no Windows PowerShell 5.1, defina antes `$env:PYTHONIOENCODING="utf-8"`):

```powershell
$env:PYTHONIOENCODING = "utf-8"

# 1. Verificação matemática sintética (4 blocos em test_synthetic_extract.py; 7 blocos em test_calibration.py,
#    incluindo Fase 2A/2B, handshake WSI P0.2, has_palisading P0.3 e emissão de cv_od P1.5)
python tests/test_synthetic_extract.py
python tests/test_calibration.py

# 2. Visualização interativa com Plotly (zoom, pan e hover com métricas)
python scripts/visualizar_interativo.py
python scripts/visualizar_interativo.py --dataset cric --image 008df697 --mpp 0.228

# 3. Exportação de JSONs (SlideInputData) a partir do dataset CRIC
python scripts/export_jsons.py --n-images 40 --mpp 0.228 --out jsons_exportados

# 4. Validação no dataset CRIC Cervix (baterias T1 a T5, padrão mpp=0.228; requer cric-export/)
python tests/test_extract_cric.py             # amostra estratificada (40 imagens)
python tests/test_extract_cric.py --all       # dataset completo (400 imagens / 3.233 células)

# 5. Boxplots e análises estatísticas a partir de uma execução salva (padrão: completo_mpp0228)
python scripts/generate_boxplots.py
python scripts/comparar_bethesda.py
python scripts/avaliar_canais_e_parametros.py --mpp 0.228

# 6. Avaliação comparativa da calibração em nível de WSI e benchmark com engine_pipeline (CRIC)
python scripts/avaliar_calibracao_wsi.py
python scripts/avaliar_novo_motor_xai.py
```

---

## Estrutura do Repositório

```text
projeto_unido/
├── segmentation_pipeline/                         # Este módulo (independente; sem import obrigatório do motor)
│   ├── README.md                                  # Visão geral e índice da documentação
│   ├── requirements.txt                           # Dependências Python
│   ├── .gitignore                                 # Filtros de datasets e saídas pesadas
│   ├── extract.py                                 # Extração celular/patch (Patch, Cel, P1..P10, to_json, validate_slide_input_payload)
│   ├── calibration.py                             # Calibração opcional WSI (SlideCalibrator, SlideCalibration, LabPrior, flat-field)
│   │
│   ├── docs/                                      # Documentação do pipeline de extração
│   │   ├── guia-de-uso.md                         # Guia prático de uso (API e CLI)
│   │   ├── arquitetura-e-funcionamento.md         # Funcionamento interno, algoritmos e decisões de projeto
│   │   ├── referencia-api.md                      # Referência técnica de extract.py, calibration.py e JSON
│   │   ├── assets/                                # Figuras explicativas do pipeline e do dataset
│   │   ├── referencias/                           # Material técnico de referência (PDF)
│   │   └── relatorios/
│   │       ├── validacao-cric.md                  # Relatório de validação (sintéticos + CRIC calibrado)
│   │       ├── analise-bethesda-e-parametros.md   # Comparação Bethesda e estudo de canais/GLCM/halo
│   │       ├── calibracao-wsi.md                  # Calibração WSI (fundo + célula média) vs. código atual
│   │       └── integracao-novo-motor-xai.md       # Benchmark Fase 2 e auditoria histórica de integração
│   │
│   ├── tests/                                     # Suítes de verificação e validação
│   │   ├── test_synthetic_extract.py              # 4 blocos analíticos sintéticos das fórmulas
│   │   ├── test_calibration.py                    # 7 blocos sintéticos de calibração WSI, P0.2, P0.3 e P1.5
│   │   └── test_extract_cric.py                   # Suíte determinística de validação no CRIC (T1–T5)
│   │
│   ├── scripts/                                   # Utilitários CLI e análises
│   │   ├── cric_io.py                             # Leitura/conversão compartilhada do dataset CRIC
│   │   ├── visualizar_interativo.py               # Visualizador interativo em Plotly
│   │   ├── export_jsons.py                        # Exportação em lote de payloads SlideInputData (CRIC)
│   │   ├── generate_boxplots.py                   # Geração de boxplots PNG por classe Bethesda
│   │   ├── comparar_bethesda.py                   # Cruzamento estatístico com referências Bethesda
│   │   ├── avaliar_canais_e_parametros.py         # Estudo empírico de canais, entropia e raio do halo
│   │   ├── avaliar_calibracao_wsi.py              # Avaliação comparativa da calibração WSI no CRIC
│   │   ├── avaliar_novo_motor_xai.py              # Benchmark de integração com o motor externo
│   │   └── legacy/                                # Protótipos anteriores arquivados
│   │
│   ├── data/                                      # Amostras leves de segmentação YOLO para testes rápidos
│   ├── resultados_testes/                         # Artefatos gerados (CSVs, JSONs de resumo e plots)
│   └── cric-export/                               # Dataset CRIC Cervix (opcional, ignorado pelo git)
│
└── engine_pipeline/                               # Diretório irmão: motor de regras Bethesda/INCA (consumidor apenas via JSON)
```
