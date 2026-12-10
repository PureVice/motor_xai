# Referência da API e Contrato JSON (`extract.py` e `calibration.py`)

Catálogo técnico completo das classes, dataclasses, constantes configuráveis, métodos, funções auxiliares e estruturas de dados retornadas por [`extract.py`](../extract.py) e [`calibration.py`](../calibration.py).

- Para tutoriais e receitas práticas, veja o [Guia de Uso](guia-de-uso.md).
- Para fórmulas, algoritmos e racional de projeto, veja [Arquitetura e Funcionamento](arquitetura-e-funcionamento.md).

---

## Sumário

1. [Classe `Patch` (`extract.py`)](#1-classe-patch-extractpy)
   - [Constantes configuráveis](#11-constantes-configuráveis)
   - [Construtor e atributos](#12-construtor-e-atributos)
   - [Métodos de `Patch`](#13-métodos-de-patch)
   - [Esquema de `cyto_rows` e `nuc_rows`](#14-esquema-de-cyto_rows-e-nuc_rows-retorno-de-collect)
   - [Esquema de `patch_metrics()`](#15-esquema-de-patch_metrics)
2. [Classe `Cel` (`extract.py`)](#2-classe-cel-extractpy)
   - [Constantes configuráveis](#21-constantes-configuráveis)
   - [Construtor e atributos](#22-construtor-e-atributos)
   - [Métodos de `Cel`](#23-métodos-de-cel)
3. [Funções de Nível de Módulo (`extract.py`)](#3-funções-de-nível-de-módulo-extractpy)
   - [`patches_to_json()`](#31-patches_to_json)
   - [`validate_slide_input_payload()`](#32-validate_slide_input_payload)
   - [`resolve_motor_xai_dir()` e ponte opcional com `engine_pipeline`](#33-resolve_motor_xai_dir-e-ponte-opcional-com-engine_pipeline)
4. [Contrato de Saída JSON (`SlideInputData`)](#4-contrato-de-saída-json-slideinputdata)
   - [Campos raiz e handshake WSI (`P0.2`)](#41-campos-raiz-e-handshake-wsi-p02)
   - [Campos de cada item em `cells` (`CellInstance`)](#42-campos-de-cada-item-em-cells-cellinstance)
   - [Campos de cada item em `clusters` (`ClusterInstance`)](#43-campos-de-cada-item-em-clusters-clusterinstance)
5. [API Pública de Calibração WSI (`calibration.py`)](#5-api-pública-de-calibração-wsi-calibrationpy)
   - [Constante e Dataclasses (`LabPrior`, `PatchBackgroundStats`, `ReferenceMetricEstimate`, `SlideCalibration`)](#51-constante-e-dataclasses)
   - [`measure_patch_background()`](#52-measure_patch_background)
   - [`SlideCalibrator` (`__init__`, `summarize_patch`, `fit`, `fit_summaries`)](#53-slidecalibrator)
   - [Catálogo de `qc_flags`](#54-catálogo-de-qc_flags)

---

## 1. Classe `Patch` (`extract.py`)

Representa um patch (imagem RGB + polígonos YOLO-seg) e orquestra pareamento, extração celular, referência intra-patch, agregações espaciais, visualização e exportação JSON.

### 1.1 Constantes configuráveis

| Constante de classe | Valor padrão | Descrição |
|---|---|---|
| `Patch.QUALITY_DEFAULTS` | `{"border": 5, "overlap": 0.2, "assignment": 0.7}` | Limiares padrão dos flags de qualidade por célula (`border` em px; `overlap` e `assignment` em fração $[0, 1]$). |
| `Patch.INTENSITY_CHANNELS` | `{"red": 0, "green": 1, "blue": 2, "gray": None}` | Canais aceitos em `intensity_channel` (`"gray"` = luminância BT.601). |
| `Patch.REFERENCE_MATURITY` | `("intermediaria", "superficial")` | Classes de maturidade (`D6`) elegíveis para a régua intra-patch (`P2`). |
| `Patch.FALLBACK_A_REF_UM2` | `35.0` | Fallback físico de área nuclear de referência ($\mu\text{m}^2$) quando `mpp != 0` e há menos de `min_cells` células de referência. |
| `Patch.PATCH_DEFAULTS` | Ver tabela abaixo | Parâmetros padrão das agregações `P5`–`P10` e limiar `halo_thr` do JSON. |

**Chaves de `Patch.PATCH_DEFAULTS`** (sobrescrevíveis via argumento `config={...}` em `patch_metrics` e `to_json`):

| Chave | Padrão | Uso |
|---|---|---|
| `eps_um` | `30.0` | $P_5$: raio do DBSCAN entre centroides nucleares ($\mu\text{m}$). |
| `eps_px_fallback` | `60.0` | $P_5$: raio fallback do DBSCAN em pixels quando `mpp == 0`. |
| `min_samples` | `2` | $P_5$: mínimo de núcleos para formar um cluster. |
| `hcg_n_min` | `3` | $P_7$: mínimo de núcleos para classificar um cluster como HCG. |
| `hcg_h_rel` | `1.30` | $P_7$: mediana mínima de $H_{\text{rel}}$ no cluster para HCG. |
| `dirty_od` | `0.12` | $P_9$: OD mínima de pixels de fundo considerados sujos. |
| `dirty_texture` | `6.0` | $P_9$: desvio-padrão local mínimo de intensidade para fundo sujo. |
| `dirty_window` | `7` | $P_9$: tamanho da janela quadrada (px) do filtro local. |
| `dirty_fraction_thr` | `0.15` | $P_9$ / JSON: fração de fundo sujo a partir da qual `has_tumor_diathesis = True`. |
| `low_solidity` | `0.85` | $P_{10}$: limiar abaixo do qual a solidez celular conta em `low_solidity_fraction`. |
| `sharpness_ref` | `50.0` | $P_{10}$: variância do Laplaciano mapeada para nitidez `1.0`. |
| `min_quality` | `0.5` | $P_{10}$ / JSON: escore abaixo do qual `is_inconclusive = True`. |
| `overlap_3d_thr` | `0.30` | $P_6$ / JSON: razão de sobreposição nuclear do cluster para `is_3d_overlapping = True`. |
| `halo_thr` | `0.90` | $D_7$ / JSON: razão `halo` abaixo da qual `has_perinuclear_halo = True`. |

### 1.2 Construtor e atributos

```python
Patch(
    image_path,
    label_path,
    coords,
    mpp=0,
    confidence=1,
    quality_checks=None,
    intensity_channel="red",
    warn_no_mpp=True,
)
```

| Parâmetro | Tipo | Padrão | Descrição |
|---|---|---|---|
| `image_path` | `str \| Path` | obrigatório | Caminho da imagem do patch (convertida para RGB). |
| `label_path` | `str \| Path` | obrigatório | Caminho do arquivo de labels YOLO-seg (`.txt`). |
| `coords` | `tuple[float, float]` | obrigatório | Coordenadas `(x, y)` de origem do patch na lâmina (usadas como offset nos `bbox` de `to_json`). |
| `mpp` | `float` | `0` | Resolução espacial em $\mu\text{m/pixel}$ (`0` = desconhecido, resultados em pixels). |
| `confidence` | `float \| Callable[[Patch], float]` | `1` | Confiança da segmentação do patch inteiro em $[0, 1]$, ou função `f(patch) -> float` avaliada ao final do `__init__`. |
| `quality_checks` | `None \| bool \| Iterable[str] \| dict[str, float \| None]` | `None` | Flags geométricos por célula: `None`/`False` desliga; `True` liga todos com `QUALITY_DEFAULTS`; lista liga os indicados; dict customiza limiares (`None` = padrão). Lança `ValueError` para nomes inválidos. |
| `intensity_channel` | `str` | `"red"` | Canal 2D usado para fotometria/textura: `"red"`, `"green"`, `"blue"` ou `"gray"`. Lança `ValueError` se inválido. |
| `warn_no_mpp` | `bool` | `True` | Emite `UserWarning` quando `mpp == 0`. |

**Principais atributos de instância após `__init__`:**
- `self.patch`: `np.ndarray` `uint8` de forma `(height, width, 3)` (RGB).
- `self.intensity`: `np.ndarray` `uint8` de forma `(height, width)` (canal selecionado).
- `self.height`, `self.width`: dimensões da imagem em pixels.
- `self.mpp`, `self.coords`, `self.image_path`, `self.label_path`, `self.intensity_channel`.
- `self.polygons`: `list[tuple[int, np.ndarray]]` retornada por `load_polygons`.
- `self.quality_checks`: `dict[str, float]` normalizado (vazio se desligado).
- `self.confidence`: `float` resolvido.

### 1.3 Métodos de `Patch`

| Assinatura | Retorno | Descrição |
|---|---|---|
| `load_polygons(label_path, width, height)` | `list[tuple[int, np.ndarray]]` | Lê o `.txt` YOLO-seg, descarta linhas com `< 7` tokens e escala vértices para pixels `(x, y)`. |
| `is_high_confidence(threshold=None)` | `bool` | Retorna `self.confidence >= threshold` (`None` usa `Cel.CONFIDENCE_THRESHOLD`). |
| `estimate_i0(percentile=99, calibration=None)` | `float` | Estima a intensidade de fundo $I_0$ pelo percentil indicado em `self.intensity` (ou retorna `float(calibration.get_i0(self))` se `calibration` for informado). |
| `build_cells(intensity=None)` | `tuple[list[Cel], Cel \| None]` | Executa o pareamento núcleo ↔ citoplasma em 2 passadas e calcula flags de qualidade. O parâmetro opcional `intensity` substitui `self.intensity` ao instanciar `Cel` (usado internamente por `collect()` após `calibration.correct_intensity()`). Retorna `(cells, orphans)`. |
| `collect(i0=None, a_ref=None, od_ref=None, e_ref=None, calibration=None)` | `tuple[list[Cel], Cel \| None, list[dict], list[dict]]` | Ponto de entrada principal. Executa `build_cells()`, numera `C1..Cn` / `N1..Nk` e retorna `(cells, orphans, cyto_rows, nuc_rows)`. Quando `calibration` é fornecido, preenche automaticamente `i0`, `a_ref`, `od_ref` e `e_ref` ausentes, aplica `calibration.correct_intensity(self.intensity)` e passa `i0=float(i0)` para `chromatin_entropy` e `chromatin_relative_heterogeneity` (transmitância normalizada). |
| `estimate_reference(i0=None, nuc_rows=None, min_cells=3, maturity=None, calibration=None)` | `dict` | Estima $P_2$ intra-patch (ou retorna `calibration.to_ref_dict()` diretamente quando `calibration` é fornecido). |
| `patch_metrics(i0=None, cells=None, orphans=None, cyto_rows=None, nuc_rows=None, ref=None, config=None, calibration=None)` | `dict` | Calcula `P1`, `P2`, `P3`, `P5`, `P6`, `P7`, `P8`, `P9`, `P10` e `cluster_labels`. Quando `calibration` é informado, `P9` e `P10` usam intensidade corrigida/normalizada por $I_0$ e escala em `mpp`. |
| `to_json(save_path=None, i0=None, slide_id=None, patch_id=None, squamous_cellularity_count=5000, obscuration_percentage=None, transformation_zone_cells_count=10, specimen_type=None, detected_organisms=None, reactive_changes=None, config=None, indent=2, calibration=None, **slide_kwargs)` | `dict` | Gera o payload completo no schema `SlideInputData` (emitindo também `microns_per_pixel` e os campos de handshake WSI quando `calibration` é informado) e grava em disco se `save_path` não for `None`. |
| `evaluate_bethesda(config_path=None, save_input_json=None, save_report_json=None, engine_dir=None, **to_json_kwargs)` | `BethesdaDiagnosticReport` | Wrapper opcional: chama `self.to_json(save_path=save_input_json, **to_json_kwargs)` e invoca `run_motor_xai(..., engine_dir=engine_dir)`. Requer `../engine_pipeline/` (ou diretório apontado via `engine_dir` / `ENGINE_PIPELINE_DIR`). |
| `plot_segmentation(save_path=None, fill_alpha=0.25, i0=None, dpi=200)` | `matplotlib.figure.Figure` | Figura estática com polígonos rotulados e duas tabelas (citoplasmas e núcleos). |
| `plot_interactive(save_path=None, i0=None, show=False)` | `plotly.graph_objects.Figure` | Figura interativa com zoom/pan e métricas no hover; salva HTML autocontido se `save_path` for informado. |

### 1.4 Esquema de `cyto_rows` e `nuc_rows` (retorno de `collect`)

**Cada dicionário em `cyto_rows`** (um por citoplasma com máscara não vazia):

| Chave | Tipo | Código | Descrição |
|---|---|---|---|
| `id` | `str` | — | Identificador sequencial `'C1'`, `'C2'`… |
| `poly` | `np.ndarray (N, 2)` | — | Vértices do citoplasma em pixels `(x, y)`. |
| `area` | `float` | $M_5$ | Área celular em $\mu\text{m}^2$ ($\text{px}^2$ se `mpp == 0`). |
| `solidity` | `float` | $M_8$ | Solidez pura do citoplasma em $(0, 1]$. |
| `n_nuc` | `int` | $M_6$ | Contagem inteira pura de núcleos atribuídos. |
| `n_nuc_w` | `float` | $M_6$ (pond.) | Contagem ponderada pela confiança do patch (`n_nuc * confidence`). |
| `confidence` | `float` | — | Confiança do patch herdada pela célula. |
| `flags` | `list[str]` | — | Lista de flags de qualidade disparados (vazia se nenhum ou se `quality_checks` desligado). |
| `high_conf` | `bool` | — | `confidence >= CONFIDENCE_THRESHOLD` e `flags == []`. |
| `ecc` | `float` | $M_7$ | Excentricidade celular. |
| `nc` | `float` | $D_2$ | Razão núcleo/citoplasma ($\sum A_n / A_c$). |
| `irregularity` | `float` | $D_{10}$ | Irregularidade celular ($1 - S_c$). |
| `maturity` | `str` | $D_6$ | `'superficial'`, `'intermediaria'`, `'parabasal'` ou `'basal'`. |

**Cada dicionário em `nuc_rows`** (um por núcleo com máscara não vazia, ordenados por citoplasma e depois órfãos):

| Chave | Tipo | Código | Condição de presença / Descrição |
|---|---|---|---|
| `id` | `str` | — | Sempre presente. `'N1'`, `'N2'`… |
| `cell` | `str` | — | Sempre presente. ID do citoplasma dono (`'C<n>'`) ou `'-'` se órfão. |
| `poly` | `np.ndarray (N, 2)` | — | Sempre presente. Vértices do núcleo em pixels `(x, y)`. |
| `centroid` | `np.ndarray (2,)` | — | Sempre presente. Média dos vértices `(x, y)` em pixels. |
| `area` | `float` | $M_1$ | Sempre presente. Área nuclear em $\mu\text{m}^2$ (ou $\text{px}^2$). |
| `perim` | `float` | — | Sempre presente. Perímetro euclidiano do polígono em $\mu\text{m}$ (ou px). |
| `solidity` | `float` | $M_2$ | Sempre presente. Solidez nuclear em $(0, 1]$. |
| `ratio` | `float` | $D_4$ aux. | Sempre presente. Razão eixo maior / eixo menor (`NaN` se eixo menor $= 0$). |
| `circularity` | `float` | $D_4$ aux. | Sempre presente. Circularidade $4\pi A_n / P^2$. |
| `irregularity` | `float` | $D_4$ | Sempre presente. Irregularidade nuclear ($1 - S_n$). |
| `a_rel` | `float` | $D_1$ | Sempre presente. $A_n / A_{\text{ref}}$ (usa `35.0` se `a_ref=None` e `mpp != 0`; `NaN` se `a_ref=None` e `mpp == 0`). |
| `entropy` | `float` | $M_4$ | Sempre presente. Entropia por `"histogram"` (`NaN` se área $< 100$ px). |
| `maturity` | `str` | $D_6$ | Sempre presente. Maturidade do citoplasma dono (`'indefinido'` para órfãos). |
| `confidence` | `float` | — | Sempre presente. Confiança do patch. |
| `flags` | `list[str]` | — | Sempre presente. Flags do citoplasma dono (`[]` para órfãos). |
| `high_conf` | `bool` | — | Sempre presente. Resultado de `cel.is_high_confidence()`. |
| `od` | `float` | $M_3$ | **Somente se `i0 is not None`.** Densidade óptica média. |
| `cv_od` | `float` | $M_4$/$D_5$ aux. | **Somente se `i0 is not None`.** Coeficiente de variação da OD pixel a pixel. |
| `iod` | `float` | $D_8$ | **Somente se `i0 is not None`.** Proxy de massa óptica ($A_n \times OD_n$). |
| `halo` | `float` | $D_7$ | **Somente se `i0 is not None`.** Razão $OD_{\text{anel}} / OD_{\text{perif}}$ (`NaN` para órfãos ou se região vazia). |
| `h_rel` | `float` | $D_3$ | **Somente se `i0 is not None` e `od_ref is not None`.** $OD_n / OD_{\text{ref}}$. |
| `e_rel` | `float` | $D_5$ | **Somente se `e_ref is not None`.** $E_n / E_{\text{ref}}$. |

### 1.5 Esquema de `patch_metrics()`

| Chave | Estrutura retornada |
|---|---|
| `P1` | `{"n_cells": int, "patch_area_mm2": float, "density_per_mm2": float}` (`NaN` se `mpp == 0`) |
| `P2` | Dict retornado por `estimate_reference()` |
| `P3` | `{"cv_area": float, "p90_p10": float}` |
| `P5` | `{"n_clusters": int, "largest_cluster": int, "clustered_fraction": float, "clusters": {"K1": ["N1", ...], ...}}` |
| `P6` | `{"overlap": float}` |
| `P7` | `{"count": int, "groups": [{"cluster": str, "n": int, "nuc_ids": list[str], "median_h_rel": float, "median_nc": float, "cv_area": float}, ...]}` |
| `P8` | `{"orientation_coherence": float, "largest_cluster_aspect": float}` |
| `P9` | `{"dirty_fraction": float}` |
| `P10` | `{"score": float, "clump_fraction": float, "low_solidity_fraction": float, "mean_confidence": float, "sharpness_var": float, "sharpness": float}` |
| `cluster_labels` | `np.ndarray[int]` alinhado a `nuc_rows` (`-1` = isolado; `>= 0` = índice do cluster `K<lab+1>`) |

---

## 2. Classe `Cel` (`extract.py`)

Representa um citoplasma com zero ou mais núcleos (ou um grupo de núcleos órfãos quando `cell_polygon=None`).

### 2.1 Constantes configuráveis

| Constante de classe | Valor padrão | Descrição |
|---|---|---|
| `Cel.CONFIDENCE_THRESHOLD` | `0.7` | Limiar mínimo de `confidence` para `is_high_confidence()` retornar `True`. |
| `Cel.MATURITY_THRESHOLDS` | `superficial`: `max_nc=0.03, min_area=1200.0`<br>`intermediaria`: `max_nc=0.08, min_area=600.0`<br>`parabasal`: `max_nc=0.25, min_area=200.0` | Limiares de $N/C$ e área celular ($\mu\text{m}^2$) para `cell_maturity()`. |
| `Cel.MIN_AREA_ENTROPY` | `{"histogram": 100, "glcm": 200}` | Área nuclear mínima em **pixels** para `chromatin_entropy()`. |

### 2.2 Construtor e atributos

```python
Cel(
    patch,
    coords,
    cell_polygon,
    nuc_polygons,
    confidence=1,
    mpp=0,
    flags=None,
    flag_values=None,
    intensity=None,
)
```

| Parâmetro | Tipo | Padrão | Descrição |
|---|---|---|---|
| `patch` | `np.ndarray (H, W, 3)` | obrigatório | Imagem RGB do patch. |
| `coords` | `tuple[float, float]` | obrigatório | Coordenadas da célula/patch. |
| `cell_polygon` | `np.ndarray (N, 2) \| None` | obrigatório | Polígono do citoplasma em pixels `(x, y)` ou `None` para órfãos. |
| `nuc_polygons` | `list[np.ndarray] \| np.ndarray` | obrigatório | Lista de polígonos de núcleos (um único array 2D também é aceito). |
| `confidence` | `float` | `1` | Confiança herdada do patch. |
| `mpp` | `float` | `0` | Resolução em $\mu\text{m/pixel}$. |
| `flags` | `dict[str, bool] \| None` | `None` | Flags de qualidade por célula (`True` = disparado). |
| `flag_values` | `dict[str, float] \| None` | `None` | Valores numéricos medidos por trás de cada flag. |
| `intensity` | `np.ndarray (H, W) \| None` | `None` | Imagem 2D de intensidade (`None` usa `patch[:, :, 0]`). |

**Atributos relevantes:** `cell_mask`, `cell_props`, `nuc_polygons` (apenas válidos), `nuc_masks`, `nuc_props`, `confidence`, `flags`, `flag_values`, `intensity`, `mpp`.

### 2.3 Métodos de `Cel`

#### Citoplasma, célula inteira e qualidade

| Método | Código | Retorno | Notas / Casos de borda |
|---|---|---|---|
| `area()` | $M_5$ | `float` | $\mu\text{m}^2$ ou $\text{px}^2$. Requer citoplasma válido (`cell_props` não vazio). |
| `cell_solidity()` | $M_8$ | `float` | Valor puro em $(0, 1]$. Requer citoplasma válido. |
| `cell_eccentricity()` | $M_7$ | `float` | `NaN` se sem citoplasma. |
| `cell_irregularity()` | $D_{10}$ | `float` | $1 - S_c$; `NaN` se sem citoplasma. |
| `num_nucleos()` | $M_6$ | `int` | `len(self.nuc_polygons)`. |
| `num_nucleos_weighted()` | $M_6$ (pond.) | `float` | `num_nucleos() * confidence`. |
| `nc_ratio()` | $D_2$ | `float` | $\sum A_n / A_c$; `NaN` se sem citoplasma. |
| `cell_maturity(thresholds=None)` | $D_6$ | `str` | `'superficial'`, `'intermediaria'`, `'parabasal'`, `'basal'` ou `'indefinido'`. |
| `triggered_flags()` | — | `list[str]` | Nomes dos flags com valor `True` em `self.flags`. |
| `is_high_confidence(threshold=None, use_flags=True)` | — | `bool` | `confidence >= threshold` e (se `use_flags`) nenhum flag disparado. |

#### Núcleo — Geometria (parâmetro `idx=0` identifica o núcleo)

| Método | Código | Retorno | Notas / Casos de borda |
|---|---|---|---|
| `nuc_area(idx=0)` | $M_1$ | `float` | $\mu\text{m}^2$ (ou $\text{px}^2$ se `mpp == 0`). |
| `nuc_solidity(idx=0)` | $M_2$ | `float` | Valor em $(0, 1]$. |
| `nuc_irregularity(idx=0)` | $D_4$ | `float` | $1 - S_n$. |
| `nuc_perimeter(idx=0, method="polygon")` | — | `float` | `"polygon"` (padrão euclidiano) ou `"regionprops"`; lança `ValueError` se inválido. Em $\mu\text{m}$ ou px. |
| `nuc_circularity(idx=0, perim_method="polygon")` | $D_4$ aux. | `float` | $4\pi A_n / P^2$; `NaN` se $P \le 0$. |
| `major_minor_axis_ratio(idx=0)` | $D_4$ aux. | `float` | Eixo maior / eixo menor; `NaN` se eixo menor $= 0$. |

#### Núcleo — Fotometria, Textura e Derivados Relativos

| Método | Código | Retorno | Notas / Casos de borda |
|---|---|---|---|
| `optical_density(i0, idx=0)` | $M_3$ | `float` | $\max\big(0,\ -\log_{10}(\operatorname{clip}(\bar{I}_n, 1, I_{0,\text{eff}}) / I_{0,\text{eff}})\big)$ com $I_{0,\text{eff}} = \max(\text{float}(i_0), 1{,}0)$ (clamp físico `OD >= 0`). |
| `cv_od(i0, idx=0)` | $M_4$/$D_5$ aux. | `float` | $\sigma(OD) / \mu(OD)$ pixel a pixel com recorte em $[1, I_{0,\text{eff}}]$ e `OD >= 0`; `NaN` se $\mu(OD) \le 10^{-12}$. |
| `optical_mass_proxy(i0, idx=0)` | $D_8$ | `float` | `nuc_area(idx) * optical_density(i0, idx)`. |
| `chromatin_entropy(idx=0, method="histogram", levels=32, min_area=None, force=False, i0=None)` | $M_4$ | `float \| tuple[float, float]` | `method` em `("histogram", "glcm")`. Se `i0 is not None and i0 > 0`, quantiza a transmitância normalizada $T = I / I_0 \in [0, 1)$ em `levels` faixas (invariante à exposição/ganho); se `i0=None`, usa quantização legada na escala `0–255`. Se `area < min_area`: retorna `NaN` (`force=False`) ou `(entropia, area/min_area)` (`force=True`). |
| `perinuclear_halo(i0, idx=0, radius_um=3.0, radius_px=None)` | $D_7$ | `float` | `OD_anel / OD_perif` com clamp físico `I in [1, I0_eff]` e `OD >= 0`. Se `radius_px=None`: usa `max(1, round(radius_um / mpp))` ou `5 px` (`mpp == 0`). `NaN` se sem citoplasma, região vazia ou `od_perif <= 1e-12`. |
| `nuc_relative_size(a_ref=None, idx=0)` | $D_1$ | `float` | $A_n / A_{\text{ref}}$. Fallback `a_ref=35.0` quando `mpp != 0`; `NaN` se `a_ref=None` e `mpp == 0`, ou se `a_ref <= 0`. |
| `nuc_relative_hyperchromasia(od_ref, i0, idx=0)` | $D_3$ | `float` | $OD_n / OD_{\text{ref}}$; `NaN` se `od_ref` for `None` ou $\le 0$. |
| `chromatin_relative_heterogeneity(e_ref, idx=0, method="histogram", levels=32, min_area=None, force=False, i0=None)` | $D_5$ | `float \| tuple[float, float]` | $E_n / E_{\text{ref}}$, repassando `i0` a `chromatin_entropy(...)`. Propaga tupla `(E_rel, conf)` se `chromatin_entropy` foi forçada abaixo de `min_area`. `NaN` se `e_ref` for `None` ou $\le 0$. |

---

## 3. Funções de Nível de Módulo (`extract.py`)

### 3.1 `patches_to_json()`

```python
patches_to_json(
    patches,
    save_path=None,
    slide_id="WSI_SLIDE_01",
    squamous_cellularity_count=5000,
    obscuration_percentage=None,
    transformation_zone_cells_count=10,
    specimen_type=None,
    detected_organisms=None,
    reactive_changes=None,
    indent=2,
    calibration=None,
    calibrate=False,
    calibrator_kwargs=None,
    **slide_kwargs,
) -> dict
```

Combina uma sequência de objetos `Patch` da mesma lâmina em um único dicionário `SlideInputData`: concatena `cells` e `clusters`, calcula `obscuration_percentage` pela média dos patches (se `None`) e `has_tumor_diathesis` pelo `OR` lógico entre patches.

- Se `calibration is None` e `calibrate=True` (com `patches` não vazio), executa automaticamente a Passada 1 via `SlideCalibrator(**cal_kw).fit(patches_list, slide_id=slide_id)` (propagando `specimen_type` via `setdefault` se fornecido) antes de serializar cada patch na Passada 2.
- Quando `calibration is not None`, injeta `microns_per_pixel` (se `patches_list[0].mpp > 0`) e os campos de handshake WSI produzidos por `_build_calibration_handshake_fields(calibration=calibration, mpp=mpp_val)` (agregando `qc_flags` da lâmina e de todos os `patch_backgrounds`).
- Quando `calibration is None` e `calibrate=False` (padrão), preserva o comportamento legado sem emitir nenhum campo de handshake WSI.

### 3.2 `validate_slide_input_payload()`

```python
validate_slide_input_payload(payload) -> list[str]
```

Valida localmente um dicionário `SlideInputData` sem exigir `engine_pipeline/` nem Pydantic. Retorna uma lista de mensagens de erro (`[]` indica conformidade completa com o contrato).

**Verificações executadas:**
1. **Raiz obrigatória:** `payload` é `dict`; `slide_id` é string não vazia; `squamous_cellularity_count` e `transformation_zone_cells_count` são inteiros não negativos (não `bool`); `obscuration_percentage` é número finito em `[0, 100]`; `cells` e `clusters` são `list`.
2. **Campos opcionais do handshake WSI (quando presentes e não `None`):**
   - `microns_per_pixel`: número finito `> 0`;
   - `measurement_unit`: `"um2"` ou `"px2"`;
   - `rule_profile`, `calibration_source`: strings não vazias;
   - `reference_a_um2`, `reference_od`, `reference_entropy`: números finitos `> 0`;
   - `reference_cells_count`: inteiro `>= 0` (não `bool`);
   - `calibration_qc_flags`: `list[str]`.
3. **Cada item de `cells`:** `dict` com `instance_id` e `patch_id` não vazios; `bbox` com `ymin, xmin, ymax, xmax` finitos e não invertidos (`ymin <= ymax`, `xmin <= xmax`); `area_nuclear > 0`; `area_cell > 0` (quando não `None`); `solidity` em `(0, 1.0001]`; `optical_density_mean >= 0`; `num_nuclei` inteiro `>= 1`; campos numéricos opcionais finitos (`chromatin_entropy`, `cv_od`, `nc_ratio`, `ratio_area_normalized`, `ratio_od_normalized`, `ratio_entropy_normalized`, `iod`, `solidity_cell`, `irregularity_contour`) e `cv_od >= 0` quando presente.
4. **Cada item de `clusters`:** `dict` com `cluster_id` e `patch_id` não vazios; `bbox` com `ymin, xmin, ymax, xmax` finitos; `num_cells` inteiro `>= 2` quando presente.

### 3.3 `resolve_motor_xai_dir()` e ponte opcional com `engine_pipeline`

`segmentation_pipeline/` é totalmente independente e não requer `engine_pipeline/`. As funções abaixo oferecem uma ponte **opcional** quando o motor de regras está disponível localmente:

```python
resolve_motor_xai_dir(engine_dir=None) -> Path | None
get_motor_xai_engine(config_path=None, engine_dir=None) -> BethesdaDeterministicRuleEngine
run_motor_xai(
    slide_input,
    config_path=None,
    save_report_json=None,
    indent=2,
    engine_dir=None,
) -> BethesdaDiagnosticReport
```

- **`resolve_motor_xai_dir(engine_dir=None)`** localiza o diretório do motor verificando a existência de `<dir>/engine/rules_engine.py`, na seguinte ordem de precedência:
  1. Argumento explícito `engine_dir` (quando não `None`);
  2. Variáveis de ambiente `ENGINE_PIPELINE_DIR` ou `MOTOR_XAI_DIR` (definir como string vazia `""` desabilita a autodescoberta e retorna `None`, forçando modo *standalone*);
  3. Diretório irmão `../engine_pipeline` (layout do repositório unificado);
  4. Diretório legado aninhado `./motor_xai`.
- **`MOTOR_XAI_DIR`** (constante de módulo): `resolve_motor_xai_dir() or (Path(__file__).resolve().parent.parent / "engine_pipeline")`.
- **`get_motor_xai_engine(config_path=None, engine_dir=None)`**: carrega `BethesdaDeterministicRuleEngine` a partir do diretório resolvido (padrão `config_path = <resolved_dir>/config/thresholds.yaml`); lança `FileNotFoundError` orientando o uso standalone caso nenhum diretório válido exista.
- **`run_motor_xai(slide_input, config_path=None, save_report_json=None, indent=2, engine_dir=None)`**: aceita `dict` ou `str | Path` de arquivo JSON `SlideInputData`, executa `engine.evaluate_slide(slide_input)` e opcionalmente grava o `BethesdaDiagnosticReport` em JSON (compatível com Pydantic v2 `.model_dump()` e v1 `.dict()`).

---

## 4. Contrato de Saída JSON (`SlideInputData`)

Estrutura exata produzida por `Patch.to_json()` e `patches_to_json()`.

### 4.1 Campos raiz e handshake WSI (`P0.2`)

| Campo | Tipo | Origem em `extract.py` |
|---|---|---|
| `slide_id` | `str` | Parâmetro `slide_id` (padrão: `calibration.slide_id` se calibrado, senão stem do nome da imagem). |
| `specimen_type` | `str \| None` | Parâmetro opcional (`"CONVENTIONAL"` ou `"LIQUID_BASED"`; em `Patch.to_json`, herda `calibration.specimen_type` se `None`). |
| `squamous_cellularity_count` | `int` | Parâmetro (padrão `5000`). |
| `obscuration_percentage` | `float` | Parâmetro em `[0, 100]`; se `None`, derivado de `dirty_fraction * 100` (ou `0.0`); em `patches_to_json`, média dos patches. |
| `transformation_zone_cells_count` | `int` | Parâmetro (padrão `10`). |
| `has_tumor_diathesis` | `bool` | `P9["dirty_fraction"] >= dirty_fraction_thr` (`0.15`); em `patches_to_json`, `OR` lógico entre patches. |
| `detected_organisms` | `list[str]` | Parâmetro (padrão `[]`). |
| `reactive_changes` | `list[str]` | Parâmetro (padrão `[]`). |
| `cells` | `list[dict]` | Lista de `CellInstance` (citoplasmas nucleados + núcleos órfãos). |
| `clusters` | `list[dict]` | Lista de `ClusterInstance` (clusters $P_5$ com $\ge 2$ núcleos). |
| `**slide_kwargs` | qualquer | Campos extras opcionais repassados diretamente ao dicionário raiz (ex.: `patient_age`, `is_atrophic`). |

**Campos adicionais emitidos somente quando `calibration is not None`** (via `Patch.to_json(calibration=...)` ou `patches_to_json(..., calibrate=True)` / `calibration=...`; omitidos no modo legado para retrocompatibilidade estrita):

| Campo de handshake WSI | Tipo | Regra de emissão (`_build_calibration_handshake_fields`) |
|---|---|---|
| `microns_per_pixel` | `float` | Emitido somente quando `mpp > 0` (`float(mpp)`). |
| `calibration_source` | `str` | Sempre `"external_wsi"`. |
| `measurement_unit` | `str` | `"um2"` se `mpp > 0`, senão `"px2"`. |
| `rule_profile` | `str` | Sempre `"upstream_calibrated"`. |
| `reference_a_um2` | `float` | `round(float(calibration.a_ref), 4)` quando finito e `> 0` *(nome fixo do contrato; quando `measurement_unit == "px2"`, armazena `a_ref` em $\text{px}^2$)*. |
| `reference_od` | `float` | `round(float(calibration.od_ref), 4)` quando finito e `> 0`. |
| `reference_entropy` | `float` | `round(float(calibration.e_ref), 4)` quando finito e `> 0`. |
| `reference_cells_count` | `int` | `int(calibration.n_ref_inliers)` quando não `None` e `>= 0`. |
| `calibration_qc_flags` | `list[str]` | União sem duplicatas de `calibration.qc_flags` com `bg.qc_flags` dos patches correspondentes (em `Patch.to_json`, filtrado pelas chaves do patch; em `patches_to_json`, todos os `patch_backgrounds` da lâmina). |

### 4.2 Campos de cada item em `cells` (`CellInstance`)

| Campo | Tipo | Célula nucleada (`<patch_id>_C<n>`) | Núcleo órfão (`<patch_id>_ORPHAN_N<k>`) |
|---|---|---|---|
| `instance_id` / `patch_id` | `str` | `f"{patch_id}_C{n}"` / `patch_id` | `f"{patch_id}_ORPHAN_N{k}"` / `patch_id` |
| `bbox` | `dict` | `{ymin, xmin, ymax, xmax}` do citoplasma + `coords` | `{ymin, xmin, ymax, xmax}` do núcleo + `coords` |
| `cell_type_annotation` | `str \| None` | `"intermediate_squamous"` se `is_reference_candidate`; `"parabasal"` se calibrado (`mpp > 0`, `high_conf`, `k == 1`, `sn >= 0.90`, `raw_mat == "parabasal"`, `0.08 < nc <= 0.25`, `an <= 1.45 * a_ref`); senão `None` | `None` |
| `is_reference_candidate` | `bool` | `calibration.is_calibrated_reference_cell(...)` (com guarda opcional `exclude_halo`) quando calibrado; senão critério composto legado (ver [Arquitetura §8](arquitetura-e-funcionamento.md#8-etapa-6--serialização-para-o-contrato-slideinputdata-to_json)) | `False` |
| `area_nuclear` | `float` | Média de $M_1$ dos núcleos da célula ($\ge 10^{-3}$) | $M_1$ do núcleo ($\ge 10^{-3}$) |
| `solidity` | `float` | Média de $M_2$ em $[0, 1]$ | $M_2$ em $[0, 1]$ |
| `optical_density_mean` | `float` | Média de $M_3$ ($\ge 0$) | $M_3$ ($\ge 0$) |
| `chromatin_entropy` | `float` | Média de $M_4$ com `force=True` (e `i0=float(i0)` se calibrado; fallback `2.5`) | $M_4$ com `force=True` (e `i0=float(i0)` se calibrado; fallback `2.5`) |
| `cv_od` | `float \| None` | Média dos `cv_od` finitos dos núcleos da célula ($\ge 0$, 4 casas), ou `None` | `cv_od` do núcleo ($\ge 0$, 4 casas) se finito, ou `None` |
| `area_cell` | `float \| None` | `max(area_nuclear, M5)` | `None` |
| `area_cytoplasmic` | `float \| None` | `max(0.0, area_cell - sum(nuc_areas))` | `None` |
| `num_nuclei` | `int` | $M_6$ (`>= 1`) | `1` |
| `eccentricity_cell` | `float \| None` | $M_7$ em $[0, 1]$ (ou `None` se não finito) | `None` |
| `solidity_cell` | `float` | $M_8$ em $[0, 1]$ | `0.95` *(placeholder)* |
| `ratio_area_normalized` | `float \| None` | `area_nuclear / a_ref` ($D_1$) | `area_nuclear / a_ref` ($D_1$) |
| `nc_ratio` | `float \| None` | $D_2$ truncado em $[0, 1]$ | `None` |
| `ratio_od_normalized` | `float \| None` | `optical_density_mean / od_ref` ($D_3$) | `optical_density_mean / od_ref` ($D_3$) |
| `irregularity_contour` | `float` | `1.0 - solidity` ($D_4$) | `1.0 - solidity` ($D_4$) |
| `circularity` | `float` | Média de `nuc_circularity` (fallback `0.90`) | `nuc_circularity` (fallback `0.90`) |
| `aspect_ratio` | `float` | Média de `major_minor_axis_ratio` ($\ge 1{,}0$) | `major_minor_axis_ratio` ($\ge 1{,}0$) |
| `ratio_entropy_normalized` | `float \| None` | `chromatin_entropy / e_ref` ($D_5$) | `chromatin_entropy / e_ref` ($D_5$) |
| `cellular_maturity` | `str` | $D_6$ (`"intermediária"` com acento) | `"indefinido"` |
| `has_perinuclear_halo` | `bool` | `halo_ratio < halo_thr` (`0.90`) | `False` |
| `perinuclear_halo_ratio` | `float \| None` | Média de $D_7$ finitos (ou `None`) | `None` |
| `iod` | `float` | `area_nuclear * optical_density_mean` ($D_8$) | `area_nuclear * optical_density_mean` ($D_8$) |
| `irregularity_contour_cell` | `float` | `1.0 - solidity_cell` ($D_{10}$) | `0.05` *(placeholder)* |
| `is_binucleated` | `bool` | `num_nuclei >= 2` | `False` |
| `is_well_preserved` / `is_poorly_preserved` | `bool` | `high_conf` / `not high_conf` | `high_conf` / `not high_conf` |
| `confidence` | `float` | `cel.confidence` em $[0, 1]$ | `orphans.confidence` em $[0, 1]$ |

### 4.3 Campos de cada item em `clusters` (`ClusterInstance`)

| Campo | Tipo | Origem em `extract.py` |
|---|---|---|
| `cluster_id` / `patch_id` | `str` | `f"{patch_id}_K<m>"` / `patch_id` |
| `bbox` | `dict` | `{ymin, xmin, ymax, xmax}` englobando todos os polígonos nucleares do cluster + `coords` |
| `num_cells` | `int` | Número de núcleos no cluster $P_5$ ($\ge 2$) |
| `nuclear_overlapping_ratio` | `float` | `_nuclear_overlap` restrito às máscaras nucleares do cluster ($P_6$ local) |
| `is_3d_overlapping` | `bool` | `nuclear_overlapping_ratio >= overlap_3d_thr` (`0.30`) |
| `is_hyperchromatic_crowded_group` | `bool` | Presença do cluster em $P_7$ (`n >= 3` e mediana $H_{\text{rel}} \ge 1{,}30$) |
| `loss_of_honeycomb` | `bool` | `is_hyperchromatic_crowded_group and is_3d_overlapping` |
| `nuclear_elongation_ratio` | `float` | Mediana da razão de eixos dos núcleos do cluster ($\ge 1{,}0$) |
| `has_palisading` | `bool` | `len(idx) >= 3 and nuclear_elongation_ratio >= 1.50 and cluster_coherence >= 0.65`, onde `cluster_coherence` $= \left|\frac{1}{N}\sum e^{i 2\theta_k}\right|$ sobre `all_props[i].orientation` finitos (`0.0` se menos de 3 orientações finitas) (`P0.3`). |
| `has_feathering`, `has_rosettes`, `has_mitoses`, `has_apoptotic_bodies` | `bool` | `False` *(placeholders — ainda não extraídos)* |
| `has_dirty_background_diathesis` | `bool` | Igual a `has_tumor_diathesis` do patch ($P_9$) |
| `patch_quality_score` | `float` | `P10["score"]` em $[0, 1]$ |
| `is_inconclusive` | `bool` | `patch_quality_score < min_quality` (`0.5`) ou `not patch.is_high_confidence()` |
| `optical_density_mean` | `float` | Média de `od` dos núcleos do cluster (fallback `1.0`) |
| `is_well_preserved` / `is_poorly_preserved` | `bool` | `(patch.is_high_confidence() and not is_inconclusive)` / negação |
| `confidence` | `float` | `patch.confidence` em $[0, 1]$ |

---

## 5. API Pública de Calibração WSI (`calibration.py`)

O módulo [`calibration.py`](../calibration.py) implementa calibração hierárquica *Empirical Bayes* em duas passadas no nível da lâmina (WSI): (1) isolamento de vidro limpo e estimação hierárquica de $I_0$ com correção opcional de *flat-field* 2D $v(x, y)$ e *black-level* $z$; (2) estimação robusta da célula média de referência (intermediárias escamosas normais) com rejeição de *outliers* por log-MAD, intervalos de confiança *bootstrap*, controle de qualidade ESACP e encolhimento logarítmico para `LabPrior`.

### 5.1 Constante e Dataclasses

- **`MAD_SCALE = 1.4826`**: constante de consistência gaussiana para o desvio absoluto mediano escalonado.

#### `LabPrior`

Dataclass que representa o *prior* de laboratório/scanner (ou *prior* Bethesda padrão) usado no encolhimento *Empirical Bayes* em escala logarítmica.

| Campo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `name` | `str` | `"bethesda_default"` | Identificador do *prior*. |
| `specimen_type` | `Optional[str]` | `None` | Tipo de preparo (`"CONVENTIONAL"`, `"LIQUID_BASED"`, etc.). |
| `mpp` | `float` | `0.0` | Resolução espacial associada ($\mu\text{m/px}$). |
| `intensity_channel` | `str` | `"red"` | Canal de intensidade associado. |
| `a_ref` | `Optional[float]` | `None` | Área nuclear de referência ($\mu\text{m}^2$ se `mpp > 0`). |
| `od_ref` | `Optional[float]` | `None` | Densidade óptica nuclear de referência. |
| `e_ref` | `Optional[float]` | `None` | Entropia de cromatina de referência. |
| `ac_ref` | `Optional[float]` | `None` | Área celular de referência. |
| `nc_ref` | `Optional[float]` | `None` | Razão $N/C$ de referência. |
| `cyto_od_ref` | `Optional[float]` | `None` | Densidade óptica citoplasmática de referência. |
| `i0_prior` | `Optional[float]` | `None` | Fallback de $I_0$ quando a lâmina não tem nenhum pixel de vidro limpo. |
| `black_level` | `float` | `0.0` | Offset *black-level* / *glare* $z$ herdado quando `SlideCalibrator.black_level=None`. |
| `tau_log` | `Dict[str, float]` | `{"a_ref": 0.28, "od_ref": 0.25, "e_ref": 0.12, "ac_ref": 0.30, "nc_ref": 0.30, "cyto_od_ref": 0.30}` | Incerteza entre lâminas em escala log natural para cada grandeza. |

**Métodos de `LabPrior`:**
- `LabPrior.bethesda_default(specimen_type: Optional[str] = None, mpp: float = 0.0, intensity_channel: str = "red") -> LabPrior`: constrói o *prior* Bethesda 3ª ed. Com `mpp > 0`, define `a_ref` = `36.0` (convencional), `34.0` (meio líquido) ou `35.0` (genérico) e `ac_ref = 1000.0`; sempre define `nc_ref = 0.038` e mantém `od_ref = e_ref = cyto_od_ref = None`.
- `LabPrior.from_calibrations(calibrations: Sequence[SlideCalibration], name: str = "empirical_lab_prior") -> LabPrior`: ajusta medianas e `tau_log` (clampado em `[0.05, 0.35]`), além de `i0_prior` e `black_level`, a partir de uma lista não vazia de `SlideCalibration`. Lança `ValueError` se `calibrations` for vazia.
- `to_dict() -> Dict[str, Any]`, `LabPrior.from_dict(data: Dict[str, Any]) -> LabPrior`, `save(path: Union[str, Path], indent: int = 2) -> None`, `LabPrior.load(path: Union[str, Path]) -> LabPrior`.

#### `PatchBackgroundStats`

Dataclass com diagnóstico de fundo limpo e estimativa hierárquica de $I_0$ para um patch (armazenada em `SlideCalibration.patch_backgrounds[patch_id]`):

| Campo | Tipo | Descrição |
|---|---|---|
| `patch_id` | `str` | Identificador do patch. |
| `raw_p99` | `float` | Percentil 99 bruto da intensidade do patch. |
| `clean_glass_i0` | `Optional[float]` | Estimativa local de $I_0$ no vidro limpo (já corrigida pelo *flat-field* médio do vidro quando ativo), ou `None`. |
| `calibrated_i0` | `float` | $I_0$ final do patch após encolhimento hierárquico com `i0_slide`. |
| `shrinkage_weight` | `float` | Peso $w_k \in [0, 1]$ dado à estimativa local (`0.0` = 100% `i0_slide`). |
| `clean_glass_fraction` | `float` | Fração de pixels classificados como vidro limpo no patch. |
| `clean_glass_px` | `int` | Contagem absoluta de pixels de vidro limpo. |
| `clean_glass_std` | `Optional[float]` | Dispersão robusta (MAD) das intensidades do vidro limpo. |
| `saturated_fraction` | `float` | Fração de pixels com algum canal RGB `>= 255`. |
| `bg_od_p95` | `Optional[float]` | Percentil 95 da OD residual no vidro limpo. |
| `white_point_rgb` | `Tuple[float, float, float]` | Ponto branco estimado (percentil 99,5 não saturado por canal RGB). |
| `qc_flags` | `List[str]` | Lista de flags de QC disparados no patch (padrão `[]`). |

#### `ReferenceMetricEstimate`

Dataclass com a estimativa robusta e metadados de QC de cada atributo da célula de referência (armazenada em `SlideCalibration.reference_cell[metric_name]`, para `a_ref`, `od_ref`, `e_ref`, `ac_ref`, `nc_ref`, `cyto_od_ref`):

| Campo | Tipo | Descrição |
|---|---|---|
| `value` | `Optional[float]` | Valor final após encolhimento *Empirical Bayes* (ou `None`). |
| `raw_median` | `Optional[float]` | Mediana bruta dos *inliers* na lâmina (ou `None`). |
| `prior_value` | `Optional[float]` | Valor do *prior* utilizado (ou `None`). |
| `shrinkage_weight` | `float` | Peso $w_{\text{ref}} \in [0, 1]$ atribuído à lâmina. |
| `n` | `int` | Número de *inliers* usados na estimativa. |
| `n_outliers_removed` | `int` | Número de *outliers* descartados pelo filtro log-MAD (e pelo filtro de área em `a_ref`). |
| `population_cv` | `Optional[float]` | CV amostral ($\text{std}/\text{mean}$, `ddof=1`) quando `n >= 2`. |
| `robust_cv` | `Optional[float]` | CV robusto ($\text{MAD}/\text{mediana}$) quando `n >= 2`. |
| `estimator_cv` | `Optional[float]` | Erro-padrão relativo da mediana via *bootstrap*. |
| `ci95` | `Tuple[Optional[float], Optional[float]]` | Intervalo de confiança *bootstrap* 95% `[2.5%, 97.5%]`. |
| `source` | `str` | Origem da estimativa: `"slide"`, `"slide_shrunk"`, `"slide_unshrunk"`, `"superficial_shrunk"`, `"superficial_fallback"`, `"prior"` ou `"none"`. |

#### `SlideCalibration`

Artefato serializável de auditoria que encapsula toda a calibração WSI retornada por `SlideCalibrator.fit()` / `fit_summaries()`.

**Campos principais:** `slide_id: str`, `mpp: float`, `intensity_channel: str`, `specimen_type: Optional[str]`, `i0_mode: str`, `i0_slide: float`, `i0_between_patch_std: float`, `bg_od_p95: float`, `bg_noise_std: float`, `n_patches: int`, `n_total_nuclei: int`, `n_ref_candidates_raw: int`, `n_ref_inliers: int`, `esacp_qc: Dict[str, Any]` (`n_reference_cells`, `esacp_target_n`, `n_min_30_met`, `precision_cv_le_6pct_met`, `a_ref_estimator_cv`, `od_ref_estimator_cv`, `status` em `{"PASS", "WARN_LOW_N", "FALLBACK"}`, `qc_flags`), `reference_cell: Dict[str, ReferenceMetricEstimate]`, `patch_backgrounds: Dict[str, PatchBackgroundStats]`, `reference_keys: List[str]`, `calibrator_config: Dict[str, Any]`, `black_level: float = 0.0`, `flat_field_coefs: Optional[List[float]] = None`, `qc_flags: List[str]`.

**Properties:**
- `has_spatial_correction -> bool`: `True` se `flat_field_coefs is not None` ou `abs(black_level) > 1e-9`.
- `a_ref`, `od_ref`, `e_ref`, `ac_ref`, `nc_ref`, `cyto_od_ref -> Optional[float]`: atalhos para `reference_cell[k].value`.

**Métodos públicos:**

| Assinatura | Retorno | Descrição |
|---|---|---|
| `correct_intensity(patch_or_intensity: Any)` | `np.ndarray` | Aplica $I_{\text{corr}}(x, y) = \operatorname{clip}((I(x, y) - z) / v(x, y), 1{,}0, 255{,}0)$ quando `has_spatial_correction` é `True`; devolve o array original intacto caso contrário. Aceita `Patch` ou array 2D. |
| `get_i0(patch_or_id: Any = None)` | `float` | Resolve $I_0$ calibrado para `None` (`i0_slide`), `str \| Path` (busca em `patch_backgrounds` por chave ou stem) ou objeto `Patch` (usa cache em `patch_backgrounds`, ou calcula encolhimento *on-the-fly* para patch inédito da mesma lâmina). |
| `is_calibrated_reference_cell(*, patch_id=None, cell_idx=None, high_conf=True, num_nuclei=1, nuc_solidity=1.0, maturity="intermediaria", area_nuclear=None, area_cell=None, nc_ratio=None)` | `bool` | Verifica se uma célula atende aos critérios de referência da lâmina (ou já consta em `reference_keys`). |
| `to_ref_dict()` | `Dict[str, Any]` | Exporta dicionário compatível com `Patch.estimate_reference()` (`P2`), acrescido de `slide_id`, `i0_slide`, `black_level`, `flat_field_applied`, `qc_flags` e `esacp_qc`. |
| `to_dict()` / `SlideCalibration.from_dict(data)` | `Dict[str, Any]` / `SlideCalibration` | Conversão completa para/de dicionário JSON-safe (sanitizando tipos NumPy e floats não finitos). |
| `save(path: Union[str, Path], indent: int = 2)` / `SlideCalibration.load(path: Union[str, Path])` | `None` / `SlideCalibration` | Persistência e recarga exata (*round-trip*) em disco. |

### 5.2 `measure_patch_background()`

```python
measure_patch_background(
    patch_rgb: np.ndarray,
    intensity: np.ndarray,
    polygons: Optional[Sequence[Tuple[int, np.ndarray]]] = None,
    glass_max_od: float = 0.08,
    glass_max_saturation: float = 0.12,
    glass_max_local_std: float = 4.0,
    glass_quantile: Union[float, str] = 0.80,
    smooth_window: int = 5,
    black_level: float = 0.0,
    grid_size: int = 16,
) -> Dict[str, Any]
```

Isola pixels de vidro limpo combinando cinco critérios físicos: (1) fora de `polygons`; (2) não saturado (`RGB < 255`, com fallback se quase todo o fundo estiver saturado); (3) baixa cromaticidade após normalização pelo ponto branco (percentil 99,5 por canal); (4) suavidade espacial (`local_std <= glass_max_local_std` em janela `smooth_window`); (5) baixa OD preliminar (`-log10(inten_net / i_top) <= glass_max_od` sobre `inten_net = max(I - black_level, 1)`). `glass_quantile` aceita float em `[0, 1]`, `"mode"` (KDE sobre histograma) ou `"median"`.

**Chaves do dicionário retornado:** `raw_p99` (`float`), `clean_glass_i0` (`float | None`), `clean_glass_px` (`int`), `clean_glass_fraction` (`float`), `clean_glass_std` (`float | None`), `local_noise_std` (`float`), `bg_od_p95` (`float | None`), `saturated_fraction` (`float`), `white_point_rgb` (`tuple[float, float, float]`), `histogram` (`np.ndarray` de 256 bins `int64`), `bg_grid_norm` (`list[list[float | None]] | None`), `bg_grid_counts` (`list[list[int]] | None`), `glass_grid_counts` (`list[list[int]] | None`) e `qc_flags` (`list[str]`).

### 5.3 `SlideCalibrator`

```python
SlideCalibrator(
    *,
    i0_mode: str = "auto",
    glass_max_od: float = 0.08,
    glass_max_saturation: float = 0.12,
    glass_max_local_std: float = 4.0,
    glass_quantile: Union[float, str] = 0.80,
    min_glass_px: int = 200,
    min_glass_fraction: float = 0.05,
    ref_glass_fraction: float = 0.10,
    sigma0_glass: float = 2.0,
    specimen_type: Optional[str] = None,
    prior: Optional[LabPrior] = None,
    nuc_area_um2_bounds: Optional[Tuple[float, float]] = (18.0, 68.0),
    min_nuc_solidity: float = 0.92,
    exclude_halo: bool = False,
    halo_thr: float = 0.90,
    mad_z: float = 3.0,
    esacp_min_cells: int = 30,
    min_cells_unshrunk: int = 2,
    allow_superficial_fallback: bool = True,
    n_bootstrap: int = 400,
    random_state: int = 42,
    estimate_flat_field: bool = True,
    flat_field_min_patches: int = 3,
    flat_field_min_coverage: float = 0.25,
    flat_field_min_range: float = 0.015,
    black_level: Optional[float] = None,
    use_normalized_entropy: bool = True,
)
```

Todos os parâmetros do construtor são *keyword-only*. `i0_mode` aceita `"auto"` (*Empirical Bayes* entre lâmina e patch), `"slide"` (exposição travada) ou `"patch"` (lança `ValueError` para outros valores).

**Métodos públicos:**

1. **`summarize_patch(pt: Any, patch_id: Optional[str] = None, cells_and_orphans: Optional[Tuple[List[Any], Any]] = None) -> Dict[str, Any]`**
   Extrai um dicionário compacto (~2 KB) de estatísticas suficientes de um `Patch` para a Passada 1, permitindo processamento em *streaming* ou paralelo sem manter imagens RGB em memória. *(Não há uma dataclass separada para esse resumo — o retorno é um `dict` simples.)*
   - **Chaves retornadas:** `patch_id` (`str`), `mpp` (`float`), `intensity_channel` (`str`), `bg_info` (`dict` de `measure_patch_background`), `n_nuclei` (`int`), `intermediate_candidates` (`list[dict]`) e `superficial_candidates` (`list[dict]`).
   - Cada candidato em `intermediate_candidates` / `superficial_candidates` contém: `patch_id`, `cell_idx`, `maturity`, `a_nuc`, `a_cel`, `nc`, `solidity`, `i_nuc`, `i_cyto`, `z_off_applied`, `entropy`, `cx_norm`, `cy_norm`.
2. **`fit(patches: Iterable[Any], slide_id: str = "WSI_SLIDE_01", mpp: Optional[float] = None, intensity_channel: str = "red", quality_checks: Any = True) -> SlideCalibration`**
   Executa a Passada 1 sobre um iterável de objetos `Patch` **ou** tuplas `(image_path, label_path)` / `(image_path, label_path, coords)` (carregados um a um), chamando `summarize_patch()` e delegando para `fit_summaries()`.
3. **`fit_summaries(summaries: Sequence[Dict[str, Any]], slide_id: str = "WSI_SLIDE_01", mpp: Optional[float] = None, intensity_channel: str = "red") -> SlideCalibration`**
   Ajusta o `SlideCalibration` completo a partir de uma sequência não vazia de resumos de `summarize_patch()`. Exige consistência de `intensity_channel` e de `mpp` (tolerância relativa de 1%) entre os patches, lançando `ValueError` em caso de lista vazia ou inconsistência.

### 5.4 Catálogo de `qc_flags`

Flags emitidos por `calibration.py` e propagados para `calibration_qc_flags` no handshake WSI (`SlideInputData`):

| Flag | Nível | Condição de disparo |
|---|---|---|
| `black_level_applied` | Lâmina (`SlideCalibration.qc_flags`) | Offset *black-level* / *glare* resolvido com `abs(z_off) > 1e-9`. |
| `no_mpp_scale_uncalibrated` | Lâmina (`SlideCalibration.qc_flags`) | `mpp == 0.0` (sem calibração espacial física; ativa blindagem `mpp=0` e `measurement_unit="px2"`). |
| `flat_field_applied` | Lâmina (`SlideCalibration.qc_flags`) | Superfície quadrática 2D $v(x, y)$ ajustada com sucesso (`flat_field_coefs is not None`). |
| `mpp0_superficial_mismatch_rejected` | Lâmina (`SlideCalibration.qc_flags`) | Em `mpp == 0`, há $\ge 3$ superficiais de âncora e `< 2` candidatos intermediários compatíveis na faixa `[0.55, 2.35] * a_sup_med` (evita contaminação por lesões superdimensionadas). |
| `mpp0_heavy_right_tail_trimmed` | Lâmina (`SlideCalibration.qc_flags`) | Em `mpp == 0`, o recorte assimétrico em torno do *half-sample mode* descartou mais de 35% dos candidatos originais (`len(inliers) < 0.65 * len(raw_candidates)`). |
| `high_saturation_255` | Patch (`PatchBackgroundStats.qc_flags`) | Mais de 5% dos pixels do patch possuem algum canal RGB saturado em `255`. |
| `overexposed_fallback` | Patch (`PatchBackgroundStats.qc_flags`) | Poucos pixels livres não saturados e `saturated_fraction > 0.25` (recorreu ao fundo livre completo). |
| `low_background` | Patch (`PatchBackgroundStats.qc_flags`) | Sem `clean_glass_i0` ou `clean_glass_px < min_glass_px` (força `w_k = 0.0` e `calibrated_i0 = i0_slide`). |
| `sparse_background` | Patch (`PatchBackgroundStats.qc_flags`) | `clean_glass_px >= min_glass_px`, porém `clean_glass_fraction < min_glass_fraction`. |
| `i0_patch_outlier` | Patch (`PatchBackgroundStats.qc_flags`) | `i0_between_patch_std > 0.5` e `|clean_glass_i0 - i0_slide| > 3.5 * max(i0_between_patch_std, 2.0)`. |
