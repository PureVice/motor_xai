# Referência da API e Contrato JSON (`extract.py`)

Catálogo técnico completo das classes, constantes configuráveis, métodos, funções auxiliares e estruturas de dados retornadas por [`extract.py`](../extract.py).

- Para tutoriais e receitas práticas, veja o [Guia de Uso](guia-de-uso.md).
- Para fórmulas, algoritmos e racional de projeto, veja [Arquitetura e Funcionamento](arquitetura-e-funcionamento.md).

---

## Sumário

1. [Classe `Patch`](#1-classe-patch)
   - [Constantes configuráveis](#11-constantes-configuráveis)
   - [Construtor e atributos](#12-construtor-e-atributos)
   - [Métodos de `Patch`](#13-métodos-de-patch)
   - [Esquema de `cyto_rows` e `nuc_rows`](#14-esquema-de-cyto_rows-e-nuc_rows-retorno-de-collect)
   - [Esquema de `patch_metrics()`](#15-esquema-de-patch_metrics)
2. [Classe `Cel`](#2-classe-cel)
   - [Constantes configuráveis](#21-constantes-configuráveis)
   - [Construtor e atributos](#22-construtor-e-atributos)
   - [Métodos de `Cel`](#23-métodos-de-cel)
3. [Funções de Nível de Módulo](#3-funções-de-nível-de-módulo)
4. [Contrato de Saída JSON (`SlideInputData`)](#4-contrato-de-saída-json-slideinputdata)

---

## 1. Classe `Patch`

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
| `estimate_i0(percentile=99, calibration=None)` | `float` | Estima a intensidade de fundo $I_0$ pelo percentil indicado em `self.intensity` (ou retorna `calibration.get_i0(self)` se `calibration` for informado). |
| `build_cells()` | `tuple[list[Cel], Cel \| None]` | Executa o pareamento núcleo ↔ citoplasma em 2 passadas e calcula flags de qualidade. Retorna `(cells, orphans)`. |
| `collect(i0=None, a_ref=None, od_ref=None, e_ref=None, calibration=None)` | `tuple[list[Cel], Cel \| None, list[dict], list[dict]]` | Ponto de entrada principal. Executa `build_cells()`, numera `C1..Cn` / `N1..Nk` e retorna `(cells, orphans, cyto_rows, nuc_rows)`. Quando `calibration` é fornecido, preenche automaticamente `i0`, `a_ref`, `od_ref` e `e_ref` ausentes. |
| `estimate_reference(i0=None, nuc_rows=None, min_cells=3, maturity=None, calibration=None)` | `dict` | Estima $P_2$ intra-patch (ou retorna `calibration.to_ref_dict()` quando `calibration` é fornecido). |
| `patch_metrics(i0=None, cells=None, orphans=None, cyto_rows=None, nuc_rows=None, ref=None, config=None, calibration=None)` | `dict` | Calcula `P1`, `P2`, `P3`, `P5`, `P6`, `P7`, `P8`, `P9`, `P10` e `cluster_labels`. Aceita `calibration` opcional. |
| `to_json(..., config=None, indent=2, calibration=None, **slide_kwargs)` | `dict` | Gera o payload completo no schema `SlideInputData` (usando $I_0$ e régua da lâmina se `calibration` for informado). |
| `evaluate_bethesda(config_path=None, save_input_json=None, save_report_json=None, **to_json_kwargs)` | `BethesdaDiagnosticReport` | Wrapper opcional: gera `to_json(...)` e invoca `run_motor_xai(...)` (requer diretório externo `motor_xai/`). |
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

## 2. Classe `Cel`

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
| `optical_density(i0, idx=0)` | $M_3$ | `float` | $-\log_{10}(\bar{I}_n / I_0)$. |
| `cv_od(i0, idx=0)` | $M_4$/$D_5$ aux. | `float` | $\sigma(OD) / \mu(OD)$ pixel a pixel; `NaN` se $\mu(OD) = 0$. |
| `optical_mass_proxy(i0, idx=0)` | $D_8$ | `float` | `nuc_area(idx) * optical_density(i0, idx)`. |
| `chromatin_entropy(idx=0, method="histogram", levels=32, min_area=None, force=False)` | $M_4$ | `float \| tuple[float, float]` | `method` em `("histogram", "glcm")`. Se `area < min_area`: retorna `NaN` (`force=False`) ou `(entropia, area/min_area)` (`force=True`). |
| `perinuclear_halo(i0, idx=0, radius_um=3.0, radius_px=None)` | $D_7$ | `float` | `OD_anel / OD_perif`. Se `radius_px=None`: usa `round(radius_um / mpp)` ou `5 px` (`mpp == 0`). `NaN` se sem citoplasma, região vazia ou `od_perif <= 0`. |
| `nuc_relative_size(a_ref=None, idx=0)` | $D_1$ | `float` | $A_n / A_{\text{ref}}$. Fallback `a_ref=35.0` quando `mpp != 0`; `NaN` se `a_ref=None` e `mpp == 0`, ou se `a_ref <= 0`. |
| `nuc_relative_hyperchromasia(od_ref, i0, idx=0)` | $D_3$ | `float` | $OD_n / OD_{\text{ref}}$; `NaN` se `od_ref` for `None` ou $\le 0$. |
| `chromatin_relative_heterogeneity(e_ref, idx=0, method="histogram", levels=32, min_area=None, force=False)` | $D_5$ | `float \| tuple[float, float]` | $E_n / E_{\text{ref}}$. Propaga tupla `(E_rel, conf)` se `chromatin_entropy` foi forçada abaixo de `min_area`. |

---

## 3. Funções de Nível de Módulo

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
Combina uma sequência de objetos `Patch` da mesma lâmina em um único dicionário `SlideInputData`: concatena `cells` e `clusters`, calcula `obscuration_percentage` pela média dos patches (se `None`) e `has_tumor_diathesis` pelo `OR` lógico entre patches. Se `calibrate=True` (ou se `calibration` for fornecido), executa a calibração WSI em duas passadas via [`calibration.py`](../calibration.py) (`SlideCalibrator`, `SlideCalibration`, `LabPrior`, `measure_patch_background`).

### Wrappers opcionais de integração com `motor_xai`
Exigem que o diretório externo `motor_xai/` esteja presente ao lado de `extract.py`:
- `get_motor_xai_engine(config_path=None)`: carrega e retorna `BethesdaDeterministicRuleEngine`.
- `run_motor_xai(slide_input, config_path=None, save_report_json=None, indent=2)`: aceita um `dict` ou caminho de arquivo `.json` no formato `SlideInputData` e retorna `BethesdaDiagnosticReport` (salvando em disco se `save_report_json` for informado).

---

## 4. Contrato de Saída JSON (`SlideInputData`)

Estrutura exata produzida por `Patch.to_json()` e `patches_to_json()`.

### 4.1 Campos raiz

| Campo | Tipo | Origem em `extract.py` |
|---|---|---|
| `slide_id` | `str` | Parâmetro `slide_id` (padrão: stem do nome da imagem). |
| `specimen_type` | `str \| None` | Parâmetro opcional (`"CONVENTIONAL"` ou `"LIQUID_BASED"`). |
| `squamous_cellularity_count` | `int` | Parâmetro (padrão `5000`). |
| `obscuration_percentage` | `float` | Parâmetro em `[0, 100]`; se `None`, derivado de `dirty_fraction * 100` (ou `0.0`). |
| `transformation_zone_cells_count` | `int` | Parâmetro (padrão `10`). |
| `has_tumor_diathesis` | `bool` | `P9["dirty_fraction"] >= dirty_fraction_thr` (`0.15`). |
| `detected_organisms` | `list[str]` | Parâmetro (padrão `[]`). |
| `reactive_changes` | `list[str]` | Parâmetro (padrão `[]`). |
| `cells` | `list[dict]` | Lista de `CellInstance` (citoplasmas nucleados + núcleos órfãos). |
| `clusters` | `list[dict]` | Lista de `ClusterInstance` (clusters $P_5$ com $\ge 2$ núcleos). |
| `**slide_kwargs` | qualquer | Campos extras opcionais repassados diretamente ao dicionário raiz. |

### 4.2 Campos de cada item em `cells` (`CellInstance`)

| Campo | Tipo | Célula nucleada (`<patch_id>_C<n>`) | Núcleo órfão (`<patch_id>_ORPHAN_N<k>`) |
|---|---|---|---|
| `instance_id` / `patch_id` | `str` | `f"{patch_id}_C{n}"` / `patch_id` | `f"{patch_id}_ORPHAN_N{k}"` / `patch_id` |
| `bbox` | `dict` | `{ymin, xmin, ymax, xmax}` do citoplasma + `coords` | `{ymin, xmin, ymax, xmax}` do núcleo + `coords` |
| `cell_type_annotation` | `str \| None` | `"intermediate_squamous"` se `is_reference_candidate`, senão `None` | `None` |
| `is_reference_candidate` | `bool` | Critério composto (ver [Arquitetura §8](arquitetura-e-funcionamento.md#8-etapa-6--serialização-para-o-contrato-slideinputdata-to_json)) | `False` |
| `area_nuclear` | `float` | Média de $M_1$ dos núcleos da célula ($\ge 10^{-3}$) | $M_1$ do núcleo ($\ge 10^{-3}$) |
| `solidity` | `float` | Média de $M_2$ em $[0, 1]$ | $M_2$ em $[0, 1]$ |
| `optical_density_mean` | `float` | Média de $M_3$ ($\ge 0$) | $M_3$ ($\ge 0$) |
| `chromatin_entropy` | `float` | Média de $M_4$ com `force=True` (fallback `2.5`) | $M_4$ com `force=True` (fallback `2.5`) |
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
| `has_palisading` | `bool` | `nuclear_elongation_ratio >= 1.50` |
| `has_feathering`, `has_rosettes`, `has_mitoses`, `has_apoptotic_bodies` | `bool` | `False` *(placeholders — ainda não extraídos)* |
| `has_dirty_background_diathesis` | `bool` | Igual a `has_tumor_diathesis` do patch ($P_9$) |
| `patch_quality_score` | `float` | `P10["score"]` em $[0, 1]$ |
| `is_inconclusive` | `bool` | `patch_quality_score < min_quality` (`0.5`) ou `not patch.is_high_confidence()` |
| `optical_density_mean` | `float` | Média de `od` dos núcleos do cluster (fallback `1.0`) |
| `is_well_preserved` / `is_poorly_preserved` | `bool` | `(patch.is_high_confidence() and not is_inconclusive)` / negação |
| `confidence` | `float` | `patch.confidence` em $[0, 1]$ |
