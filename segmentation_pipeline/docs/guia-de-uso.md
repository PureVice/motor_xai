# Guia de Uso — Módulo de Extração (`extract.py`)

Este guia mostra, de forma prática, como instalar o ambiente, preparar os dados de entrada, extrair medidas celulares e de patch em Python, visualizar segmentações, exportar o contrato JSON e executar os scripts auxiliares.

- Quer entender **como os cálculos funcionam por dentro**? Veja [Arquitetura e Funcionamento](arquitetura-e-funcionamento.md).
- Precisa consultar **assinaturas exatas, parâmetros e campos de retorno**? Veja a [Referência da API](referencia-api.md).

---

## Sumário

1. [Instalação e Ambiente](#1-instalação-e-ambiente)
2. [Formato dos Dados de Entrada](#2-formato-dos-dados-de-entrada)
3. [Fluxo Básico em Python](#3-fluxo-básico-em-python)
4. [Opções Avançadas de Extração](#4-opções-avançadas-de-extração)
5. [Visualização Estática e Interativa](#5-visualização-estática-e-interativa)
6. [Exportação do Contrato JSON (`SlideInputData`)](#6-exportação-do-contrato-json-slideinputdata)
7. [Scripts Utilitários (CLI)](#7-scripts-utilitários-cli)
8. [Boas Práticas e Problemas Comuns](#8-boas-práticas-e-problemas-comuns)

---

## 1. Instalação e Ambiente

O módulo fica no diretório `segmentation_pipeline/` do repositório unificado (lado a lado com `../engine_pipeline/`, mantendo desacoplamento total sem `import` obrigatório entre os dois pipelines — a integração ocorre apenas via contrato JSON `SlideInputData`).

Requer **Python 3.10+**. Instale todas as dependências dentro de `segmentation_pipeline/`:

```bash
pip install -r requirements.txt
```

Principais bibliotecas utilizadas por `extract.py` e `calibration.py`: `numpy`, `scipy`, `scikit-image`, `scikit-learn`, `Pillow`, `matplotlib` e `plotly` (somente para `plot_interactive`).

> [!TIP]
> **Console do Windows (PowerShell 5.1):** antes de rodar os scripts de CLI que imprimem acentos e símbolos (`µm²`, `ρ`), configure a codificação do terminal e use `;` em vez de `&&`:
> ```powershell
> $env:PYTHONIOENCODING="utf-8"
> ```

---

## 2. Formato dos Dados de Entrada

Para analisar um patch, o módulo `extract.py` espera **dois arquivos** e um parâmetro de escala espacial:

### 2.1 Imagem do patch (`image_path`)
Qualquer formato suportado pelo `Pillow` (`.png`, `.jpg`, `.tif`, etc.). A imagem é carregada e convertida automaticamente para **RGB** (`uint8`, forma `H × W × 3`).

### 2.2 Arquivo de segmentação (`label_path` — formato YOLO-seg)
Um arquivo texto (`.txt`) com **um polígono por linha** e coordenadas normalizadas em `[0, 1]` relativas à largura (`W`) e altura (`H`) da imagem:

```text
<classe> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>
```

| Classe | Estrutura |
|---|---|
| `0` | Citoplasma (polígono da célula completa, incluindo o núcleo) |
| `1` | Núcleo |

Regras de leitura (`Patch.load_polygons`):
- Cada polígono precisa ter pelo menos **3 vértices** (mínimo de 7 valores na linha: classe + 3 pares `x y`). Linhas com menos valores são ignoradas.
- Os vértices são convertidos para coordenadas em pixels `(x, y)` multiplicando `x` por `width` e `y` por `height`.
- Um citoplasma pode conter **0, 1 ou vários núcleos** (multinucleação). Núcleos fora de qualquer citoplasma não são perdidos: são agrupados como **órfãos** (`cell = '-'`).

Exemplo de arquivo `labels/patch_01.txt`:

```text
0 0.120000 0.340000 0.250000 0.310000 0.280000 0.480000 0.140000 0.500000
1 0.185000 0.390000 0.215000 0.388000 0.218000 0.422000 0.182000 0.420000
```

Há exemplos prontos para teste rápido em `data/segmentation-sample/images/` e `data/segmentation-sample/labels/`.

### 2.3 Calibração espacial (`mpp`)
O parâmetro `mpp` (*microns per pixel*, $\mu\text{m/px}$) converte áreas para $\mu\text{m}^2$ ($A = N_{\text{pix}} \times \text{mpp}^2$) e perímetros/raios para $\mu\text{m}$.

- **Sempre informe `mpp` quando conhecido** (ex.: no dataset CRIC Cervix, `mpp = 0.228`).
- Se `mpp=0` (padrão do construtor), `Patch` emite um `UserWarning` e mantém medidas geométricas em pixels/pixels². Nesse modo:
  - medidas adimensionais (`nc`, `solidity`, `circularity`, `irregularity`, `ratio`, `od`, `cv_od`, `entropy`) continuam válidas;
  - `a_rel` ($D_1$) retorna `NaN` se `a_ref` não for passado explicitamente;
  - a maturidade celular ($D_6$) usa apenas o fallback baseado em $N/C$ (sem pisos de área em $\mu\text{m}^2$);
  - o halo perinuclear ($D_7$) e o DBSCAN ($P_5$) usam raios fallback em pixels (`5 px` e `60 px`).
- Se você estiver trabalhando em pixels de forma intencional, suprima o aviso passando `warn_no_mpp=False`.

---

## 3. Fluxo Básico em Python

### 3.1 Extração completa com régua intra-patch (fluxo recomendado)

O Sistema Bethesda compara células suspeitas com células intermediárias/superficiais normais da própria amostra. O fluxo padrão em duas etapas estima essa referência ($P_2$) antes de coletar os derivados relativos ($D_1, D_3, D_5$):

```python
import pandas as pd
from extract import Patch

patch = Patch(
    image_path="data/segmentation-sample/images/exemplo.jpg",
    label_path="data/segmentation-sample/labels/exemplo.txt",
    coords=(0, 0),          # posição (x, y) do patch na lâmina (para bboxes globais)
    mpp=0.228,              # resolução em µm/px
    quality_checks=True,    # habilita flags geométricos por célula
)

# Passo 1: intensidade do fundo branco da lâmina (I0)
# Prefira o I0 calibrado da lâmina inteira quando disponível;
# na ausência dele, estimate_i0() usa o percentil 99 do canal configurado.
i0 = patch.estimate_i0()

# Passo 2: estima a régua interna (P2: A_ref, OD_ref, E_ref)
ref = patch.estimate_reference(i0=i0)
print("Referência estimada:", ref)

# Passo 3: coleta todas as métricas de citoplasmas e núcleos
cells, orphans, cyto_rows, nuc_rows = patch.collect(
    i0=i0,
    a_ref=ref["a_ref"],
    od_ref=ref["od_ref"],
    e_ref=ref["e_ref"],
)

# Passo 4: tabula facilmente com pandas (removendo a coluna de polígonos)
df_cyto = pd.DataFrame(cyto_rows).drop(columns="poly")
df_nuc = pd.DataFrame(nuc_rows).drop(columns=["poly", "centroid"])
print(df_nuc[["id", "cell", "area", "a_rel", "od", "h_rel", "entropy", "high_conf"]].head())
```

### 3.2 Consultas comuns sobre `cyto_rows` e `nuc_rows`

```python
# Núcleos pertencentes ao citoplasma C3
nucs_c3 = [r for r in nuc_rows if r["cell"] == "C3"]

# Núcleos órfãos (fora de qualquer citoplasma)
orfaos = [r for r in nuc_rows if r["cell"] == "-"]

# Células multinucleadas
multinucleadas = [r["id"] for r in cyto_rows if r["n_nuc"] > 1]

# Células confiáveis (sem flags de qualidade e acima do limiar de confiança)
confiaveis = [r for r in cyto_rows if r["high_conf"]]
```

### 3.3 Acessando objetos `Cel` diretamente (opções que não estão no padrão do `collect`)

O método `collect()` utiliza as configurações padrão (por exemplo, entropia por `"histogram"` e raio de halo de `3.0 µm`). Para calcular variantes como entropia por **GLCM**, entropia forçada em núcleos pequenos (`force=True`) ou halo com raio customizado, acesse os objetos `Cel` retornados em `cells` (ou `orphans`):

```python
for idx_cel, cel in enumerate(cells, start=1):
    for i in range(cel.num_nucleos()):
        # Entropia espacial por GLCM (exige >= 200 px por padrão)
        ent_glcm = cel.chromatin_entropy(idx=i, method="glcm")

        # Forçar cálculo mesmo em núcleos abaixo de min_area:
        # ATENÇÃO: retorna float se área >= min_area, ou tupla (entropia, conf) se área < min_area
        res = cel.chromatin_entropy(idx=i, method="histogram", force=True)
        ent, conf_amostral = res if isinstance(res, tuple) else (res, 1.0)

        # Halo perinuclear com raio explícito em µm ou em pixels
        halo_2um = cel.perinuclear_halo(i0=i0, idx=i, radius_um=2.0)
        halo_10px = cel.perinuclear_halo(i0=i0, idx=i, radius_px=10)
```

---

## 4. Opções Avançadas de Extração

### 4.1 Seleção do canal de intensidade (`intensity_channel`)

Todas as grandezas fotométricas e texturais (`optical_density`, `cv_od`, `optical_mass_proxy`, `perinuclear_halo`, `chromatin_entropy`, `_dirty_background` e `estimate_i0`) operam sobre um canal 2D escolhido na criação do `Patch`:

```python
patch = Patch(img_path, lbl_path, (0, 0), mpp=0.228, intensity_channel="red")
```

Valores aceitos: `"red"` (**padrão**, canal 0 — maior contraste da hematoxilina no Papanicolaou), `"green"`, `"blue"` e `"gray"` (luminância ITU-R BT.601).

> [!IMPORTANT]
> Ao alterar `intensity_channel`, **sempre** recalcule `i0` no mesmo canal (usando `patch.estimate_i0()` ou medindo o fundo nesse mesmo canal). Misturar `i0` de um canal com pixels de outro distorce todas as medidas de densidade óptica.

### 4.2 Confiança de segmentação e flags de qualidade

O módulo mantém os **valores físicos puros** (nenhuma métrica geométrica ou fotométrica é multiplicada pela confiança) e propaga metadados de confiabilidade ao lado das medidas:

- **`confidence`** (nível de patch, padrão `1.0`): um `float` em `[0, 1]` **ou** uma função `callable(patch) -> float` avaliada automaticamente após carregar a imagem e os polígonos.
- **`quality_checks`** (nível de célula, padrão `None` = desligado): heurísticas geométricas calculadas a partir das máscaras para sinalizar células suspeitas dentro de um patch bom.

```python
# Exemplo A: confiança fixa + todos os flags com limiares padrão
patch = Patch(img_path, lbl_path, (0, 0), mpp=0.228, confidence=0.85, quality_checks=True)

# Exemplo B: confiança plugada via função externa + limiares customizados de flags
patch = Patch(
    img_path,
    lbl_path,
    (0, 0),
    mpp=0.228,
    confidence=lambda p: obter_confianca_do_segmentador(p.image_path),
    quality_checks={"border": 10, "overlap": 0.15},  # liga só border e overlap
)

# Inspecionando células sinalizadas
cells, orphans, cyto_rows, nuc_rows = patch.collect(i0=patch.estimate_i0())
for cel, row in zip(cells, cyto_rows):
    if not row["high_conf"]:
        print(row["id"], "flags:", row["flags"], "medidas:", cel.flag_values)
```

Os três flags disponíveis são:
- `border` (padrão `5` px): distância mínima do citoplasma às bordas do patch (`<= limiar` dispara).
- `overlap` (padrão `0.2`): maior fração de área do citoplasma compartilhada com outro citoplasma (`>= limiar` dispara).
- `assignment` (padrão `0.7`): pior fração de vértices de um núcleo dentro do citoplasma dono (`< limiar` dispara).

Uma célula tem `high_conf == True` somente se `confidence >= Cel.CONFIDENCE_THRESHOLD` (padrão `0.7`, configurável) **e** nenhum flag foi disparado.

### 4.3 Métricas agregadas no nível do patch (`patch_metrics`)

Para calcular os parâmetros espaciais e populacionais do patch ($P_1$–$P_{10}$):

```python
i0 = patch.estimate_i0()
P = patch.patch_metrics(
    i0=i0,
    config={
        "eps_um": 30.0,       # raio do DBSCAN entre centroides nucleares (µm)
        "hcg_n_min": 3,       # mínimo de núcleos para grupo hipercromático (HCG)
        "hcg_h_rel": 1.30,    # mediana mínima de H_rel para HCG
    },
)

print("Densidade (cel/mm²):", P["P1"]["density_per_mm2"])
print("Anisonucleose CV:", P["P3"]["cv_area"])
print("Clusters DBSCAN:", P["P5"]["n_clusters"], "maior:", P["P5"]["largest_cluster"])
print("Sobreposição nuclear (P6):", P["P6"]["overlap"])
print("Grupos HCG (P7):", P["P7"]["count"])
print("Fundo sujo (P9):", P["P9"]["dirty_fraction"])
print("Qualidade do patch (P10):", P["P10"]["score"])
```

Se você já tiver chamado `collect()` e `estimate_reference()`, passe `cells`, `orphans`, `cyto_rows`, `nuc_rows` e `ref` para `patch_metrics(...)` para evitar recomputá-los.

---

## 5. Visualização Estática e Interativa

### 5.1 Pela API Python

```python
i0 = patch.estimate_i0()

# Figura estática (PNG) com imagem anotada (C1.., N1..) e tabelas de citoplasmas e núcleos
fig_static = patch.plot_segmentation(save_path="out/patch_anotado.png", i0=i0, dpi=200)

# Figura interativa (HTML autocontido com Plotly: zoom com scroll, pan e hover com métricas)
fig_html = patch.plot_interactive(save_path="out/patch_interativo.html", i0=i0, show=True)
```

Na visualização, citoplasmas aparecem em verde (`C1, C2...`), núcleos pareados em magenta com contorno contínuo (`N1, N2...`) e núcleos órfãos com contorno tracejado.

### 5.2 Pelo script CLI `scripts/visualizar_interativo.py`

Para navegar pelos datasets disponíveis (`cric-export/` ou `data/segmentation-sample/`) sem escrever código:

```bash
# Menu interativo (permite paginar com n/p e filtrar por classe/nome com /hsil, /lsil, etc.)
python scripts/visualizar_interativo.py

# Abertura direta por prefixo do nome da imagem
python scripts/visualizar_interativo.py --dataset cric --image 008df697 --mpp 0.228

# Apenas gerar o HTML sem abrir o navegador
python scripts/visualizar_interativo.py --dataset sample --image 0f9de371 --no-show --save out/amostra.html
```

---

## 6. Exportação do Contrato JSON (`SlideInputData`)

O módulo serializa as métricas celulares ($M_1$–$M_8$, $D_1$–$D_{10}$, incluindo `cv_od`) e de patch ($P_1$–$P_{10}$) no schema JSON `SlideInputData`, pronto para ser consumido por módulos downstream (como o motor de regras em `../engine_pipeline/`, sem `import` obrigatório entre os pipelines).

### 6.1 Patch único

```python
from extract import validate_slide_input_payload

payload = patch.to_json(
    save_path="out/lamina_01_patch.json",
    i0=patch.estimate_i0(),
    slide_id="SLIDE_001",
    patch_id="PATCH_01",
    specimen_type="CONVENTIONAL",
)

# Validação local do contrato JSON (sem exigir engine_pipeline)
erros = validate_slide_input_payload(payload)
assert erros == [], erros
```

### 6.2 Lâmina inteira (múltiplos patches) e Handshake WSI (`P0.2`)

Para combinar vários objetos `Patch` de uma mesma lâmina em um único payload JSON (unificando `cells`, `clusters`, média de `obscuration_percentage` e `has_tumor_diathesis` por disjunção lógica):

```python
from extract import Patch, patches_to_json, validate_slide_input_payload

patches = [
    Patch("p1.png", "p1.txt", coords=(0, 0), mpp=0.228),
    Patch("p2.png", "p2.txt", coords=(1024, 0), mpp=0.228),
]

slide_payload = patches_to_json(
    patches,
    save_path="out/lamina_completa.json",
    slide_id="WSI_SLIDE_01",
    calibrate=True,  # opcional (padrão False): calibra I0 e célula média na WSI em 2 passadas
)

# Com calibrate=True, o payload inclui automaticamente o handshake WSI:
# calibration_source="external_wsi", measurement_unit ("um2"/"px2"),
# rule_profile="upstream_calibrated", microns_per_pixel (se mpp > 0),
# reference_a_um2, reference_od, reference_entropy, reference_cells_count, calibration_qc_flags
assert validate_slide_input_payload(slide_payload) == []
```

### 6.3 Calibração explícita em nível de WSI (`calibration.py` — opcional)

Para inspecionar, persistir em JSON ou reutilizar a calibração da lâmina (e opcionalmente um *prior* empírico do laboratório/scanner via `LabPrior`):

```python
from calibration import LabPrior, SlideCalibrator, SlideCalibration
from extract import Patch, validate_slide_input_payload

# Passada 1: acumula vidro limpo (I0 hierárquico + flat-field) e intermediárias normais da WSI
calibrator = SlideCalibrator(
    i0_mode="auto",              # "auto" (Empirical Bayes), "slide" (exposição fixa) ou "patch"
    specimen_type="CONVENTIONAL",
)
cal = calibrator.fit(patches, slide_id="WSI_SLIDE_01")
cal.save("out/wsi_slide_01_calibration.json")
print("I0 lâmina:", cal.i0_slide, "| A_ref:", cal.a_ref, "| OD_ref:", cal.od_ref, "| QC ESACP:", cal.esacp_qc)

# Passada 2: extrai qualquer patch da lâmina usando a calibração (emite handshake WSI no JSON)
cells, orphans, cyto_rows, nuc_rows = patches[0].collect(calibration=cal)
payload_patch = patches[0].to_json(calibration=cal)
assert payload_patch["calibration_source"] == "external_wsi"
assert validate_slide_input_payload(payload_patch) == []
```

> [!NOTE]
> `extract.py` também expõe a ponte **opcional** `resolve_motor_xai_dir()`, `patch.evaluate_bethesda(..., engine_dir=...)` e `run_motor_xai(..., engine_dir=...)` para conveniência quando o diretório irmão `../engine_pipeline/` (ou o caminho definido em `ENGINE_PIPELINE_DIR`) está presente no ambiente. Para forçar o modo estritamente *standalone*, defina `ENGINE_PIPELINE_DIR=""`. A manutenção e a lógica de inferência do motor pertencem exclusivamente a `../engine_pipeline/`.

---

## 7. Scripts Utilitários (CLI)

Todos os scripts abaixo devem ser executados a partir de `segmentation_pipeline/` (com `$env:PYTHONIOENCODING="utf-8"` no PowerShell 5.1):

| Script | Finalidade | Exemplos de execução |
|---|---|---|
| `tests/test_synthetic_extract.py` | 4 blocos sintéticos: entropia ($M_4$), Beer-Lambert ($M_3$/`cv_od`/$D_8$), halo ($D_7$), alerta `mpp=0`, `intensity_channel` e $M_6$ ponderado | `python tests/test_synthetic_extract.py` |
| `tests/test_calibration.py` | 7 blocos sintéticos: vidro limpo, $I_0$ hierárquico, célula média/resgate HSIL, entropia normalizada e clamp OD (Fase 2A), blindagem `mpp=0` e P9/P10, *flat-field* + *black-level* (Fase 2B), handshake WSI `P0.2` + coerência de orientação em `has_palisading` (`P0.3`) + `cv_od` (`P1.5`) | `python tests/test_calibration.py` |
| `tests/test_extract_cric.py` | Executa as baterias determinísticas `T1`–`T5` no dataset CRIC Cervix e grava CSVs, `resumo.json`, `relatorio.txt` e JSONs individuais (requer `cric-export/`) | `python tests/test_extract_cric.py` (40 imgs, `mpp=0.228`)<br>`python tests/test_extract_cric.py --all` (400 imgs)<br>`python tests/test_extract_cric.py --n-images 30 --mpp 0 --out pasta` |
| `scripts/export_jsons.py` | Exporta apenas os JSONs `SlideInputData` do CRIC sem rodar as estatísticas da suíte de validação | `python scripts/export_jsons.py --mpp 0.228 --out jsons_exportados`<br>`python scripts/export_jsons.py --n-images 40`<br>`python scripts/export_jsons.py --images 008df697.png` |
| `scripts/generate_boxplots.py` | Gera os boxplots individuais e o painel `boxplots_painel.png` a partir de um `nucleos.csv` (padrão: `resultados_testes/completo_mpp0228`) | `python scripts/generate_boxplots.py`<br>`python scripts/generate_boxplots.py --run resultados_testes/sanidade_40_mpp0228` |
| `scripts/visualizar_interativo.py` | Visualizador interativo em Plotly para CRIC e amostra YOLO | `python scripts/visualizar_interativo.py --dataset cric --image 008df697` |
| `scripts/comparar_bethesda.py` | Compara medianas/médias e percentuais de `nucleos.csv` com referências citopatológicas Bethesda (padrão: `completo_mpp0228`; suporta `--out` em UTF-8) | `python scripts/comparar_bethesda.py`<br>`python scripts/comparar_bethesda.py --out relatorio.txt` |
| `scripts/avaliar_canais_e_parametros.py` | Avalia canais (`red`/`green`/`blue`/`gray`), `histogram` vs `glcm` e raios do halo (1–5 µm) nas 40 imagens estratificadas (suporta `--out` em UTF-8) | `python scripts/avaliar_canais_e_parametros.py --mpp 0.228` |
| `scripts/avaliar_calibracao_wsi.py` | Avalia a calibração WSI (`calibration.py`) vs. extrator legado nas 400 imagens do CRIC e cenários S0–S3 | `python scripts/avaliar_calibracao_wsi.py` |
| `scripts/avaliar_novo_motor_xai.py` | Benchmark de integração lado a lado contra `../engine_pipeline/` no CRIC (requer `cric-export/` e `../engine_pipeline/`) | `python scripts/avaliar_novo_motor_xai.py` |

---

## 8. Boas Práticas e Problemas Comuns

| Sintoma / Dúvida | Causa | Como resolver |
|---|---|---|
| `UserWarning: mpp not provided (mpp=0)` e `a_rel` vindo `NaN` | `Patch` foi criado sem `mpp` (padrão `0`) e `collect()` não recebeu `a_ref` | Informe o `mpp` real da imagem (ex.: `mpp=0.228`) ou, se quiser trabalhar em pixels conscientemente, passe `warn_no_mpp=False` e forneça `a_ref` em px². |
| Chaves `od`, `cv_od`, `iod`, `halo`, `h_rel` ausentes em `nuc_rows` | `patch.collect()` foi chamado com `i0=None` | Passe `i0=patch.estimate_i0()` (ou o `i0` calibrado da lâmina). Para `h_rel` e `e_rel`, passe também `od_ref` e `e_ref` (obtidos via `patch.estimate_reference(i0)`). |
| `TypeError` ou erro de desempacotamento em `chromatin_entropy(..., force=True)` | Com `force=True`, o método retorna `float` quando `area >= min_area`, e **tupla** `(entropia, confiança)` quando `area < min_area` | Sempre verifique `isinstance(res, tuple)` ao usar `force=True`. |
| Citoplasma aparece em `cyto_rows`, mas não aparece no JSON de `to_json()` | Citoplasmas com `n_nuc == 0` (sem nenhum núcleo atribuído) são incluídos em `collect()`, mas omitidos em `to_json()` | Comportamento esperado do contrato `SlideInputData` (cada `CellInstance` representa uma célula nucleada ou um núcleo órfão). |
| `halo` retorna `NaN` em células muito pequenas (ex.: HSIL com `mpp=0.228`) | O anel de dilatação (`r = 3 µm ≈ 13 px`) cobre todo o citoplasma restante, deixando a máscara do citoplasma periférico vazia | Comportamento esperado: não há citoplasma periférico suficiente para contrastar com o anel. Em `to_json()`, `perinuclear_halo_ratio` fica `None` e `has_perinuclear_halo` fica `False`. |
| `ValueError: unknown quality checks` ou `unknown intensity_channel` | Nome de flag ou canal digitado fora dos valores permitidos | Use apenas flags em `{'border', 'overlap', 'assignment'}` e canais em `{'red', 'green', 'blue', 'gray'}`. |
| `FileNotFoundError` ao chamar `run_motor_xai` ou `evaluate_bethesda` | Diretório irmão `../engine_pipeline/` não encontrado (ou `ENGINE_PIPELINE_DIR=""` ativo) | Para usar o módulo sem motor, gere e valide o JSON via `to_json()` / `patches_to_json()` + `validate_slide_input_payload()`. Se quiser acionar o motor, passe `engine_dir="/caminho/para/engine_pipeline"` ou defina `ENGINE_PIPELINE_DIR`. |
