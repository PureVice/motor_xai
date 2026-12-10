# Arquitetura e Funcionamento — Módulo de Extração (`extract.py`)

Este documento explica **como o módulo de extração funciona por dentro**: seu fluxo de execução, algoritmos internos, fórmulas matemáticas, decisões de projeto, otimizações de desempenho e limitações conhecidas.

- Para exemplos práticos de uso (API e CLI), veja o [Guia de Uso](guia-de-uso.md).
- Para assinaturas exatas, padrões e schema JSON, veja a [Referência da API](referencia-api.md).

---

## Sumário

1. [Visão Geral do Pipeline](#1-visão-geral-do-pipeline)
2. [Convenções Fundamentais e Anti-Patterns Evitados](#2-convenções-fundamentais-e-anti-patterns-evitados)
3. [Etapa 1 — Ingestão de Imagem, Canal de Intensidade e Polígonos](#3-etapa-1--ingestão-de-imagem-canal-de-intensidade-e-polígonos)
4. [Etapa 2 — Pareamento Núcleo ↔ Citoplasma em Duas Passadas](#4-etapa-2--pareamento-núcleo--citoplasma-em-duas-passadas)
5. [Etapa 3 — Medidas Celulares (M1–M8 e D1–D10)](#5-etapa-3--medidas-celulares-m1m8-e-d1d10)
   - [Aprofundamento: Entropia da Cromatina (M4)](#53-aprofundamento-entropia-da-cromatina-m4)
   - [Aprofundamento: Halo Perinuclear (D7) e Recorte por Bounding Box](#54-aprofundamento-halo-perinuclear-d7-e-recorte-por-bounding-box)
6. [Etapa 4 — Confiança de Segmentação e Flags de Qualidade](#6-etapa-4--confiança-de-segmentação-e-flags-de-qualidade)
7. [Etapa 5 — Referência Intra-Patch (P2) e Agregação Espacial (P1–P10)](#7-etapa-5--referência-intra-patch-p2-e-agregação-espacial-p1p10)
8. [Etapa 6 — Serialização para o Contrato `SlideInputData` (`to_json`)](#8-etapa-6--serialização-para-o-contrato-slideinputdata-to_json)
9. [Limitações Conhecidas e Pontos de Atenção](#9-limitações-conhecidas-e-pontos-de-atenção)

---

## 1. Visão Geral do Pipeline

O diretório `segmentation_pipeline/` (que convive no repositório unificado lado a lado com `../engine_pipeline/`, sem `import` obrigatório entre pipelines) combina [`extract.py`](../extract.py) e a calibração opcional [`calibration.py`](../calibration.py) para transformar **uma imagem RGB de citologia cervical** e **um conjunto de polígonos de segmentação** (citoplasmas e núcleos) em três camadas progressivas de representação:

1. **Nível celular (`Cel` / `collect`):** medidas geométricas, fotométricas e texturais de cada citoplasma e de cada núcleo ($M_1$–$M_8$ e $D_1$–$D_{10}$, incluindo `cv_od`), anotadas com confiança e flags geométricos de qualidade.
2. **Nível de patch e lâmina (`estimate_reference`, `patch_metrics` e opcionalmente `SlideCalibrator`):** normalização pela régua interna de células maduras normais ($P_2$ intra-patch ou calibrada na WSI com *flat-field* 2D, *black-level* e $I_0$ hierárquico) e agregações espaciais/populacionais ($P_1$–$P_{10}$).
3. **Contrato de saída (`to_json` / `patches_to_json` + `validate_slide_input_payload`):** serialização padronizada no formato `SlideInputData` (listas `cells` e `clusters`, acrescidas do handshake WSI explícito quando calibrado), desacoplando integralmente a extração do motor de decisão downstream (`../engine_pipeline/`).

![Visão geral das 4 etapas do pipeline de extração em uma imagem real do CRIC](assets/como_funciona_pipeline.png)

### Fluxo interno de dados

```mermaid
flowchart TD
    IN1["Imagem RGB (PNG/JPG/TIFF)"] --> P["Patch.__init__()"]
    IN2["Polígonos YOLO-seg (0=cito, 1=núcleo)"] --> LP["Patch.load_polygons()"]
    LP --> P
    P --> CH["Seleção do canal de intensidade<br/>(red / green / blue / gray)"]
    P --> BC["Patch.build_cells()<br/>Pareamento em 2 passadas + quality_checks"]
    CH --> BC
    BC --> CEL["Objetos Cel (máscaras polygon2mask + regionprops)<br/>cells (citoplasmas) + orphans (núcleos sem citoplasma)"]
    CEL --> COL["Patch.collect(i0, a_ref, od_ref, e_ref)<br/>cyto_rows + nuc_rows (M1–M8, D1–D10)"]
    COL --> REF["Patch.estimate_reference() (P2)<br/>Mediana de intermediárias/superficiais mononucleadas"]
    REF -.->|"realimenta a_ref, od_ref, e_ref"| COL
    COL --> PM["Patch.patch_metrics()<br/>P1, P2, P3, P5..P10 (DBSCAN, HCG, P6, P9, P10)"]
    PM --> JSON["Patch.to_json() / patches_to_json()<br/>Payload SlideInputData (cells + clusters)"]
```

---

## 2. Convenções Fundamentais e Anti-Patterns Evitados

O projeto de `extract.py` segue um conjunto estrito de convenções científicas e de engenharia derivadas da morfometria citológica alinhada ao Sistema Bethesda:

### Convenções adotadas
1. **Calibração espacial explícita ($\text{mpp}$):** toda área é convertida para micrômetros quadrados por $A = N_{\text{pix}} \times \text{mpp}^2$ e todo comprimento para micrômetros por $L = L_{\text{pix}} \times \text{mpp}$. Sem $\text{mpp}$, `Patch.__init__` emite `UserWarning` e impede misturar grandezas incompatíveis (ex.: $D_1$ retorna `NaN` em vez de dividir $\text{px}^2$ por $35\ \mu\text{m}^2$).
2. **Referência interna (Régua de Bethesda — $P_2$):** o Sistema Bethesda compara núcleos suspeitos com o núcleo de **células escamosas intermediárias/superficiais normais da mesma amostra**, mitigando variações de coloração, fixação e scanner. Por isso o módulo estima $(A_{\text{ref}}, OD_{\text{ref}}, E_{\text{ref}})$ no próprio patch antes de recorrer a fallbacks.
3. **Definição estrita de razão núcleo/citoplasma ($N/C$):** definida como a soma das áreas de todos os núcleos da célula dividida pela **área celular total (incluindo os núcleos)**:
   $$N/C = \frac{\sum_{i} A_{n,i}}{A_c}$$
4. **Valores físicos puros + confiabilidade ao lado:** nenhuma medida morfológica ou fotométrica tem seu valor físico alterado por fatores de confiança. A confiança do patch (`confidence`) e os alertas geométricos (`flags`, `high_conf`) viajam como colunas/campos paralelos.

### Anti-patterns deliberadamente evitados
- **Não usar deconvolução de cor H&E (`rgb2hed`):** o Papanicolaou utiliza 5 corantes (hematoxilina, OG-6 e EA-36/50) projetados em 3 canais RGB — um sistema subdeterminado (mal-posto). A hipercromasia é medida via **Densidade Óptica (Lei de Beer-Lambert)** em um canal de intensidade único (`red` por padrão).
- **Não calcular textura (GLCM) no *bounding box*:** incluir pixels externos ao núcleo contamina a matriz com citoplasma e fundo. Em `extract.py`, o GLCM é restrito estritamente aos pixels da máscara nuclear.
- **Não usar contagem bruta de pixels para perímetro:** o serrilhado (*aliasing*) da grade de pixels superestima sistematicamente o perímetro e degrada a circularidade. `Cel.nuc_perimeter` usa por padrão o **perímetro euclidiano dos vértices do polígono** (`method="polygon"`).
- **Não interpretar $IOD_p$ como estequiometria de DNA:** a hematoxilina de rotina no Papanicolaou não é estequiométrica; `optical_mass_proxy` ($A_n \times OD_n$) é tratado apenas como proxy de massa óptica.

---

## 3. Etapa 1 — Ingestão de Imagem, Canal de Intensidade e Polígonos

### 3.1 Leitura da imagem e construção de `self.intensity`
No construtor `Patch.__init__`:
1. A imagem é carregada via `PIL.Image.open(image_path).convert("RGB")` para um array `uint8` (`self.patch`, forma `(height, width, 3)`).
2. Constrói-se a matriz 2D `self.intensity` usada em todas as métricas fotométricas e texturais (`optical_density`, `cv_od`, `optical_mass_proxy`, `perinuclear_halo`, `chromatin_entropy`, `_dirty_background` e `estimate_i0`):
   - `"red"` (**padrão**): canal `0` (`self.patch[:, :, 0]`).
   - `"green"`: canal `1`; `"blue"`: canal `2`.
   - `"gray"`: luminância ITU-R BT.601 arredondada para `uint8`:
     $$I_{\text{gray}} = \operatorname{rint}(0{,}299\,R + 0{,}587\,G + 0{,}114\,B)$$

**Por que `"red"` é o padrão?** A hematoxilina (azul-arroxeada) tem pico de absorção na faixa vermelho-alaranjada ($\approx 560\text{–}620\text{ nm}$), maximizando o contraste dos núcleos no canal R e reduzindo interferência dos contracorantes citoplasmáticos. A escolha foi confirmada empiricamente no CRIC (ver [Análise Morfométrica e Parâmetros](relatorios/analise-bethesda-e-parametros.md#51-canal-de-intensidade-intensity_channel)).

### 3.2 Leitura e rasterização de polígonos
- `Patch.load_polygons()` lê o arquivo YOLO-seg, ignora linhas com menos de 7 tokens (classe + 3 vértices), e multiplica as colunas pares por `width` e ímpares por `height`, armazenando tuplas `(classe, ndarray(N, 2))` em coordenadas `(x, y)`.
- Ao instanciar cada `Cel`:
  - `polygon2mask(shape, poly[:, ::-1])` rasteriza citoplasma e núcleos invertendo `(x, y)` para `(row, col)`.
  - `regionprops(mask.astype(int), intensity_image=self.intensity)` extrai as propriedades geométricas e fotométricas de cada núcleo (e `regionprops(cell_mask.astype(int))` para o citoplasma).
  - Polígonos degenerados cuja máscara rasterizada fica vazia (`props == []`) são descartados silenciosamente para impedir divisões por zero; citoplasmas com máscara vazia não entram em `cells`.

---

## 4. Etapa 2 — Pareamento Núcleo ↔ Citoplasma em Duas Passadas

No formato YOLO-seg, citoplasmas (classe `0`) e núcleos (classe `1`) chegam como listas independentes, sem chave ligando qual núcleo pertence a qual célula. Além disso, células cervicais frequentemente se sobrepõem e podem ser multinucleadas (ou apresentar núcleos livres/órfãos).

`Patch.build_cells()` resolve a associação em **duas passadas** sobre os pares candidatos:

```mermaid
flowchart LR
    A["Pares (núcleo i, citoplasma j)<br/>com fração de vértices dentro >= 0,5"] --> B["Ordenação por chave:<br/>1. fração dentro (desc)<br/>2. -distância normalizada (desc)<br/>3. -área do citoplasma (desc)"]
    B --> C["1ª Passada (1-para-1 gulosa)<br/>No máximo 1 núcleo por citoplasma"]
    C --> D{"Sobraram núcleos<br/>com candidato?"}
    D -- "Sim" --> E["2ª Passada (Multinucleação)<br/>Cada núcleo restante vai ao seu melhor candidato"]
    D -- "Não" --> F["Núcleos sem candidato >= 0,5<br/>viram órfãos (cell = '-')"]
    E --> F
```

### Detalhes matemáticos do critério de pareamento
1. **Filtragem de candidatos:** para cada núcleo $i$ e citoplasma $j$, calcula-se `frac = MplPath(cyto_j).contains_points(nuc_i).mean()`. Apenas pares com $\text{frac} \ge 0{,}5$ entram na lista de candidatos (implementando a regra de interseção $\ge 50\%$ de $M_6$).
2. **Distância normalizada ao centroide:** para desempatar citoplasmas sobrepostos que contêm o mesmo núcleo, mede-se a distância entre os centroides dos vértices normalizada pela escala linear do citoplasma:
   $$d(i, j) = \frac{\|\bar{p}_{n,i} - \bar{p}_{c,j}\|_2}{\sqrt{\max(A_{\text{shoelace}}(c_j), 10^{-9})}}$$
3. **Por que duas passadas?** Em aglomerados densos, o núcleo da célula A frequentemente cai 100% dentro do citoplasma sobreposto da vizinha B. Se B tiver área menor que A, uma atribuição simples ("maior fração, depois menor área") faria B "roubar" o núcleo de A, deixando A anucleada e B falsamente binucleada. A **1ª passada 1-para-1** garante primeiro um núcleo para cada célula com melhor encaixe geométrico; a **2ª passada** atribui núcleos excedentes ao melhor candidato, preservando células genuinamente multinucleadas.

Essa mudança elevou a acurácia de pareamento no dataset CRIC de **98,24% para 99,32%** (3.211 / 3.233 núcleos corretos).

---

## 5. Etapa 3 — Medidas Celulares (M1–M8 e D1–D10)

### 5.1 Medidas Primitivas (M1–M8)

| Código | Nome | Método em `Cel` | Fórmula / Implementação | Observações técnicas |
|---|---|---|---|---|
| **$M_1$** | Área nuclear ($A_n$) | `nuc_area(idx)` | $N_{\text{pix}}(\text{núcleo}) \times \text{mpp}^2$ | Em $\text{px}^2$ se `mpp == 0`. Usa `nuc_props[idx].area`. |
| **$M_2$** | Solidez nuclear ($S_n$) | `nuc_solidity(idx)` | $A_n / A_{\text{conv}}$ | Em $(0, 1]$; $1{,}0$ = perfeitamente convexo. Queda indica chanfros/reentrâncias. |
| **$M_3$** | Densidade óptica nuclear ($OD_n$) | `optical_density(i0, idx)` | $\max\big(0,\ -\log_{10}(\operatorname{clip}(\bar{I}_n, 1, I_{0,\text{eff}}) / I_{0,\text{eff}})\big)$ | $\bar{I}_n$ é a média de `self.intensity` na máscara nuclear (`intensity_mean`), com clamp físico `I <= I0` e `OD >= 0`. |
| **$M_4$** | Entropia da cromatina ($E_n$) | `chromatin_entropy(idx, ..., i0=None)` | $-\sum P \log_2 P$ (bits) | Suporta `method="histogram"` (padrão) e `"glcm"`, com `levels=32` em escala `0–255` (`i0=None`) ou transmitância normalizada $T = I/I_0$ (`i0 > 0`). Ver [§5.3](#53-aprofundamento-entropia-da-cromatina-m4). |
| **$M_5$** | Área celular ($A_c$) | `area()` | $N_{\text{pix}}(\text{célula}) \times \text{mpp}^2$ | Assume que o polígono do citoplasma inclui a área do(s) núcleo(s). |
| **$M_6$** | Número de núcleos ($n_n$) | `num_nucleos()` e `num_nucleos_weighted()` | $k = \|\text{núcleos atribuídos}\|$ e $k_w = k \times \text{confidence}$ | `n_nuc` preserva a contagem inteira pura; `n_nuc_w` viaja ao lado como contagem efetiva ponderada pela confiança do patch. |
| **$M_7$** | Excentricidade celular ($e_c$) | `cell_eccentricity()` | $\sqrt{1 - (b/a)^2}$ | Dos semieixos da elipse de mesmos momentos (`cell_props[0].eccentricity`). `NaN` para órfãos. |
| **$M_8$** | Solidez celular ($S_c$) | `cell_solidity()` | $A_c / A_{\text{conv}, c}$ | Valor puro (não multiplicado por `confidence`); interpretar junto com `high_conf`. |

**Medidas auxiliares também calculadas em `Cel`:**
- **Perímetro nuclear (`nuc_perimeter`):** por padrão (`method="polygon"`), soma euclidiana das arestas consecutivas dos vértices do polígono multiplicada por `mpp` (opção `"regionprops"` mantida apenas para comparação).
- **Razão de eixos nuclear (`major_minor_axis_ratio`):** `axis_major_length / axis_minor_length` (`NaN` se eixo menor $= 0$).
- **Coeficiente de variação da OD (`cv_od`):** $\sigma(OD_{\text{pix}}) / \mu(OD_{\text{pix}})$ sobre os pixels internos da máscara nuclear (com recorte em $[1{,}0,\ I_{0,\text{eff}}]$ e clamp `OD >= 0`, evitando $\log 0$ e ODs negativas). Complementa $M_4$ em núcleos pequenos e é emitido no contrato `SlideInputData` (`cv_od`).

> [!NOTE]
> **Sutileza entre `optical_density` e `cv_od` / `perinuclear_halo`:** `optical_density(i0, idx)` aplica $\max(0, -\log_{10}(\operatorname{clip}(\bar{I}, 1, I_0)/I_0))$ sobre a **intensidade média** do núcleo, enquanto `cv_od(i0, idx)` e `perinuclear_halo(i0, idx)` computam $\max(0, -\log_{10}(\operatorname{clip}(I(x), 1, I_0) / I_0))$ **pixel a pixel** antes de agregar média e desvio-padrão. Em núcleos heterogêneos, pela desigualdade de Jensen, a média dos $-\log_{10}$ pixel a pixel é ligeiramente superior a $-\log_{10}$ da intensidade média.

### 5.2 Parâmetros Derivados (D1–D10)

| Código | Nome | Método em `Cel` | Fórmula / Implementação | Observações técnicas |
|---|---|---|---|---|
| **$D_1$** | Tamanho nuclear relativo ($A_{\text{rel}}$) | `nuc_relative_size(a_ref, idx)` | $A_n / A_{\text{ref}}$ | Se `a_ref=None`: usa fallback `35.0 µm²` quando `mpp != 0`, ou retorna `NaN` quando `mpp == 0`. |
| **$D_2$** | Razão núcleo/citoplasma ($N/C$) | `nc_ratio()` | $\sum_i A_{n,i} / A_c$ | Adimensional (independe de `mpp`). `NaN` sem citoplasma. |
| **$D_3$** | Hipercromasia relativa ($H_{\text{rel}}$) | `nuc_relative_hyperchromasia(od_ref, i0, idx)` | $OD_n / OD_{\text{ref}}$ | `NaN` se `od_ref` ausente ou $\le 0$. |
| **$D_4$** | Irregularidade do contorno nuclear ($I_c$) | `nuc_irregularity(idx)` + `nuc_circularity(idx)` | $I_c = 1 - S_n$ e $C = \frac{4\pi A_n}{P^2}$ | $I_c$ é o descritor principal (insensível a alongamento); $C$ e `major_minor_axis_ratio` são auxiliares. |
| **$D_5$** | Heterogeneidade da cromatina ($E_{\text{rel}}$) | `chromatin_relative_heterogeneity(e_ref, idx, ...)` | $E_n / E_{\text{ref}}$ (complementado por `cv_od`) | Se `force=True` e área $< \text{min\_area}$, propaga tupla `(E_rel, conf)`. |
| **$D_6$** | Maturidade celular ($M_c$) | `cell_maturity(thresholds)` | `superficial`, `intermediaria`, `parabasal`, `basal` ou `indefinido` | Com `mpp != 0` usa pisos de $A_c$ e tetos de $N/C$ (tabela abaixo); com `mpp == 0` usa apenas $N/C$. |
| **$D_7$** | Halo perinuclear ($\text{Hal}$) | `perinuclear_halo(i0, idx, ...)` | $OD_{\text{anel}} / OD_{\text{cito\_perif}}$ | Halo claro (coilocitose) produz $\text{Hal} < 1{,}0$. Ver [§5.4](#54-aprofundamento-halo-perinuclear-d7-e-recorte-por-bounding-box). |
| **$D_8$** | Proxy de massa óptica ($IOD_p$) | `optical_mass_proxy(i0, idx)` | $A_n \times OD_n$ | Unidades: $\text{OD}\cdot\mu\text{m}^2$ (ou $\text{OD}\cdot\text{px}^2$). Não estequiométrico. |
| **$D_9$** | Graus fuzzy ($\mu_k$) | *Fora de `extract.py`* | — | Responsabilidade da camada simbólica/regras downstream (`motor_xai`). |
| **$D_{10}$** | Irregularidade do contorno celular ($I_{\text{cel}}$) | `cell_irregularity()` | $1 - S_c$ | Valor puro; usar somente quando `high_conf == True`. |

**Limiares padrão de maturidade funcional (`Cel.MATURITY_THRESHOLDS` — $D_6$):**

| Classe de maturidade | Condição com `mpp != 0` | Condição fallback (`mpp == 0`) |
|---|---|---|
| `superficial` | $N/C \le 0{,}03$ e $A_c \ge 1.200\ \mu\text{m}^2$ | $N/C \le 0{,}03$ |
| `intermediaria` | $N/C \le 0{,}08$ e $A_c \ge 600\ \mu\text{m}^2$ | $N/C \le 0{,}08$ |
| `parabasal` | $N/C \le 0{,}25$ e $A_c \ge 200\ \mu\text{m}^2$ | $N/C \le 0{,}25$ |
| `basal` | Caso contrário | Caso contrário |
| `indefinido` | Sem citoplasma ou $N/C = \text{NaN}$ | Sem citoplasma ou $N/C = \text{NaN}$ |

### 5.3 Aprofundamento: Entropia da Cromatina (M4)

`Cel.chromatin_entropy` oferece dois estimadores em bits ($\log_2$) sobre os pixels internos da máscara nuclear, sempre com `levels=32` faixas fixas (sem renormalizar `min..max` por núcleo, para que núcleos uniformemente escuros mantenham entropia baixa e valores sejam comparáveis entre células):

- **Modo legado (`i0=None`):** quantização fixa na escala global `0–255` (`clip(I * levels / 256.0, 0, levels - 1)`).
- **Modo invariante à exposição (`i0 > 0`, ativado automaticamente em `collect()` e `to_json()` quando `calibration` é fornecida):** quantização da **transmitância normalizada** $T = I / I_0 \in [0, 1)$ em `levels` faixas (`clip((I / i0) * levels, 0, levels - 1)`), eliminando a deriva causada por variações de ganho/exposição do microscópio (mesmo parâmetro propagado por `chromatin_relative_heterogeneity(..., i0=...)`).

| Aspecto | `method="histogram"` (padrão) | `method="glcm"` (opt-in) |
|---|---|---|
| Distribuição | $P(i)$ do histograma de intensidades dos pixels da máscara | $P(i, j)$ da matriz de co-ocorrência (`graycomatrix`, distância `1`, ângulos `0°, 45°, 90°, 135°`, simétrica) |
| O que captura | Variedade de tons (distribuição de 1ª ordem) | Textura espacial (grumos vs. cromatina difusa — 2ª ordem) |
| Máximo teórico (`levels=32`) | $\log_2 32 = 5{,}0$ bits | $2 \log_2 32 = 10{,}0$ bits |
| Isolamento do fundo | Apenas `q[mask]` entra em `np.bincount` | Pixels fora da máscara recebem nível sentinela `levels` (= 32); apenas a submatriz `[:levels, :levels]` é somada, descartando todos os pares envolvendo fundo |
| Área mínima padrão (`MIN_AREA_ENTROPY`) | `100` px | `200` px (matriz $32 \times 32$ fica esparsa em núcleos pequenos) |

**Política de área mínima e `force=True`:**
- O limite `min_area` é sempre em **pixels** (independente de `mpp`), pois representa tamanho amostral mínimo.
- Quando `area < min_area` e `force=False` (padrão), retorna `NaN` para não misturar estimativas enviesadas com válidas.
- Quando `area < min_area` e `force=True`, calcula a entropia **pura** e retorna a tupla `(entropia, area / min_area)`. A confiança amostral é uma heurística linear em $[0, 1)$, nunca multiplicada ao valor. (No `to_json()`, `force=True` é usado para garantir preenchimento do campo numérico no contrato, descartando a confiança amostral.)

### 5.4 Aprofundamento: Halo Perinuclear (D7) e Recorte por Bounding Box

Para quantificar a cavitação clara ao redor do núcleo (coilocitose):
1. Converte o raio físico para pixels: `radius_px = max(1, round(radius_um / mpp))` (com padrão `radius_um = 3.0 µm`, resultando em `13 px` no CRIC a `mpp = 0.228`; ou fallback `5 px` se `mpp == 0`).
2. Constrói a máscara dilatada `dilated = dilation(nuc_mask, disk(radius_px))` e particiona o citoplasma em duas regiões disjuntas:
   - **Anel perinuclear:** $\text{ring} = (\text{dilated} \setminus \text{nuc\_mask}) \cap \text{cell\_mask}$
   - **Citoplasma periférico:** $\text{perif} = \text{cell\_mask} \setminus \text{dilated}$
3. Calcula a OD média pixel a pixel em cada região (intensidade recortada em $\ge 1{,}0$) e devolve $\text{Hal} = OD_{\text{anel}} / OD_{\text{perif}}$. Se qualquer uma das regiões for vazia ou $OD_{\text{perif}} \le 0$, retorna `NaN`.

**Otimização implementada (recorte por *bounding box*):**
A versão original aplicava `skimage.morphology.dilation` sobre a imagem inteira ($1020 \times 1376 \approx 1{,}4\text{ M}$ pixels) para cada núcleo, consumindo **76% do tempo total** de `Patch.to_json()`. Como nenhum pixel além de `radius_px` fora da *bounding box* do citoplasma pode afetar `ring_mask` ou `perif_mask`, `perinuclear_halo` recorta `nuc_mask`, `cell_mask` e `self.intensity` exatamente para a *bounding box* da célula expandida por `radius_px`. O resultado é **bit a bit idêntico**, com ganho de **2,9× a 6×** em tempo de execução.

---

## 6. Etapa 4 — Confiança de Segmentação e Flags de Qualidade

Em segmentações reais sem escore calibrado por instância, o módulo separa explicitamente dois conceitos complementares:

| Conceito | Granularidade | Origem | Função |
|---|---|---|---|
| **Confiança do patch** (`confidence`) | 1 valor para o patch inteiro | Passado no construtor de `Patch` (`float` em $[0, 1]$ ou `callable(patch) -> float`) | Avaliar/descartar o patch como um todo ($P_{10}$) |
| **Flags de qualidade** (`quality_checks`) | Por citoplasma | Heurísticas geométricas derivadas dos próprios polígonos | Sinalizar células individuais suspeitas dentro de um patch bom |

### Como os 3 flags geométricos são calculados (`Patch._quality_flags`)
1. **`border`** (padrão `5` px): menor distância em pixels dos vértices do citoplasma às quatro bordas da imagem (`min(x_min, y_min, W - x_max, H - y_max) <= thr`). Identifica células cortadas pela borda do campo.
2. **`overlap`** (padrão `0.2`): maior fração da área rasterizada do citoplasma compartilhada com qualquer outro citoplasma do patch (`>= thr`). Para eficiência, `Patch._overlap_fractions` rasteriza cada polígono apenas em sua própria *bounding box* (`_local_mask`) e só computa interseção de pixels quando as caixas se interceptam.
3. **`assignment`** (padrão `0.7`): pior fração de vértices dentro do citoplasma entre todos os núcleos atribuídos àquela célula (`< thr`; `1.0` se a célula não tem núcleos). Sinaliza atribuição ambígua em aglomerados.

### Regra de combinação (`high_conf`)
```text
high_conf = (confidence >= Cel.CONFIDENCE_THRESHOLD) AND (nenhum flag disparado)
```
- Os valores medidos (`area`, `solidity`, `nc`, `irregularity`, `halo`) permanecem **puros**.
- Não há "decaimento artificial" por profundidade de fórmula: um derivado só é penalizado pela qualidade da sua fonte.
- Em `nuc_rows`, cada núcleo herda `confidence`, `flags` e `high_conf` do citoplasma dono (núcleos órfãos não possuem citoplasma, logo têm `flags = []` e dependem apenas de `confidence >= CONFIDENCE_THRESHOLD`).

---

## 7. Etapa 5 — Referência Intra-Patch (P2) e Agregação Espacial (P1–P10)

### 7.1 Régua intra-patch (`Patch.estimate_reference` — P2)
Seleciona apenas núcleos que satisfazem **simultaneamente** quatro critérios:
1. pertencem a um citoplasma (`cell != '-'`);
2. pertencem a uma célula confiável (`high_conf == True`);
3. têm maturidade em `Patch.REFERENCE_MATURITY` (`("intermediaria", "superficial")`);
4. pertencem a uma célula **mononucleada** (`n_nuc == 1`).

Para cada grandeza (`area`, `od`, `entropy`), se houver pelo menos `min_cells = 3` valores finitos no pool, calcula-se a **mediana** (`source = "patch"`). Caso contrário:
- `a_ref` recorre ao fallback físico `Patch.FALLBACK_A_REF_UM2 = 35.0` $\mu\text{m}^2$ quando `mpp != 0` (`source = "fallback"`), ou permanece `None` se `mpp == 0` (`source = "none"`).
- `od_ref` e `e_ref` não possuem constante universal segura entre scanners/colorações e permanecem `None` (`source = "none"`).

### 7.2 Parâmetros agregados de patch (`Patch.patch_metrics`)

| Código | Nome | Implementação em `extract.py` | Notas |
|---|---|---|---|
| **$P_1$** | Densidade celular | $N_{\text{cel}} / A_{\text{patch}}$ em $\text{células}/\text{mm}^2$, com $A_{\text{patch}} = \frac{W \cdot H \cdot \text{mpp}^2}{10^6}$ | `NaN` quando `mpp == 0`. |
| **$P_2$** | Referência intra-patch | Retorno completo de `estimate_reference()` | Base para normalizar $D_1$, $D_3$, $D_5$. |
| **$P_3$** | Anisonucleose | $CV(A_n) = \sigma / \mu$ e razão interdecil $P_{90}(A_n) / P_{10}(A_n)$ sobre todos os núcleos do patch | Mede variação de tamanho nuclear no campo. |
| *($P_4$)* | *Fração sinalizada* | *Não calculado em `extract.py`* | Depende dos predicados fuzzy ($D_9$), pertencentes ao motor downstream. |
| **$P_5$** | Aglomeração espacial | `DBSCAN` nos centroides nucleares (`eps = 30 µm / mpp` ou `60 px` sem `mpp`; `min_samples = 2`) | Retorna `n_clusters`, `largest_cluster`, `clustered_fraction` e `clusters` (`K1`, `K2`…). Rótulo `-1` = núcleo isolado. |
| **$P_6$** | Sobreposição nuclear | Acumula mapa inteiro `count[y, x]` somando todas as máscaras nucleares; interseções par a par $= \sum \frac{c(c-1)}{2}$ dividido por $\sum A_n$ | Complexidade linear $O(N \cdot H \cdot W)$ em vez de $O(N^2)$ pares. |
| **$P_7$** | Grupos hipercromáticos aglomerados (HCG) | Clusters de $P_5$ com $n \ge 3$ núcleos e mediana de $H_{\text{rel}} \ge 1{,}30$ | Registra `n`, `nuc_ids`, `median_h_rel`, `median_nc` e `cv_area` de cada grupo. |
| **$P_8$** | Arquitetura glandular | Coerência de orientação $R = \left|\frac{1}{N}\sum e^{i 2\theta_k}\right|$ (`props.orientation`) e razão de aspecto $\sqrt{\lambda_2 / \lambda_1}$ da matriz de covariância dos centroides do maior cluster ($\ge 3$ núcleos) | Indicador geométrico inicial de orientação/alongamento de agrupamentos. |
| **$P_9$** | Fundo sujo / diátese | Fração de pixels **fora de todas as máscaras** (citoplasmas e núcleos) com $OD \ge \text{thr}_{OD}$ **e** desvio-padrão local em janela $7 \times 7 \ge \text{thr}_{\text{tex}}$ (via `scipy.ndimage.uniform_filter`). Sem calibração: `thr_od = 0.12`, `thr_tex = 6.0`. Com `calibration`: usa intensidade corrigida escalada por `255 / I0`, com pisos adaptativos `max(0.12, 2.5 * bg_od_p95)` e `max(6.0, 2.5 * noise_scaled)` | `NaN` sem `i0` ou sem pixels de fundo. |
| **$P_{10}$** | Qualidade composta | Média aritmética em $[0, 1]$ de: $(1 - f_{\text{clump}})$, $(1 - f_{\text{low\_solidity}})$, `confidence` e `min(1, var(Laplaciano) / sharp_ref)` | Sem calibração: Laplaciano na média RGB com `sharp_ref = 50.0`. Com `calibration`: usa intensidade corrigida escalada por `255 / I0` e `sharp_ref` ajustado em `mpp` (`50.0 * clip((mpp/0.25)^2, 0.25, 2.0)`). |

---

## 8. Etapa 6 — Serialização para o Contrato `SlideInputData` (`to_json`)

`Patch.to_json()` e `patches_to_json()` traduzem os objetos internos para o schema esperado por consumidores downstream (`../engine_pipeline/`), validável localmente sem dependências externas por `validate_slide_input_payload()`. É importante conhecer **as transformações específicas que ocorrem nessa fronteira** (e que diferem levemente dos valores crus de `collect()`):

1. **Fallback secundário de referência:** se `estimate_reference()` devolver `None` para `a_ref`, `od_ref` ou `e_ref` (ex.: patch sem células maduras normais e `mpp == 0`, ou sem `od_ref`/`e_ref`), `to_json()` recorre à **mediana global de todos os núcleos do patch** para preencher `ratio_area_normalized`, `ratio_od_normalized` e `ratio_entropy_normalized`. Quando `calibration` é fornecida, usa-se a régua WSI calibrada (evitando o colapso de $H_{\text{rel}} \to 1{,}0$ em patches puramente lesionais).
2. **Citoplasmas sem núcleos são omitidos:** citoplasmas com `num_nucleos() == 0` aparecem em `collect()`, mas não geram `CellInstance` em `to_json()`.
3. **Agregação em células multinucleadas ($k \ge 2$) e emissão de `cv_od` (`P1.5`):** cada citoplasma nucleado gera **1 único `CellInstance`**, usando a **média** das áreas nucleares (`an = mean(nuc_areas)`), de forma que `(area_nuclear * num_nuclei) / area_cell == nc_ratio` continue consistente; solidez, OD, `cv_od` (média dos `cv_od` finitos dos núcleos, ou `None`), entropia, circularidade, razão de eixos e halo também são agregados pela média.
4. **Saneamento de limites numéricos:**
   - `nc_ratio` é truncado para `[0.0, 1.0]` (protegendo contra anotações inconsistentes de datasets onde um núcleo excede a área do citoplasma).
   - `area_cell` é garantido como `max(area_nuclear, cel.area())` e `area_cytoplasmic = max(0.0, area_cell - sum(nuc_areas))`.
   - `chromatin_entropy` é calculada com `force=True` (e `i0=float(i0)` quando calibrado), recorrendo a `2.5` apenas se ainda resultar não finita ou negativa.
   - `cellular_maturity` converte `"intermediaria"` para `"intermediária"` (com acento).
5. **Critério de `is_reference_candidate` e `cell_type_annotation`:**
   - **Modo calibrado (`calibration is not None`):** delega a `calibration.is_calibrated_reference_cell(...)` (respeitando `exclude_halo` se habilitado em `calibrator_config`), marcando `cell_type_annotation = "intermediate_squamous"` quando `True`. Células parabasais benignas (`mpp > 0`, `high_conf`, `k == 1`, `solidity >= 0.90`, `0.08 < nc <= 0.25`, `an <= 1.45 * a_ref`) recebem `cell_type_annotation = "parabasal"`.
   - **Modo legado (`calibration is None`):** `is_reference_candidate = True` (e `"intermediate_squamous"`) quando a célula é `high_conf`, mononucleada (`k == 1`), sem halo (`not has_halo`), com solidez nuclear `>= 0.92`, **e** atende a `(maturidade in ('intermediaria', 'superficial') e nc <= 0.25)` ou `(mpp != 0, area_cell >= 200 µm², nc <= 0.22 e 15 <= area_nuclear <= 65 µm²)`.
6. **Núcleos órfãos (`ORPHAN_N<k>`):** exportados como `CellInstance` com `cv_od` do núcleo (se finito, senão `None`), `area_cell`, `area_cytoplasmic`, `nc_ratio`, `eccentricity_cell` e `perinuclear_halo_ratio` iguais a `None`, `cellular_maturity = "indefinido"`, e valores neutros de preenchimento para `solidity_cell = 0.95` e `irregularity_contour_cell = 0.05`.
7. **Clusters (`ClusterInstance`) e critério direcional de `has_palisading` (`P0.3`):** gerados a partir de cada cluster de $P_5$ ($n \ge 2$). Alguns indicadores citomorfológicos ainda não extraídos por `extract.py` são serializados explicitamente como `False` (`has_feathering`, `has_rosettes`, `has_mitoses`, `has_apoptotic_bodies`). Já `has_palisading` exige simultaneamente **três condições**: `len(idx) >= 3` núcleos no cluster, mediana da razão de eixos `nuclear_elongation_ratio >= 1.50` **e** coerência de orientação dos núcleos do cluster $R = \left|\frac{1}{N}\sum e^{i 2\theta_k}\right| \ge 0{,}65$ (calculada sobre `all_props[i].orientation` finitos; se houver menos de 3 orientações finitas, $R = 0{,}0$), evitando falsos positivos em agrupamentos com núcleos alongados porém desalinhados. `loss_of_honeycomb` usa `is_hcg and overlap >= 0.30`.
8. **Handshake explícito de calibração WSI (`P0.2`):** somente quando `calibration is not None` (via `Patch.to_json(calibration=...)` ou `patches_to_json(..., calibrate=True)`), o payload raiz recebe `microns_per_pixel` (se `mpp > 0`) e os metadados de `_build_calibration_handshake_fields()`: `calibration_source="external_wsi"`, `measurement_unit` (`"um2"` ou `"px2"`), `rule_profile="upstream_calibrated"`, `reference_a_um2`, `reference_od`, `reference_entropy`, `reference_cells_count` e `calibration_qc_flags` (união sem duplicatas de `qc_flags` da lâmina e dos patches). Quando `calibration=None` / `calibrate=False`, nenhum desses campos é emitido, preservando retrocompatibilidade estrita.

---

## 9. Limitações Conhecidas e Pontos de Atenção

1. **Confiança única por patch:** `confidence` é compartilhado por todas as células do patch porque a origem de confiança por instância do segmentador automático ainda não está acoplada; a discriminação por célula hoje vem exclusivamente das heurísticas geométricas em `quality_checks`.
2. **Estimativa local de $I_0$:** `estimate_i0(percentile=99)` é uma heurística útil quando não há calibração de lâmina, mas pode subestimar $I_0$ em patches densos sem fundo branco limpo ou superestimá-lo em 254–255 quando há saturação/reflexo especular. Para lâminas com múltiplos campos (WSI), utilize o módulo opcional [`calibration.py`](../calibration.py) (`SlideCalibrator`), que isola pixels de vidro limpo e estima $I_0$ de forma hierárquica (*Empirical Bayes*), além de calibrar a célula média de referência na lâmina inteira (ver [Relatório de Calibração WSI](relatorios/calibracao-wsi.md)).
3. **Fallback de $A_{\text{ref}} = 35\ \mu\text{m}^2$ no modo por patch:** em campos isolados sem células normais suficientes (326 das 400 imagens do CRIC), `estimate_reference()` sem `calibration` recorre a `FALLBACK_A_REF_UM2 = 35.0` (e `to_json()` recorre à mediana dos núcleos do patch). Com `SlideCalibration`, a régua é estimada estritamente sobre intermediárias normais da WSI com rejeição de *outliers* por log-MAD e encolhimento *Empirical Bayes* para `LabPrior`.
4. **Limitações empíricas de alguns descritores no CRIC:** com polígonos manuais suavizados do CRIC, `perinuclear_halo` não discrimina LSIL de Normal isoladamente e `nuc_irregularity` tem efeito fraco para HSIL (sendo útil sobretudo para Carcinoma Invasivo). Com segmentação automática (ex.: Cellpose), os descritores de contorno e a distribuição de áreas precisarão ser reavaliados.
5. **Convenção de área celular:** `Cel.area()` assume que o polígono de classe `0` representa a célula inteira (incluindo o núcleo). Caso um segmentador produza anéis citoplasmáticos com o núcleo subtraído, a fórmula de $N/C$ precisaria somar área nuclear ao denominador.
6. **Campos arquiteturais/mitóticos em clusters:** `has_feathering`, `has_rosettes`, `has_mitoses` e `has_apoptotic_bodies` no JSON são placeholders (`False`) reservados para extratores especializados futuros.
