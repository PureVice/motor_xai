"""
Motor de Regras Diferenciável (Fuzzy / PyTorch) para o Sistema Bethesda (TBS 2014).

Módulo paralelo a `engine/rules_engine.py` que preserva 100% da retrocompatibilidade do
`BethesdaDeterministicRuleEngine` (nenhum arquivo determinístico ou teste existente é alterado).

Implementa os componentes da arquitetura neurossimbólica diferenciável:
  1. Pesos treináveis (`torch.nn.Parameter`):
     - Ponderação de importância dos atributos/predicados morfométricos via hedges de potência
       `w = 2 * sigmoid(attr_importance_logits) in (0, 2)` (inicializados em `w = 1.0`, preservando
       exatamente `0 -> 0`, `1 -> 1` e a dualidade de De Morgan sem vazamento de falsos-positivos).
     - Limiares contínuos opcionais `t` (`thresholds`, inicializados a partir de `thresholds.yaml`
       ou de priores normativos puros sem tocar nos dados de avaliação).
     - Temperaturas/escalas suaves opcionais `T` (`raw_temperatures`, estritamente positivas via `softplus`).
     - Matriz treinável interpretável regra -> classe (`rule_class_weights` com diagonal positiva
       dominante e `class_bias`).
  2. Versão diferenciável completa das regras Bethesda (Estágio 2A celular, Estágio 3 Regra R5
     contextual intra-lâmina e Estágio 4 agregação R1–R3 em nível de lâmina):
     - Predicados contínuos: `sigmoid((a - t) / T)`.
     - E lógico (t-norma produto algébrico): `A * B` (e `weighted_fuzzy_and` via `A^w`).
     - OU lógico (t-conorma soma probabilística): `A + B - A * B` (e `weighted_fuzzy_or` via `1 - (1 - A)^w`).
     - NÃO lógico (negação padrão): `1 - A`.
     - Saída final contínua: vetor de logits e probabilidades para as 6 classes canônicas Bethesda
       (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`), compatível com `CrossEntropyLoss`,
       perda ordinal diferenciável (alinhada ao QWK) e `BCEWithLogitsLoss` (multirrótulo R3).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import AdequacyStatus, CellInstance, SlideInputData

# ==============================================================================
# CONSTANTES DE DOMÍNIO E ESQUEMA DE ATRIBUTOS MORFOMÉTRICOS
# ==============================================================================

CANONICAL_BETHESDA_CLASSES: Tuple[str, ...] = (
    "NILM",
    "ASC-US",
    "LSIL",
    "ASC-H",
    "HSIL",
    "CEC",
)

CLASS_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_BETHESDA_CLASSES)}
INDEX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CANONICAL_BETHESDA_CLASSES)}

CELL_FEATURE_NAMES: Tuple[str, ...] = (
    "ratio_area_normalized",       # 0: D1 - A_rel = An / A_ref
    "nc_ratio",                    # 1: D2 - Razão N/C
    "ratio_od_normalized",         # 2: D3 - H_rel = ODn / OD_ref
    "irregularity_contour",        # 3: D4 - Ic = 1 - Sn
    "circularity",                 # 4: D4 - Circularidade nuclear C
    "aspect_ratio",                # 5: D4 - Razão de eixos nuclear/celular AR
    "irregularity_contour_cell",   # 6: D10 - Icel = 1 - Sc
    "rel_cell_area",               # 7: D6 - Ac / A_ref (maturidade citoplasmática)
    "ratio_entropy_normalized",    # 8: D5 - E_rel = En / E_ref
    "has_perinuclear_halo",        # 9: D7 - Coilocitose / halo perinuclear [0, 1]
    "is_multinucleated",           # 10: M6 - Bi/multinucleação (nn > 1) [0, 1]
    "has_macronucleolus",          # 11: Macronucléolo proeminente [0, 1]
    "is_pleomorphic",              # 12: Pleomorfismo bizarro (girino/fuso) [0, 1]
    "is_unequivocal_high_grade",   # 13: Alto grau inequívoco anotado [0, 1]
    "is_orphan_nucleus",           # 14: Núcleo órfão sem citoplasma [0, 1]
    "obscuration_percentage",      # 15: Percentual de obscurecimento da lâmina [0, 100]
    "slide_has_tumor_diathesis",   # 16: P9 - Diátese tumoral de fundo [0, 1]
    "has_artifact_or_uncertainty", # 17: Dessecamento / má preservação / incerteza [0, 1]
    "is_reparative",               # 18: Processo reparativo típico benigno [0, 1]
)

FEATURE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CELL_FEATURE_NAMES)}
NUM_CELL_FEATURES: int = len(CELL_FEATURE_NAMES)

PREDICATE_NAMES: Tuple[str, ...] = (
    "area_ascus",              # 0: A_rel >= t_area_ascus
    "area_lsil",               # 1: A_rel >= t_area_lsil
    "nc_ascus",                # 2: N/C >= t_nc_ascus
    "nc_high",                 # 3: N/C >= t_nc_high (entrada direta no eixo basal/alto grau)
    "nc_hsil_primary",         # 4: N/C >= t_nc_hsil_primary (confirmação primária HSIL)
    "nc_marked",               # 5: N/C >= t_nc_marked (N/C marcadamente elevada)
    "nc_small_cell",           # 6: N/C >= t_nc_small_cell (célula pequena imatura/metaplásica)
    "small_cell_area_max",     # 7: rel_cell_area <= t_small_cell_area_max
    "very_small_area_rel_min", # 8: A_rel >= t_very_small_area_rel_min (evita FP em célula normal pequena)
    "mature_cyto_area",        # 9: rel_cell_area >= t_mature_cyto_area
    "hyper_ascus",             # 10: H_rel >= t_od_ascus
    "hyper_lsil",              # 11: H_rel >= t_od_lsil
    "hyper_lsil_strong",       # 12: H_rel >= t_od_lsil_strong
    "hyper_hsil_primary",      # 13: H_rel >= t_od_hsil_primary
    "hyper_hsil_strong",       # 14: H_rel >= t_od_hsil_strong
    "irreg_lsil",              # 15: Ic >= t_ic_lsil (irregularidade nuclear leve/moderada)
    "irreg_hsil",              # 16: Ic >= t_ic_hsil (irregularidade nuclear acentuada HSIL/CEC)
    "irreg_cell_cec",          # 17: Icel >= t_icel_cec (irregularidade citoplasmática em girino)
    "aspect_cec",              # 18: AR >= t_aspect_cec (alongamento em fibra/fuso)
    "low_circ_cec",            # 19: circularity <= t_circ_cec (baixa circularidade bizarra)
    "obscuration_cec",         # 20: obscuration_pct >= t_obsc_cec
    "entropy_lsil",            # 21: E_rel >= t_entropy_lsil
    "basaloid_nc_min",         # 22: N/C >= t_basaloid_nc_min (CEC basaloide/bizarro)
    "basaloid_area_max",       # 23: A_rel <= t_basaloid_area_max (núcleo compacto escuro basaloide)
)

PREDICATE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(PREDICATE_NAMES)}

ATTRIBUTE_GATE_NAMES: Tuple[str, ...] = PREDICATE_NAMES + (
    "halo_indicator",
    "multinuc_indicator",
    "macronuc_indicator",
    "pleomorphic_indicator",
    "unequivocal_indicator",
    "orphan_indicator",
    "diathesis_indicator",
    "artifact_indicator",
    "reparative_indicator",
)

GATE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(ATTRIBUTE_GATE_NAMES)}


def normalize_bethesda_label(label: str) -> str:
    """Normaliza sinônimos e subcategorias celulares/lâmina para uma das 6 classes canônicas Bethesda."""
    raw = str(label or "").strip()
    upper = raw.upper()
    if upper in ("NILM", "NORMAL") or "NEGATIVE FOR INTRAEPITHELIAL" in upper:
        return "NILM"
    if upper in ("ASC-US", "ASC_US", "ASCUS"):
        return "ASC-US"
    if upper == "LSIL":
        return "LSIL"
    if upper in ("ASC-H", "ASC_H", "ASCH", "CANDIDATA_ASC_H"):
        return "ASC-H"
    if upper in ("HSIL", "CANDIDATA_ALTO_GRAU") or raw == "HSIL com características suspeitas de invasão":
        return "HSIL"
    if upper in ("CEC", "SCC", "CARCINOMA", "INVASIVE CARCINOMA") or "CARCINOMA EPIDERMOIDE" in upper:
        return "CEC"
    if upper == "AIS" or upper.startswith("ADENOCARCINOMA") or upper.startswith("OUTRAS NEOPLASIAS"):
        return "CEC"
    if "AGC FAVORECENDO" in upper:
        return "HSIL"
    if upper.startswith("AGC"):
        return "ASC-H"
    raise ValueError(f"Rótulo Bethesda desconhecido para mapeamento nas 6 classes canônicas: '{label}'")


def encode_bethesda_class_index(label: str) -> int:
    """Converte um rótulo Bethesda em seu índice ordinal canônico (0=NILM .. 5=CEC)."""
    return CLASS_TO_INDEX[normalize_bethesda_label(label)]


def encode_multilabel_bethesda(categories: Sequence[str]) -> List[float]:
    """
    Codifica uma lista de categorias Bethesda em vetor multirrótulo [0.0, 1.0]^6
    compatível com `nn.BCEWithLogitsLoss` (suporta coexistência R3 `LSIL + ASC-H`).
    """
    vec = [0.0] * len(CANONICAL_BETHESDA_CLASSES)
    if not categories:
        vec[CLASS_TO_INDEX["NILM"]] = 1.0
        return vec
    for cat in categories:
        norm = normalize_bethesda_label(cat)
        vec[CLASS_TO_INDEX[norm]] = 1.0
    if any(vec[1:]):
        vec[0] = 0.0
    return vec


# ==============================================================================
# OPERADORES FUZZY CONTÍNUOS E DIFERENCIÁVEIS EM TENSORES PYTORCH
# ==============================================================================

def fuzzy_sigmoid(a: torch.Tensor, t: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """
    Predicado fuzzy contínuo para `a >= t`:
        mu(a; t, T) = sigmoid((a - t) / T)
    """
    safe_temp = torch.clamp(temperature, min=1e-4)
    return torch.sigmoid((a - t) / safe_temp)


def fuzzy_not(a: torch.Tensor) -> torch.Tensor:
    """Negação fuzzy padrão: `NOT(A) = 1 - A`."""
    return 1.0 - a


def fuzzy_lt(a: torch.Tensor, t: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """
    Predicado fuzzy contínuo para `a <= t` via negação de `fuzzy_sigmoid`:
        mu_lt(a; t, T) = 1 - sigmoid((a - t) / T)
    """
    return fuzzy_not(fuzzy_sigmoid(a, t, temperature))


def fuzzy_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Conjunção fuzzy (t-norma produto algébrico): `AND(A, B) = A * B`."""
    return a * b


def fuzzy_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Disjunção fuzzy (t-conorma soma algébrica/probabilística): `OR(A, B) = A + B - A * B`."""
    return a + b - (a * b)


def fuzzy_and_many(terms: Sequence[torch.Tensor]) -> torch.Tensor:
    """Encadeia `A * B` sobre uma sequência de tensores em `[0, 1]`."""
    if not terms:
        raise ValueError("fuzzy_and_many requer ao menos um tensor.")
    acc = terms[0]
    for term in terms[1:]:
        acc = fuzzy_and(acc, term)
    return acc


def fuzzy_or_many(terms: Sequence[torch.Tensor]) -> torch.Tensor:
    """Encadeia `A + B - A * B` sobre uma sequência de tensores em `[0, 1]`."""
    if not terms:
        raise ValueError("fuzzy_or_many requer ao menos um tensor.")
    acc = terms[0]
    for term in terms[1:]:
        acc = fuzzy_or(acc, term)
    return acc


def weighted_fuzzy_and(
    terms: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Conjunção fuzzy ponderada diferenciável via hedges de potência (`A_i ^ w_i` com `w_i >= 0`):
        A_tilde_i = 0                             se A_i <= eps e w_i > 0
                  = exp(w_i * log(clamp(A_i)))    caso contrário (inclui w_i = 0 -> 1)
        AND_w = prod_i A_tilde_i  (via `A * B`)
    Propriedades matemáticas:
      - Se w_i = 1 -> A_tilde_i = A_i (reduz exatamente a `A * B`).
      - Se w_i = 0 -> A_tilde_i = 1 (elemento neutro da conjunção).
      - Se A_i ~ 0 e w_i > 0 -> A_tilde_i = 0 (predicados falsos permanecem falsos, sem vazar eps^w).
      - Se w_i > 1 -> enfatiza atributos críticos; se 0 < w_i < 1 -> atenua atributos ruidosos.
    """
    if len(terms) != len(weights):
        raise ValueError("terms e weights devem ter o mesmo comprimento.")
    gated: List[torch.Tensor] = []
    for term, w in zip(terms, weights):
        w_pos = torch.clamp(w, min=0.0)
        raw = torch.exp(w_pos * torch.log(torch.clamp(term, min=eps, max=1.0)))
        gated.append(torch.where((term <= eps) & (w_pos > 0.0), torch.zeros_like(raw), raw))
    return fuzzy_and_many(gated)


def weighted_fuzzy_or(
    terms: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Disjunção fuzzy ponderada diferenciável dual de De Morgan (`1 - (1 - A_i) ^ w_i`):
        A_hat_i = 1                                  se (1 - A_i) <= eps e w_i > 0
                = 1 - exp(w_i * log(clamp(1 - A_i))) caso contrário (inclui w_i = 0 -> 0)
        OR_w = OR_many(A_hat_i)  (via `A + B - A * B`)
    Propriedades matemáticas:
      - Se w_i = 1 -> A_hat_i = A_i (reduz exatamente a `A + B - A * B`).
      - Se w_i = 0 -> A_hat_i = 0 (elemento neutro da disjunção).
      - Se A_i = 0 -> A_hat_i = 0 exato para qualquer w_i.
      - Se A_i = 1 e w_i > 0 -> A_hat_i = 1 exato (sem vazar 1 - eps^w).
      - Dualidade exata de De Morgan: `1 - weighted_fuzzy_or(A, w) == weighted_fuzzy_and(1 - A, w)`.
    """
    if len(terms) != len(weights):
        raise ValueError("terms e weights devem ter o mesmo comprimento.")
    gated: List[torch.Tensor] = []
    for term, w in zip(terms, weights):
        w_pos = torch.clamp(w, min=0.0)
        comp = 1.0 - term
        raw = 1.0 - torch.exp(w_pos * torch.log(torch.clamp(comp, min=eps, max=1.0)))
        gated.append(torch.where((comp <= eps) & (w_pos > 0.0), torch.ones_like(raw), raw))
    return fuzzy_or_many(gated)


def _inverse_softplus(y: float, min_val: float = 1e-3) -> float:
    """Inversa numérica de `softplus(x) + min_val = y` para inicialização exata de temperaturas."""
    target = max(float(y) - min_val, 1e-4)
    if target > 20.0:
        return target
    return math.log(math.expm1(target))


# ==============================================================================
# CONVERSÃO DE DADOS (SlideInputData / CellInstance / Dict) PARA TENSORES
# ==============================================================================

def cell_to_feature_vector(
    cell: CellInstance,
    a_ref: float = 35.0,
    area_to_um2: float = 1.0,
    obscuration_percentage: float = 0.0,
    slide_has_tumor_diathesis: bool = False,
    slide_has_drying_artifact: bool = False,
) -> List[float]:
    """
    Extrai o vetor numérico ordenado (`CELL_FEATURE_NAMES`, 19 atributos) de uma `CellInstance`
    já calibrada (ou com razões normalizadas preenchidas).

    Nota sobre `rel_cell_area` (`Ac / A_ref`):
      Conforme o Sistema Bethesda (Material_Regras_Bethesda-1.pdf, Seção 6.1 e Apêndice A.5),
      a área celular relativa é expressa como múltiplo da referência nuclear intra-lâmina `a_ref`
      (mesmo critério do caminho padrão Bethesda e do `external_wsi_calibration`). No caminho
      legado CRIC em pixels do motor determinístico (`rules_engine.py`, `is_ext_calib=False`),
      `rel_ac` usa a âncora fixa de coorte (`750 px²`); a divergência é intencional para preservar
      invariância intra-lâmina na pilha diferenciável.
    """
    safe_a_ref = max(float(a_ref), 1.0)
    an_scaled = float(cell.area_nuclear) * float(area_to_um2)
    ratio_area = (
        float(cell.ratio_area_normalized)
        if cell.ratio_area_normalized is not None
        else (an_scaled / safe_a_ref)
    )

    is_orphan = (
        cell.area_cell is None
        and cell.area_cytoplasmic is None
        and (cell.nc_ratio is None or "_ORPHAN_N" in str(cell.instance_id))
    )

    if cell.nc_ratio is not None:
        nc = float(cell.nc_ratio)
    elif is_orphan:
        nc = 0.0
    else:
        ac_raw = cell.area_cell or (cell.area_nuclear + (cell.area_cytoplasmic or 0.0))
        nc = float(cell.area_nuclear) / float(ac_raw) if ac_raw and ac_raw > 0 else 0.10

    ratio_od = float(cell.ratio_od_normalized) if cell.ratio_od_normalized is not None else 1.0
    ic = (
        float(cell.irregularity_contour)
        if cell.irregularity_contour is not None
        else max(0.0, 1.0 - float(cell.solidity))
    )
    circ = float(cell.circularity) if cell.circularity is not None else 0.90
    ar = float(cell.aspect_ratio) if cell.aspect_ratio is not None else 1.0
    ic_cell = (
        float(cell.irregularity_contour_cell)
        if cell.irregularity_contour_cell is not None
        else max(0.0, 1.0 - float(cell.solidity_cell if cell.solidity_cell is not None else 0.95))
    )

    if cell.area_cell is not None and cell.area_cell > 0:
        rel_cell_area = (float(cell.area_cell) * float(area_to_um2)) / safe_a_ref
    elif cell.area_cytoplasmic is not None and cell.area_cytoplasmic > 0:
        rel_cell_area = ((float(cell.area_nuclear) + float(cell.area_cytoplasmic)) * float(area_to_um2)) / safe_a_ref
    else:
        mat = str(cell.cellular_maturity or "").strip().lower()
        if mat in ("basal", "parabasal", "basal/parabasal"):
            rel_cell_area = 4.0
        elif mat == "superficial":
            rel_cell_area = 13.0
        elif is_orphan:
            rel_cell_area = 0.0
        else:
            rel_cell_area = 10.0

    ratio_ent = float(cell.ratio_entropy_normalized) if cell.ratio_entropy_normalized is not None else 1.0
    has_halo = 1.0 if cell.has_perinuclear_halo else 0.0
    is_multinuc = 1.0 if (cell.num_nuclei > 1 or cell.is_binucleated) else 0.0
    has_macronuc = 1.0 if cell.has_macronucleolus else 0.0
    is_pleo = 1.0 if cell.is_pleomorphic else 0.0
    is_unequiv = 1.0 if cell.is_unequivocal_high_grade else 0.0

    unc_val = cell.classifier_uncertainty
    if isinstance(unc_val, bool):
        unc_score = 1.0 if unc_val else 0.0
    elif isinstance(unc_val, (int, float)):
        unc_score = 1.0 if float(unc_val) > 0.30 else 0.0
    else:
        unc_score = 0.0

    cid_str = str(cell.instance_id)
    pid_str = str(cell.patch_id)
    is_upstream_id = cid_str.startswith(f"{pid_str}_C") or "_ORPHAN_N" in cid_str
    has_drying = (
        bool(cell.has_drying_artifact)
        or bool(slide_has_drying_artifact)
        or (bool(cell.is_poorly_preserved) and not is_upstream_id)
    )
    has_artifact_or_unc = 1.0 if (
        has_drying
        or unc_score > 0.5
        or bool(cell.is_abstained)
        or bool(cell.is_qualitatively_insufficient)
    ) else 0.0
    is_rep = 1.0 if cell.is_reparative else 0.0

    return [
        ratio_area,
        nc,
        ratio_od,
        ic,
        circ,
        ar,
        ic_cell,
        rel_cell_area,
        ratio_ent,
        has_halo,
        is_multinuc,
        has_macronuc,
        is_pleo,
        is_unequiv,
        1.0 if is_orphan else 0.0,
        float(obscuration_percentage or 0.0),
        1.0 if slide_has_tumor_diathesis else 0.0,
        has_artifact_or_unc,
        is_rep,
    ]


def slide_to_cell_tensor(
    slide_input: Union[SlideInputData, Dict[str, Any]],
    deterministic_calibrator: Optional[BethesdaDeterministicRuleEngine] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, List[str]]:
    """
    Executa a calibração intra-lâmina (Estágio 1 em cópia isolada, sem mutar a entrada)
    e converte todas as células de um `SlideInputData` em um tensor `(N_cells, 19)`.

    Retorna:
        (features_tensor, cell_instance_ids)
    """
    if isinstance(slide_input, dict):
        if hasattr(SlideInputData, "model_validate"):
            data = SlideInputData.model_validate(slide_input)
        else:
            data = SlideInputData.parse_obj(slide_input)
    else:
        if hasattr(slide_input, "model_copy"):
            data = slide_input.model_copy(deep=True)
        else:
            data = slide_input.copy(deep=True)

    calibrator = deterministic_calibrator or BethesdaDeterministicRuleEngine()
    active_th, is_rejected, _ = calibrator._stage_0_preanalytic_gate(data, [])
    if is_rejected or len(data.cells) == 0:
        empty = torch.zeros((0, NUM_CELL_FEATURES), dtype=dtype, device=device)
        return empty, []

    calib_summary = calibrator._stage_1_internal_calibration(data, active_th, [])
    scale_ctx = calibrator._resolve_scale_and_profile(data, active_th)
    a_ref = float(calib_summary.median_nuclear_area_um2)
    area_to_um2 = float(scale_ctx["area_to_um2"])
    slide_diathesis = bool(
        data.has_tumor_diathesis or any(cl.has_dirty_background_diathesis for cl in data.clusters)
    )

    rows: List[List[float]] = []
    ids: List[str] = []
    for cell in data.cells:
        rows.append(
            cell_to_feature_vector(
                cell=cell,
                a_ref=a_ref,
                area_to_um2=area_to_um2,
                obscuration_percentage=float(data.obscuration_percentage or 0.0),
                slide_has_tumor_diathesis=slide_diathesis,
                slide_has_drying_artifact=bool(data.has_drying_artifact),
            )
        )
        ids.append(cell.instance_id)

    tensor = torch.tensor(rows, dtype=dtype, device=device)
    return tensor, ids


# ==============================================================================
# MOTOR DE REGRAS DIFERENCIÁVEL PYTORCH (nn.Module)
# ==============================================================================

class BethesdaDifferentiableRuleEngine(nn.Module):
    """
    Versão diferenciável em PyTorch (`nn.Module`) do Motor de Regras Bethesda.

    Substitui os `if/else` discretos por predicados sigmoidais contínuos `sigmoid((a - t) / T)`
    e operadores lógicos fuzzy algébricos (`A * B`, `A + B - A * B`, `1 - A`) com ponderação
    de atributos via hedges de potência (`A^w` e `1 - (1 - A)^w`), mantendo total
    interpretabilidade clínica dos limiares `t`, temperaturas `T` e pesos `w`.
    """

    def __init__(
        self,
        config_source: Optional[Union[str, Path, Dict[str, Any]]] = None,
        profile: str = "standard_bethesda",
        train_attribute_weights: bool = True,
        train_thresholds: bool = True,
        train_temperatures: bool = True,
        train_rule_weights: bool = True,
        init_attr_logit: float = 0.0,
        init_logit_scale: float = 6.0,
        min_temperature: float = 1e-3,
        enforce_positive_diagonal_head: bool = True,
        diagonal_head_only: bool = False,
        slide_aggregation: str = "max",
        use_obscuration_cec: bool = True,
    ) -> None:
        """
        Args:
            config_source: Caminho para `thresholds.yaml` ou dicionário de configuração.
            profile:
                - `'standard_bethesda'` / `'normative_zero_shot'`: inicialização baseada nos referenciais
                  da literatura TBS 2014 (ex.: `2,5x`, `3,0x`, `N/C 0,50`, `10` células) combinados a
                  priores heurísticos operacionais iniciais para predicados contínuos sem número fechado
                  no TBS 2014 (sem otimização supervisionada nos folds de teste).
                - `'upstream_calibrated'`: limiares de `upstream_pipeline_pixel_calibration` do YAML.
            train_attribute_weights: Se True, otimiza os pesos `w = 2 * sigmoid(logit)` dos atributos.
            train_thresholds: Se True, otimiza os limiares morfométricos `t`.
            train_temperatures: Se True, otimiza as temperaturas/escalas `T` dos sigmoides.
            train_rule_weights: Se True, otimiza a projeção linear final regra -> logits das classes.
            init_attr_logit: Logit inicial dos pesos `w = 2 * sigmoid(logit)` (0.0 -> w = 1.0000 exato,
                             com derivada máxima dw/dlogit = 0.50).
            init_logit_scale: Escala inicial dos logits `z = scale * (r - 0.5)`.
            min_temperature: Piso estritamente positivo para `T = softplus(raw_T) + min_temperature`.
            enforce_positive_diagonal_head: Se True, mantém os ganhos diagonais regra -> classe >= 0.5
                                            para preservar o alinhamento semântico de cada regra.
            diagonal_head_only: Se True, zera estritamente todos os pesos fora da diagonal da projeção
                                regra -> logits (`W = diag(max(w_ii, 0.5))`), garantindo XAI sem mistura.
            slide_aggregation: Operador de agregação celular R1 (`'max'` = t-conorma de Gödel vetorizada,
                               imune à saturação em lâminas grandes; `'probabilistic_sum'` = soma
                               probabilística vetorizada em log-espaço).
            use_obscuration_cec: Se True, inclui o predicado `obscuration_cec` nas vias tadpole/bizarra/basaloide
                                 de CEC; se False, desacopla CEC de `obscuration_percentage`.
        """
        super().__init__()
        default_yaml_path = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"
        effective_source = default_yaml_path if config_source is None else config_source

        if isinstance(effective_source, (str, Path)):
            with open(Path(effective_source), "r", encoding="utf-8") as f:
                self.config: Dict[str, Any] = yaml.safe_load(f)
        elif isinstance(effective_source, dict):
            self.config = dict(effective_source)
        else:
            raise TypeError("config_source deve ser str, Path ou dict.")

        self.profile = profile.strip().lower()
        self.min_temperature = float(min_temperature)
        self.enforce_positive_diagonal_head = bool(enforce_positive_diagonal_head)
        self.diagonal_head_only = bool(diagonal_head_only)
        agg_mode = str(slide_aggregation).strip().lower()
        if agg_mode not in ("max", "probabilistic_sum"):
            raise ValueError(f"slide_aggregation inválido: {slide_aggregation!r}. Use 'max' ou 'probabilistic_sum'.")
        self.slide_aggregation = agg_mode
        self.use_obscuration_cec = bool(use_obscuration_cec)

        init_t, init_s, r5_count_t, r5_count_s = self._extract_initial_thresholds_and_scales(self.profile)
        self._register_initial_anchors(init_t, init_s, r5_count_t, r5_count_s, init_logit_scale)

        # 1. Pesos treináveis de ponderação dos atributos/predicados: w_k = 2 * sigmoid(logit_k) in (0, 2)
        attr_logits_init = torch.full((len(ATTRIBUTE_GATE_NAMES),), float(init_attr_logit), dtype=torch.float32)
        self.attr_importance_logits = nn.Parameter(attr_logits_init, requires_grad=bool(train_attribute_weights))

        # 2. Limiares treináveis t_k
        t_tensor = torch.tensor(init_t, dtype=torch.float32)
        self.thresholds = nn.Parameter(t_tensor, requires_grad=bool(train_thresholds))

        # 3. Temperaturas/escalas treináveis T_k > 0 via softplus(raw_temperatures) + min_temperature
        raw_s_list = [_inverse_softplus(s_val, self.min_temperature) for s_val in init_s]
        self.raw_temperatures = nn.Parameter(
            torch.tensor(raw_s_list, dtype=torch.float32),
            requires_grad=bool(train_temperatures),
        )

        # Parâmetros contínuos da Regra R5 (agregação populacional em nível de lâmina)
        self.r5_min_cells_threshold = nn.Parameter(
            torch.tensor(float(r5_count_t), dtype=torch.float32),
            requires_grad=bool(train_thresholds),
        )
        self.r5_raw_temperature = nn.Parameter(
            torch.tensor(_inverse_softplus(r5_count_s, self.min_temperature), dtype=torch.float32),
            requires_grad=bool(train_temperatures),
        )

        # 4. Camada treinável interpretável Regra -> Logits das 6 classes Bethesda
        num_classes = len(CANONICAL_BETHESDA_CLASSES)
        init_w = torch.eye(num_classes, dtype=torch.float32) * float(init_logit_scale)
        init_b = torch.full((num_classes,), -0.5 * float(init_logit_scale), dtype=torch.float32)
        self.rule_class_weights = nn.Parameter(init_w, requires_grad=bool(train_rule_weights))
        self.class_bias = nn.Parameter(init_b, requires_grad=bool(train_rule_weights))

    def _extract_initial_thresholds_and_scales(
        self,
        profile: str,
    ) -> Tuple[List[float], List[float], float, float]:
        """Carrega os limiares `t` e temperaturas `T` iniciais conforme o perfil selecionado."""
        calib = self.config.get("calibrated_thresholds", {})
        univ = self.config.get("bethesda_universal_constants", {})
        ref_cfg = calib.get("reference_cell", {})
        sq_cfg = calib.get("squamous_isolated", {})
        fuzzy_cfg = calib.get("fuzzy_parameters", {})
        px_cfg = calib.get("upstream_pipeline_pixel_calibration", {})

        is_upstream = profile in (
            "upstream_calibrated",
            "upstream_wsi_calibrated",
            "upstream",
            "cric",
        )

        if is_upstream:
            cec_px = px_cfg.get("cec", {})
            hg_px = px_cfg.get("high_grade", {})
            lg_px = px_cfg.get("low_grade", {})
            t_map = {
                "area_ascus": float(lg_px.get("ratio_area_ascus_min", 1.65)),
                "area_lsil": float(lg_px.get("ratio_area_lsil_min", 2.00)),
                "nc_ascus": float(lg_px.get("nc_ratio_ascus_min", 0.06)),
                "nc_high": float(hg_px.get("nc_ratio_direct_min", 0.48)),
                "nc_hsil_primary": float(hg_px.get("hsil_nc_min_primary", 0.56)),
                "nc_marked": float(hg_px.get("hsil_nc_min_secondary", 0.64)),
                "nc_small_cell": float(hg_px.get("nc_ratio_small_cell_min", 0.35)),
                "small_cell_area_max": float(hg_px.get("small_cell_max_rel_area", 7.50)),
                "very_small_area_rel_min": float(hg_px.get("very_small_cell_min_ratio_area", 1.15)),
                "mature_cyto_area": 5.50,
                "hyper_ascus": float(lg_px.get("hpv_cytopathy_min_ratio_od", 0.60)),
                "hyper_lsil": float(lg_px.get("lsil_min_ratio_od", 0.74)),
                "hyper_lsil_strong": float(lg_px.get("lsil_strong_ratio_od", 0.86)),
                "hyper_hsil_primary": float(hg_px.get("hsil_od_min_primary", 1.20)),
                "hyper_hsil_strong": float(hg_px.get("hsil_od_min_tertiary", 1.45)),
                "irreg_lsil": float(lg_px.get("lsil_min_irregularity_nucleus", 0.050)),
                "irreg_hsil": float(cec_px.get("bizarre_min_irregularity_nucleus", 0.11)),
                "irreg_cell_cec": float(cec_px.get("tadpole_min_irregularity_cell", 0.20)),
                "aspect_cec": float(cec_px.get("bizarre_min_aspect_ratio", 2.00)),
                "low_circ_cec": float(cec_px.get("bizarre_max_circularity", 0.55)),
                "obscuration_cec": float(cec_px.get("tadpole_min_obscuration_pct", 30.0)),
                "entropy_lsil": float(lg_px.get("lsil_min_ratio_entropy", 1.08)),
                "basaloid_nc_min": float(cec_px.get("basaloid_min_nc_ratio", 0.13)),
                "basaloid_area_max": float(cec_px.get("basaloid_max_ratio_area", 1.85)),
            }
            s_map = {
                "area_ascus": 0.22,
                "area_lsil": 0.25,
                "nc_ascus": 0.025,
                "nc_high": 0.05,
                "nc_hsil_primary": 0.05,
                "nc_marked": 0.05,
                "nc_small_cell": 0.045,
                "small_cell_area_max": 0.90,
                "very_small_area_rel_min": 0.20,
                "mature_cyto_area": 1.00,
                "hyper_ascus": 0.12,
                "hyper_lsil": 0.10,
                "hyper_lsil_strong": 0.10,
                "hyper_hsil_primary": 0.12,
                "hyper_hsil_strong": 0.14,
                "irreg_lsil": 0.018,
                "irreg_hsil": 0.025,
                "irreg_cell_cec": 0.035,
                "aspect_cec": 0.25,
                "low_circ_cec": 0.07,
                "obscuration_cec": 5.0,
                "entropy_lsil": 0.07,
                "basaloid_nc_min": 0.035,
                "basaloid_area_max": 0.25,
            }
        else:
            # Inicialização padrão Bethesda: combina âncoras da literatura TBS 2014
            # (area_ascus=2.50, area_lsil=3.00, nc_high=0.50, r5=10 células) com priores
            # heurísticos operacionais para predicados contínuos sem valor fechado no TBS 2014
            # (conforme Material_Regras_Bethesda-1.pdf, Seção 11.2 e Apêndice A.1).
            # Nota de procedência: constantes como nc_hsil_primary=0.56, irreg_cell_cec=0.20,
            # low_circ_cec=0.55 e obscuration_cec=35.0 são priores operacionais heurísticos
            # compartilhados com a especificação de domínio (não derivados normativamente do TBS 2014).
            conv_sq = self.config.get("specimen_profiles", {}).get("conventional", {}).get("squamous_isolated", sq_cfg)
            f_nc = fuzzy_cfg.get("nc_high_grade", {})
            f_area = fuzzy_cfg.get("ratio_area_lsil", {})
            f_irreg = fuzzy_cfg.get("irregularity_high_grade", {})
            f_hyper = fuzzy_cfg.get("hyperchromasia_high_grade", {})

            t_map = {
                "area_ascus": float(conv_sq.get("ratio_area_ascus_min", 2.50)),
                "area_lsil": float(conv_sq.get("ratio_area_lsil_min", 3.00)),
                "nc_ascus": float(conv_sq.get("nc_ratio_ascus_min", 0.15)),
                "nc_high": float(conv_sq.get("nc_ratio_high_grade_min", 0.50)),
                "nc_hsil_primary": 0.56,
                "nc_marked": float(conv_sq.get("nc_ratio_high_grade_marked", 0.65)),
                "nc_small_cell": 0.42,
                "small_cell_area_max": float(ref_cfg.get("mature_cytoplasm_relative_area_min", 7.0)),
                "very_small_area_rel_min": 1.25,
                "mature_cyto_area": float(ref_cfg.get("mature_cytoplasm_relative_area_min", 7.0)),
                "hyper_ascus": float(conv_sq.get("hyperchromasia_ratio_ascus_min", 1.15)),
                "hyper_lsil": float(conv_sq.get("hyperchromasia_ratio_lsil_min", 1.30)),
                "hyper_lsil_strong": 1.35,
                "hyper_hsil_primary": 1.30,
                "hyper_hsil_strong": float(conv_sq.get("hyperchromasia_ratio_hsil_min", 1.45)),
                "irreg_lsil": 0.06,
                "irreg_hsil": float(conv_sq.get("irregularity_contour_min", 0.12)),
                "irreg_cell_cec": 0.20,
                "aspect_cec": float(conv_sq.get("aspect_ratio_pleomorphism_cec_min", 2.20)),
                "low_circ_cec": 0.55,
                "obscuration_cec": 35.0,
                "entropy_lsil": 1.10,
                "basaloid_nc_min": 0.15,
                "basaloid_area_max": 2.00,
            }
            s_map = {
                "area_ascus": 0.25,
                "area_lsil": float(f_area.get("scale_s", 0.40)),
                "nc_ascus": 0.03,
                "nc_high": float(f_nc.get("scale_s", 0.08)),
                "nc_hsil_primary": 0.06,
                "nc_marked": 0.06,
                "nc_small_cell": 0.06,
                "small_cell_area_max": 1.00,
                "very_small_area_rel_min": 0.20,
                "mature_cyto_area": 1.00,
                "hyper_ascus": 0.12,
                "hyper_lsil": 0.12,
                "hyper_lsil_strong": 0.12,
                "hyper_hsil_primary": 0.14,
                "hyper_hsil_strong": float(f_hyper.get("scale_s", 0.15)),
                "irreg_lsil": 0.025,
                "irreg_hsil": float(f_irreg.get("scale_s", 0.03)),
                "irreg_cell_cec": 0.04,
                "aspect_cec": 0.25,
                "low_circ_cec": 0.08,
                "obscuration_cec": 5.0,
                "entropy_lsil": 0.08,
                "basaloid_nc_min": 0.04,
                "basaloid_area_max": 0.25,
            }

        init_t = [t_map[name] for name in PREDICATE_NAMES]
        init_s = [s_map[name] for name in PREDICATE_NAMES]
        r5_min_cells = float(univ.get("high_grade_count", {}).get("min_cells_for_hsil", 10))
        r5_scale = 1.5
        return init_t, init_s, r5_min_cells, r5_scale

    def _register_initial_anchors(
        self,
        init_t: List[float],
        init_s: List[float],
        r5_t: float,
        r5_s: float,
        init_logit_scale: float,
    ) -> None:
        """Armazena buffers de referência inicial para auditoria XAI e regularização simbólica."""
        num_classes = len(CANONICAL_BETHESDA_CLASSES)
        self.register_buffer("initial_thresholds", torch.tensor(init_t, dtype=torch.float32))
        self.register_buffer("initial_temperatures", torch.tensor(init_s, dtype=torch.float32))
        self.register_buffer("initial_r5_threshold", torch.tensor(float(r5_t), dtype=torch.float32))
        self.register_buffer("initial_r5_temperature", torch.tensor(float(r5_s), dtype=torch.float32))
        self.register_buffer(
            "initial_rule_class_weights",
            torch.eye(num_classes, dtype=torch.float32) * float(init_logit_scale),
        )

    @property
    def temperatures(self) -> torch.Tensor:
        """Retorna as temperaturas positivas efetivas `T_k = softplus(raw_T_k) + min_temperature`."""
        return F.softplus(self.raw_temperatures) + self.min_temperature

    @property
    def r5_temperature(self) -> torch.Tensor:
        """Temperatura positiva efetiva do quantificador populacional R5."""
        return F.softplus(self.r5_raw_temperature) + self.min_temperature

    @property
    def attribute_weights(self) -> torch.Tensor:
        """
        Pesos de importância (expoentes de potência fuzzy) no intervalo `(0, 2)`:
          - `w = 1.0` (logit = 0.0): operador fuzzy exato (`A * B` e `A + B - A * B`).
          - `0 < w < 1`: atenua atributos ruidosos ou secundários.
          - `1 < w < 2`: reforça atributos decisivos (hedge linguístico "muito").
        """
        return 2.0 * torch.sigmoid(self.attr_importance_logits)

    @property
    def effective_rule_class_weights(self) -> torch.Tensor:
        """
        Matriz efetiva regra -> logits preservando positividade na diagonal principal para
        garantir que cada classe Bethesda continue positivamente ancorada à sua própria regra.
        Quando `diagonal_head_only=True`, zera estritamente todos os pesos fora da diagonal.
        """
        if self.diagonal_head_only:
            eye = torch.eye(
                self.rule_class_weights.shape[0],
                dtype=self.rule_class_weights.dtype,
                device=self.rule_class_weights.device,
            )
            return torch.clamp(self.rule_class_weights, min=0.5) * eye
        if not self.enforce_positive_diagonal_head:
            return self.rule_class_weights
        eye = torch.eye(
            self.rule_class_weights.shape[0],
            dtype=self.rule_class_weights.dtype,
            device=self.rule_class_weights.device,
        )
        diag_pos = torch.clamp(self.rule_class_weights, min=0.5) * eye
        off_diag = self.rule_class_weights * (1.0 - eye)
        return diag_pos + off_diag

    def compute_predicates(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Calcula todos os graus de pertinência fuzzy `mu_k(x) in [0, 1]` para um tensor
        de células `x` de formato `(..., 19)`.
        """
        if x.shape[-1] != NUM_CELL_FEATURES:
            raise ValueError(
                f"Esperado tensor com {NUM_CELL_FEATURES} atributos na última dimensão, recebido shape={tuple(x.shape)}."
            )

        t = self.thresholds
        temp = self.temperatures

        a_rel = x[..., FEATURE_INDEX["ratio_area_normalized"]]
        nc = x[..., FEATURE_INDEX["nc_ratio"]]
        h_rel = x[..., FEATURE_INDEX["ratio_od_normalized"]]
        ic = x[..., FEATURE_INDEX["irregularity_contour"]]
        circ = x[..., FEATURE_INDEX["circularity"]]
        ar = x[..., FEATURE_INDEX["aspect_ratio"]]
        ic_cell = x[..., FEATURE_INDEX["irregularity_contour_cell"]]
        rel_ac = x[..., FEATURE_INDEX["rel_cell_area"]]
        e_rel = x[..., FEATURE_INDEX["ratio_entropy_normalized"]]
        obsc = x[..., FEATURE_INDEX["obscuration_percentage"]]

        def gt(val: torch.Tensor, name: str) -> torch.Tensor:
            idx = PREDICATE_INDEX[name]
            return fuzzy_sigmoid(val, t[idx], temp[idx])

        def lt(val: torch.Tensor, name: str) -> torch.Tensor:
            idx = PREDICATE_INDEX[name]
            return fuzzy_lt(val, t[idx], temp[idx])

        preds: Dict[str, torch.Tensor] = {
            "area_ascus": gt(a_rel, "area_ascus"),
            "area_lsil": gt(a_rel, "area_lsil"),
            "nc_ascus": gt(nc, "nc_ascus"),
            "nc_high": gt(nc, "nc_high"),
            "nc_hsil_primary": gt(nc, "nc_hsil_primary"),
            "nc_marked": gt(nc, "nc_marked"),
            "nc_small_cell": gt(nc, "nc_small_cell"),
            "small_cell_area_max": lt(rel_ac, "small_cell_area_max"),
            "very_small_area_rel_min": gt(a_rel, "very_small_area_rel_min"),
            "mature_cyto_area": gt(rel_ac, "mature_cyto_area"),
            "hyper_ascus": gt(h_rel, "hyper_ascus"),
            "hyper_lsil": gt(h_rel, "hyper_lsil"),
            "hyper_lsil_strong": gt(h_rel, "hyper_lsil_strong"),
            "hyper_hsil_primary": gt(h_rel, "hyper_hsil_primary"),
            "hyper_hsil_strong": gt(h_rel, "hyper_hsil_strong"),
            "irreg_lsil": gt(ic, "irreg_lsil"),
            "irreg_hsil": gt(ic, "irreg_hsil"),
            "irreg_cell_cec": gt(ic_cell, "irreg_cell_cec"),
            "aspect_cec": gt(ar, "aspect_cec"),
            "low_circ_cec": lt(circ, "low_circ_cec"),
            "obscuration_cec": gt(obsc, "obscuration_cec"),
            "entropy_lsil": gt(e_rel, "entropy_lsil"),
            "basaloid_nc_min": gt(nc, "basaloid_nc_min"),
            "basaloid_area_max": lt(a_rel, "basaloid_area_max"),
            # Indicadores fenotípicos contínuos no intervalo [0, 1]
            "halo_indicator": torch.clamp(x[..., FEATURE_INDEX["has_perinuclear_halo"]], 0.0, 1.0),
            "multinuc_indicator": torch.clamp(x[..., FEATURE_INDEX["is_multinucleated"]], 0.0, 1.0),
            "macronuc_indicator": torch.clamp(x[..., FEATURE_INDEX["has_macronucleolus"]], 0.0, 1.0),
            "pleomorphic_indicator": torch.clamp(x[..., FEATURE_INDEX["is_pleomorphic"]], 0.0, 1.0),
            "unequivocal_indicator": torch.clamp(x[..., FEATURE_INDEX["is_unequivocal_high_grade"]], 0.0, 1.0),
            "orphan_indicator": torch.clamp(x[..., FEATURE_INDEX["is_orphan_nucleus"]], 0.0, 1.0),
            "diathesis_indicator": torch.clamp(x[..., FEATURE_INDEX["slide_has_tumor_diathesis"]], 0.0, 1.0),
            "artifact_indicator": torch.clamp(x[..., FEATURE_INDEX["has_artifact_or_uncertainty"]], 0.0, 1.0),
            "reparative_indicator": torch.clamp(x[..., FEATURE_INDEX["is_reparative"]], 0.0, 1.0),
        }
        return preds

    def compute_cell_rule_degrees(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Avalia de forma 100% diferenciável as regras celulares do Estágio 2A usando apenas
        `sigmoid((a - t) / T)`, `A * B`, `A + B - A * B` e `1 - A` ponderados pelos pesos `w`.

        Args:
            x: Tensor de atributos celulares de shape `(..., 19)`.

        Returns:
            (rule_degrees, details) onde `rule_degrees` tem shape `(..., 6)` correspondente a
            `[NILM, ASC-US, LSIL, ASC-H, HSIL, CEC]`, com valores em `[0, 1]`.
        """
        p = self.compute_predicates(x)
        w = self.attribute_weights
        one_w = torch.ones((), dtype=w.dtype, device=w.device)

        def gw(name: str) -> torch.Tensor:
            return w[GATE_INDEX[name]]

        reparative = weighted_fuzzy_or([p["reparative_indicator"]], [gw("reparative_indicator")])
        not_reparative = fuzzy_not(reparative)
        artifact = weighted_fuzzy_or([p["artifact_indicator"]], [gw("artifact_indicator")])
        not_artifact = fuzzy_not(artifact)

        # ----------------------------------------------------------------------
        # 1. Regra Diferenciável Completa de CEC (Carcinoma Epidermoide)
        #    Cobre os 4 fenótipos do motor determinístico:
        #    (a) Diátese tumoral + alto grau + (macronucléolo OU pleomorfismo)
        #    (b) CEC queratinizante clássico (pleomorfismo + razão de eixos elevada)
        #    (c) CEC em girino / tadpole (obscurecimento + Icel + Ic + hipercromasia)
        #    (d) CEC bizarro / basaloide (N/C moderada em célula pequena, núcleo escuro e irregular)
        # ----------------------------------------------------------------------
        cec_pleo_signal = weighted_fuzzy_or(
            [
                p["pleomorphic_indicator"],
                weighted_fuzzy_and(
                    [p["aspect_cec"], p["irreg_hsil"], p["low_circ_cec"]],
                    [gw("aspect_cec"), gw("irreg_hsil"), gw("low_circ_cec")],
                ),
            ],
            [gw("pleomorphic_indicator"), one_w],
        )
        cec_diathesis_branch = weighted_fuzzy_and(
            [
                p["nc_high"],
                p["diathesis_indicator"],
                weighted_fuzzy_or(
                    [p["macronuc_indicator"], cec_pleo_signal],
                    [gw("macronuc_indicator"), one_w],
                ),
            ],
            [gw("nc_high"), gw("diathesis_indicator"), one_w],
        )
        cec_keratinizing_branch = weighted_fuzzy_and(
            [p["nc_high"], p["pleomorphic_indicator"], p["aspect_cec"]],
            [gw("nc_high"), gw("pleomorphic_indicator"), gw("aspect_cec")],
        )
        if self.use_obscuration_cec:
            cec_tadpole_branch = weighted_fuzzy_and(
                [p["obscuration_cec"], p["irreg_cell_cec"], p["irreg_lsil"], p["hyper_lsil_strong"]],
                [gw("obscuration_cec"), gw("irreg_cell_cec"), gw("irreg_lsil"), gw("hyper_lsil_strong")],
            )
        else:
            cec_tadpole_branch = weighted_fuzzy_and(
                [p["irreg_cell_cec"], p["irreg_lsil"], p["hyper_lsil_strong"]],
                [gw("irreg_cell_cec"), gw("irreg_lsil"), gw("hyper_lsil_strong")],
            )
        cec_bizarre_sub = weighted_fuzzy_and(
            [p["irreg_hsil"], p["low_circ_cec"], p["aspect_cec"]],
            [gw("irreg_hsil"), gw("low_circ_cec"), gw("aspect_cec")],
        )
        cec_basaloid_sub = weighted_fuzzy_and(
            [p["basaloid_area_max"], p["irreg_lsil"], p["hyper_hsil_strong"], fuzzy_not(p["nc_high"])],
            [gw("basaloid_area_max"), gw("irreg_lsil"), gw("hyper_hsil_strong"), one_w],
        )
        if self.use_obscuration_cec:
            cec_bizarre_or_basaloid = weighted_fuzzy_and(
                [
                    p["obscuration_cec"],
                    p["basaloid_nc_min"],
                    p["small_cell_area_max"],
                    p["hyper_hsil_primary"],
                    fuzzy_or(cec_bizarre_sub, cec_basaloid_sub),
                ],
                [
                    gw("obscuration_cec"),
                    gw("basaloid_nc_min"),
                    gw("small_cell_area_max"),
                    gw("hyper_hsil_primary"),
                    one_w,
                ],
            )
        else:
            cec_bizarre_or_basaloid = weighted_fuzzy_and(
                [
                    p["basaloid_nc_min"],
                    p["small_cell_area_max"],
                    p["hyper_hsil_primary"],
                    fuzzy_or(cec_bizarre_sub, cec_basaloid_sub),
                ],
                [
                    gw("basaloid_nc_min"),
                    gw("small_cell_area_max"),
                    gw("hyper_hsil_primary"),
                    one_w,
                ],
            )
        r_cec = fuzzy_and_many([
            fuzzy_or_many([
                cec_diathesis_branch,
                cec_keratinizing_branch,
                cec_tadpole_branch,
                cec_bizarre_or_basaloid,
            ]),
            not_reparative,
            not_artifact,
        ])

        # ----------------------------------------------------------------------
        # 2. Eixo Basal / Metaplásico de Alto Grau (HSIL vs. ASC-H)
        #    Exige cariomegalia mínima (`very_small_area_rel_min`) no ramo de células pequenas
        #    para impedir falsos-positivos em células normais pequenas / parabasais benignas.
        # ----------------------------------------------------------------------
        small_immature_high_nc = weighted_fuzzy_and(
            [p["nc_small_cell"], p["small_cell_area_max"], p["very_small_area_rel_min"]],
            [gw("nc_small_cell"), gw("small_cell_area_max"), gw("very_small_area_rel_min")],
        )
        hg_axis = fuzzy_and(
            weighted_fuzzy_or(
                [p["nc_high"], small_immature_high_nc],
                [gw("nc_high"), one_w],
            ),
            not_reparative,
        )

        # Confirmação morfológica nuclear de HSIL (formulação fuzzy inspirada no Estágio 2A;
        # `rel_cell_area` usa `A_ref` intra-lâmina conforme TBS 2014 Seção 6.1 / Apêndice A.5)
        hg_primary_branch = weighted_fuzzy_and(
            [p["nc_hsil_primary"], p["hyper_hsil_primary"]],
            [gw("nc_hsil_primary"), gw("hyper_hsil_primary")],
        )
        hg_marked_nc_branch = weighted_fuzzy_and(
            [
                p["nc_marked"],
                weighted_fuzzy_or(
                    [p["hyper_ascus"], p["irreg_hsil"]],
                    [gw("hyper_ascus"), gw("irreg_hsil")],
                ),
            ],
            [gw("nc_marked"), one_w],
        )
        hg_strong_hyper_branch = weighted_fuzzy_and(
            [p["nc_high"], p["hyper_hsil_strong"]],
            [gw("nc_high"), gw("hyper_hsil_strong")],
        )
        hg_contour_and_hyper = weighted_fuzzy_and(
            [p["irreg_hsil"], p["hyper_hsil_primary"]],
            [gw("irreg_hsil"), gw("hyper_hsil_primary")],
        )
        hg_unequiv_morph = weighted_fuzzy_or(
            [
                p["unequivocal_indicator"],
                weighted_fuzzy_and(
                    [p["nc_marked"], p["hyper_hsil_strong"]],
                    [gw("nc_marked"), gw("hyper_hsil_strong")],
                ),
            ],
            [gw("unequivocal_indicator"), one_w],
        )
        hg_morph_complete = fuzzy_or_many([
            hg_primary_branch,
            hg_marked_nc_branch,
            hg_strong_hyper_branch,
            hg_contour_and_hyper,
            hg_unequiv_morph,
        ])

        r_unequiv_hg = fuzzy_and_many([hg_axis, hg_unequiv_morph, not_artifact, fuzzy_not(r_cec)])
        r_hsil = fuzzy_and_many([hg_axis, hg_morph_complete, not_artifact, fuzzy_not(r_cec)])

        # ----------------------------------------------------------------------
        # 3. Regra Diferenciável de ASC-H
        # ----------------------------------------------------------------------
        asch_from_incomplete_hg = fuzzy_and(
            hg_axis,
            fuzzy_or(fuzzy_not(hg_morph_complete), artifact),
        )
        orphan_gated = weighted_fuzzy_or([p["orphan_indicator"]], [gw("orphan_indicator")])
        asch_from_orphan = fuzzy_and(orphan_gated, not_reparative)
        r_asch = fuzzy_and(
            fuzzy_or(asch_from_incomplete_hg, asch_from_orphan),
            fuzzy_not(r_cec),
        )

        # ----------------------------------------------------------------------
        # 4. Eixo Epidérmico Maduro: Regra Diferenciável de LSIL
        #    Exige citopatia clássica de HPV (halo/multinucleação) OU hipercromasia LSIL
        #    confirmada por H_rel forte, irregularidade nuclear ou heterogeneidade de cromatina.
        # ----------------------------------------------------------------------
        classic_hpv = weighted_fuzzy_or(
            [p["halo_indicator"], p["multinuc_indicator"]],
            [gw("halo_indicator"), gw("multinuc_indicator")],
        )
        lsil_chromatin_support = weighted_fuzzy_and(
            [
                p["hyper_lsil"],
                weighted_fuzzy_or(
                    [p["hyper_lsil_strong"], p["irreg_lsil"], p["entropy_lsil"]],
                    [gw("hyper_lsil_strong"), gw("irreg_lsil"), gw("entropy_lsil")],
                ),
            ],
            [gw("hyper_lsil"), one_w],
        )
        lsil_cytopathy = fuzzy_or(classic_hpv, lsil_chromatin_support)
        epidermal_axis = fuzzy_and(fuzzy_not(hg_axis), fuzzy_not(orphan_gated))
        lsil_raw = fuzzy_and(
            weighted_fuzzy_and(
                [p["area_lsil"], p["mature_cyto_area"], lsil_cytopathy],
                [gw("area_lsil"), gw("mature_cyto_area"), one_w],
            ),
            epidermal_axis,
        )
        r_lsil = fuzzy_and_many([lsil_raw, not_artifact, fuzzy_not(r_cec)])

        # ----------------------------------------------------------------------
        # 5. Regra Diferenciável de ASC-US
        # ----------------------------------------------------------------------
        ascus_cyto_or_hyper = weighted_fuzzy_or(
            [p["mature_cyto_area"], p["hyper_ascus"]],
            [gw("mature_cyto_area"), gw("hyper_ascus")],
        )
        ascus_borderline = fuzzy_and_many([
            weighted_fuzzy_and(
                [p["area_ascus"], p["nc_ascus"], ascus_cyto_or_hyper],
                [gw("area_ascus"), gw("nc_ascus"), one_w],
            ),
            epidermal_axis,
            fuzzy_not(r_lsil),
        ])
        ascus_from_lsil_uncertainty = fuzzy_and(lsil_raw, artifact)
        r_ascus = fuzzy_and(
            fuzzy_or(ascus_borderline, ascus_from_lsil_uncertainty),
            fuzzy_not(r_cec),
        )

        # ----------------------------------------------------------------------
        # 6. Regra Diferenciável de NILM (Complemento de De Morgan de todas as atipias)
        # ----------------------------------------------------------------------
        any_abnormality = fuzzy_or_many([r_ascus, r_lsil, r_asch, r_hsil, r_cec])
        r_nilm = fuzzy_not(any_abnormality)

        rule_degrees = torch.stack([r_nilm, r_ascus, r_lsil, r_asch, r_hsil, r_cec], dim=-1)
        details = {
            "predicates": p,
            "r_unequiv_hg": r_unequiv_hg,
            "hg_axis": hg_axis,
            "hg_morph_complete": hg_morph_complete,
            "rule_degrees": rule_degrees,
        }
        return rule_degrees, details

    def rules_to_logits(self, rule_degrees: torch.Tensor) -> torch.Tensor:
        """
        Projeta o vetor contínuo de ativação das regras `[0, 1]^6` nos logits finais das
        6 classes Bethesda usando os parâmetros treináveis `effective_rule_class_weights` e `class_bias`.
        """
        return F.linear(rule_degrees, self.effective_rule_class_weights, self.class_bias)

    def forward(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        Forward pass celular padrão (Estágio 2A isolado, `nn.Module`):
        Recebe `x` de shape `(batch_size, 19)` (ou `(19,)`) e retorna os `logits` `(batch_size, 6)`.
        """
        squeeze_output = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_output = True

        rule_degrees, details = self.compute_cell_rule_degrees(x)
        logits = self.rules_to_logits(rule_degrees)

        if squeeze_output:
            logits = logits.squeeze(0)
            rule_degrees = rule_degrees.squeeze(0)

        if not return_details:
            return logits

        return {
            "logits": logits,
            "probabilities": F.softmax(logits, dim=-1),
            "multilabel_probabilities": torch.sigmoid(logits),
            "rule_degrees": rule_degrees,
            "predicates": details["predicates"],
            "r_unequiv_hg": details["r_unequiv_hg"],
        }

    def aggregate_slide_rule_degrees(
        self,
        cell_features: torch.Tensor,
        cell_mask: Optional[torch.Tensor] = None,
        single_label_hierarchy: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Agregação diferenciável de células para lâmina inteira E consolidação celular pós-Regra R5
        (Estágios 3 e 4 do Sistema Bethesda sem `if/else` discretos):
          - Regra R1: Quantificador existencial fuzzy vetorizado (`max` de Gödel por padrão —
            imune à saturação exponencial em lâminas grandes — ou `probabilistic_sum` em log-espaço).
          - Regra R5: Confirmação populacional contínua de HSIL (`sum(r_hsil) >= t_min_cells` OU
            célula inequívoca); caso contrário, rebaixamento contínuo para ASC-H tanto no nível
            da lâmina quanto nos graus celulares pós-R5 (`cell_stage3_rule_degrees`).
          - Regra R2: Supressão hierárquica intra-linhagem.
          - Regra R3: Preservação simultânea de `LSIL + ASC-H` quando `single_label_hierarchy=False`.
        """
        single_slide = False
        if cell_features.dim() == 2:
            cell_features = cell_features.unsqueeze(0)
            single_slide = True
            if cell_mask is not None and cell_mask.dim() == 1:
                cell_mask = cell_mask.unsqueeze(0)

        batch_size, max_cells, _ = cell_features.shape
        device = cell_features.device
        dtype = cell_features.dtype

        if max_cells == 0:
            nilm_only = torch.zeros((batch_size, len(CANONICAL_BETHESDA_CLASSES)), dtype=dtype, device=device)
            nilm_only[:, 0] = 1.0
            empty_cells = torch.zeros((batch_size, 0, len(CANONICAL_BETHESDA_CLASSES)), dtype=dtype, device=device)
            if single_slide:
                nilm_only = nilm_only.squeeze(0)
                empty_cells = empty_cells.squeeze(0)
            return nilm_only, {
                "expected_hg_count": torch.zeros((batch_size,), dtype=dtype, device=device),
                "cell_rule_degrees": empty_cells,
                "cell_stage3_rule_degrees": empty_cells,
            }

        cell_rules, cell_details = self.compute_cell_rule_degrees(cell_features)
        cell_unequiv = cell_details["r_unequiv_hg"]

        if cell_mask is not None:
            mask_f = cell_mask.to(dtype=dtype)
            masked_cell_rules = cell_rules * mask_f.unsqueeze(-1)
            masked_cell_unequiv = cell_unequiv * mask_f
        else:
            mask_f = torch.ones((batch_size, max_cells), dtype=dtype, device=device)
            masked_cell_rules = cell_rules
            masked_cell_unequiv = cell_unequiv

        # Quantificador existencial fuzzy R1 vetorizado ao longo das M células (sem loop O(M))
        if self.slide_aggregation == "max":
            any_rules = masked_cell_rules.max(dim=1).values
            any_unequiv = masked_cell_unequiv.max(dim=1).values
        else:
            any_rules = 1.0 - torch.exp(
                torch.log(torch.clamp(1.0 - masked_cell_rules, min=1e-7)).sum(dim=1)
            )
            any_unequiv = 1.0 - torch.exp(
                torch.log(torch.clamp(1.0 - masked_cell_unequiv, min=1e-7)).sum(dim=1)
            )

        any_ascus = any_rules[:, CLASS_TO_INDEX["ASC-US"]]
        any_lsil = any_rules[:, CLASS_TO_INDEX["LSIL"]]
        any_asch = any_rules[:, CLASS_TO_INDEX["ASC-H"]]
        any_hsil = any_rules[:, CLASS_TO_INDEX["HSIL"]]
        any_cec = any_rules[:, CLASS_TO_INDEX["CEC"]]

        # Regra R5 diferenciável: contagem esperada contínua de células de alto grau na própria lâmina
        expected_hg_count = masked_cell_rules[:, :, CLASS_TO_INDEX["HSIL"]].sum(dim=1)
        pop_confirmed = fuzzy_sigmoid(expected_hg_count, self.r5_min_cells_threshold, self.r5_temperature)
        hsil_r5_gate = fuzzy_or(any_unequiv, pop_confirmed)

        # Graus celulares pós-Estágio 3 (Regra R5 contextual intra-lâmina, sem vazamento entre lâminas)
        gate_exp = hsil_r5_gate.unsqueeze(-1)
        c_nilm = cell_rules[:, :, CLASS_TO_INDEX["NILM"]]
        c_ascus = cell_rules[:, :, CLASS_TO_INDEX["ASC-US"]]
        c_lsil = cell_rules[:, :, CLASS_TO_INDEX["LSIL"]]
        c_asch = cell_rules[:, :, CLASS_TO_INDEX["ASC-H"]]
        c_hsil = cell_rules[:, :, CLASS_TO_INDEX["HSIL"]]
        c_cec = cell_rules[:, :, CLASS_TO_INDEX["CEC"]]

        c_hsil_s3 = fuzzy_or(cell_unequiv, fuzzy_and(c_hsil, gate_exp))
        c_downgraded_to_asch = fuzzy_and_many([
            c_hsil,
            fuzzy_not(cell_unequiv),
            fuzzy_not(gate_exp),
        ])
        c_asch_s3 = fuzzy_or(c_asch, c_downgraded_to_asch)
        cell_stage3_rules = torch.stack(
            [c_nilm, c_ascus, c_lsil, c_asch_s3, c_hsil_s3, c_cec],
            dim=-1,
        ) * mask_f.unsqueeze(-1)

        # Agregação de lâmina Estágio 4 (Regras R1, R2 e R3)
        slide_cec = any_cec
        slide_hsil = fuzzy_and_many([any_hsil, hsil_r5_gate, fuzzy_not(slide_cec)])
        slide_hsil_plus = fuzzy_or(slide_cec, slide_hsil)

        downgraded_hg_to_asch = fuzzy_and(any_hsil, fuzzy_not(hsil_r5_gate))
        slide_asch = fuzzy_and(
            fuzzy_or(any_asch, downgraded_hg_to_asch),
            fuzzy_not(slide_hsil_plus),
        )

        if single_label_hierarchy:
            slide_lsil = fuzzy_and_many([any_lsil, fuzzy_not(slide_hsil_plus), fuzzy_not(slide_asch)])
        else:
            slide_lsil = fuzzy_and(any_lsil, fuzzy_not(slide_hsil_plus))

        higher_than_ascus = fuzzy_or_many([slide_lsil, slide_asch, slide_hsil_plus])
        slide_ascus = fuzzy_and(any_ascus, fuzzy_not(higher_than_ascus))

        any_slide_abnormality = fuzzy_or_many([slide_ascus, slide_lsil, slide_asch, slide_hsil, slide_cec])
        slide_nilm = fuzzy_not(any_slide_abnormality)

        slide_degrees = torch.stack(
            [slide_nilm, slide_ascus, slide_lsil, slide_asch, slide_hsil, slide_cec],
            dim=-1,
        )
        if single_slide:
            slide_degrees = slide_degrees.squeeze(0)

        agg_details = {
            "expected_hg_count": expected_hg_count.squeeze(0) if single_slide else expected_hg_count,
            "pop_confirmed": pop_confirmed.squeeze(0) if single_slide else pop_confirmed,
            "any_unequiv": any_unequiv.squeeze(0) if single_slide else any_unequiv,
            "hsil_r5_gate": hsil_r5_gate.squeeze(0) if single_slide else hsil_r5_gate,
            "cell_rule_degrees": masked_cell_rules.squeeze(0) if single_slide else masked_cell_rules,
            "cell_stage3_rule_degrees": cell_stage3_rules.squeeze(0) if single_slide else cell_stage3_rules,
        }
        return slide_degrees, agg_details

    def forward_slides(
        self,
        cell_features: torch.Tensor,
        cell_mask: Optional[torch.Tensor] = None,
        single_label_hierarchy: bool = True,
        return_details: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        Forward pass em nível de lâmina inteira (com agregação diferenciável R1–R5).
        Quando `return_details=True`, também devolve `cell_stage3_logits` `(B, M, 6)` (ou `(N, 6)`),
        permitindo avaliar e treinar conjuntamente células pós-R5 e lâmina inteira.
        """
        slide_degrees, agg_details = self.aggregate_slide_rule_degrees(
            cell_features=cell_features,
            cell_mask=cell_mask,
            single_label_hierarchy=single_label_hierarchy,
        )
        logits = self.rules_to_logits(slide_degrees)
        if not return_details:
            return logits

        cell_s3_degrees = agg_details["cell_stage3_rule_degrees"]
        cell_s3_logits = self.rules_to_logits(cell_s3_degrees)

        return {
            "logits": logits,
            "probabilities": F.softmax(logits, dim=-1),
            "multilabel_probabilities": torch.sigmoid(logits),
            "slide_rule_degrees": slide_degrees,
            "cell_stage3_logits": cell_s3_logits,
            "cell_stage3_probabilities": F.softmax(cell_s3_logits, dim=-1) if cell_s3_logits.numel() > 0 else cell_s3_logits,
            **agg_details,
        }

    def evaluate_slide_differentiable(
        self,
        slide_input: Union[SlideInputData, Dict[str, Any]],
        deterministic_calibrator: Optional[BethesdaDeterministicRuleEngine] = None,
        single_label_hierarchy: bool = True,
        multilabel_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Avalia um `SlideInputData` (ou dict JSON no contrato canônico do projeto) e retorna
        as probabilidades/logits contínuos da lâmina e das células pós-R5, sem mutar a entrada.

        Modos hierárquicos:
          - `single_label_hierarchy=True` (padrão, alinhado ao treino CrossEntropy R1+R2):
            `predicted_class` contém a classe de maior probabilidade (`argmax(softmax(logits))`)
            e `predicted_classes_multilabel == [predicted_class]`.
          - `single_label_hierarchy=False` (modo multirrótulo R3):
            preserva coexistência `LSIL + ASC-H`; `predicted_classes_multilabel` lista todas as
            classes com `sigmoid(logits) >= multilabel_threshold`, enquanto `predicted_class`
            mantém o rótulo dominante `argmax(softmax(logits))`.

        Segurança clínica pré-analítica (Camada A / Tabela A.1 do TBS 2014):
          - Lâminas rejeitadas (quebradas, sem identificação ou `is_rejected=True`) são
            bloqueadas no Estágio 0 e NUNCA recebem classificação `NILM` (`predicted_class=None`,
            `predicted_classes_multilabel=[]`, `is_rejected=True`, `adequacy_status=AdequacyStatus.REJECTED.value`).
          - Lâminas sem células segmentadas (`len(cells) == 0`) são sinalizadas como
            insatisfatórias/vazias (`predicted_class=None`, `predicted_classes_multilabel=[]`,
            `is_unsatisfactory_empty=True`, `adequacy_status=AdequacyStatus.UNSATISFACTORY.value`),
            impedindo falso `NILM`.
        """
        device = self.thresholds.device
        dtype = self.thresholds.dtype
        hierarchy_mode = "single_label_r1_r2" if single_label_hierarchy else "multilabel_r3"

        if isinstance(slide_input, dict):
            if hasattr(SlideInputData, "model_validate"):
                data = SlideInputData.model_validate(slide_input)
            else:
                data = SlideInputData.parse_obj(slide_input)
        else:
            if hasattr(slide_input, "model_copy"):
                data = slide_input.model_copy(deep=True)
            else:
                data = slide_input.copy(deep=True)

        calibrator = deterministic_calibrator or BethesdaDeterministicRuleEngine()
        stage0_trace: List[Any] = []
        _, is_rejected, _ = calibrator._stage_0_preanalytic_gate(data, stage0_trace)

        num_classes = len(CANONICAL_BETHESDA_CLASSES)
        if is_rejected:
            rejection_reasons = [
                tr.description for tr in stage0_trace if getattr(tr, "operator", None) == "BLOCK"
            ] or ["Amostra rejeitada pré-analiticamente no Estágio 0."]
            zeros_slide = torch.zeros((num_classes,), dtype=dtype, device=device)
            zeros_cells = torch.zeros((0, num_classes), dtype=dtype, device=device)
            return {
                "predicted_class": None,
                "predicted_classes_multilabel": [],
                "hierarchy_mode": hierarchy_mode,
                "adequacy_status": AdequacyStatus.REJECTED.value,
                "is_rejected": True,
                "is_unsatisfactory_empty": False,
                "rejection_reasons": rejection_reasons,
                "class_names": list(CANONICAL_BETHESDA_CLASSES),
                "logits": None,
                "probabilities": zeros_slide,
                "multilabel_probabilities": zeros_slide.clone(),
                "slide_rule_degrees": zeros_slide.clone(),
                "cell_ids": [],
                "cell_rule_degrees": zeros_cells,
                "cell_stage3_rule_degrees": zeros_cells.clone(),
                "cell_stage3_logits": zeros_cells.clone(),
                "expected_hg_count": torch.tensor(0.0, dtype=dtype, device=device),
            }

        if len(data.cells) == 0:
            zeros_slide = torch.zeros((num_classes,), dtype=dtype, device=device)
            zeros_cells = torch.zeros((0, num_classes), dtype=dtype, device=device)
            return {
                "predicted_class": None,
                "predicted_classes_multilabel": [],
                "hierarchy_mode": hierarchy_mode,
                "adequacy_status": AdequacyStatus.UNSATISFACTORY.value,
                "is_rejected": False,
                "is_unsatisfactory_empty": True,
                "rejection_reasons": [
                    "Nenhuma célula morfométrica disponível para avaliação (amostra insatisfatória; não pode ser laudada como NILM)."
                ],
                "class_names": list(CANONICAL_BETHESDA_CLASSES),
                "logits": None,
                "probabilities": zeros_slide,
                "multilabel_probabilities": zeros_slide.clone(),
                "slide_rule_degrees": zeros_slide.clone(),
                "cell_ids": [],
                "cell_rule_degrees": zeros_cells,
                "cell_stage3_rule_degrees": zeros_cells.clone(),
                "cell_stage3_logits": zeros_cells.clone(),
                "expected_hg_count": torch.tensor(0.0, dtype=dtype, device=device),
            }

        cell_tensor, cell_ids = slide_to_cell_tensor(
            slide_input=data,
            deterministic_calibrator=calibrator,
            device=device,
            dtype=dtype,
        )
        out = self.forward_slides(
            cell_features=cell_tensor,
            single_label_hierarchy=single_label_hierarchy,
            return_details=True,
        )
        probs = out["probabilities"]
        ml_probs = out["multilabel_probabilities"]
        top_idx = int(torch.argmax(probs).item())
        top_cls = INDEX_TO_CLASS[top_idx]
        if single_label_hierarchy:
            multilabel_preds = [top_cls]
        else:
            multilabel_preds = [
                CANONICAL_BETHESDA_CLASSES[i]
                for i in range(num_classes)
                if float(ml_probs[i].item()) >= float(multilabel_threshold)
            ]

        return {
            "predicted_class": top_cls,
            "predicted_classes_multilabel": multilabel_preds,
            "hierarchy_mode": hierarchy_mode,
            "adequacy_status": "AVALIADA",
            "is_rejected": False,
            "is_unsatisfactory_empty": False,
            "rejection_reasons": [],
            "class_names": list(CANONICAL_BETHESDA_CLASSES),
            "logits": out["logits"],
            "probabilities": probs,
            "multilabel_probabilities": ml_probs,
            "slide_rule_degrees": out["slide_rule_degrees"],
            "cell_ids": cell_ids,
            "cell_rule_degrees": out.get("cell_rule_degrees"),
            "cell_stage3_rule_degrees": out.get("cell_stage3_rule_degrees"),
            "cell_stage3_logits": out.get("cell_stage3_logits"),
            "expected_hg_count": out["expected_hg_count"],
        }

    def export_learned_parameters(self) -> Dict[str, Any]:
        """
        Exporta um resumo legível e auditável (XAI) comparando os parâmetros iniciais
        com os limiares `t`, temperaturas `T` e pesos `w` aprendidos.
        """
        with torch.no_grad():
            curr_t = self.thresholds.detach().cpu().tolist()
            init_t = self.initial_thresholds.detach().cpu().tolist()
            curr_s = self.temperatures.detach().cpu().tolist()
            init_s = self.initial_temperatures.detach().cpu().tolist()
            curr_w = self.attribute_weights.detach().cpu().tolist()

            predicates_summary: Dict[str, Dict[str, float]] = {}
            for idx, name in enumerate(PREDICATE_NAMES):
                predicates_summary[name] = {
                    "initial_threshold_t": round(float(init_t[idx]), 4),
                    "learned_threshold_t": round(float(curr_t[idx]), 4),
                    "delta_t": round(float(curr_t[idx] - init_t[idx]), 4),
                    "initial_temperature_T": round(float(init_s[idx]), 4),
                    "learned_temperature_T": round(float(curr_s[idx]), 4),
                    "attribute_weight_w": round(float(curr_w[idx]), 4),
                }

            indicators_summary: Dict[str, float] = {}
            for name in ATTRIBUTE_GATE_NAMES[len(PREDICATE_NAMES):]:
                indicators_summary[name] = round(float(curr_w[GATE_INDEX[name]]), 4)

            return {
                "profile": self.profile,
                "predicates": predicates_summary,
                "indicators_weights": indicators_summary,
                "r5_population_rule": {
                    "initial_min_cells_t": round(float(self.initial_r5_threshold.item()), 4),
                    "learned_min_cells_t": round(float(self.r5_min_cells_threshold.item()), 4),
                    "initial_temperature_T": round(float(self.initial_r5_temperature.item()), 4),
                    "learned_temperature_T": round(float(self.r5_temperature.item()), 4),
                },
                "rule_class_weights": self.effective_rule_class_weights.detach().cpu().tolist(),
                "class_bias": self.class_bias.detach().cpu().tolist(),
            }
