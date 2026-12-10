"""
Gerador Determinístico da Amostra Estratificada de 30 JSONs de Morfometria e Ground Truth Bethesda.
Localização: tests/validation/generate_stratified_mock_dataset.py

Objetivo Científico:
  Construir um benchmark sintético estratificado (N = 30 lâminas, 6 estratos clínicos de 5 lâminas cada)
  com células hipotéticas cujas propriedades morfométricas (M1-M8, D1-D10, P1-P10) seguem estritamente
  as definições citopatológicas do Sistema Bethesda (TBS 2014 / Nayar & Wilbur 2015) e da Nomenclatura
  Brasileira para Laudos Citopatológicos do INCA (2012).

Estratos Cientificamente Delineados (5 lâminas por estrato = 30 JSONs):
  - ESTRATO 1 (Slides 01-05): Controle de Qualidade, Pré-Analítico, Imitadores Benignos e NILM.
  - ESTRATO 2 (Slides 06-10): Eixo Epidérmico de Baixo Grau (ASC-US, LSIL, Coilocitose HPV e Revogação).
  - ESTRATO 3 (Slides 11-15): Eixo Basal/Metaplásico Limítrofe (ASC-H, Regra R5 < 10 células e Regra R3 LSIL+ASC-H).
  - ESTRATO 4 (Slides 16-20): Lesão de Alto Grau Definitiva (HSIL Populacional >= 10, HSIL Inequívoco e Suspeita de Invasão).
  - ESTRATO 5 (Slides 21-25): Malignidade Escamosa Invasora (CEC Não-Queratinizante c/ Diátese e CEC Queratinizante).
  - ESTRATO 6 (Slides 26-30): Linhagem Glandular (AGC, AIS, Adenocarcinoma) e Lesões Mistas Sincrônicas (Regra R4).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MOCKED_JSONS_DIR = ROOT_DIR / "data" / "mocked_jsons"
SINGLE_MOCK_PATH = ROOT_DIR / "data" / "mock_morfometria_input.json"
GROUND_TRUTH_PATH = ROOT_DIR / "tests" / "validation" / "mocked_30_ground_truth.json"


def make_bbox(idx: int, width: float = 40.0, height: float = 40.0) -> Dict[str, float]:
    """Gera uma BoundingBox espacialmente separada em grade para cada instância celular."""
    row = idx // 10
    col = idx % 10
    ymin = round(100.0 + row * 120.0, 1)
    xmin = round(100.0 + col * 120.0, 1)
    return {
        "ymin": ymin,
        "xmin": xmin,
        "ymax": round(ymin + height, 1),
        "xmax": round(xmin + width, 1),
    }


def make_reference_intermediate_cell(
    slide_id: str,
    idx: int,
    rng: random.Random,
    base_area: float = 35.0,
    base_od: float = 1.00,
    base_entropy: float = 2.45,
) -> Dict[str, Any]:
    """
    Cria uma célula escamosa intermediária normal (gabarito interno de referência A_ref ~ 35 um²).
    No Bethesda (Schmidt et al., 2008), possui citoplasma amplo poligonal (Ac ~ 320 um²),
    N/C ~ 0.11, solidez elevada (>= 0.95) e cromatina fina uniforme.
    """
    area_nuc = round(base_area + rng.uniform(-1.2, 1.2), 2)
    area_cell = round(320.0 + rng.uniform(-20.0, 25.0), 2)
    solidity = round(rng.uniform(0.955, 0.985), 4)
    od = round(base_od + rng.uniform(-0.03, 0.03), 4)
    entropy = round(base_entropy + rng.uniform(-0.06, 0.06), 4)

    return {
        "instance_id": f"{slide_id}_CELL_{idx:03d}_REF_NILM",
        "patch_id": f"{slide_id}_P01",
        "bbox": make_bbox(idx, 45.0, 45.0),
        "cell_type_annotation": "intermediate_squamous",
        "is_reference_candidate": True,
        "area_nuclear": area_nuc,
        "area_cell": area_cell,
        "area_cytoplasmic": round(area_cell - area_nuc, 2),
        "solidity": solidity,
        "optical_density_mean": od,
        "chromatin_entropy": entropy,
        "num_nuclei": 1,
        "solidity_cell": round(rng.uniform(0.94, 0.98), 4),
        "eccentricity_cell": round(rng.uniform(0.35, 0.55), 4),
        "circularity": round(rng.uniform(0.89, 0.95), 4),
        "aspect_ratio": round(rng.uniform(1.02, 1.12), 4),
        "cellular_maturity": "intermediaria",
        "has_perinuclear_halo": False,
        "is_binucleated": False,
        "is_well_preserved": True,
        "is_poorly_preserved": False,
        "has_drying_artifact": False,
        "is_reparative": False,
        "is_atypical_metaplastic": False,
        "is_pleomorphic": False,
        "has_macronucleolus": False,
        "is_unequivocal_high_grade": False,
        "confidence": round(rng.uniform(0.96, 0.99), 3),
    }


def make_ascus_cell(
    slide_id: str,
    idx: int,
    rng: random.Random,
    a_ref: float = 35.0,
    od_ref: float = 1.00,
    drying_routed: bool = False,
) -> Dict[str, Any]:
    """
    Cria célula com morfometria formal de ASC-US (TBS 2014, Cap. 5):
      - Se `drying_routed=False`: Aumento nuclear de 2.5x a 3.0x A_ref (ex: 2.65x -> ~92.7 um²),
        N/C entre 0.18 e 0.32, hipercromasia discreta (OD_rel ~ 1.22 a 1.32).
      - Se `drying_routed=True`: Célula madura com aumento nuclear > 3.0x (ex: 3.3x), porém com
        artefato de dessecamento/incerteza, roteada para ASC-US pela Regra R5 / Tabela 8.
    """
    if not drying_routed:
        ratio_a = round(rng.uniform(2.58, 2.92), 3)
        nc = round(rng.uniform(0.18, 0.30), 3)
        ratio_od = round(rng.uniform(1.22, 1.32), 3)
        has_drying = False
        uncertainty = 0.05
    else:
        ratio_a = round(rng.uniform(3.20, 3.55), 3)
        nc = round(rng.uniform(0.22, 0.34), 3)
        ratio_od = round(rng.uniform(1.38, 1.48), 3)
        has_drying = True
        uncertainty = 0.42

    area_nuc = round(a_ref * ratio_a, 2)
    area_cell = round(area_nuc / nc, 2)
    solidity = round(rng.uniform(0.91, 0.95), 4)
    od = round(od_ref * ratio_od, 4)

    return {
        "instance_id": f"{slide_id}_CELL_{idx:03d}_ASCUS",
        "patch_id": f"{slide_id}_P02",
        "bbox": make_bbox(idx, 52.0, 52.0),
        "cell_type_annotation": None,
        "is_reference_candidate": False,
        "area_nuclear": area_nuc,
        "area_cell": area_cell,
        "area_cytoplasmic": round(area_cell - area_nuc, 2),
        "solidity": solidity,
        "optical_density_mean": od,
        "chromatin_entropy": round(2.45 * rng.uniform(1.05, 1.15), 4),
        "num_nuclei": 1,
        "solidity_cell": round(rng.uniform(0.92, 0.96), 4),
        "eccentricity_cell": round(rng.uniform(0.45, 0.65), 4),
        "circularity": round(rng.uniform(0.84, 0.90), 4),
        "aspect_ratio": round(rng.uniform(1.08, 1.20), 4),
        "cellular_maturity": "intermediaria",
        "has_perinuclear_halo": False,
        "is_binucleated": False,
        "is_well_preserved": not has_drying,
        "is_poorly_preserved": has_drying,
        "has_drying_artifact": has_drying,
        "classifier_uncertainty": uncertainty,
        "is_reparative": False,
        "is_atypical_metaplastic": False,
        "is_pleomorphic": False,
        "has_macronucleolus": False,
        "is_unequivocal_high_grade": False,
        "confidence": round(rng.uniform(0.88, 0.96), 3),
    }


def make_lsil_cell(
    slide_id: str,
    idx: int,
    rng: random.Random,
    a_ref: float = 35.0,
    od_ref: float = 1.00,
    with_koilocytosis: bool = True,
) -> Dict[str, Any]:
    """
    Cria célula com morfometria formal de LSIL (TBS 2014, Cap. 6):
      - Aumento nuclear > 3.0x A_ref (ex: 3.35x a 4.10x -> 117 a 143 um²).
      - Citoplasma amplo e maduro (Ac > 350 um², N/C <= 0.42).
      - Coilocitose (halo perinuclear + binucleação) e/ou hipercromasia (OD_rel >= 1.38).
    """
    ratio_a = round(rng.uniform(3.35, 4.10), 3)
    nc = round(rng.uniform(0.20, 0.34), 3)
    ratio_od = round(rng.uniform(1.38, 1.58), 3)
    area_nuc = round(a_ref * ratio_a, 2)
    num_nuc = 2 if (with_koilocytosis and rng.random() > 0.35) else 1
    area_cell = round(max(420.0, (area_nuc * num_nuc) / nc), 2)
    solidity = round(rng.uniform(0.90, 0.94), 4)
    od = round(od_ref * ratio_od, 4)

    return {
        "instance_id": f"{slide_id}_CELL_{idx:03d}_LSIL",
        "patch_id": f"{slide_id}_P02",
        "bbox": make_bbox(idx, 60.0, 60.0),
        "cell_type_annotation": None,
        "is_reference_candidate": False,
        "area_nuclear": area_nuc,
        "area_cell": area_cell,
        "area_cytoplasmic": round(area_cell - area_nuc, 2),
        "solidity": solidity,
        "optical_density_mean": od,
        "chromatin_entropy": round(2.45 * rng.uniform(1.10, 1.22), 4),
        "num_nuclei": num_nuc,
        "solidity_cell": round(rng.uniform(0.91, 0.95), 4),
        "eccentricity_cell": round(rng.uniform(0.50, 0.70), 4),
        "circularity": round(rng.uniform(0.83, 0.89), 4),
        "aspect_ratio": round(rng.uniform(1.10, 1.24), 4),
        "cellular_maturity": "superficial",
        "has_perinuclear_halo": with_koilocytosis,
        "perinuclear_halo_ratio": round(rng.uniform(1.45, 1.85), 3) if with_koilocytosis else 1.0,
        "is_binucleated": (num_nuc > 1),
        "is_well_preserved": True,
        "is_poorly_preserved": False,
        "has_drying_artifact": False,
        "is_reparative": False,
        "is_atypical_metaplastic": False,
        "is_pleomorphic": False,
        "has_macronucleolus": False,
        "is_unequivocal_high_grade": False,
        "confidence": round(rng.uniform(0.93, 0.98), 3),
    }


def make_high_grade_cell(
    slide_id: str,
    idx: int,
    rng: random.Random,
    a_ref: float = 35.0,
    od_ref: float = 1.00,
    unequivocal: bool = False,
    atypical_metaplastic: bool = False,
    qualitatively_borderline_asch: bool = False,
) -> Dict[str, Any]:
    """
    Cria célula do Eixo Basal/Metaplásico (Candidata a HSIL ou ASC-H):
      - Razão N/C elevada (> 0.50; se inequívoca >= 0.72).
      - Contorno nuclear irregular: solidez <= 0.85 (Ic >= 0.15).
      - Hipercromasia acentuada: OD_rel >= 1.52.
      - Se `qualitatively_borderline_asch=True`: incerteza/preservação limítrofe que a torna CANDIDATA_ASC_H direto no Stage 2.
    """
    if unequivocal:
        nc = round(rng.uniform(0.72, 0.82), 3)
        solidity = round(rng.uniform(0.74, 0.81), 4)
        ratio_od = round(rng.uniform(1.68, 1.90), 3)
    elif qualitatively_borderline_asch:
        nc = round(rng.uniform(0.54, 0.62), 3)
        solidity = round(rng.uniform(0.84, 0.87), 4)
        ratio_od = round(rng.uniform(1.25, 1.45), 3)
    else:
        nc = round(rng.uniform(0.58, 0.72), 3)
        solidity = round(rng.uniform(0.78, 0.85), 4)
        ratio_od = round(rng.uniform(1.52, 1.75), 3)

    ratio_a = round(rng.uniform(1.65, 2.35), 3)
    area_nuc = round(a_ref * ratio_a, 2)
    area_cell = round(area_nuc / nc, 2)
    od = round(od_ref * ratio_od, 4)

    label_tag = "HSIL_CAND" if not qualitatively_borderline_asch else "ASCH_CAND"
    return {
        "instance_id": f"{slide_id}_CELL_{idx:03d}_{label_tag}",
        "patch_id": f"{slide_id}_P03",
        "bbox": make_bbox(idx, 36.0, 36.0),
        "cell_type_annotation": "metaplastic" if atypical_metaplastic else None,
        "is_reference_candidate": False,
        "area_nuclear": area_nuc,
        "area_cell": area_cell,
        "area_cytoplasmic": round(area_cell - area_nuc, 2),
        "solidity": solidity,
        "optical_density_mean": od,
        "chromatin_entropy": round(2.45 * rng.uniform(1.28, 1.48), 4),
        "num_nuclei": 1,
        "solidity_cell": round(rng.uniform(0.82, 0.89), 4),
        "eccentricity_cell": round(rng.uniform(0.55, 0.78), 4),
        "circularity": round(rng.uniform(0.72, 0.81), 4),
        "aspect_ratio": round(rng.uniform(1.18, 1.38), 4),
        "cellular_maturity": "parabasal",
        "has_perinuclear_halo": False,
        "is_binucleated": False,
        "is_well_preserved": True,
        "is_poorly_preserved": False,
        "has_drying_artifact": False,
        "classifier_uncertainty": 0.38 if qualitatively_borderline_asch else 0.04,
        "is_qualitatively_insufficient": qualitatively_borderline_asch,
        "is_reparative": False,
        "is_atypical_metaplastic": atypical_metaplastic,
        "is_pleomorphic": False,
        "has_macronucleolus": False,
        "is_unequivocal_high_grade": unequivocal,
        "confidence": round(rng.uniform(0.91, 0.98), 3),
    }


def make_lsil_borderline_downgrade_cell(
    slide_id: str,
    idx: int,
    a_ref: float = 35.0,
    od_ref: float = 1.00,
) -> Dict[str, Any]:
    """
    Cria célula escamosa madura com aumento nuclear limítrofe (> 3.0x porém mu_area_lsil < 0.55,
    ex: A_rel = 3.04x -> mu = 0.525) e hipercromasia (OD_rel = 1.42 >= 1.35), mas SEM efeito
    citopático clássico de HPV (sem halo e mononucleada).
    - Estágio 2: Candidata a LSIL (R2A_EPID_LSIL).
    - Estágio 3: Rebaixada deterministicamente para ASC-US pela Regra R5 (R5_LOW_GRADE_DOWNGRADE_ASCUS).
    """
    area_nuc = round(a_ref * 3.04, 2)
    area_cell = 450.0
    return {
        "instance_id": f"{slide_id}_CELL_{idx:03d}_LSIL_DOWNGRADE_ASCUS",
        "patch_id": f"{slide_id}_P02",
        "bbox": make_bbox(idx, 56.0, 56.0),
        "cell_type_annotation": None,
        "is_reference_candidate": False,
        "area_nuclear": area_nuc,
        "area_cell": area_cell,
        "area_cytoplasmic": round(area_cell - area_nuc, 2),
        "solidity": 0.925,
        "optical_density_mean": round(od_ref * 1.42, 4),
        "chromatin_entropy": 2.75,
        "num_nuclei": 1,
        "solidity_cell": 0.94,
        "eccentricity_cell": 0.52,
        "circularity": 0.87,
        "aspect_ratio": 1.12,
        "cellular_maturity": "superficial",
        "has_perinuclear_halo": False,
        "is_binucleated": False,
        "is_well_preserved": True,
        "is_poorly_preserved": False,
        "has_drying_artifact": False,
        "is_reparative": False,
        "is_atypical_metaplastic": False,
        "is_pleomorphic": False,
        "has_macronucleolus": False,
        "is_unequivocal_high_grade": False,
        "confidence": 0.95,
    }


def make_cec_cell(
    slide_id: str,
    idx: int,
    rng: random.Random,
    a_ref: float = 35.0,
    od_ref: float = 1.00,
    keratinizing_tadpole: bool = False,
) -> Dict[str, Any]:
    """
    Cria célula de Carcinoma Epidermoide Invasor (CEC - TBS 2014, Seção 6.2):
      - N/C > 0.50, irregularidade marcante de contorno (solidez <= 0.82), hipercromasia.
      - Se `keratinizing_tadpole=True`: célula bizarra em fibra/girino (aspect_ratio >= 2.4, is_pleomorphic=True).
      - Se `keratinizing_tadpole=False`: CEC não-queratinizante com macronucléolo proeminente em fundo de diátese.
    """
    nc = round(rng.uniform(0.58, 0.74), 3)
    solidity = round(rng.uniform(0.72, 0.82), 4)
    ratio_od = round(rng.uniform(1.62, 1.92), 3)
    ratio_a = round(rng.uniform(1.90, 2.80), 3)
    area_nuc = round(a_ref * ratio_a, 2)
    area_cell = round(area_nuc / nc, 2)
    od = round(od_ref * ratio_od, 4)

    return {
        "instance_id": f"{slide_id}_CELL_{idx:03d}_CEC",
        "patch_id": f"{slide_id}_P04",
        "bbox": make_bbox(idx, 55.0, 32.0),
        "cell_type_annotation": None,
        "is_reference_candidate": False,
        "area_nuclear": area_nuc,
        "area_cell": area_cell,
        "area_cytoplasmic": round(area_cell - area_nuc, 2),
        "solidity": solidity,
        "optical_density_mean": od,
        "chromatin_entropy": round(2.45 * rng.uniform(1.35, 1.60), 4),
        "num_nuclei": 1,
        "solidity_cell": round(rng.uniform(0.70, 0.84), 4),
        "eccentricity_cell": round(rng.uniform(0.82, 0.94), 4),
        "circularity": round(rng.uniform(0.55, 0.72), 4),
        "aspect_ratio": round(rng.uniform(2.45, 3.20), 4) if keratinizing_tadpole else round(rng.uniform(1.25, 1.55), 4),
        "cellular_maturity": "basal",
        "has_perinuclear_halo": False,
        "is_binucleated": False,
        "is_well_preserved": True,
        "is_poorly_preserved": False,
        "has_drying_artifact": False,
        "is_reparative": False,
        "is_atypical_metaplastic": False,
        "is_pleomorphic": keratinizing_tadpole,
        "has_macronucleolus": not keratinizing_tadpole,
        "is_unequivocal_high_grade": False,
        "confidence": round(rng.uniform(0.94, 0.99), 3),
    }


def build_30_stratified_slides() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Constrói os 30 JSONs de lâminas estratificadas e os respectivos registros de Ground Truth
    (tanto por lâmina quanto por célula individual).
    """
    rng = random.Random(2026)
    slides_payloads: List[Dict[str, Any]] = []
    gt_records: List[Dict[str, Any]] = []

    # Definição declarativa dos 30 cenários clínicos estratificados
    scenarios = [
        # ======================================================================
        # ESTRATO 1: CONTROLE DE QUALIDADE, PRÉ-ANALÍTICO E NILM (01 a 05)
        # ======================================================================
        {
            "idx": 1,
            "slide_id": "MOCK_SLIDE_01",
            "stratum": "E1_ADEQUABILIDADE_E_NILM",
            "split": "DEV_CALIBRATION",
            "title": "NILM Clássico em Citologia de Meio Líquido (CML)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 7200,
            "obscuration": 12.0,
            "zt_count": 18,
            "ref_count": 6,
            "extra_cells": [],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["NILM"],
            "rationale": "Lâmina CML com 7.200 células (>= 5.000), ZT representada (18 células) e 6 células intermediárias normais de referência sem atipias.",
        },
        {
            "idx": 2,
            "slide_id": "MOCK_SLIDE_02",
            "stratum": "E1_ADEQUABILIDADE_E_NILM",
            "split": "DEV_CALIBRATION",
            "title": "NILM em Convencional (CPS) com Reparo Típico e Microbiologia",
            "specimen_type": "CONVENTIONAL",
            "cellularity": 9600,
            "obscuration": 35.0,
            "zt_count": 14,
            "organisms": ["Candida", "Trichomonas vaginalis"],
            "reactive": ["Inflamação", "Reparo"],
            "ref_count": 5,
            "extra_cells": [("REPAIR_NILM", 2)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["NILM"],
            "rationale": "Amostra convencional satisfatória (9.600 >= 8.000) com organismos e 2 células em reparo típico (is_reparative=True), que não devem gerar falso-positivo neoplásico.",
        },
        {
            "idx": 3,
            "slide_id": "MOCK_SLIDE_03",
            "stratum": "E1_ADEQUABILIDADE_E_NILM",
            "split": "TEST_HOLDOUT",
            "title": "NILM com Células Endometriais Benignas em Mulher >= 45 Anos",
            "specimen_type": "LIQUID_BASED",
            "patient_age": 54,
            "has_endometrial_cells": True,
            "endometrial_cells_count": 8,
            "is_endometrial_cytologically_benign": True,
            "cellularity": 6400,
            "obscuration": 18.0,
            "zt_count": 12,
            "ref_count": 6,
            "extra_cells": [],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["NILM"],
            "rationale": "Mulher de 54 anos (>= 45) com células endometriais citologicamente benignas. Emite NILM com categorização geral OUTRO (endometriais >= 45 anos).",
        },
        {
            "idx": 4,
            "slide_id": "MOCK_SLIDE_04",
            "stratum": "E1_ADEQUABILIDADE_E_NILM",
            "split": "TEST_HOLDOUT",
            "title": "Amostra Insatisfatória por Hipocelularidade e Obscurecimento (Sem Atipia)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 1950,
            "obscuration": 84.0,
            "zt_count": 4,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [],
            "expected_adequacy": "INSATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": [],
            "rationale": "Amostra puramente normal (NILM) com celularidade escamosa insuficiente (1.950 < 5.000) e obscurecimento > 75% (84%). Bloqueada na Camada A como INSATISFATÓRIA.",
        },
        {
            "idx": 5,
            "slide_id": "MOCK_SLIDE_05",
            "stratum": "E1_ADEQUABILIDADE_E_NILM",
            "split": "TEST_HOLDOUT",
            "title": "Amostra Rejeitada no Portão Pré-Analítico (Lâmina Quebrada)",
            "specimen_type": "CONVENTIONAL",
            "is_broken": True,
            "cellularity": 0,
            "obscuration": 0.0,
            "zt_count": 0,
            "ref_count": 0,
            "extra_cells": [],
            "clusters": [],
            "expected_adequacy": "INSATISFATÓRIA PARA AVALIAÇÃO — AMOSTRA REJEITADA / NÃO PROCESSADA",
            "expected_revocation": False,
            "expected_categories": [],
            "rationale": "Lâmina danificada irreparavelmente no recebimento (is_broken=True). Rejeitada no Estágio 0 sem processamento morfológico.",
        },

        # ======================================================================
        # ESTRATO 2: EIXO EPIDÉRMICO DE BAIXO GRAU — ASC-US E LSIL (06 a 10)
        # ======================================================================
        {
            "idx": 6,
            "slide_id": "MOCK_SLIDE_06",
            "stratum": "E2_EPIDERMICO_BAIXO_GRAU",
            "split": "DEV_CALIBRATION",
            "title": "ASC-US Clássico por Cariomegalia Moderada (2.5x a 3.0x A_ref)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 6800,
            "obscuration": 20.0,
            "zt_count": 15,
            "ref_count": 5,
            "extra_cells": [("ASC-US", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-US"],
            "rationale": "Presença de 3 células escamosas maduras com aumento nuclear entre 2.5x e 3.0x A_ref, razão N/C discreta e hipercromasia leve (TBS 2014, Cap. 5).",
        },
        {
            "idx": 7,
            "slide_id": "MOCK_SLIDE_07",
            "stratum": "E2_EPIDERMICO_BAIXO_GRAU",
            "split": "TEST_HOLDOUT",
            "title": "ASC-US por Roteamento de Dessecamento/Incerteza em Célula Aumentada (Regra R5)",
            "specimen_type": "CONVENTIONAL",
            "cellularity": 8900,
            "obscuration": 30.0,
            "zt_count": 12,
            "ref_count": 5,
            "extra_cells": [("ASC-US_DRYING", 2)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-US"],
            "rationale": "Duas células maduras com A_rel > 3.0x, porém afetadas por artefato de dessecamento e incerteza do classificador. Roteadas deterministicamente para ASC-US.",
        },
        {
            "idx": 8,
            "slide_id": "MOCK_SLIDE_08",
            "stratum": "E2_EPIDERMICO_BAIXO_GRAU",
            "split": "DEV_CALIBRATION",
            "title": "LSIL Clássico com Coilocitose e Binucleação por HPV",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 7500,
            "obscuration": 15.0,
            "zt_count": 22,
            "ref_count": 5,
            "extra_cells": [("LSIL_HPV", 4)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["LSIL"],
            "rationale": "Quatro células maduras exibindo cariomegalia acentuada (A_rel > 3.3x), halo perinuclear típico (coilocitose) e binucleação (TBS 2014, Cap. 6).",
        },
        {
            "idx": 9,
            "slide_id": "MOCK_SLIDE_09",
            "stratum": "E2_EPIDERMICO_BAIXO_GRAU",
            "split": "TEST_HOLDOUT",
            "title": "LSIL com Supressão Hierárquica de ASC-US Concomitante (Regra R2)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 6200,
            "obscuration": 22.0,
            "zt_count": 11,
            "ref_count": 5,
            "extra_cells": [("ASC-US", 2), ("LSIL_NO_HALO", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["LSIL"],
            "rationale": "Coexistência de 2 células ASC-US e 3 células LSIL francas (A_rel > 3.4x e H_rel > 1.40). Pela Regra R2, LSIL suprime ASC-US no laudo final.",
        },
        {
            "idx": 10,
            "slide_id": "MOCK_SLIDE_10",
            "stratum": "E2_EPIDERMICO_BAIXO_GRAU",
            "split": "TEST_HOLDOUT",
            "title": "LSIL em Amostra Hipocelular/Obscurecida com Revogação de Insatisfatoriedade (Camada A)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 1600,
            "obscuration": 82.0,
            "zt_count": 0,
            "ref_count": 5,
            "extra_cells": [("LSIL_HPV", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": True,
            "expected_categories": ["LSIL"],
            "rationale": "Apesar da celularidade < 5.000 (1.600) e obscurecimento de 82%, a detecção de células de LSIL revoga a insatisfatoriedade (TBS 2014, Cap. 1).",
        },

        # ======================================================================
        # ESTRATO 3: EIXO BASAL / METAPLÁSICO — ASC-H E REGRA R3 (11 a 15)
        # ======================================================================
        {
            "idx": 11,
            "slide_id": "MOCK_SLIDE_11",
            "stratum": "E3_BASAL_ASCH_E_REGRA_R3",
            "split": "DEV_CALIBRATION",
            "title": "ASC-H por Insuficiência Quantitativa na Regra R5 (4 células < 10)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 6900,
            "obscuration": 18.0,
            "zt_count": 16,
            "ref_count": 5,
            "extra_cells": [("HG_CAND_TO_ASCH", 4)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-H"],
            "rationale": "Quatro células com morfologia de alto grau (N/C > 0.58, solidez <= 0.85, H_rel >= 1.52), mas abaixo do limiar populacional (4 < 10) e sem flag inequívoca -> rebaixadas para ASC-H (Regra R5).",
        },
        {
            "idx": 12,
            "slide_id": "MOCK_SLIDE_12",
            "stratum": "E3_BASAL_ASCH_E_REGRA_R3",
            "split": "DEV_CALIBRATION",
            "title": "ASC-H por Metaplasia Escamosa Imatura Atípica (Imitador Morfológico)",
            "specimen_type": "CONVENTIONAL",
            "cellularity": 9100,
            "obscuration": 28.0,
            "zt_count": 20,
            "ref_count": 5,
            "extra_cells": [("ASCH_METAPLASTIC", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-H"],
            "rationale": "Três células metaplásicas imaturas atípicas com N/C > 0.55. Enquadradas em ASC-H com alerta de diagnóstico diferencial contra metaplasia imatura.",
        },
        {
            "idx": 13,
            "slide_id": "MOCK_SLIDE_13",
            "stratum": "E3_BASAL_ASCH_E_REGRA_R3",
            "split": "TEST_HOLDOUT",
            "title": "ASC-H em Lâmina Atrófica sem Certeza Inequívoca (Blindagem contra Falso HSIL)",
            "specimen_type": "LIQUID_BASED",
            "is_atrophic": True,
            "cellularity": 5400,
            "obscuration": 20.0,
            "zt_count": 8,
            "ref_count": 5,
            "extra_cells": [("HG_CAND_TO_ASCH", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-H"],
            "rationale": "Fundo atrófico (is_atrophic=True) com 3 células de alta razão N/C sem estigma inequívoco. Retido em ASC-H com alerta de atrofia mimetizadora.",
        },
        {
            "idx": 14,
            "slide_id": "MOCK_SLIDE_14",
            "stratum": "E3_BASAL_ASCH_E_REGRA_R3",
            "split": "TEST_HOLDOUT",
            "title": "ASC-H por Qualidade Limítrofe + Supressão de ASC-US (Regra R2)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 6100,
            "obscuration": 24.0,
            "zt_count": 13,
            "ref_count": 5,
            "extra_cells": [("ASC-US", 2), ("ASCH_BORDERLINE", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-H"],
            "rationale": "Presença simultânea de 2 células ASC-US e 3 células ASC-H qualitativas. Pela Regra R2, ASC-H suprime ASC-US no laudo final.",
        },
        {
            "idx": 15,
            "slide_id": "MOCK_SLIDE_15",
            "stratum": "E3_BASAL_ASCH_E_REGRA_R3",
            "split": "TEST_HOLDOUT",
            "title": "Coexistência Legítima LSIL + ASC-H na Mesma Lâmina (Regra R3)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 7800,
            "obscuration": 16.0,
            "zt_count": 19,
            "ref_count": 5,
            "extra_cells": [("LSIL_HPV", 3), ("HG_CAND_TO_ASCH", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["LSIL", "ASC-H"],
            "rationale": "Exceção legítima obrigatória da Regra R3: população de LSIL clássica acompanhada de foco suspeito de alto grau (ASC-H). Ambas devem constar no laudo.",
        },

        # ======================================================================
        # ESTRATO 4: LESÃO DE ALTO GRAU DEFINITIVA — HSIL (16 a 20)
        # ======================================================================
        {
            "idx": 16,
            "slide_id": "MOCK_SLIDE_16",
            "stratum": "E4_ALTO_GRAU_HSIL",
            "split": "DEV_CALIBRATION",
            "title": "HSIL Confirmado por Contagem Populacional Consolidada (11 células >= 10)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 8100,
            "obscuration": 19.0,
            "zt_count": 21,
            "ref_count": 5,
            "extra_cells": [("HSIL_CONFIRMED", 11)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["HSIL"],
            "rationale": "Onze células com morfometria clássica de alto grau (N/C > 0.58, solidez <= 0.85, H_rel >= 1.52). Atinge o limiar populacional >= 10 da Regra R5, confirmando HSIL.",
        },
        {
            "idx": 17,
            "slide_id": "MOCK_SLIDE_17",
            "stratum": "E4_ALTO_GRAU_HSIL",
            "split": "DEV_CALIBRATION",
            "title": "HSIL Confirmado por Célula Inequívoca em Baixa Contagem (Regra R5 Situação 1)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 6300,
            "obscuration": 14.0,
            "zt_count": 15,
            "ref_count": 5,
            "extra_cells": [("HSIL_UNEQUIVOCAL", 2)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["HSIL"],
            "rationale": "Apenas 2 células de alto grau, porém com estigma morfológico inequívoco (is_unequivocal_high_grade=True, N/C > 0.72, solidez < 0.80). Confirma HSIL diretamente.",
        },
        {
            "idx": 18,
            "slide_id": "MOCK_SLIDE_18",
            "stratum": "E4_ALTO_GRAU_HSIL",
            "split": "TEST_HOLDOUT",
            "title": "HSIL Suprimindo LSIL e ASC-US Concomitantes (Regra R1/R2)",
            "specimen_type": "CONVENTIONAL",
            "cellularity": 9200,
            "obscuration": 25.0,
            "zt_count": 17,
            "ref_count": 5,
            "extra_cells": [("ASC-US", 2), ("LSIL_HPV", 2), ("HSIL_CONFIRMED", 10)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["HSIL"],
            "rationale": "Presença de ASC-US, LSIL e 10 células de HSIL. Pelas Regras R1 e R2, HSIL domina a linhagem escamosa e suprime as lesões de menor grau.",
        },
        {
            "idx": 19,
            "slide_id": "MOCK_SLIDE_19",
            "stratum": "E4_ALTO_GRAU_HSIL",
            "split": "TEST_HOLDOUT",
            "title": "HSIL em Preparo Convencional Hipocelular com Revogação de Insatisfatoriedade",
            "specimen_type": "CONVENTIONAL",
            "cellularity": 3800,
            "obscuration": 40.0,
            "zt_count": 6,
            "ref_count": 5,
            "extra_cells": [("HSIL_CONFIRMED", 10)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": True,
            "expected_categories": ["HSIL"],
            "rationale": "Preparo convencional com 3.800 células (< 8.000 exigidos para CPS), porém com 10 células de HSIL. Revoga insatisfatoriedade e confirma HSIL.",
        },
        {
            "idx": 20,
            "slide_id": "MOCK_SLIDE_20",
            "stratum": "E4_ALTO_GRAU_HSIL",
            "split": "TEST_HOLDOUT",
            "title": "HSIL com Características Suspeitas de Invasão (Fundo de Diátese s/ Macronucléolo)",
            "specimen_type": "LIQUID_BASED",
            "has_tumor_diathesis": True,
            "cellularity": 7100,
            "obscuration": 45.0,
            "zt_count": 12,
            "ref_count": 5,
            "extra_cells": [("HSIL_SUSPECT_INV", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["HSIL com características suspeitas de invasão"],
            "rationale": "Células de alto grau (N/C > 0.58, contorno irregular e hipercromasia) em fundo com diátese tumoral, mas sem macronucléolos nem pleomorfismo em fibra/girino (TBS 2014, Seção 6.1).",
        },

        # ======================================================================
        # ESTRATO 5: MALIGNIDADE ESCAMOSA INVASORA — CEC (21 a 25)
        # ======================================================================
        {
            "idx": 21,
            "slide_id": "MOCK_SLIDE_21",
            "stratum": "E5_CARCINOMA_EPIDERMOIDE_CEC",
            "split": "DEV_CALIBRATION",
            "title": "CEC Não-Queratinizante Clássico (Macronucléolos + Diátese Tumoral)",
            "specimen_type": "LIQUID_BASED",
            "has_tumor_diathesis": True,
            "cellularity": 7400,
            "obscuration": 48.0,
            "zt_count": 10,
            "ref_count": 5,
            "extra_cells": [("CEC_NON_KERAT", 4)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["CEC"],
            "rationale": "Quatro células malignas com alta razão N/C, macronucléolos proeminentes e diátese tumoral de fundo (TBS 2014, Seção 6.2).",
        },
        {
            "idx": 22,
            "slide_id": "MOCK_SLIDE_22",
            "stratum": "E5_CARCINOMA_EPIDERMOIDE_CEC",
            "split": "DEV_CALIBRATION",
            "title": "CEC Queratinizante Clássico (Células em Fibra/Girino com Aspect Ratio >= 2.2)",
            "specimen_type": "CONVENTIONAL",
            "has_tumor_diathesis": False,
            "cellularity": 8600,
            "obscuration": 32.0,
            "zt_count": 11,
            "ref_count": 5,
            "extra_cells": [("CEC_KERAT", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["CEC"],
            "rationale": "Três células com pleomorfismo bizarro em fibra/girino (is_pleomorphic=True, aspect_ratio >= 2.45) e N/C > 0.50, diagnóstico de CEC queratinizante mesmo sem diátese.",
        },
        {
            "idx": 23,
            "slide_id": "MOCK_SLIDE_23",
            "stratum": "E5_CARCINOMA_EPIDERMOIDE_CEC",
            "split": "TEST_HOLDOUT",
            "title": "CEC Suprimindo HSIL e LSIL na Mesma Lâmina (Topo da Hierarquia Escamosa)",
            "specimen_type": "LIQUID_BASED",
            "has_tumor_diathesis": True,
            "cellularity": 7900,
            "obscuration": 42.0,
            "zt_count": 14,
            "ref_count": 5,
            "extra_cells": [("LSIL_HPV", 2), ("HSIL_UNEQUIVOCAL", 2), ("CEC_NON_KERAT", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["CEC"],
            "rationale": "Presença simultânea de LSIL, HSIL inequívoco e CEC. Pelas Regras R1 e R2, o grau máximo invasor (CEC) suprime todas as lesões precursoras intraepiteliais.",
        },
        {
            "idx": 24,
            "slide_id": "MOCK_SLIDE_24",
            "stratum": "E5_CARCINOMA_EPIDERMOIDE_CEC",
            "split": "TEST_HOLDOUT",
            "title": "CEC em Lâmina com 88% de Obscurecimento Hemorrágico (Revogação Camada A)",
            "specimen_type": "CONVENTIONAL",
            "has_tumor_diathesis": True,
            "cellularity": 4200,
            "obscuration": 88.0,
            "zt_count": 5,
            "ref_count": 5,
            "extra_cells": [("CEC_NON_KERAT", 3)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": True,
            "expected_categories": ["CEC"],
            "rationale": "Amostra com sangramento maciço (88% de obscurecimento) e celularidade reduzida, porém com 3 células francas de CEC. Revoga insatisfatoriedade para não omitir câncer invasor.",
        },
        {
            "idx": 25,
            "slide_id": "MOCK_SLIDE_25",
            "stratum": "E5_CARCINOMA_EPIDERMOIDE_CEC",
            "split": "TEST_HOLDOUT",
            "title": "CEC Misto (Queratinizante + Não-Queratinizante com Diátese)",
            "specimen_type": "LIQUID_BASED",
            "has_tumor_diathesis": True,
            "cellularity": 6700,
            "obscuration": 52.0,
            "zt_count": 9,
            "ref_count": 5,
            "extra_cells": [("CEC_KERAT", 2), ("CEC_NON_KERAT", 2)],
            "clusters": [],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["CEC"],
            "rationale": "Combinação de células em girino queratinizantes e células com macronucléolo em diátese tumoral, fechando CEC de forma unânime.",
        },

        # ======================================================================
        # ESTRATO 6: LINHAGEM GLANDULAR E LESÕES SINCRÔNICAS R4 (26 a 30)
        # ======================================================================
        {
            "idx": 26,
            "slide_id": "MOCK_SLIDE_26",
            "stratum": "E6_GLANDULAR_E_SINCRONICAS_R4",
            "split": "DEV_CALIBRATION",
            "title": "AGC Favorecendo Neoplasia Isolado (Cluster 3D com Atipia Marcante)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 7100,
            "obscuration": 15.0,
            "zt_count": 24,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_26_CL01_AGC_FN",
                    "patch_id": "MOCK_SLIDE_26_P04",
                    "bbox": make_bbox(20, 95.0, 85.0),
                    "num_cells": 16,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.44,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.45,
                    "has_mitoses": False,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.48,
                    "is_well_preserved": True,
                    "confidence": 0.94,
                    "expected_cluster_category": "AGC favorecendo neoplasia",
                },
                {
                    "cluster_id": "MOCK_SLIDE_26_CL02_ADENO_DOWNGRADE_ARTIFACT",
                    "patch_id": "MOCK_SLIDE_26_P04",
                    "bbox": make_bbox(21, 95.0, 85.0),
                    "num_cells": 14,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.42,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.40,
                    "has_mitoses": False,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": True,
                    "has_dirty_background_diathesis": False,
                    "has_drying_artifact": True,
                    "is_poorly_preserved": True,
                    "is_well_preserved": False,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.45,
                    "confidence": 0.85,
                    "expected_cluster_category": "AGC favorecendo neoplasia",
                },
                {
                    "cluster_id": "MOCK_SLIDE_26_CL03_AIS_DOWNGRADE_UNCERTAINTY",
                    "patch_id": "MOCK_SLIDE_26_P04",
                    "bbox": make_bbox(22, 95.0, 85.0),
                    "num_cells": 15,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.43,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": True,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 2.05,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": False,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "classifier_uncertainty": 0.45,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.46,
                    "is_well_preserved": True,
                    "confidence": 0.82,
                    "expected_cluster_category": "AGC favorecendo neoplasia",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["AGC favorecendo neoplasia"],
            "rationale": "Células escamosas normais + 3 clusters glandulares convergindo para AGC favorecendo neoplasia (incluindo retenções de segurança R2B_GLAND_ARTIFACT_UNCERTAINTY_DOWNGRADE e R2B_GLAND_AIS_ARTIFACT_UNCERTAINTY_DOWNGRADE).",
        },
        {
            "idx": 27,
            "slide_id": "MOCK_SLIDE_27",
            "stratum": "E6_GLANDULAR_E_SINCRONICAS_R4",
            "split": "DEV_CALIBRATION",
            "title": "Adenocarcinoma In Situ Endocervical (AIS — Feathering, Mitoses e Alongamento)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 7600,
            "obscuration": 14.0,
            "zt_count": 28,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_27_CL01_AIS",
                    "patch_id": "MOCK_SLIDE_27_P04",
                    "bbox": make_bbox(20, 110.0, 90.0),
                    "num_cells": 22,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.46,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": True,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 2.15,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": True,
                    "has_marked_nuclear_atypia": False,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.55,
                    "is_well_preserved": True,
                    "confidence": 0.96,
                    "expected_cluster_category": "AIS",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["AIS"],
            "rationale": "Cluster glandular com perda de favo de mel, feathering, rosetas, figuras de mitose, corpos apoptóticos e alongamento nuclear 2.15 (>= 1.80), fechando AIS (TBS 2014, Seção 7.4).",
        },
        {
            "idx": 28,
            "slide_id": "MOCK_SLIDE_28",
            "stratum": "E6_GLANDULAR_E_SINCRONICAS_R4",
            "split": "TEST_HOLDOUT",
            "title": "Adenocarcinoma Endocervical Invasor (Macronucléolos + Diátese em Cluster 3D)",
            "specimen_type": "LIQUID_BASED",
            "has_tumor_diathesis": True,
            "cellularity": 6900,
            "obscuration": 38.0,
            "zt_count": 19,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_28_CL01_ADENO",
                    "patch_id": "MOCK_SLIDE_28_P04",
                    "bbox": make_bbox(20, 120.0, 95.0),
                    "num_cells": 25,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.52,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.60,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": True,
                    "has_dirty_background_diathesis": True,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.65,
                    "is_well_preserved": True,
                    "confidence": 0.97,
                    "expected_cluster_category": "Adenocarcinoma endocervical",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["Adenocarcinoma endocervical"],
            "rationale": "Aglomerado glandular 3D com macronucléolos proeminentes, atipia nuclear marcante, diátese tumoral e origem endocervical (TBS 2014, Seção 7.5).",
        },
        {
            "idx": 29,
            "slide_id": "MOCK_SLIDE_29",
            "stratum": "E6_GLANDULAR_E_SINCRONICAS_R4",
            "split": "TEST_HOLDOUT",
            "title": "Lesão Mista Sincrônica: LSIL + AGC Endocervical (Regra R4)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 8200,
            "obscuration": 17.0,
            "zt_count": 22,
            "ref_count": 5,
            "extra_cells": [("LSIL_HPV", 3)],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_29_CL01_AGC_ENDO",
                    "patch_id": "MOCK_SLIDE_29_P04",
                    "bbox": make_bbox(20, 90.0, 80.0),
                    "num_cells": 14,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.34,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": False,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.40,
                    "has_mitoses": False,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": False,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.42,
                    "is_well_preserved": True,
                    "confidence": 0.92,
                    "expected_cluster_category": "AGC (origem endocervical)",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["LSIL", "AGC (origem endocervical)"],
            "rationale": "Pela Regra R4 (Independência entre Linhagens), a presença de coilócitos escamosos (LSIL) e de aglomerado glandular atípico endocervical emite ambos no laudo.",
        },
        {
            "idx": 30,
            "slide_id": "MOCK_SLIDE_30",
            "stratum": "E6_GLANDULAR_E_SINCRONICAS_R4",
            "split": "TEST_HOLDOUT",
            "title": "Lesão Mista Sincrônica de Alto Grau: HSIL + AIS (Regra R4 Duplo Alto Grau)",
            "specimen_type": "LIQUID_BASED",
            "cellularity": 8500,
            "obscuration": 16.0,
            "zt_count": 26,
            "ref_count": 5,
            "extra_cells": [("HSIL_CONFIRMED", 10)],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_30_CL01_AIS",
                    "patch_id": "MOCK_SLIDE_30_P04",
                    "bbox": make_bbox(25, 105.0, 88.0),
                    "num_cells": 20,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.45,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": True,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 2.05,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": True,
                    "has_marked_nuclear_atypia": False,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": "endocervical",
                    "optical_density_mean": 1.52,
                    "is_well_preserved": True,
                    "confidence": 0.96,
                    "expected_cluster_category": "AIS",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["HSIL", "AIS"],
            "rationale": "Coexistência sincrônica clássica de lesão intraepitelial escamosa de alto grau (10 células HSIL) e Adenocarcinoma in situ endocervical (AIS). Preserva ambos pela Regra R4.",
        },

        # ======================================================================
        # ESTRATO 7: COMPLETUDE TAXONÔMICA MÍNIMA (100% CATEGORIAS & REGRAS - 31 a 35)
        # ======================================================================
        {
            "idx": 31,
            "slide_id": "MOCK_SLIDE_31",
            "stratum": "E7_COMPLETUDE_TAXONOMICA_RARA",
            "split": "DEV_CALIBRATION",
            "title": "AGC NOS + Rebaixamento de LSIL s/ HPV Limítrofe p/ ASC-US (R5) + Preparo Não Especificado",
            "specimen_type": None,
            "cellularity": 6800,
            "obscuration": 15.0,
            "zt_count": 14,
            "ref_count": 5,
            "extra_cells": [("LSIL_BORDERLINE_DOWNGRADE", 1)],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_31_CL01_AGC_NOS",
                    "patch_id": "MOCK_SLIDE_31_P04",
                    "bbox": make_bbox(20, 90.0, 80.0),
                    "num_cells": 12,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.34,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": False,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.38,
                    "has_mitoses": False,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": False,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": None,
                    "optical_density_mean": 1.42,
                    "is_well_preserved": True,
                    "confidence": 0.91,
                    "expected_cluster_category": "AGC (sem outra especificação / NOS)",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["ASC-US", "AGC (sem outra especificação / NOS)"],
            "rationale": "Cobre 3 casos normativos simultâneos: preparo não especificado (R_STAGE0_SPECIMEN_TYPE_UNSPECIFIED), rebaixamento de candidata a LSIL sem coilocitose e com grau fuzzy mu_area < 0.55 para ASC-US (R5_LOW_GRADE_DOWNGRADE_ASCUS) e cluster AGC sem origem especificada (R2B_GLAND_AGC_NOS).",
        },
        {
            "idx": 32,
            "slide_id": "MOCK_SLIDE_32",
            "stratum": "E7_COMPLETUDE_TAXONOMICA_RARA",
            "split": "DEV_CALIBRATION",
            "title": "AGC de Origem Endometrial (Cluster + Endometriais Atípicas) + Células Glandulares Pós-Histerectomia",
            "specimen_type": "LIQUID_BASED",
            "patient_age": 58,
            "has_endometrial_cells": True,
            "endometrial_cells_count": 6,
            "is_endometrial_cytologically_benign": False,
            "patient_is_post_hysterectomy": True,
            "has_post_hysterectomy_benign_glandular_cells": True,
            "cellularity": 6400,
            "obscuration": 20.0,
            "zt_count": 0,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_32_CL01_AGC_ENDOMETRIAL",
                    "patch_id": "MOCK_SLIDE_32_P04",
                    "bbox": make_bbox(20, 85.0, 80.0),
                    "num_cells": 10,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.35,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": False,
                    "has_palisading": False,
                    "nuclear_elongation_ratio": 1.30,
                    "has_mitoses": False,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": False,
                    "has_macronucleoli": False,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": "endometrial",
                    "optical_density_mean": 1.44,
                    "is_well_preserved": True,
                    "confidence": 0.93,
                    "expected_cluster_category": "AGC (origem endometrial)",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["AGC (origem endometrial)"],
            "rationale": "Cobre AGC de origem endometrial por cluster (R2B_GLAND_AGC_ENDOMETRIAL) e por células endometriais atípicas (R2B_GLAND_AGC_ENDOMETRIAL_ATYPICAL), além do qualificador obrigatório de células glandulares pós-histerectomia (R_POST_HYSTERECTOMY_GLANDULAR_CELLS).",
        },
        {
            "idx": 33,
            "slide_id": "MOCK_SLIDE_33",
            "stratum": "E7_COMPLETUDE_TAXONOMICA_RARA",
            "split": "TEST_HOLDOUT",
            "title": "Coexistência de Adenocarcinoma Endometrial e Extrauterino + Endometriais Fisiológicas na Menstruação",
            "specimen_type": "LIQUID_BASED",
            "patient_age": 46,
            "is_menstrual_phase": True,
            "has_endometrial_cells": True,
            "endometrial_cells_count": 5,
            "is_endometrial_cytologically_benign": True,
            "has_tumor_diathesis": True,
            "cellularity": 7100,
            "obscuration": 32.0,
            "zt_count": 15,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_33_CL01_ADENO_ENDOMETRIAL",
                    "patch_id": "MOCK_SLIDE_33_P04",
                    "bbox": make_bbox(20, 110.0, 90.0),
                    "num_cells": 18,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.50,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": False,
                    "nuclear_elongation_ratio": 1.45,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": True,
                    "has_dirty_background_diathesis": True,
                    "glandular_origin": "endometrial",
                    "optical_density_mean": 1.62,
                    "is_well_preserved": True,
                    "confidence": 0.96,
                    "expected_cluster_category": "Adenocarcinoma endometrial",
                },
                {
                    "cluster_id": "MOCK_SLIDE_33_CL02_ADENO_EXTRAUTERINE",
                    "patch_id": "MOCK_SLIDE_33_P04",
                    "bbox": make_bbox(21, 110.0, 90.0),
                    "num_cells": 16,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.48,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": False,
                    "nuclear_elongation_ratio": 1.42,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": True,
                    "has_dirty_background_diathesis": False,
                    "glandular_origin": "extrauterino",
                    "optical_density_mean": 1.60,
                    "is_well_preserved": True,
                    "confidence": 0.95,
                    "expected_cluster_category": "Adenocarcinoma extrauterino",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["Adenocarcinoma endometrial", "Adenocarcinoma extrauterino"],
            "rationale": "Preservação simultânea de origens anatômicas distintas de mesmo nível/especificidade (Adenocarcinoma endometrial + extrauterino) e regra de células endometriais benignas fisiológicas durante fase menstrual em mulher >= 45 anos (R_ENDOMETRIAL_CELLS_MENSTRUAL_PHYSIOLOGICAL).",
        },
        {
            "idx": 34,
            "slide_id": "MOCK_SLIDE_34",
            "stratum": "E7_COMPLETUDE_TAXONOMICA_RARA",
            "split": "TEST_HOLDOUT",
            "title": "Adenocarcinoma Invasor Genérico + Outras Neoplasias Malignas Não-Epiteliais (Regra R4)",
            "specimen_type": "LIQUID_BASED",
            "has_tumor_diathesis": True,
            "has_other_malignant_neoplasms": True,
            "other_malignant_neoplasms_details": "Melanoma maligno metastático",
            "cellularity": 6900,
            "obscuration": 36.0,
            "zt_count": 14,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_34_CL01_ADENO_GENERIC",
                    "patch_id": "MOCK_SLIDE_34_P04",
                    "bbox": make_bbox(20, 115.0, 92.0),
                    "num_cells": 20,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.51,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.55,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": True,
                    "has_dirty_background_diathesis": True,
                    "glandular_origin": None,
                    "optical_density_mean": 1.64,
                    "is_well_preserved": True,
                    "confidence": 0.96,
                    "expected_cluster_category": "Adenocarcinoma",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["Adenocarcinoma", "Outras neoplasias malignas"],
            "rationale": "Cobre a categoria Adenocarcinoma genérico e a categoria Outras neoplasias malignas não-epiteliais (R4_OTHER_MALIGNANT_NEOPLASMS, TBS 2014 Seção 5.4.3) coexistindo pela Regra R4.",
        },
        {
            "idx": 35,
            "slide_id": "MOCK_SLIDE_35",
            "stratum": "E7_COMPLETUDE_TAXONOMICA_RARA",
            "split": "TEST_HOLDOUT",
            "title": "Adenocarcinoma NOS + Células Endometriais Benignas Fisiológicas em Fase Menstrual (>= 45 anos)",
            "specimen_type": "LIQUID_BASED",
            "patient_age": 47,
            "is_menstrual_phase": True,
            "has_endometrial_cells": True,
            "endometrial_cells_count": 5,
            "is_endometrial_cytologically_benign": True,
            "has_tumor_diathesis": True,
            "cellularity": 7300,
            "obscuration": 29.0,
            "zt_count": 16,
            "ref_count": 5,
            "extra_cells": [],
            "clusters": [
                {
                    "cluster_id": "MOCK_SLIDE_35_CL01_ADENO_NOS",
                    "patch_id": "MOCK_SLIDE_35_P04",
                    "bbox": make_bbox(20, 112.0, 90.0),
                    "num_cells": 19,
                    "is_3d_overlapping": True,
                    "nuclear_overlapping_ratio": 0.49,
                    "is_hyperchromatic_crowded_group": True,
                    "loss_of_honeycomb": True,
                    "has_feathering": False,
                    "has_rosettes": True,
                    "has_palisading": True,
                    "nuclear_elongation_ratio": 1.52,
                    "has_mitoses": True,
                    "has_apoptotic_bodies": False,
                    "has_marked_nuclear_atypia": True,
                    "has_macronucleoli": True,
                    "has_dirty_background_diathesis": True,
                    "glandular_origin": "sem outra especificação (NOS)",
                    "optical_density_mean": 1.63,
                    "is_well_preserved": True,
                    "confidence": 0.95,
                    "expected_cluster_category": "Adenocarcinoma (sem outra especificação / NOS)",
                }
            ],
            "expected_adequacy": "SATISFATÓRIA PARA AVALIAÇÃO",
            "expected_revocation": False,
            "expected_categories": ["Adenocarcinoma (sem outra especificação / NOS)"],
            "rationale": "Cobre a subcategoria formal Adenocarcinoma (sem outra especificação / NOS) com nível de especificidade intermediário (2) na resolução determinística glandular.",
        },
    ]

    for sc in scenarios:
        slide_id = sc["slide_id"]
        cells_list: List[Dict[str, Any]] = []
        cell_gt_list: List[Dict[str, Any]] = []
        cell_counter = 1

        # 1. Gera células intermediárias normais de referência
        for _ in range(sc["ref_count"]):
            c = make_reference_intermediate_cell(slide_id, cell_counter, rng)
            cells_list.append(c)
            cell_gt_list.append({
                "instance_id": c["instance_id"],
                "expected_stage2_class": "NILM",
                "expected_stage3_class": "NILM",
                "cell_role": "reference_intermediate_nilm",
            })
            cell_counter += 1

        # 2. Gera células adicionais conforme o cenário
        for kind, count in sc["extra_cells"]:
            for _ in range(count):
                if kind == "REPAIR_NILM":
                    c = make_high_grade_cell(slide_id, cell_counter, rng)
                    c["instance_id"] = f"{slide_id}_CELL_{cell_counter:03d}_REPAIR_NILM"
                    c["is_reparative"] = True
                    exp_s2, exp_s3 = "NILM", "NILM"
                elif kind == "ASC-US":
                    c = make_ascus_cell(slide_id, cell_counter, rng, drying_routed=False)
                    exp_s2, exp_s3 = "ASC-US", "ASC-US"
                elif kind == "ASC-US_DRYING":
                    c = make_ascus_cell(slide_id, cell_counter, rng, drying_routed=True)
                    exp_s2, exp_s3 = "ASC-US", "ASC-US"
                elif kind == "LSIL_HPV":
                    c = make_lsil_cell(slide_id, cell_counter, rng, with_koilocytosis=True)
                    exp_s2, exp_s3 = "LSIL", "LSIL"
                elif kind == "LSIL_NO_HALO":
                    c = make_lsil_cell(slide_id, cell_counter, rng, with_koilocytosis=False)
                    exp_s2, exp_s3 = "LSIL", "LSIL"
                elif kind == "LSIL_BORDERLINE_DOWNGRADE":
                    c = make_lsil_borderline_downgrade_cell(slide_id, cell_counter)
                    exp_s2, exp_s3 = "LSIL", "ASC-US"
                elif kind == "HG_CAND_TO_ASCH":
                    c = make_high_grade_cell(slide_id, cell_counter, rng, unequivocal=False)
                    exp_s2, exp_s3 = "HSIL", "ASC-H"
                elif kind == "ASCH_METAPLASTIC":
                    c = make_high_grade_cell(slide_id, cell_counter, rng, unequivocal=False, atypical_metaplastic=True)
                    exp_s2, exp_s3 = "HSIL", "ASC-H"
                elif kind == "ASCH_BORDERLINE":
                    c = make_high_grade_cell(slide_id, cell_counter, rng, qualitatively_borderline_asch=True)
                    exp_s2, exp_s3 = "ASC-H", "ASC-H"
                elif kind == "HSIL_CONFIRMED":
                    c = make_high_grade_cell(slide_id, cell_counter, rng, unequivocal=False)
                    exp_s2, exp_s3 = "HSIL", "HSIL"
                elif kind == "HSIL_UNEQUIVOCAL":
                    c = make_high_grade_cell(slide_id, cell_counter, rng, unequivocal=True)
                    if sc.get("has_tumor_diathesis", False):
                        exp_s2 = "HSIL com características suspeitas de invasão"
                        exp_s3 = "HSIL com características suspeitas de invasão"
                    else:
                        exp_s2, exp_s3 = "HSIL", "HSIL"
                elif kind == "HSIL_SUSPECT_INV":
                    c = make_high_grade_cell(slide_id, cell_counter, rng, unequivocal=False)
                    c["instance_id"] = f"{slide_id}_CELL_{cell_counter:03d}_HSIL_SUSP_INV"
                    exp_s2, exp_s3 = "HSIL com características suspeitas de invasão", "HSIL com características suspeitas de invasão"
                elif kind == "CEC_NON_KERAT":
                    c = make_cec_cell(slide_id, cell_counter, rng, keratinizing_tadpole=False)
                    exp_s2, exp_s3 = "CEC", "CEC"
                elif kind == "CEC_KERAT":
                    c = make_cec_cell(slide_id, cell_counter, rng, keratinizing_tadpole=True)
                    exp_s2, exp_s3 = "CEC", "CEC"
                else:
                    raise ValueError(f"Tipo celular desconhecido: {kind}")

                cells_list.append(c)
                cell_gt_list.append({
                    "instance_id": c["instance_id"],
                    "expected_stage2_class": exp_s2,
                    "expected_stage3_class": exp_s3,
                    "cell_role": kind,
                })
                cell_counter += 1

        # 3. Prepara os clusters (removendo chave auxiliar de ground truth do JSON de entrada)
        clusters_clean = []
        clusters_gt = []
        for cl in sc["clusters"]:
            cl_copy = dict(cl)
            exp_cl_cat = cl_copy.pop("expected_cluster_category")
            clusters_clean.append(cl_copy)
            clusters_gt.append({
                "cluster_id": cl_copy["cluster_id"],
                "expected_category": exp_cl_cat,
            })

        slide_json = {
            "slide_id": slide_id,
            "specimen_type": sc["specimen_type"] if "specimen_type" in sc else "LIQUID_BASED",
            "is_rejected": sc.get("is_rejected", False),
            "is_broken": sc.get("is_broken", False),
            "has_patient_identification": sc.get("has_patient_identification", True),
            "patient_age": sc.get("patient_age", 34),
            "is_menstrual_phase": sc.get("is_menstrual_phase", None),
            "has_endometrial_cells": sc.get("has_endometrial_cells", False),
            "endometrial_cells_count": sc.get("endometrial_cells_count", 0),
            "is_endometrial_cytologically_benign": sc.get("is_endometrial_cytologically_benign", None),
            "patient_is_post_hysterectomy": sc.get("patient_is_post_hysterectomy", False),
            "has_post_hysterectomy_benign_glandular_cells": sc.get("has_post_hysterectomy_benign_glandular_cells", False),
            "is_atrophic": sc.get("is_atrophic", False),
            "has_drying_artifact": sc.get("has_drying_artifact", False),
            "has_tumor_diathesis": sc.get("has_tumor_diathesis", False),
            "has_other_malignant_neoplasms": sc.get("has_other_malignant_neoplasms", False),
            "other_malignant_neoplasms_details": sc.get("other_malignant_neoplasms_details", None),
            "squamous_cellularity_count": sc["cellularity"],
            "obscuration_percentage": sc["obscuration"],
            "transformation_zone_cells_count": sc["zt_count"],
            "detected_organisms": sc.get("organisms", []),
            "reactive_changes": sc.get("reactive", []),
            "cells": cells_list,
            "clusters": clusters_clean,
        }
        slides_payloads.append(slide_json)

        gt_records.append({
            "sample_index": sc["idx"],
            "slide_id": slide_id,
            "file_path": f"data/mocked_jsons/{slide_id}.json",
            "split": sc["split"],
            "stratum": sc["stratum"],
            "title": sc["title"],
            "expected_slide_ground_truth": {
                "adequacy_status": sc["expected_adequacy"],
                "revocation_applied": sc["expected_revocation"],
                "bethesda_categories": sc["expected_categories"],
                "clinical_rationale": sc["rationale"],
            },
            "expected_cells_ground_truth": cell_gt_list,
            "expected_clusters_ground_truth": clusters_gt,
        })

    return slides_payloads, gt_records


def main():
    MOCKED_JSONS_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)

    slides_payloads, gt_records = build_30_stratified_slides()

    # Salva os 30 JSONs individuais em data/mocked_jsons/
    for slide_json in slides_payloads:
        out_path = MOCKED_JSONS_DIR / f"{slide_json['slide_id']}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(slide_json, f, indent=2, ensure_ascii=False)

    # Atualiza também o data/mock_morfometria_input.json com uma lâmina rica (MOCK_SLIDE_15: LSIL + ASC-H)
    showcase_slide = next(s for s in slides_payloads if s["slide_id"] == "MOCK_SLIDE_15")
    with open(SINGLE_MOCK_PATH, "w", encoding="utf-8") as f:
        json.dump(showcase_slide, f, indent=2, ensure_ascii=False)

    # Contabiliza estatísticas do dataset gerado
    total_cells = sum(len(r["expected_cells_ground_truth"]) for r in gt_records)
    total_clusters = sum(len(r["expected_clusters_ground_truth"]) for r in gt_records)
    strata_counts: Dict[str, int] = {}
    splits_counts: Dict[str, int] = {}
    for r in gt_records:
        strata_counts[r["stratum"]] = strata_counts.get(r["stratum"], 0) + 1
        splits_counts[r["split"]] = splits_counts.get(r["split"], 0) + 1

    gt_bundle = {
        "metadata": {
            "dataset": "Synthetic Stratified Bethesda Morphometry Benchmark (30 Slides)",
            "normative_reference": "The Bethesda System for Reporting Cervical Cytology (3rd ed., TBS 2014) & INCA (2012)",
            "random_seed": 2026,
            "total_slides": len(gt_records),
            "total_cells": total_cells,
            "total_clusters": total_clusters,
            "splits": splits_counts,
            "strata_counts": strata_counts,
        },
        "samples": gt_records,
    }

    with open(GROUND_TRUTH_PATH, "w", encoding="utf-8") as f:
        json.dump(gt_bundle, f, indent=2, ensure_ascii=False)

    print("=" * 90)
    print("GERAÇÃO DOS 30 JSONS ESTRATIFICADOS E DO GROUND TRUTH BETHESDA CONCLUÍDA")
    print("=" * 90)
    print(f"• Diretório dos 30 JSONs:   {MOCKED_JSONS_DIR}")
    print(f"• JSON Mock Principal:      {SINGLE_MOCK_PATH}")
    print(f"• Ground Truth Consolidado: {GROUND_TRUTH_PATH}")
    print(f"• Total de Lâminas:         {len(gt_records)}")
    print(f"• Total de Células:         {total_cells}")
    print(f"• Total de Clusters 3D:     {total_clusters}")
    print("• Distribuição por Estrato:")
    for st, cnt in strata_counts.items():
        print(f"    - {st}: {cnt} lâminas")


if __name__ == "__main__":
    main()
