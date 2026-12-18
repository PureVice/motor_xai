"""
Testes Unitários Automatizados para o Motor de Regras Determinístico Bethesda (Grupo 1).
Verifica a integração do Subconjunto Mínimo de Morfometria Papanicolau (M1–M8, D1–D10, P1–P10)
e as restrições arquiteturais Bethesda (R1 a R5, Adequação Revogável e Calibração Interna).
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Garante inclusão da raiz do projeto no path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import pytest
except ImportError:
    pytest = None

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import (
    AdequacyStatus,
    GeneralCategorization,
    SpecimenPreparation,
    SquamousBethesdaCategory,
    GlandularBethesdaCategory,
    OtherMalignantBethesdaCategory,
    BoundingBox,
    CellInstance,
    ClusterInstance,
    SlideInputData,
)


if pytest is not None:
    fixture = pytest.fixture
else:
    def fixture(func):
        return func


@fixture
def engine():
    config_path = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"
    return BethesdaDeterministicRuleEngine(config_path)


def test_stage_0_morphometry_ingestion(engine):
    """Verifica se o portão do Estágio 0 ingere e valida o pacote morfométrico."""
    slide = SlideInputData(
        slide_id="TEST-INGEST-01",
        cells=[],
        clusters=[],
        squamous_cellularity_count=6000,
        obscuration_percentage=10.0,
    )
    report = engine.evaluate_slide(slide)
    assert report.slide_id == "TEST-INGEST-01"
    assert any("R_STAGE0_MORPHOMETRY_INGESTION" in r.rule_id for r in report.audit_log.rules_fired)


def test_stage_1_internal_calibration_and_invariance(engine):
    """Verifica se o motor calcula a mediana intra-lâmina e normaliza A_ref, OD_ref e E_ref."""
    norm_cells = [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=36.0,
            area_cell=300.0,
            solidity=0.98,
            optical_density_mean=1.0,
            chromatin_entropy=2.4,
        )
        for i in range(10)
    ]
    target_cell = CellInstance(
        instance_id="TARGET_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=100, xmin=100, ymax=150, xmax=150),
        area_nuclear=108.0,
        area_cell=300.0,
        solidity=0.92,
        optical_density_mean=1.4,
        chromatin_entropy=2.8,
    )

    slide = SlideInputData(
        slide_id="TEST-CALIB-01",
        cells=norm_cells + [target_cell],
        squamous_cellularity_count=6000,
    )

    report = engine.evaluate_slide(slide)
    assert report.audit_log.calibration.median_nuclear_area_um2 == 36.0
    assert report.audit_log.calibration.median_optical_density == 1.0
    assert report.audit_log.calibration.median_chromatin_entropy == 2.4
    # Input original permanece imutável após evaluate_slide() (P1.4)
    assert target_cell.ratio_area_normalized is None
    assert target_cell.ratio_entropy_normalized is None
    # Em cópia direta no Estágio 1, valida os rácios exatos normalizados
    slide_copy = slide.model_copy(deep=True) if hasattr(slide, "model_copy") else slide.copy(deep=True)
    active_th, _, _ = engine._stage_0_preanalytic_gate(slide_copy, [])
    engine._stage_1_internal_calibration(slide_copy, active_th, [])
    assert slide_copy.cells[-1].ratio_area_normalized == 3.0
    assert slide_copy.cells[-1].ratio_entropy_normalized == round(2.8 / 2.4, 3)


def test_minimal_morphometric_parameters_derivation(engine):
    """
    Testa a derivação automática do Subconjunto Mínimo de Morfometria:
      - M1 (An), M2 (Sn), M3 (ODn), M4 (En), M5 (Ac), M6 (nn), M8 (Sc)
      - D1 (Arel), D2 (N/C), D3 (Hrel), D4 (Ic = 1 - Sn), D8 (IOD = An * ODn), D10 (Icel = 1 - Sc)
      - D9 (graus fuzzy mu_k)
    """
    cell = CellInstance(
        instance_id="MORPHO_FULL_01",
        patch_id="patch_01",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=60.0,             # M1
        solidity=0.85,                 # M2
        optical_density_mean=1.5,      # M3
        chromatin_entropy=3.0,         # M4
        area_cell=120.0,               # M5
        num_nuclei=1,                  # M6
        solidity_cell=0.90,            # M8
    )

    # Verifica derivação automática dos atributos
    assert cell.nc_ratio == 0.50                       # D2: 60 / 120 = 0.5
    assert cell.irregularity_contour == 0.15           # D4: 1 - 0.85 = 0.15
    assert cell.irregularity_contour_cell == 0.10      # D10: 1 - 0.90 = 0.10
    assert cell.iod == 90.0                            # D8: 60 * 1.5 = 90.0

    slide = SlideInputData(
        slide_id="TEST-MORPHO-DERIVED",
        cells=[cell],
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)

    # evaluate_slide() não muta o objeto original (P1.4)
    assert cell.fuzzy_scores == {}
    # Em cópia no Estágio 1, verifica se os graus fuzzy D9 foram calculados após calibração
    slide_copy = slide.model_copy(deep=True) if hasattr(slide, "model_copy") else slide.copy(deep=True)
    active_th, _, _ = engine._stage_0_preanalytic_gate(slide_copy, [])
    engine._stage_1_internal_calibration(slide_copy, active_th, [])
    derived_cell = slide_copy.cells[0]
    assert "mu_nc_high" in derived_cell.fuzzy_scores
    assert "mu_irregularity_high" in derived_cell.fuzzy_scores
    assert 0.0 <= derived_cell.fuzzy_scores["mu_nc_high"] <= 1.0


def test_case_1_revocation_of_cellularity_and_rule_r3(engine):
    """
    Testa o Caso 1 completo:
    - 2.500 células (< 5.000)
    - LSIL clássico + 4 células de alto grau (N/C = 0.73, solidez = 0.82)
    - Valida: Satisfatória (revogada por atipia epitelial), diagnóstico ["LSIL", "ASC-H"].
    """
    norm_cells = [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=35.0,
            area_cell=300.0,
            solidity=0.97,
            optical_density_mean=1.0,
        )
        for i in range(6)
    ]
    lsil_cells = [
        CellInstance(
            instance_id=f"LSIL_{i}",
            patch_id="p2",
            bbox=BoundingBox(ymin=50, xmin=50, ymax=100, xmax=100),
            area_nuclear=115.0,  # > 3x
            area_cell=565.0,
            solidity=0.93,
            optical_density_mean=1.45,
            has_perinuclear_halo=True,
            num_nuclei=2,
        )
        for i in range(10)
    ]
    high_grade_cells = [
        CellInstance(
            instance_id=f"HG_{i}",
            patch_id="p3",
            bbox=BoundingBox(ymin=150, xmin=150, ymax=180, xmax=180),
            area_nuclear=73.0,
            area_cell=100.0,  # N/C = 0.73
            solidity=0.82,    # contorno irregular
            optical_density_mean=1.6,
        )
        for i in range(4)  # 4 < 10 células -> ASC-H pela Regra R5
    ]

    slide = SlideInputData(
        slide_id="CASE-1-TEST",
        cells=norm_cells + lsil_cells + high_grade_cells,
        squamous_cellularity_count=2500,  # < 5.000
        obscuration_percentage=20.0,
        transformation_zone_cells_count=15,
    )

    report = engine.evaluate_slide(slide)

    # 1. Adequação Revogável
    assert report.adequacy.status == AdequacyStatus.SATISFACTORY
    assert report.adequacy.revocation_applied is True

    # 2. Exceção Legítima R3 (LSIL + ASC-H)
    assert "LSIL" in report.interpretation.bethesda_categories
    assert "ASC-H" in report.interpretation.bethesda_categories
    assert len(report.interpretation.bethesda_categories) == 2

    # 3. Categorização Geral
    assert report.general_categorization == GeneralCategorization.EPITHELIAL_ABNORMALITY

    # 4. Mapeamento INCA
    assert any("baixo grau" in s for s in report.interpretation.inca_classification)
    assert any("não se podendo excluir lesão de alto grau" in s for s in report.interpretation.inca_classification)


def test_case_2_normal_unsatisfactory(engine):
    """
    Testa o Caso 2 completo:
    - 3.500 células (< 5.000) e 80% de obscurecimento (> 75%)
    - Sem atipias (NILM)
    - Valida: Bloqueio como INSATISFATÓRIA PARA AVALIAÇÃO com ambos os motivos.
    """
    normal_cells = [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=35.0,
            area_cell=300.0,
            solidity=0.97,
            optical_density_mean=1.0,
        )
        for i in range(6)
    ]

    slide = SlideInputData(
        slide_id="CASE-2-TEST",
        cells=normal_cells,
        squamous_cellularity_count=3500,  # < 5.000
        obscuration_percentage=80.0,      # > 75%
        transformation_zone_cells_count=2,
    )

    report = engine.evaluate_slide(slide)

    assert report.adequacy.status == AdequacyStatus.UNSATISFACTORY
    assert report.general_categorization is None  # Correção Médico-Legal: Amostra insatisfatória não pode ser NEGATIVE
    assert len(report.adequacy.reasons) == 2
    assert any("Celularidade" in r for r in report.adequacy.reasons)
    assert any("Obscurecimento" in r for r in report.adequacy.reasons)
    assert len(report.interpretation.bethesda_categories) == 0


def test_rule_r5_confirmed_hsil_with_10_or_more_cells(engine):
    """Verifica se >= 10 células de alto grau confirmam HSIL."""
    norm_cells = [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=35.0,
            area_cell=300.0,
            solidity=0.97,
            optical_density_mean=1.0,
        )
        for i in range(6)
    ]
    high_grade_cells = [
        CellInstance(
            instance_id=f"HG_{i}",
            patch_id="p2",
            bbox=BoundingBox(ymin=100, xmin=100, ymax=130, xmax=130),
            area_nuclear=65.0,
            area_cell=90.0,  # N/C = 0.72
            solidity=0.81,
            optical_density_mean=1.6,
        )
        for i in range(12)  # 12 >= 10 células -> Confirma HSIL!
    ]

    slide = SlideInputData(
        slide_id="TEST-HSIL-10",
        cells=norm_cells + high_grade_cells,
        squamous_cellularity_count=6000,
    )

    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["HSIL"]
    assert any("R5_HIGH_GRADE_CONFIRMED_HSIL" in r.rule_id for r in report.audit_log.rules_fired)


def test_rule_r4_multivalued_squamous_and_glandular(engine):
    """Verifica se anormalidades escamosa e glandular coexistem no mesmo laudo (Regra R4)."""
    norm_cells = [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=35.0,
            area_cell=300.0,
            solidity=0.97,
            optical_density_mean=1.0,
        )
        for i in range(6)
    ]
    high_grade_cells = [
        CellInstance(
            instance_id=f"HG_{i}",
            patch_id="p2",
            bbox=BoundingBox(ymin=100, xmin=100, ymax=130, xmax=130),
            area_nuclear=65.0,
            area_cell=90.0,
            solidity=0.81,
            optical_density_mean=1.6,
        )
        for i in range(10)
    ]
    glandular_cluster = ClusterInstance(
        cluster_id="CLUSTER_GLAND_01",
        patch_id="patch_gland_01",
        bbox=BoundingBox(ymin=400, xmin=400, ymax=500, xmax=500),
        num_cells=15,
        is_3d_overlapping=True,
        nuclear_overlapping_ratio=0.45,  # P6
        loss_of_honeycomb=True,
        has_rosettes=True,
        has_feathering=True,
    )

    slide = SlideInputData(
        slide_id="TEST-R4-MULTIVALUED",
        cells=norm_cells + high_grade_cells,
        clusters=[glandular_cluster],
        squamous_cellularity_count=7000,
    )

    report = engine.evaluate_slide(slide)
    categories = report.interpretation.bethesda_categories
    assert "HSIL" in categories
    assert any("AGC" in c for c in categories)
    assert any("R4_MULTIVALUED_INDEPENDENCE" in r.rule_id for r in report.audit_log.rules_fired)


def test_transformation_zone_reporting_never_blocks(engine):
    """Verifica se a ausência de células da ZT gera nota descritiva mas NUNCA bloqueia a amostra."""
    norm_cells = [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=35.0,
            area_cell=300.0,
            solidity=0.97,
            optical_density_mean=1.0,
        )
        for i in range(6)
    ]

    slide = SlideInputData(
        slide_id="TEST-ZT-ABSENT",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        obscuration_percentage=10.0,
        transformation_zone_cells_count=0,  # ZT ausente
    )

    report = engine.evaluate_slide(slide)
    assert report.adequacy.status == AdequacyStatus.SATISFACTORY
    assert report.adequacy.transformation_zone_represented is False
    assert "não torna o exame insatisfatório" in report.adequacy.transformation_zone_note


def _get_norm_cells(n: int = 6) -> List[CellInstance]:
    return [
        CellInstance(
            instance_id=f"NORM_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=35.0,
            area_cell=300.0,
            solidity=0.97,
            optical_density_mean=1.0,
        )
        for i in range(n)
    ]


def test_stage_0_preanalytic_rejection_broken_and_unidentified(engine):
    """Verifica se lâminas quebradas ou sem identificação são bloqueadas no Estágio 0 como REJECTED."""
    # 1. Lâmina quebrada
    slide_broken = SlideInputData(
        slide_id="TEST-BROKEN-01",
        is_broken=True,
        cells=_get_norm_cells(6),
        squamous_cellularity_count=6000,
    )
    rep_broken = engine.evaluate_slide(slide_broken)
    assert rep_broken.adequacy.status == AdequacyStatus.REJECTED
    assert rep_broken.general_categorization is None
    assert len(rep_broken.interpretation.bethesda_categories) == 0
    assert any("quebrada" in r.lower() for r in rep_broken.adequacy.reasons)
    assert any(r.rule_id == "R_STAGE0_PREANALYTIC_REJECTION" for r in rep_broken.audit_log.rules_fired)

    # 2. Ausência de identificação
    slide_no_id = SlideInputData(
        slide_id="TEST-NO-ID-01",
        has_patient_identification=False,
        cells=_get_norm_cells(6),
        squamous_cellularity_count=6000,
    )
    rep_no_id = engine.evaluate_slide(slide_no_id)
    assert rep_no_id.adequacy.status == AdequacyStatus.REJECTED
    assert any("identificação" in r.lower() for r in rep_no_id.adequacy.reasons)


def test_stage_5_dynamic_cellularity_by_specimen_type(engine):
    """
    Verifica se o limiar de celularidade escamosa chaveia deterministicamente:
      - CONVENTIONAL: 8.000 células
      - LIQUID_BASED: 5.000 células
    """
    norm_cells = _get_norm_cells(6)

    # Citologia Convencional com 6.500 células (< 8.000): deve ser INSATISFATÓRIA
    slide_conv = SlideInputData(
        slide_id="TEST-CONV-6500",
        specimen_type=SpecimenPreparation.CONVENTIONAL,
        cells=norm_cells,
        squamous_cellularity_count=6500,
    )
    rep_conv = engine.evaluate_slide(slide_conv)
    assert rep_conv.specimen_type == "Citologia Convencional"
    assert rep_conv.adequacy.status == AdequacyStatus.UNSATISFACTORY
    assert rep_conv.general_categorization is None
    assert any("8000" in r for r in rep_conv.adequacy.reasons)

    # Citologia em Meio Líquido com as mesmas 6.500 células (>= 5.000): deve ser SATISFATÓRIA
    slide_lbc = SlideInputData(
        slide_id="TEST-LBC-6500",
        specimen_type=SpecimenPreparation.LIQUID_BASED,
        cells=norm_cells,
        squamous_cellularity_count=6500,
    )
    rep_lbc = engine.evaluate_slide(slide_lbc)
    assert rep_lbc.specimen_type == "Citologia em Meio Líquido (CML)"
    assert rep_lbc.adequacy.status == AdequacyStatus.SATISFACTORY
    assert rep_lbc.general_categorization == GeneralCategorization.NEGATIVE


def test_stage_5_endometrial_cells_rule_ge_45(engine):
    """
    Verifica a regra numérica estrita de células endometriais:
      - Idade >= 45 anos: relato mandatório, categoria geral OTHER se não houver atipia epitelial.
      - Idade < 45 anos: achado fisiológico normal, não reportado como OTHER.
    """
    norm_cells = _get_norm_cells(6)

    # Paciente com 52 anos (>= 45) com presença de células endometriais
    slide_ge_45 = SlideInputData(
        slide_id="TEST-ENDO-52",
        patient_age=52,
        has_endometrial_cells=True,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_ge_45 = engine.evaluate_slide(slide_ge_45)
    assert rep_ge_45.general_categorization == GeneralCategorization.OTHER
    assert rep_ge_45.interpretation.endometrial_cells_finding is not None
    assert "52 anos" in rep_ge_45.interpretation.endometrial_cells_finding
    assert any(r.rule_id == "R_ENDOMETRIAL_CELLS_GE_45" for r in rep_ge_45.audit_log.rules_fired)
    assert any("45 anos" in inca or "pós-menopausa" in inca for inca in rep_ge_45.interpretation.inca_classification)

    # Paciente jovem (32 anos) com células endometriais normais
    slide_lt_45 = SlideInputData(
        slide_id="TEST-ENDO-32",
        patient_age=32,
        has_endometrial_cells=True,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_lt_45 = engine.evaluate_slide(slide_lt_45)
    assert rep_lt_45.general_categorization == GeneralCategorization.NEGATIVE
    assert rep_lt_45.interpretation.endometrial_cells_finding is None


def test_stage_3_differential_warnings_atrophy_and_hpv(engine):
    """Verifica emissão de alertas determinísticos para imitadores (atrofia mimetizando HSIL e efeito citopático HPV)."""
    norm_cells = _get_norm_cells(6)

    # Células com alta razão N/C em lâmina com padrão atrófico
    high_nc_cells = [
        CellInstance(
            instance_id=f"HG_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            area_nuclear=65.0,
            area_cell=90.0,
            solidity=0.82,
            optical_density_mean=1.6,
        )
        for i in range(10)
    ]
    slide_atrophy = SlideInputData(
        slide_id="TEST-ATROPHY-MIMIC",
        cells=norm_cells + high_nc_cells,
        is_atrophic=True,
        squamous_cellularity_count=6000,
    )
    rep_atrophy = engine.evaluate_slide(slide_atrophy)
    assert any("atrófico" in w.lower() for w in rep_atrophy.educational_notes.differential_diagnosis_warnings)
    assert any(r.rule_id == "R_DIFF_ATROPHY_MIMIC" for r in rep_atrophy.audit_log.rules_fired)

    # Coilocitose e binucleação em células maduras (efeito citopático por HPV)
    koilo_cell = CellInstance(
        instance_id="KOILO_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=60, xmax=60),
        area_nuclear=115.0,
        area_cell=520.0,
        solidity=0.92,
        optical_density_mean=1.4,
        has_perinuclear_halo=True,
        is_binucleated=True,
    )
    slide_hpv = SlideInputData(
        slide_id="TEST-HPV-CYTOPATHY",
        cells=norm_cells + [koilo_cell],
        squamous_cellularity_count=6000,
    )
    rep_hpv = engine.evaluate_slide(slide_hpv)
    assert any("hpv" in w.lower() for w in rep_hpv.educational_notes.differential_diagnosis_warnings)


def test_stage_2_squamous_hsil_suspect_invasion_and_cec(engine):
    """Verifica a distinção entre HSIL_SUSPECT_INVASION e CEC com base em diátese tumoral e macronucléolos/pleomorfismo."""
    norm_cells = _get_norm_cells(6)

    # 1. HSIL com suspeita de invasão: critérios de alto grau + diátese sem macronucléolos/pleomorfismo extremo
    hsil_inv_cell = CellInstance(
        instance_id="HSIL_INV_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
        area_nuclear=70.0,
        area_cell=95.0,
        solidity=0.81,
        optical_density_mean=1.65,
        has_macronucleolus=False,
        is_pleomorphic=False,
    )
    slide_inv = SlideInputData(
        slide_id="TEST-HSIL-INV",
        cells=norm_cells + [hsil_inv_cell],
        has_tumor_diathesis=True,
        squamous_cellularity_count=6000,
    )
    rep_inv = engine.evaluate_slide(slide_inv)
    assert "HSIL com características suspeitas de invasão" in rep_inv.interpretation.bethesda_categories
    assert any(r.rule_id == "R2A_BASAL_HSIL_SUSPECT_INVASION" for r in rep_inv.audit_log.rules_fired)

    # 2. CEC: critérios de alto grau + diátese + macronucléolo proeminente
    cec_cell = CellInstance(
        instance_id="CEC_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
        area_nuclear=72.0,
        area_cell=98.0,
        solidity=0.80,
        optical_density_mean=1.70,
        has_macronucleolus=True,
    )
    slide_cec = SlideInputData(
        slide_id="TEST-CEC",
        cells=norm_cells + [cec_cell],
        has_tumor_diathesis=True,
        squamous_cellularity_count=6000,
    )
    rep_cec = engine.evaluate_slide(slide_cec)
    assert SquamousBethesdaCategory.CEC.value in rep_cec.interpretation.bethesda_categories
    assert any("CEC" in r.rule_id for r in rep_cec.audit_log.rules_fired)


def test_stage_2_glandular_full_spectrum(engine):
    """Verifica a cobertura do espectro de categorias glandulares (Adenocarcinoma, AIS, AGC Favor Neoplasia, AGC Endocervical)."""
    norm_cells = _get_norm_cells(6)

    # 1. Adenocarcinoma Invasor: cluster 3D com perda de favo de mel, macronucléolos e atipia marcante
    cl_adeno = ClusterInstance(
        cluster_id="CL_ADENO",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=20,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_macronucleoli=True,
        has_marked_nuclear_atypia=True,
        has_dirty_background_diathesis=True,
    )
    rep_adeno = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-ADENO", cells=norm_cells, clusters=[cl_adeno], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.ADENOCARCINOMA.value in rep_adeno.interpretation.bethesda_categories
    assert any(r.rule_id == "R2B_GLAND_ADENOCARCINOMA" for r in rep_adeno.audit_log.rules_fired)

    # 2. AIS: cluster 3D com figuras de mitose e alongamento nuclear
    cl_ais = ClusterInstance(
        cluster_id="CL_AIS",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=20,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_mitoses=True,
    )
    rep_ais = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-AIS", cells=norm_cells, clusters=[cl_ais], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.AIS.value in rep_ais.interpretation.bethesda_categories
    assert any(r.rule_id == "R2B_GLAND_AIS" for r in rep_ais.audit_log.rules_fired)

    # 3. AGC de Origem Endocervical
    cl_endo = ClusterInstance(
        cluster_id="CL_ENDO",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=15,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        glandular_origin="endocervical",
    )
    rep_endo = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-ENDO", cells=norm_cells, clusters=[cl_endo], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.AGC_ENDOCERVICAL.value in rep_endo.interpretation.bethesda_categories

    # 4. AGC Favorecendo Neoplasia: cluster com atipia nuclear marcante
    cl_favor = ClusterInstance(
        cluster_id="CL_FAVOR",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=15,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_marked_nuclear_atypia=True,
    )
    rep_favor = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-FAVOR", cells=norm_cells, clusters=[cl_favor], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA.value in rep_favor.interpretation.bethesda_categories

    # 5. AGC de Origem Endometrial
    cl_endometrial = ClusterInstance(
        cluster_id="CL_ENDOM",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=15,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        glandular_origin="endometrial",
    )
    rep_endometrial = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-ENDOM", cells=norm_cells, clusters=[cl_endometrial], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.AGC_ENDOMETRIAL.value in rep_endometrial.interpretation.bethesda_categories


def test_stage_6_canonical_interpretation_block_with_organisms_and_reactive(engine):
    """Verifica se microrganismos e alterações reativas qualificam o laudo NILM no Bloco 4 (InterpretationBlock)."""
    norm_cells = _get_norm_cells(6)

    slide = SlideInputData(
        slide_id="TEST-CANONICAL-NILM",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        detected_organisms=["Candida spp."],
        reactive_changes=["Inflamação"],
    )
    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["NILM"]
    assert "Candida spp." in report.interpretation.organisms_detected
    assert "Inflamação" in report.interpretation.reactive_changes
    assert "Negativo para lesão intraepitelial ou malignidade (NILM)" in report.interpretation.summary_narrative
    assert "Inflamação" in report.interpretation.summary_narrative
    assert "Candida spp." in report.interpretation.summary_narrative
    assert any("Candida" in inca for inca in report.interpretation.inca_classification)
    assert any("inflamação" in inca.lower() for inca in report.interpretation.inca_classification)


def test_rule_r5_single_unequivocal_cell_confirms_hsil(engine):
    """Verifica se uma única célula inequívoca confirma HSIL sem necessitar de 10 células (Item 2 da Auditoria)."""
    norm_cells = _get_norm_cells(6)
    unequivocal_cell = CellInstance(
        instance_id="HG_UNEQUIVOCAL_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=20, xmin=20, ymax=60, xmax=60),
        area_nuclear=75.0,
        area_cell=98.0,
        solidity=0.80,
        optical_density_mean=1.70,
        is_unequivocal_high_grade=True,
    )
    slide = SlideInputData(
        slide_id="TEST-R5-SINGLE-UNEQUIVOCAL",
        cells=norm_cells + [unequivocal_cell],
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["HSIL"]
    assert any(r.rule_id == "R5_HIGH_GRADE_UNEQUIVOCAL_HSIL" for r in report.audit_log.rules_fired)


def test_rule_r5_quantitative_insufficiency_downgrades_to_asch(engine):
    """Verifica se contagem < 10 células sem atestado inequívoco resulta em ASC-H por insuficiência quantitativa."""
    norm_cells = _get_norm_cells(6)
    hg_cells = [
        CellInstance(
            instance_id=f"HG_SPARSE_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            area_nuclear=65.0,
            area_cell=90.0,
            solidity=0.82,
            optical_density_mean=1.55,
            is_unequivocal_high_grade=False,
        )
        for i in range(3)  # 3 células < 10
    ]
    slide = SlideInputData(
        slide_id="TEST-R5-SPARSE-ASCH",
        cells=norm_cells + hg_cells,
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["ASC-H"]
    assert any(r.rule_id == "R5_HIGH_GRADE_DOWNGRADE_ASCH" for r in report.audit_log.rules_fired)


def test_rule_r5_qualitative_insufficiency_atypical_metaplasia(engine):
    """Verifica se metaplasia atípica induz rebaixamento para ASC-H e gera alerta diferencial mesmo com >= 10 células."""
    norm_cells = _get_norm_cells(6)
    metaplastic_cells = [
        CellInstance(
            instance_id=f"HG_META_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            area_nuclear=65.0,
            area_cell=90.0,
            solidity=0.82,
            optical_density_mean=1.55,
            is_atypical_metaplastic=True,
        )
        for i in range(12)  # 12 células >= 10, mas qualitativamente insuficientes por mimetizador
    ]
    slide = SlideInputData(
        slide_id="TEST-R5-META-ASCH",
        cells=norm_cells + metaplastic_cells,
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["ASC-H"]
    assert any("metaplasia" in w.lower() for w in report.educational_notes.differential_diagnosis_warnings)


def test_adenocarcinoma_specific_origins(engine):
    """Verifica preservação da origem anatômica do adenocarcinoma (endocervical vs endometrial vs NOS)."""
    norm_cells = _get_norm_cells(6)

    # 1. Endocervical
    cl_endo = ClusterInstance(
        cluster_id="CL_ADENO_ENDO",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=20,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_macronucleoli=True,
        has_marked_nuclear_atypia=True,
        glandular_origin="endocervical",
    )
    rep_endo = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-ADENO-ENDO", cells=norm_cells, clusters=[cl_endo], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL.value in rep_endo.interpretation.bethesda_categories

    # 2. Endometrial
    cl_endometrial = ClusterInstance(
        cluster_id="CL_ADENO_ENDOM",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=20,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_macronucleoli=True,
        has_marked_nuclear_atypia=True,
        glandular_origin="endometrial",
    )
    rep_endometrial = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-ADENO-ENDOM", cells=norm_cells, clusters=[cl_endometrial], squamous_cellularity_count=6000)
    )
    assert GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL.value in rep_endometrial.interpretation.bethesda_categories


def test_endometrial_benignity_qualification(engine):
    """Verifica que 'citologicamente benignas' só é afirmado com anotação explícita (Item 6 da Auditoria)."""
    norm_cells = _get_norm_cells(6)

    # Caso 1: Benignidade confirmada explicitamente
    slide_benign = SlideInputData(
        slide_id="TEST-ENDO-BENIGN",
        patient_age=50,
        has_endometrial_cells=True,
        is_endometrial_cytologically_benign=True,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_benign = engine.evaluate_slide(slide_benign)
    assert "citologicamente benignas" in rep_benign.interpretation.endometrial_cells_finding

    # Caso 2: Benignidade não informada (None)
    slide_unconfirmed = SlideInputData(
        slide_id="TEST-ENDO-UNCONFIRMED",
        patient_age=50,
        has_endometrial_cells=True,
        is_endometrial_cytologically_benign=None,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_unconfirmed = engine.evaluate_slide(slide_unconfirmed)
    assert "citologicamente benignas" not in rep_unconfirmed.interpretation.endometrial_cells_finding
    assert "50 anos" in rep_unconfirmed.interpretation.endometrial_cells_finding


def test_unspecified_specimen_type_fallback_trace(engine):
    """Verifica a aplicação da política explícita de preparo não informado (Item 7.1 da Auditoria)."""
    norm_cells = _get_norm_cells(6)
    slide_unspecified = SlideInputData(
        slide_id="TEST-SPECIMEN-UNSPECIFIED",
        specimen_type=None,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep = engine.evaluate_slide(slide_unspecified)
    assert any(r.rule_id == "R_STAGE0_SPECIMEN_TYPE_UNSPECIFIED" for r in rep.audit_log.rules_fired)


def test_ancillary_tests_and_post_hysterectomy_qualifiers(engine):
    """Verifica integração de testes auxiliares e células glandulares pós-histerectomia (Item 8 da Auditoria)."""
    norm_cells = _get_norm_cells(6)
    slide = SlideInputData(
        slide_id="TEST-ANCILLARY-HYST",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        patient_is_post_hysterectomy=True,
        has_post_hysterectomy_benign_glandular_cells=True,
        ancillary_tests={"HPV_DNA": "Positivo para genótipo 16 (alto risco oncogênico)"},
    )
    report = engine.evaluate_slide(slide)
    # Testes auxiliares preservados e registrados no Bloco 5
    assert report.ancillary_testing_and_automated_review.ancillary_tests is not None
    assert "HPV_DNA" in report.ancillary_testing_and_automated_review.ancillary_tests
    # Células glandulares benignas pós-histerectomia
    assert report.interpretation.post_hysterectomy_glandular_finding is not None
    assert any(r.rule_id == "R_POST_HYSTERECTOMY_GLANDULAR_CELLS" for r in report.audit_log.rules_fired)


def test_organism_and_reactive_in_abnormal_report_narrative(engine):
    """Verifica que microrganismos e alterações reativas qualificam o laudo mesmo quando há atipia epitelial."""
    norm_cells = _get_norm_cells(6)
    lsil_cell = CellInstance(
        instance_id="LSIL_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=60, xmax=60),
        area_nuclear=115.0,
        area_cell=520.0,
        solidity=0.92,
        optical_density_mean=1.4,
        has_perinuclear_halo=True,
        is_binucleated=True,
    )
    slide = SlideInputData(
        slide_id="TEST-ABNORMAL-WITH-ORGANISMS",
        cells=norm_cells + [lsil_cell],
        squamous_cellularity_count=6000,
        detected_organisms=["Trichomonas vaginalis"],
        reactive_changes=["Reparação celular típica"],
    )
    report = engine.evaluate_slide(slide)
    assert "LSIL" in report.interpretation.bethesda_categories
    assert "Trichomonas vaginalis" in report.interpretation.organisms_detected
    assert "Reparação celular típica" in report.interpretation.reactive_changes
    assert "Trichomonas vaginalis" in report.interpretation.summary_narrative
    assert "Reparação celular típica" in report.interpretation.summary_narrative
    assert any("Trichomonas" in inca for inca in report.interpretation.inca_classification)


def test_audit_item_1_rule_r5_single_unequivocal_no_duplicate_no_asch(engine):
    """
    Item 1 da Auditoria:
    Verifica que quando count_unequivocal >= 1 e count_high_grade < min_cells_hsil (ex.: 1 célula inequívoca),
    o motor confirma HSIL na Situação 1 e NÃO adiciona ASC-H indevidamente, NÃO duplica HSIL,
    e NÃO gera trace contraditório R5_HIGH_GRADE_DOWNGRADE_ASCH.
    """
    norm_cells = _get_norm_cells(6)
    unequivocal_cell = CellInstance(
        instance_id="UNEQUIVOCAL_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=100, xmin=100, ymax=130, xmax=130),
        area_nuclear=80.0,
        area_cell=100.0,
        solidity=0.75,
        optical_density_mean=1.7,
        is_unequivocal_high_grade=True,
    )
    # Total de células de alto grau = 1 (< 10)
    slide = SlideInputData(
        slide_id="TEST-AUDIT-ITEM1",
        cells=norm_cells + [unequivocal_cell],
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    
    # 1. HSIL confirmado
    assert SquamousBethesdaCategory.HSIL.value in report.interpretation.bethesda_categories
    # 2. ASC-H NÃO pode estar presente
    assert SquamousBethesdaCategory.ASC_H.value not in report.interpretation.bethesda_categories
    # 3. HSIL não deve ser duplicado
    assert report.interpretation.bethesda_categories.count(SquamousBethesdaCategory.HSIL.value) == 1
    # 4. Traço de rebaixamento para ASC-H NÃO deve existir
    assert not any(r.rule_id == "R5_HIGH_GRADE_DOWNGRADE_ASCH" for r in report.audit_log.rules_fired)
    # 5. Traço de confirmação por célula inequívoca DEVE existir
    assert any(r.rule_id == "R5_HIGH_GRADE_UNEQUIVOCAL_HSIL" for r in report.audit_log.rules_fired)


def test_audit_item_2_metrics_derivation_order_in_stage_1(engine):
    """
    Item 2 da Auditoria:
    Verifica que as métricas D2 (N/C), D4, D10 etc. são calculadas ANTES do filtro de seleção de ref_candidates.
    Células fornecidas apenas com primitivas M1-M8 e nc_ratio=None devem ter nc_ratio calculado
    e ser devidamente selecionadas como candidatas a referência intermediária.
    """
    cell_raw = CellInstance(
        instance_id="RAW_INTERMEDIATE_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
        area_nuclear=36.0,             # M1
        solidity=0.97,                 # M2
        optical_density_mean=1.05,     # M3
        chromatin_entropy=2.3,         # M4
        area_cell=300.0,               # M5
        num_nuclei=1,                  # M6
        solidity_cell=0.93,            # M8
        nc_ratio=None,                 # Não anotado - deve ser derivado como D2 = 36/300 = 0.12 <= 0.22
    )
    # 10 células idênticas sem anotação prévia de nc_ratio
    raw_cells = [cell_raw.model_copy(update={"instance_id": f"RAW_{i}"}) if hasattr(cell_raw, "model_copy") else cell_raw.copy(update={"instance_id": f"RAW_{i}"}) for i in range(10)]
    
    slide = SlideInputData(
        slide_id="TEST-AUDIT-ITEM2",
        cells=raw_cells,
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    
    # Verifica calibração interna bem-sucedida sem fallback
    assert report.audit_log.calibration.is_fallback_used is False
    assert report.audit_log.calibration.reference_cells_count == 10
    assert report.audit_log.calibration.median_nuclear_area_um2 == 36.0
    # Input original não é mutado por evaluate_slide() (P1.4)
    assert raw_cells[0].nc_ratio == round(36.0 / 300.0, 4)
    assert raw_cells[0].ratio_area_normalized is None
    assert raw_cells[0].fuzzy_scores == {}
    # Verifica em cópia executada no Estágio 1 que D2 e métricas normalizadas são computados na ordem correta
    slide_copy = slide.model_copy(deep=True) if hasattr(slide, "model_copy") else slide.copy(deep=True)
    active_th, _, _ = engine._stage_0_preanalytic_gate(slide_copy, [])
    engine._stage_1_internal_calibration(slide_copy, active_th, [])
    assert slide_copy.cells[0].nc_ratio == round(36.0 / 300.0, 4)
    assert slide_copy.cells[0].ratio_area_normalized == 1.0
    assert "mu_nc_high" in slide_copy.cells[0].fuzzy_scores


def test_audit_item_3_glandular_aggregation_determinism_and_tiebreaking(engine):
    """
    Item 3 da Auditoria:
    Verifica ordenação determinística e desempate explícito na agregação glandular:
    1. Origens especificadas (Endocervical, Endometrial) suprimem NOS no mesmo nível de gravidade.
    2. Coexistência de origens anatômicas distintas (AGC_ENDOCERVICAL e AGC_ENDOMETRIAL) preserva ambas deterministamente.
    """
    norm_cells = _get_norm_cells(6)
    cluster_endocervical = ClusterInstance(
        cluster_id="CL_ENDO",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=100, xmax=100),
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_feathering=True,
        glandular_origin="endocervical",
    )
    cluster_endometrial = ClusterInstance(
        cluster_id="CL_ENDOM",
        patch_id="p2",
        bbox=BoundingBox(ymin=20, xmin=20, ymax=120, xmax=120),
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_palisading=True,
        glandular_origin="endometrial",
    )
    cluster_nos = ClusterInstance(
        cluster_id="CL_NOS",
        patch_id="p3",
        bbox=BoundingBox(ymin=30, xmin=30, ymax=130, xmax=130),
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        glandular_origin="nos",
    )

    slide = SlideInputData(
        slide_id="TEST-AUDIT-ITEM3",
        cells=norm_cells,
        clusters=[cluster_endocervical, cluster_endometrial, cluster_nos],
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    
    gland_findings = report.interpretation.glandular_findings
    # Ambas origens anatômicas específicas foram preservadas
    assert GlandularBethesdaCategory.AGC_ENDOCERVICAL.value in gland_findings
    assert GlandularBethesdaCategory.AGC_ENDOMETRIAL.value in gland_findings
    # NOS foi suprimido pela presença de origens especificadas
    assert GlandularBethesdaCategory.AGC_NOS.value not in gland_findings
    # Ordem determinística garantida (ordenada por categoria)
    assert gland_findings == sorted(gland_findings)


def test_audit_item_4_qualitative_insufficiency_and_classifier_uncertainty(engine):
    """
    Item 4 da Auditoria:
    Verifica que:
    1. Células pequenas/imaturas com N/C alta, mas insuficiência qualitativa ou incerteza do classificador,
       são capturadas como ASC-H no Estágio 2 e Estágio 3.
    2. Células com padrão de LSIL associadas a incerteza do classificador são roteadas para ASC-US.
    """
    norm_cells = _get_norm_cells(6)
    # Célula com N/C alta porém incerteza do classificador (abstenção)
    cell_high_nc_uncertain = CellInstance(
        instance_id="UNCERTAIN_HG_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=100, xmin=100, ymax=130, xmax=130),
        area_nuclear=65.0,
        area_cell=100.0,  # N/C = 0.65
        solidity=0.86,
        optical_density_mean=1.45,
        classifier_uncertainty=0.75,
        is_abstained=True,
    )
    slide_asch = SlideInputData(
        slide_id="TEST-AUDIT-ITEM4-ASCH",
        cells=norm_cells + [cell_high_nc_uncertain],
        squamous_cellularity_count=6000,
    )
    rep_asch = engine.evaluate_slide(slide_asch)
    assert SquamousBethesdaCategory.ASC_H.value in rep_asch.interpretation.bethesda_categories
    assert any(r.rule_id == "R2A_BASAL_QUALITATIVE_ASCH" for r in rep_asch.audit_log.rules_fired)

    # Célula madura com aumento nuclear de LSIL (> 3x), porém incerteza do classificador
    cell_lsil_uncertain = CellInstance(
        instance_id="UNCERTAIN_LSIL_01",
        patch_id="p2",
        bbox=BoundingBox(ymin=50, xmin=50, ymax=100, xmax=100),
        area_nuclear=120.0,
        area_cell=500.0,
        solidity=0.94,
        optical_density_mean=1.4,
        has_perinuclear_halo=True,
        classifier_uncertainty=0.60,
    )
    slide_ascus = SlideInputData(
        slide_id="TEST-AUDIT-ITEM4-ASCUS",
        cells=norm_cells + [cell_lsil_uncertain],
        squamous_cellularity_count=6000,
    )
    rep_ascus = engine.evaluate_slide(slide_ascus)
    assert SquamousBethesdaCategory.ASC_US.value in rep_ascus.interpretation.bethesda_categories
    assert any(r.rule_id == "R2A_EPID_UNCERTAINTY_ROUTED_ASCUS" for r in rep_ascus.audit_log.rules_fired)


def test_audit_item_5_active_differential_exclusions_atrophy_and_drying(engine):
    """
    Item 5 da Auditoria:
    Verifica que:
    1. Em lâmina atrófica (is_atrophic=True), 12 células parabasais com N/C alta sem certeza inequívoca
       NÃO confirmam HSIL por contagem; são rebaixadas ativamente para ASC-H com alerta R_DIFF_ATROPHY_MIMIC.
    2. Artefato de dessecamento (has_drying_artifact=True) emite R_DIFF_DRYING_ARTIFACT_MIMIC e protege contra falso HSIL.
    """
    norm_cells = _get_norm_cells(6)
    # 12 células parabasais com N/C elevada mas sem atipia inequívoca
    atrophic_cells = [
        CellInstance(
            instance_id=f"ATROPHIC_PB_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=30, xmax=30),
            area_nuclear=60.0,
            area_cell=100.0,  # N/C = 0.60
            solidity=0.86,
            optical_density_mean=1.4,
            cellular_maturity="parabasal",
            cell_type_annotation="parabasal",
            is_unequivocal_high_grade=False,
        )
        for i in range(12)
    ]
    slide_atrophy = SlideInputData(
        slide_id="TEST-AUDIT-ITEM5-ATROPHY",
        cells=norm_cells + atrophic_cells,
        squamous_cellularity_count=6000,
        is_atrophic=True,
    )
    rep_atrophy = engine.evaluate_slide(slide_atrophy)
    # Não confirma HSIL puro por contagem! Rebaixa para ASC-H devido à interferência atrófica
    assert SquamousBethesdaCategory.HSIL.value not in rep_atrophy.interpretation.bethesda_categories
    assert SquamousBethesdaCategory.ASC_H.value in rep_atrophy.interpretation.bethesda_categories
    assert any(r.rule_id == "R_DIFF_ATROPHY_MIMIC" for r in rep_atrophy.audit_log.rules_fired)

    # Teste de dessecamento
    slide_drying = SlideInputData(
        slide_id="TEST-AUDIT-ITEM5-DRYING",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        has_drying_artifact=True,
    )
    rep_drying = engine.evaluate_slide(slide_drying)
    assert any(r.rule_id == "R_DIFF_DRYING_ARTIFACT_MIMIC" for r in rep_drying.audit_log.rules_fired)


def test_audit_item_6_adequacy_revocation_qualifying_note(engine):
    """
    Item 6 da Auditoria:
    Verifica que quando a insatisfatoriedade é revogada pela presença de atipia epitelial,
    o AdequacyBlock preserva uma nota qualificadora explícita (revocation_qualifying_note)
    descrevendo a condição limitante superada (baixa celularidade ou obscurecimento > 75%).
    """
    norm_cells = _get_norm_cells(6)
    ascus_cell = CellInstance(
        instance_id="ASCUS_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
        area_nuclear=95.0,
        area_cell=350.0,
        solidity=0.92,
        optical_density_mean=1.35,
    )
    slide = SlideInputData(
        slide_id="TEST-AUDIT-ITEM6-REVOKE",
        cells=norm_cells + [ascus_cell],
        squamous_cellularity_count=1500,  # < 5.000 (baixa celularidade)
        obscuration_percentage=80.0,       # > 75.0% (obscurecimento acentuado)
    )
    report = engine.evaluate_slide(slide)
    
    assert report.adequacy.status == AdequacyStatus.SATISFACTORY
    assert report.adequacy.revocation_applied is True
    assert report.adequacy.revocation_qualifying_note is not None
    assert "baixa celularidade" in report.adequacy.revocation_qualifying_note
    assert "obscurecimento" in report.adequacy.revocation_qualifying_note
    assert report.adequacy.partial_obscuration_note is not None


def test_audit_item_7_atypical_endometrial_menstrual_and_other_malignant(engine):
    """
    Item 7 da Auditoria:
    1. Células endometriais atípicas ativam AGC_ENDOMETRIAL independentemente da idade (< 45 anos).
    2. Células endometriais benignas >= 45 anos respeitam o qualificador menstrual.
    3. Suporte à categoria 'Outras neoplasias malignas' (OTHER_MALIGNANT_NEOPLASMS).
    """
    norm_cells = _get_norm_cells(6)
    # Paciente jovem (30 anos) com células endometriais atípicas
    slide_young_atypical = SlideInputData(
        slide_id="TEST-AUDIT-ITEM7-YOUNG-ENDO",
        patient_age=30,
        cells=norm_cells,
        has_endometrial_cells=True,
        is_endometrial_cytologically_benign=False,
        squamous_cellularity_count=6000,
    )
    rep_young = engine.evaluate_slide(slide_young_atypical)
    assert GlandularBethesdaCategory.AGC_ENDOMETRIAL.value in rep_young.interpretation.bethesda_categories
    assert rep_young.general_categorization == GeneralCategorization.EPITHELIAL_ABNORMALITY

    # Mulher de 50 anos com células benignas fora do período menstrual
    slide_post_menstrual = SlideInputData(
        slide_id="TEST-AUDIT-ITEM7-MENSTRUAL",
        patient_age=50,
        cells=norm_cells,
        has_endometrial_cells=True,
        is_endometrial_cytologically_benign=True,
        is_menstrual_phase=False,
        squamous_cellularity_count=6000,
    )
    rep_menstrual = engine.evaluate_slide(slide_post_menstrual)
    assert "(fora do período menstrual)" in rep_menstrual.interpretation.endometrial_cells_finding
    assert rep_menstrual.general_categorization == GeneralCategorization.OTHER

    # Outras neoplasias malignas
    slide_other_malig = SlideInputData(
        slide_id="TEST-AUDIT-ITEM7-OTHER-MALIG",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        has_other_malignant_neoplasms=True,
        other_malignant_neoplasms_details="Infiltração citológica por Melanoma Maligno Metastático",
    )
    rep_other = engine.evaluate_slide(slide_other_malig)
    assert OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value in rep_other.interpretation.bethesda_categories
    assert rep_other.interpretation.other_malignant_findings == [
        "Outras neoplasias malignas: Infiltração citológica por Melanoma Maligno Metastático"
    ]
    assert "Outras neoplasias malignas: Infiltração citológica por Melanoma Maligno Metastático" in rep_other.interpretation.inca_classification
    assert "Outras neoplasias malignas" not in rep_other.interpretation.inca_classification
    assert rep_other.general_categorization == GeneralCategorization.OTHER


def test_audit_item_8_canonical_blocks_and_inca_mapping_completeness(engine):
    """
    Item 8 da Auditoria:
    Verifica a conformidade com os blocos canônicos e a tradução fiel de todas as categorias para o INCA.
    """
    from mappings.inca_mapping import map_bethesda_category_to_inca
    
    test_terms = [
        ("NILM", "Negativo para lesão intraepitelial ou malignidade"),
        ("ASC-US", "Células escamosas atípicas de significado indeterminado, possivelmente não neoplásicas (ASC-US)"),
        ("ASC-H", "Células escamosas atípicas de significado indeterminado, não se podendo excluir lesão de alto grau (ASC-H)"),
        ("LSIL", "Lesão intraepitelial escamosa de baixo grau (LSIL / NIC 1)"),
        ("HSIL", "Lesão intraepitelial escamosa de alto grau (HSIL / NIC 2 e NIC 3)"),
        ("HSIL com características suspeitas de invasão", "Lesão intraepitelial escamosa de alto grau com características suspeitas de microinvasão"),
        ("CEC", "Carcinoma epidermoide invasor"),
        ("AGC", "Células glandulares atípicas de significado indeterminado (AGC)"),
        ("AIS", "Adenocarcinoma in situ"),
        ("Adenocarcinoma", "Adenocarcinoma invasor"),
        ("Outras neoplasias malignas", "Outras neoplasias malignas"),
    ]
    for b_term, expected_inca_sub in test_terms:
        inca_trans = map_bethesda_category_to_inca(b_term)
        assert expected_inca_sub in inca_trans, f"Falha na tradução de {b_term}: {inca_trans}"


def test_fix_1_no_false_positive_atrophy_with_single_parabasal_and_10_hsil(engine):
    """
    Correção 1:
    Verifica que 1 única célula basal/parabasal normal na lâmina (ou cellular_maturity derivado em células HSIL)
    NÃO transforma a lâmina em atrófica e NÃO rebaixa 10 células clássicas de HSIL para ASC-H.
    Verifica também que o predomínio real de parabasais benignas anotadas (>= 5 e >= 50%) ativa atrofia.
    """
    norm_cells = _get_norm_cells(6)
    single_parabasal = CellInstance(
        instance_id="PB_NORM_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=30, xmax=30),
        area_nuclear=30.0,
        area_cell=120.0,
        solidity=0.95,
        optical_density_mean=1.0,
        cell_type_annotation="parabasal",
        cellular_maturity="parabasal",
    )
    hsil_cells = [
        CellInstance(
            instance_id=f"HSIL_{i}",
            patch_id="p2",
            bbox=BoundingBox(ymin=100, xmin=100, ymax=130, xmax=130),
            area_nuclear=65.0,
            area_cell=90.0,
            solidity=0.81,
            optical_density_mean=1.6,
            cellular_maturity=None,
            is_unequivocal_high_grade=False,
        )
        for i in range(10)
    ]
    slide = SlideInputData(
        slide_id="TEST-FIX1-NO-FALSE-ATROPHY",
        cells=norm_cells + [single_parabasal] + hsil_cells,
        squamous_cellularity_count=6000,
        is_atrophic=False,
    )
    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["HSIL"]
    assert not any(r.rule_id == "R_DIFF_ATROPHY_MIMIC" for r in report.audit_log.rules_fired)

    # Caso com predomínio real de células parabasais benignas anotadas (6 parabasais benignas vs 5 intermediárias)
    many_parabasals = [
        CellInstance(
            instance_id=f"PB_BENIGN_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=30, xmax=30),
            area_nuclear=30.0,
            area_cell=120.0,
            solidity=0.96,
            optical_density_mean=1.0,
            cell_type_annotation="parabasal",
        )
        for i in range(6)
    ]
    slide_predom_atrophy = SlideInputData(
        slide_id="TEST-FIX1-REAL-PARABASAL-PREDOM",
        cells=_get_norm_cells(5) + many_parabasals + hsil_cells,
        squamous_cellularity_count=6000,
        is_atrophic=False,
    )
    rep_predom = engine.evaluate_slide(slide_predom_atrophy)
    assert rep_predom.interpretation.bethesda_categories == ["ASC-H"]
    assert any(r.rule_id == "R_DIFF_ATROPHY_MIMIC" for r in rep_predom.audit_log.rules_fired)


def test_fix_2_scale_invariance_annotated_intermediate_reference_cells(engine):
    """
    Correção 2:
    Verifica invariância de escala na calibração interna (Estágio 1):
    Células com anotação explícita de intermediária (is_annotated_intermediate=True) e sem atipias
    NÃO sofrem bloqueio por faixa absoluta hardcoded de area_nuclear (ex.: 75.0 µm²).
    """
    scaled_ref_cells = [
        CellInstance(
            instance_id=f"SCALED_INT_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
            cell_type_annotation="intermediate_squamous",
            is_reference_candidate=False,
            area_nuclear=75.0,
            area_cell=600.0,
            solidity=0.95,
            optical_density_mean=1.0,
            chromatin_entropy=2.5,
        )
        for i in range(6)
    ]
    slide = SlideInputData(
        slide_id="TEST-FIX2-SCALE-INVARIANCE",
        cells=scaled_ref_cells,
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    assert report.audit_log.calibration.is_fallback_used is False
    assert report.audit_log.calibration.reference_cells_count == 6
    assert report.audit_log.calibration.median_nuclear_area_um2 == 75.0


def test_fix_3_multinucleated_nc_ratio_calculation(engine):
    """
    Correção 3:
    Verifica o cálculo de nc_ratio (D2) em células multinucleadas:
    - Quando (area_nuclear * num_nuclei) / ac <= 1.0, usa (area_nuclear * num_nuclei) / ac.
    - Quando (area_nuclear * num_nuclei) > ac (indicando área nuclear já somada), usa area_nuclear / ac.
    """
    cell_binuc = CellInstance(
        instance_id="BINUC_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=100.0,
        area_cell=500.0,
        num_nuclei=2,
        nc_ratio=None,
    )
    assert cell_binuc.nc_ratio == 0.40

    cell_summed = CellInstance(
        instance_id="BINUC_SUMMED_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=140.0,
        area_cell=200.0,
        num_nuclei=2,
        nc_ratio=None,
    )
    assert cell_summed.nc_ratio == 0.70


def test_fix_4_lsil_vs_ascus_borderline_without_classic_hpv_cytopathy(engine):
    """
    Correção 4:
    Verifica que uma célula isolada sem efeito citopático clássico de HPV (sem halo e mononucleada)
    e com grau fuzzy mu_area_lsil limítrofe (< 0.55) é rebaixada para ASC-US no Estágio 3.
    """
    norm_cells = _get_norm_cells(6)  # A_ref = 35.0
    borderline_cell = CellInstance(
        instance_id="BORDERLINE_LSIL_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=60, xmax=60),
        area_nuclear=106.0,  # A_rel = 106 / 35 = 3.029 -> mu_area_lsil = 0.518 < 0.55
        area_cell=500.0,
        solidity=0.94,
        optical_density_mean=1.45,
        has_perinuclear_halo=False,
        num_nuclei=1,
    )
    slide = SlideInputData(
        slide_id="TEST-FIX4-BORDERLINE-LSIL-TO-ASCUS",
        cells=norm_cells + [borderline_cell],
        squamous_cellularity_count=6000,
    )
    report = engine.evaluate_slide(slide)
    assert report.interpretation.bethesda_categories == ["ASC-US"]
    assert any(r.rule_id == "R5_LOW_GRADE_DOWNGRADE_ASCUS" for r in report.audit_log.rules_fired)


def test_fix_5_endometrial_cells_ge_45_menstrual_and_endocervical_atypia(engine):
    """
    Correção 5:
    1. Mulher >= 45 anos em fase menstrual ativa (is_menstrual_phase=True) com células endometriais benignas
       NÃO dispara relato patológico nem altera general_categorization para OTHER.
    2. Mulher >= 45 anos com células endometriais benignas e atipia glandular endocervical (AGC_ENDOCERVICAL)
       mantém o texto endometrial como benigno (não rotula falsamente como AGC endometrial).
    """
    norm_cells = _get_norm_cells(6)

    # 1. Fase menstrual ativa
    slide_menstrual = SlideInputData(
        slide_id="TEST-FIX5-MENSTRUAL-TRUE",
        patient_age=50,
        is_menstrual_phase=True,
        has_endometrial_cells=True,
        is_endometrial_cytologically_benign=True,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_menstrual = engine.evaluate_slide(slide_menstrual)
    assert rep_menstrual.general_categorization == GeneralCategorization.NEGATIVE
    assert rep_menstrual.interpretation.endometrial_cells_finding is None
    assert not any(r.rule_id == "R_ENDOMETRIAL_CELLS_GE_45" for r in rep_menstrual.audit_log.rules_fired)

    # 2. Células endometriais benignas + cluster AGC endocervical
    cl_endo = ClusterInstance(
        cluster_id="CL_AGC_ENDO",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=15,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        glandular_origin="endocervical",
    )
    slide_endo_cluster = SlideInputData(
        slide_id="TEST-FIX5-BENIGN-ENDO-WITH-ENDOCERVICAL-AGC",
        patient_age=50,
        is_menstrual_phase=False,
        has_endometrial_cells=True,
        is_endometrial_cytologically_benign=True,
        cells=norm_cells,
        clusters=[cl_endo],
        squamous_cellularity_count=6000,
    )
    rep_endo_cluster = engine.evaluate_slide(slide_endo_cluster)
    assert GlandularBethesdaCategory.AGC_ENDOCERVICAL.value in rep_endo_cluster.interpretation.bethesda_categories
    assert "citologicamente benignas" in rep_endo_cluster.interpretation.endometrial_cells_finding
    assert "AGC de origem endometrial" not in rep_endo_cluster.interpretation.endometrial_cells_finding


def test_fix_6_glandular_artifact_uncertainty_protection_and_other_malignant_details(engine):
    """
    Correção 6:
    1. Cluster com arquitetura de AIS mas mal preservado (is_poorly_preserved=True) ou com incerteza
       é retido em AGC_FAVOR_NEOPLASIA e registrado no rules_trace.
    2. Detalhes de outras neoplasias malignas (other_malignant_neoplasms_details) são incluídos em
       other_malignant_findings e no summary_narrative.
    """
    norm_cells = _get_norm_cells(6)
    cl_ais_poor = ClusterInstance(
        cluster_id="CL_AIS_POOR",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        num_cells=20,
        is_3d_overlapping=True,
        loss_of_honeycomb=True,
        has_mitoses=True,
        is_poorly_preserved=True,
    )
    slide_ais_poor = SlideInputData(
        slide_id="TEST-FIX6-AIS-POOR",
        cells=norm_cells,
        clusters=[cl_ais_poor],
        squamous_cellularity_count=6000,
    )
    rep_ais_poor = engine.evaluate_slide(slide_ais_poor)
    assert GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA.value in rep_ais_poor.interpretation.bethesda_categories
    assert GlandularBethesdaCategory.AIS.value not in rep_ais_poor.interpretation.bethesda_categories
    assert any(r.rule_id == "R2B_GLAND_AIS_ARTIFACT_UNCERTAINTY_DOWNGRADE" for r in rep_ais_poor.audit_log.rules_fired)

    # Detalhes de outras neoplasias malignas
    slide_other = SlideInputData(
        slide_id="TEST-FIX6-OTHER-DETAILS",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        has_other_malignant_neoplasms=True,
        other_malignant_neoplasms_details="Linfoma não-Hodgkin",
    )
    rep_other = engine.evaluate_slide(slide_other)
    assert rep_other.interpretation.other_malignant_findings == ["Outras neoplasias malignas: Linfoma não-Hodgkin"]
    assert "Outras neoplasias malignas" not in rep_other.interpretation.inca_classification
    assert "Outras neoplasias malignas: Linfoma não-Hodgkin" in rep_other.interpretation.inca_classification
    assert "Outras neoplasias malignas: Linfoma não-Hodgkin" in rep_other.interpretation.summary_narrative


def test_final_5_edge_case_adjustments(engine):
    """
    Valida os 5 ajustes pontuais de casos de borda:
    1. Eliminação da zona morta em ASC-US (0.40 < N/C <= 0.50, Ic >= 0.14 e incerteza/artefato).
    2. Auxiliar unificado _is_slide_atrophic(data) e inclusão de 'Atrofia' em reactive_changes sem mutar input.
    3. Blindagem da calibração interna (Estágio 1) contra dessecamento, má preservação, reparo, metaplasia atípica e abstenção.
    4. Restrição de R4_MULTIVALUED_INDEPENDENCE à coexistência real (>= 2 linhagens ou >= 2 categorias).
    5. Ausência de duplicação em other_malignant_findings e inca_classification quando há detalhes.
    """
    norm_cells = _get_norm_cells(6)  # A_ref = 35.0

    # 1. Célula na antiga zona morta (ratio_area = 2.7, N/C = 0.45, Ic = 0.16) -> deve ser ASC-US (não NILM)
    dead_zone_cell = CellInstance(
        instance_id="DEAD_ZONE_ASCUS_01",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=94.5,  # 2.7 * 35.0
        area_cell=210.0,    # N/C = 94.5 / 210 = 0.45 (entre 0.40 e 0.50)
        solidity=0.84,      # Ic = 0.16 >= 0.14
        optical_density_mean=1.25,
    )
    rep_dz = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-FINAL-1A", cells=norm_cells + [dead_zone_cell], squamous_cellularity_count=6000)
    )
    assert rep_dz.interpretation.bethesda_categories == ["ASC-US"]
    # Apenas 1 linhagem ativa ("ASC-US") -> R4_MULTIVALUED_INDEPENDENCE NÃO deve disparar (Ajuste 4)
    assert not any(r.rule_id == "R4_MULTIVALUED_INDEPENDENCE" for r in rep_dz.audit_log.rules_fired)

    # 1b. Célula com ratio_area = 2.6, N/C = 0.30, sem hipercromasia mas com incerteza do classificador -> ASC-US
    uncertain_ascus_cell = CellInstance(
        instance_id="UNCERTAIN_ASCUS_02",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=91.0,  # 2.6 * 35.0
        area_cell=300.0,
        solidity=0.95,
        optical_density_mean=1.0,
        classifier_uncertainty=0.50,
    )
    rep_unc = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-FINAL-1B", cells=norm_cells + [uncertain_ascus_cell], squamous_cellularity_count=6000)
    )
    assert rep_unc.interpretation.bethesda_categories == ["ASC-US"]

    # 2. Lâmina NILM atrófica sem "Atrofia" em data.reactive_changes -> inclui "Atrofia" no relatório sem mutar input
    slide_atrophic_nilm = SlideInputData(
        slide_id="TEST-FINAL-2",
        cells=norm_cells,
        squamous_cellularity_count=6000,
        is_atrophic=True,
        reactive_changes=[],
    )
    assert engine._is_slide_atrophic(slide_atrophic_nilm) is True
    rep_atrophic_nilm = engine.evaluate_slide(slide_atrophic_nilm)
    assert "Atrofia" in rep_atrophic_nilm.interpretation.reactive_changes
    assert "Atrofia" in rep_atrophic_nilm.educational_notes.reactive_changes
    assert slide_atrophic_nilm.reactive_changes == []  # Input original intacto

    # 3. Calibração interna ignora células com dessecamento, má preservação ou reparo
    contaminated_candidates = [
        CellInstance(
            instance_id=f"DRY_REF_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
            is_reference_candidate=True,
            area_nuclear=90.0,  # Espuriamente aumentada por dessecamento
            area_cell=450.0,
            solidity=0.96,
            optical_density_mean=1.0,
            has_drying_artifact=True,
        )
        for i in range(6)
    ]
    rep_calib = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-FINAL-3",
            cells=norm_cells + contaminated_candidates,
            squamous_cellularity_count=6000,
        )
    )
    assert rep_calib.audit_log.calibration.reference_cells_count == 6
    assert rep_calib.audit_log.calibration.median_nuclear_area_um2 == 35.0


def test_p02_external_wsi_handshake_and_cross_lab_invariance(engine):
    """
    P0.2: Handshake oficial WSI + Invariância Cross-Lab (0.55x Lab Claro, 1.0x Base, 1.80x Lab Escuro).
    Verifica ausência de shrinkage ao CRIC (0.49 / 38.99), preservação de cellular_maturity válida,
    propagação de calibration_qc_flags e idêntica classificação Bethesda / H_rel / contagem HSIL.
    """
    base_ref_od = 0.48
    base_ref_a = 44.0
    base_ref_e = 3.20

    def _run_domain(od_scale: float):
        ref_cells = [
            CellInstance(
                instance_id=f"WSI_P1_C{i+1}",
                patch_id="WSI_P1",
                bbox=BoundingBox(ymin=10, xmin=10, ymax=80, xmax=80),
                cell_type_annotation="intermediate_squamous",
                is_reference_candidate=True,
                area_nuclear=base_ref_a,
                area_cell=620.0,
                solidity=0.96,
                optical_density_mean=round(base_ref_od * od_scale, 4),
                chromatin_entropy=base_ref_e,
                cellular_maturity="intermediária",
            )
            for i in range(4)
        ]
        # Célula basal benigna pré-classificada válida (não deve ser sobrescrita) + célula indefinida (deve ser calculada)
        preserved_sup = CellInstance(
            instance_id="WSI_P1_C5",
            patch_id="WSI_P1",
            bbox=BoundingBox(ymin=100, xmin=10, ymax=190, xmax=100),
            area_nuclear=30.0,
            area_cell=350.0,  # rel_ac ~ 7.95 (< 11.4), mas já veio validamente anotada como 'superficial'
            solidity=0.96,
            optical_density_mean=round(0.45 * od_scale, 4),
            chromatin_entropy=base_ref_e,
            cellular_maturity="superficial",
        )
        undef_cell = CellInstance(
            instance_id="WSI_P1_C6",
            patch_id="WSI_P1",
            bbox=BoundingBox(ymin=200, xmin=10, ymax=280, xmax=90),
            area_nuclear=38.0,
            area_cell=580.0,
            solidity=0.96,
            optical_density_mean=round(0.47 * od_scale, 4),
            chromatin_entropy=base_ref_e,
            cellular_maturity="indefinido",
        )
        # 10 células HSIL com H_rel = 0.72 / 0.48 = 1.50 (em Lab Claro 0.55x -> OD=0.396 < 0.49! Sem handshake falharia!)
        hsil_cells = [
            CellInstance(
                instance_id=f"WSI_P2_C{i+1}",
                patch_id="WSI_P2",
                bbox=BoundingBox(ymin=10 + i * 5, xmin=10, ymax=40 + i * 5, xmax=40),
                area_nuclear=74.0,
                area_cell=120.0,  # N/C = 0.617
                solidity=0.82,    # Ic = 0.18
                optical_density_mean=round(0.72 * od_scale, 4),
                chromatin_entropy=2.85,
                cellular_maturity="basal",
            )
            for i in range(10)
        ]
        slide = SlideInputData(
            slide_id=f"CROSS_LAB_{od_scale:.2f}",
            specimen_type=SpecimenPreparation.LIQUID_BASED,
            microns_per_pixel=0.25,
            measurement_unit="um2",
            rule_profile="upstream_calibrated",
            calibration_source="external_wsi",
            reference_a_um2=base_ref_a,
            reference_od=round(base_ref_od * od_scale, 4),
            reference_entropy=base_ref_e,
            reference_cells_count=12,
            calibration_qc_flags=["flat_field_applied", "low_background"],
            cells=ref_cells + [preserved_sup, undef_cell] + hsil_cells,
            squamous_cellularity_count=6500,
        )
        rep = engine.evaluate_slide(slide)
        return rep, preserved_sup, undef_cell, hsil_cells

    rep_base, sup_base, undef_base, hsil_base = _run_domain(1.0)
    rep_light, _, _, _ = _run_domain(0.55)
    rep_dark, _, _, _ = _run_domain(1.80)

    for rep, scale in ((rep_base, 1.0), (rep_light, 0.55), (rep_dark, 1.80)):
        cal = rep.audit_log.calibration
        assert cal is not None
        assert cal.calibration_method == "external_wsi_calibration"
        assert cal.is_fallback_used is False
        assert cal.calibration_unit == "um2"
        assert cal.median_nuclear_area_um2 == base_ref_a
        assert cal.median_optical_density == round(base_ref_od * scale, 2)
        assert cal.median_chromatin_entropy == round(base_ref_e, 2)
        assert cal.reference_cells_count == 12
        assert cal.qc_flags == ["flat_field_applied", "low_background"]
        assert rep.interpretation.bethesda_categories == ["HSIL"], (scale, rep.interpretation.bethesda_categories)

    # Verifica QC flags no Estágio 0 (sem rule_id órfão) e Estágio 1
    s0 = [r for r in rep_base.audit_log.rules_fired if r.rule_id == "R_STAGE0_MORPHOMETRY_INGESTION"][0]
    assert s0.measured_value["calibration_qc_flags"] == ["flat_field_applied", "low_background"]
    assert "flat_field_applied" in s0.description

    # Preservação de cellular_maturity válida e não-mutação de 'indefinido' no input original (P0.2 + P1.4)
    assert sup_base.cellular_maturity == "superficial"
    assert undef_base.cellular_maturity == "indefinido"
    # Na cópia do Estágio 1, verifica que 'superficial' é preservado e 'indefinido' é resolvido
    slide_wsi_copy = SlideInputData(
        slide_id="CROSS_LAB_CHECK_MAT",
        specimen_type=SpecimenPreparation.LIQUID_BASED,
        microns_per_pixel=0.25,
        measurement_unit="um2",
        rule_profile="upstream_calibrated",
        calibration_source="external_wsi",
        reference_a_um2=base_ref_a,
        reference_od=base_ref_od,
        reference_entropy=base_ref_e,
        reference_cells_count=12,
        cells=[
            sup_base.model_copy(deep=True) if hasattr(sup_base, "model_copy") else sup_base.copy(deep=True),
            undef_base.model_copy(deep=True) if hasattr(undef_base, "model_copy") else undef_base.copy(deep=True),
        ],
        squamous_cellularity_count=6500,
    )
    th_wsi, _, _ = engine._stage_0_preanalytic_gate(slide_wsi_copy, [])
    engine._stage_1_internal_calibration(slide_wsi_copy, th_wsi, [])
    assert slide_wsi_copy.cells[0].cellular_maturity == "superficial"
    assert slide_wsi_copy.cells[1].cellular_maturity != "indefinido"

    # Mesmo H_rel e mesma contagem/sensibilidade de HSIL nos 3 laboratórios
    def _hsil_h_rels(rep):
        return [
            r.measured_value["H_rel"]
            for r in rep.audit_log.rules_fired
            if r.rule_id in ("R2A_BASAL_HIGH_GRADE", "R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL")
        ]

    h_base = _hsil_h_rels(rep_base)
    h_light = _hsil_h_rels(rep_light)
    h_dark = _hsil_h_rels(rep_dark)
    assert len(h_base) == 10 and len(h_light) == 10 and len(h_dark) == 10
    assert h_base == h_light == h_dark
    assert all(abs(h - 1.50) <= 0.01 for h in h_base)


def test_p03_squamous_hcg_does_not_trigger_agc_or_ais(engine):
    """
    P0.3: Ramo 2B não deve classificar HCG escamoso real (sincício de HSIL sem arquitetura glandular
    positiva e sem origem glandular) como AIS ou AGC_NOS, mesmo quando nuclear_elongation_ratio >= 1.80.
    """
    norm_cells = _get_norm_cells(6)

    for palisading_flag in (False, True):
        for profile in ("upstream_calibrated", "standard_bethesda"):
            squamous_hcg = ClusterInstance(
                cluster_id="CRIC_SQUAMOUS_HCG_K2",
                patch_id="p_hcg",
                bbox=BoundingBox(ymin=20, xmin=20, ymax=220, xmax=220),
                num_cells=67,
                optical_density_mean=0.838,
                nuclear_overlapping_ratio=0.035,
                is_3d_overlapping=False,
                is_hyperchromatic_crowded_group=True,
                loss_of_honeycomb=False,
                has_rosettes=False,
                has_feathering=False,
                has_palisading=palisading_flag,
                nuclear_elongation_ratio=1.90,
            )
            rep = engine.evaluate_slide(
                SlideInputData(
                    slide_id=f"TEST-P03-HCG-{profile}-{palisading_flag}",
                    rule_profile=profile,
                    cells=norm_cells,
                    clusters=[squamous_hcg],
                    squamous_cellularity_count=6000,
                )
            )
            assert rep.interpretation.glandular_findings == [], (profile, palisading_flag, rep.interpretation.glandular_findings)
            assert rep.interpretation.bethesda_categories == ["NILM"]

    # Cluster com atipia nuclear marcante e alongamento >= 1.80, porém SEM arquitetura glandular positiva,
    # não deve cair em AIS (pode cair em AGC favorecendo neoplasia, nunca AIS por alongamento isolado).
    elong_only_atypia = ClusterInstance(
        cluster_id="ELONG_NO_GLAND_ARCH",
        patch_id="p_hcg",
        bbox=BoundingBox(ymin=20, xmin=20, ymax=150, xmax=150),
        num_cells=12,
        is_3d_overlapping=False,
        nuclear_overlapping_ratio=0.05,
        is_hyperchromatic_crowded_group=True,
        loss_of_honeycomb=False,
        has_rosettes=False,
        has_feathering=False,
        has_palisading=False,
        has_marked_nuclear_atypia=True,
        nuclear_elongation_ratio=1.95,
    )
    rep_no_ais = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-P03-NO-FALSE-AIS",
            cells=norm_cells,
            clusters=[elong_only_atypia],
            squamous_cellularity_count=6000,
        )
    )
    assert GlandularBethesdaCategory.AIS.value not in rep_no_ais.interpretation.bethesda_categories
    assert GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA.value in rep_no_ais.interpretation.bethesda_categories


def test_p04_endometrial_atypical_inca_note_no_contradiction(engine):
    """
    P0.4: Quando is_endometrial_cytologically_benign=False em mulher >= 45 anos (ex.: 52 anos),
    a tradução INCA não pode afirmar 'citologicamente normais'.
    """
    from mappings.inca_mapping import format_endometrial_cell_note_inca

    norm_cells = _get_norm_cells(6)
    slide_atypical_52 = SlideInputData(
        slide_id="TEST-P04-ENDO-ATYPICAL-52",
        patient_age=52,
        has_endometrial_cells=True,
        endometrial_cells_count=6,
        is_endometrial_cytologically_benign=False,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_atyp = engine.evaluate_slide(slide_atypical_52)
    assert GlandularBethesdaCategory.AGC_ENDOMETRIAL.value in rep_atyp.interpretation.bethesda_categories
    assert not any("citologicamente normais" in item.lower() for item in rep_atyp.interpretation.inca_classification)
    assert any("endometriais atípicas" in item.lower() for item in rep_atyp.interpretation.inca_classification)

    # is_benign=None também não deve afirmar 'citologicamente normais'
    slide_none_52 = SlideInputData(
        slide_id="TEST-P04-ENDO-NONE-52",
        patient_age=52,
        has_endometrial_cells=True,
        endometrial_cells_count=4,
        is_endometrial_cytologically_benign=None,
        cells=norm_cells,
        squamous_cellularity_count=6000,
    )
    rep_none = engine.evaluate_slide(slide_none_52)
    assert not any("citologicamente normais" in item.lower() for item in rep_none.interpretation.inca_classification)

    # Retrocompatibilidade direta da assinatura com default is_benign=True
    assert "citologicamente normais" in format_endometrial_cell_note_inca(52)


def _dump_model(obj: Any) -> Dict[str, Any]:
    return obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()


def test_p14_evaluate_slide_does_not_mutate_input(engine):
    """
    P1.4: Passar um SlideInputData para evaluate_slide() não deve mutar nenhum campo
    do objeto de entrada (células, flags, nc_ratio, fuzzy_scores, reactive_changes, etc.).
    """
    raw_cell = CellInstance(
        instance_id="IMMUT_01",
        patch_id="p_immut",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=70.0,
        area_cell=110.0,
        solidity=0.81,
        optical_density_mean=1.65,
        chromatin_entropy=2.9,
        num_nuclei=2,
        is_binucleated=False,
        nc_ratio=None,
        cellular_maturity="indefinido",
    )
    slide = SlideInputData(
        slide_id="TEST-P14-IMMUTABLE",
        specimen_type=SpecimenPreparation.LIQUID_BASED,
        cells=_get_norm_cells(6) + [raw_cell],
        squamous_cellularity_count=6000,
        is_atrophic=True,
        reactive_changes=[],
        calibration_qc_flags=["flat_field_applied"],
    )
    snapshot_before = _dump_model(slide)
    report = engine.evaluate_slide(slide)
    snapshot_after = _dump_model(slide)

    assert snapshot_before == snapshot_after
    assert report.interpretation.reactive_changes == ["Atrofia"]


def test_p14_thread_pool_concurrent_determinism(engine):
    """
    P1.4: Execução concorrente em ThreadPoolExecutor (8 threads) com payloads heterogêneos
    (CPS, CML, upstream px2, external_wsi, glandular/R4, rejeição pré-analítica) sobre uma
    mesma instância compartilhada do motor deve ser 100% idêntica à execução sequencial.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _comparable(rep) -> Dict[str, Any]:
        d = _dump_model(rep)
        d["audit_log"]["execution_timestamp"] = "FIXED"
        return d

    # Monta 6 lâminas heterogêneas
    norm = _get_norm_cells(6)
    s_cps_unsat = SlideInputData(
        slide_id="CONC_CPS_UNSAT",
        specimen_type=SpecimenPreparation.CONVENTIONAL,
        cells=norm,
        squamous_cellularity_count=6500,
    )
    s_cml_hsil = SlideInputData(
        slide_id="CONC_CML_HSIL",
        specimen_type=SpecimenPreparation.LIQUID_BASED,
        cells=norm + [
            CellInstance(
                instance_id=f"HS_{i}",
                patch_id="p2",
                bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
                area_nuclear=68.0,
                area_cell=95.0,
                solidity=0.80,
                optical_density_mean=1.65,
            )
            for i in range(10)
        ],
        squamous_cellularity_count=7000,
    )
    s_px_upstream = SlideInputData(
        slide_id="CONC_UPSTREAM_PX2",
        measurement_unit="px2",
        rule_profile="upstream_calibrated",
        cells=[
            CellInstance(
                instance_id=f"PX_P1_C{i+1}",
                patch_id="PX_P1",
                bbox=BoundingBox(ymin=10, xmin=10, ymax=80, xmax=80),
                is_reference_candidate=True,
                area_nuclear=740.0,
                area_cell=12000.0,
                solidity=0.96,
                optical_density_mean=0.48,
                chromatin_entropy=3.3,
            )
            for i in range(5)
        ] + [
            CellInstance(
                instance_id="PX_P1_C6",
                patch_id="PX_P1",
                bbox=BoundingBox(ymin=100, xmin=100, ymax=150, xmax=150),
                area_nuclear=1650.0,
                area_cell=12500.0,
                solidity=0.90,
                optical_density_mean=0.60,
                chromatin_entropy=3.4,
                has_perinuclear_halo=True,
            )
        ],
        squamous_cellularity_count=6000,
    )
    s_ext_wsi = SlideInputData(
        slide_id="CONC_EXT_WSI",
        specimen_type=SpecimenPreparation.LIQUID_BASED,
        microns_per_pixel=0.25,
        measurement_unit="um2",
        rule_profile="upstream_calibrated",
        calibration_source="external_wsi",
        reference_a_um2=44.0,
        reference_od=0.264,
        reference_entropy=3.20,
        reference_cells_count=10,
        cells=[
            CellInstance(
                instance_id=f"EXT_P1_C{i+1}",
                patch_id="EXT_P1",
                bbox=BoundingBox(ymin=10, xmin=10, ymax=40, xmax=40),
                area_nuclear=74.0,
                area_cell=115.0,
                solidity=0.81,
                optical_density_mean=0.41,
                chromatin_entropy=2.9,
            )
            for i in range(10)
        ],
        squamous_cellularity_count=6500,
    )
    s_gland_r4 = SlideInputData(
        slide_id="CONC_GLAND_R4",
        specimen_type=SpecimenPreparation.LIQUID_BASED,
        cells=norm + [
            CellInstance(
                instance_id="LS_1",
                patch_id="p1",
                bbox=BoundingBox(ymin=20, xmin=20, ymax=80, xmax=80),
                area_nuclear=125.0,
                area_cell=550.0,
                solidity=0.92,
                optical_density_mean=1.45,
                has_perinuclear_halo=True,
                num_nuclei=2,
            )
        ],
        clusters=[
            ClusterInstance(
                cluster_id="CL_CONC",
                patch_id="p1",
                bbox=BoundingBox(ymin=200, xmin=200, ymax=300, xmax=300),
                num_cells=14,
                is_3d_overlapping=True,
                nuclear_overlapping_ratio=0.38,
                loss_of_honeycomb=True,
                glandular_origin="endocervical",
            )
        ],
        squamous_cellularity_count=6200,
    )
    s_rejected = SlideInputData(
        slide_id="CONC_REJECTED",
        is_broken=True,
        cells=norm,
        squamous_cellularity_count=6000,
    )

    payloads = [s_cps_unsat, s_cml_hsil, s_px_upstream, s_ext_wsi, s_gland_r4, s_rejected]
    expected_by_id = {p.slide_id: _comparable(engine.evaluate_slide(p)) for p in payloads}

    # 24 submissões concorrentes em 8 threads alternando a ordem dos domínios
    tasks = [payloads[i % len(payloads)] for i in range(24)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(engine.evaluate_slide, tasks))

    for req, rep in zip(tasks, results):
        assert _comparable(rep) == expected_by_id[req.slide_id], f"Divergência concorrente em {req.slide_id}"


def test_p15_normative_refinements_r4_nc_atrophy_cvod_and_exports(engine):
    """
    P1.5: Valida os 7 ajustes finos:
    1. R4 só dispara com >= 2 linhagens ativas (LSIL + ASC-H intra-linhagem é apenas R3).
    2. min_mu_area_lsil_without_cytopathy é lido de thresholds.yaml (não 0.55 hardcoded).
    3. Fronteira N/C == 0.50 entra no eixo basal/alto grau (>= 0.50).
    4. _is_slide_atrophic não marca células grandes (A_rel > 1.45) como parabasais atróficas.
    5. CellInstance aceita cv_od >= 0 opcional (retrocompatível).
    6. Exports SpecimenPreparation, OtherMalignantBethesdaCategory e format_endometrial_cell_note_inca.
    """
    import copy
    from schemas import SpecimenPreparation as ExportedPrep, OtherMalignantBethesdaCategory as ExportedOther
    from mappings import format_endometrial_cell_note_inca as exported_endo_fn

    assert ExportedPrep.CONVENTIONAL.value == "CONVENTIONAL"
    assert ExportedOther.OTHER_MALIGNANT_NEOPLASMS.value == "Outras neoplasias malignas"
    assert "50 anos" in exported_endo_fn(50)

    norm = _get_norm_cells(6)

    # 1. LSIL + ASC-H (mesma linhagem escamosa): R3 dispara, R4 NÃO dispara
    lsil_cell = CellInstance(
        instance_id="P15_LSIL_1",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=120.0,
        area_cell=550.0,
        solidity=0.92,
        optical_density_mean=1.45,
        has_perinuclear_halo=True,
        num_nuclei=2,
        cv_od=0.33,
    )
    hg_sparse = CellInstance(
        instance_id="P15_HG_1",
        patch_id="p1",
        bbox=BoundingBox(ymin=60, xmin=60, ymax=90, xmax=90),
        area_nuclear=65.0,
        area_cell=95.0,
        solidity=0.81,
        optical_density_mean=1.6,
        cv_od=0.41,
    )
    rep_r3 = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-P15-R3-NOT-R4",
            cells=norm + [lsil_cell, hg_sparse],
            squamous_cellularity_count=6000,
        )
    )
    assert rep_r3.interpretation.bethesda_categories == ["LSIL", "ASC-H"]
    assert any(r.rule_id == "R3_EXCEPTION_LSIL_ASCH" for r in rep_r3.audit_log.rules_fired)
    assert not any(r.rule_id == "R4_MULTIVALUED_INDEPENDENCE" for r in rep_r3.audit_log.rules_fired)

    # 2. min_mu_area_lsil_without_cytopathy configurável via thresholds.yaml
    cfg_custom = copy.deepcopy(engine.config)
    cfg_custom["bethesda_universal_constants"]["low_grade_count"]["min_mu_area_lsil_without_cytopathy"] = 0.40
    custom_engine = BethesdaDeterministicRuleEngine(cfg_custom)
    borderline_cell = CellInstance(
        instance_id="P15_BORDERLINE_LSIL",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=60, xmax=60),
        area_nuclear=106.0,  # A_rel = 3.029 -> mu_area_lsil ~ 0.518 (entre 0.40 e 0.55)
        area_cell=500.0,
        solidity=0.94,
        optical_density_mean=1.45,
        has_perinuclear_halo=False,
        num_nuclei=1,
    )
    rep_custom = custom_engine.evaluate_slide(
        SlideInputData(slide_id="TEST-P15-YAML-MU", cells=norm + [borderline_cell], squamous_cellularity_count=6000)
    )
    assert rep_custom.interpretation.bethesda_categories == ["LSIL"]

    # 3. Fronteira exata N/C == 0.50 entra no eixo basal/alto grau
    nc_boundary_cell = CellInstance(
        instance_id="P15_NC_050",
        patch_id="p1",
        bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
        area_nuclear=60.0,
        area_cell=120.0,  # N/C == 0.50 exato
        solidity=0.84,    # Ic = 0.16
        optical_density_mean=1.50,
    )
    rep_nc050 = engine.evaluate_slide(
        SlideInputData(slide_id="TEST-P15-NC050", cells=norm + [nc_boundary_cell], squamous_cellularity_count=6000)
    )
    assert rep_nc050.interpretation.bethesda_categories == ["ASC-H"]
    assert any(r.rule_id == "R2A_BASAL_HIGH_GRADE" for r in rep_nc050.audit_log.rules_fired)

    # 4. _is_slide_atrophic não trata células grandes (A_rel > 1.45) como parabasais atróficas
    large_misannotated = [
        CellInstance(
            instance_id=f"LARGE_PB_{i}",
            patch_id="p1",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
            area_nuclear=95.0,  # A_rel = 95 / 35 = 2.71 > 1.45
            area_cell=550.0,    # N/C = 0.173
            solidity=0.95,
            optical_density_mean=1.1,
            cell_type_annotation="parabasal",
        )
        for i in range(6)
    ]
    hsil_10 = [
        CellInstance(
            instance_id=f"P15_HSIL_{i}",
            patch_id="p2",
            bbox=BoundingBox(ymin=100, xmin=100, ymax=130, xmax=130),
            area_nuclear=65.0,
            area_cell=90.0,
            solidity=0.81,
            optical_density_mean=1.6,
        )
        for i in range(10)
    ]
    rep_no_false_atrophy = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-P15-NO-FALSE-ATROPHY-LARGE",
            cells=norm + large_misannotated + hsil_10,
            squamous_cellularity_count=6000,
        )
    )
    assert rep_no_false_atrophy.interpretation.bethesda_categories == ["HSIL"]
    assert not any(r.rule_id == "R_DIFF_ATROPHY_MIMIC" for r in rep_no_false_atrophy.audit_log.rules_fired)


def test_wsi_calibrated_profile_thresholds_cvod_and_fuzzy_scope(engine):
    """Regressão do perfil opt-in external_wsi_calibration (rule_profile='upstream_wsi_calibrated'):
    (1) Ativa limiares low_grade/high_grade sob rule_profile='upstream_wsi_calibrated' + external_wsi
        vs. preserva comportamento legado em 'upstream_calibrated' (opt-in explícito) e sem external_wsi;
    (2) Promove LSIL via cv_od >= 0.30 exclusivamente quando o perfil calibrado WSI está ativo;
    (3) Aplica fuzzy_ratio_area_lsil_t=2.55 apenas em upstream_wsi_calibrated + external_wsi_calibration
        (nunca vaza para standard_bethesda nem para upstream_calibrated).
    """
    bbox = BoundingBox(ymin=0, xmin=0, ymax=80, xmax=80)

    def _make_lg_cell(cv_od_val):
        return CellInstance(
            instance_id="P1_C1",
            patch_id="P1",
            bbox=bbox,
            area_nuclear=85.1,       # 85.1 / 46.0 = 1.85x (entre 1.80 WSI e 2.00 legado)
            area_cell=900.0,
            nc_ratio=0.095,
            solidity=0.97,
            irregularity_contour=0.03,
            optical_density_mean=0.38,  # 0.38 / 0.50 = 0.76x (entre 0.72 e 0.84)
            cv_od=cv_od_val,
            chromatin_entropy=3.35,     # 3.35 / 3.35 = 1.00x
            has_perinuclear_halo=False,
            num_nuclei=1,
            cellular_maturity="intermediaria",
        )

    # (1a) e (2): opt-in upstream_wsi_calibrated + external_wsi + cv_od >= 0.30 -> LSIL
    slide_wsi_cvod = SlideInputData(
        slide_id="WSI_CVOD_ON",
        microns_per_pixel=0.228,
        measurement_unit="um2",
        rule_profile="upstream_wsi_calibrated",
        calibration_source="external_wsi",
        reference_a_um2=46.0,
        reference_od=0.50,
        reference_entropy=3.35,
        reference_cells_count=20,
        cells=[_make_lg_cell(0.35)],
        squamous_cellularity_count=8000,
    )
    rep_wsi_cvod = engine.evaluate_slide(slide_wsi_cvod)
    assert "LSIL" in rep_wsi_cvod.interpretation.squamous_findings, (
        f"Esperado LSIL via upstream_wsi_calibrated + external_wsi + cv_od>=0.30, obtido {rep_wsi_cvod.interpretation.squamous_findings}"
    )
    lsil_traces = [rf for rf in rep_wsi_cvod.audit_log.rules_fired if rf.rule_id == "R2A_EPID_LSIL"]
    assert lsil_traces and lsil_traces[0].measured_value.get("cv_od") == 0.35

    # Opt-in com cv_od=None -> permanece ASC-US
    slide_wsi_nocvod = SlideInputData(
        slide_id="WSI_CVOD_NONE",
        microns_per_pixel=0.228,
        measurement_unit="um2",
        rule_profile="upstream_wsi_calibrated",
        calibration_source="external_wsi",
        reference_a_um2=46.0,
        reference_od=0.50,
        reference_entropy=3.35,
        reference_cells_count=20,
        cells=[_make_lg_cell(None)],
        squamous_cellularity_count=8000,
    )
    rep_wsi_nocvod = engine.evaluate_slide(slide_wsi_nocvod)
    assert "ASC-US" in rep_wsi_nocvod.interpretation.squamous_findings and "LSIL" not in rep_wsi_nocvod.interpretation.squamous_findings

    # Perfil padrão upstream_calibrated (sem opt-in) preserva limiares legados mesmo com external_wsi + cv_od=0.35
    slide_default_ext = SlideInputData(
        slide_id="UPSTREAM_DEFAULT_EXT_WSI",
        microns_per_pixel=0.228,
        measurement_unit="um2",
        rule_profile="upstream_calibrated",
        calibration_source="external_wsi",
        reference_a_um2=46.0,
        reference_od=0.50,
        reference_entropy=3.35,
        reference_cells_count=20,
        cells=[_make_lg_cell(0.35)],
        squamous_cellularity_count=8000,
    )
    rep_default_ext = engine.evaluate_slide(slide_default_ext)
    assert "ASC-US" in rep_default_ext.interpretation.squamous_findings and "LSIL" not in rep_default_ext.interpretation.squamous_findings

    # Sem external_wsi (mesmo solicitando upstream_wsi_calibrated): cv_od e limiares WSI permanecem inativos -> ASC-US
    cell_leg = CellInstance(
        instance_id="P2_C1",
        patch_id="P2",
        bbox=bbox,
        area_nuclear=80.0,      # 80.0 / 38.99 = 2.05x (>= 2.00 legado)
        area_cell=900.0,
        nc_ratio=0.089,
        solidity=0.97,
        irregularity_contour=0.03,
        optical_density_mean=0.372,  # 0.372 / 0.49 = 0.76x (entre 0.74 e 0.86)
        cv_od=0.35,
        chromatin_entropy=3.35,      # E_rel = 1.00 (< 1.08)
        has_perinuclear_halo=False,
        num_nuclei=1,
    )
    slide_legacy = SlideInputData(
        slide_id="LEGACY_NO_WSI",
        microns_per_pixel=0.228,
        measurement_unit="um2",
        rule_profile="upstream_wsi_calibrated",
        cells=[cell_leg],
        squamous_cellularity_count=8000,
    )
    rep_legacy = engine.evaluate_slide(slide_legacy)
    assert "ASC-US" in rep_legacy.interpretation.squamous_findings and "LSIL" not in rep_legacy.interpretation.squamous_findings

    # (1b) high_grade.small_cell_max_rel_area: 6.40 sob upstream_wsi_calibrated + external_wsi vs. 7.50 no legado.
    cell_hg_border_wsi = CellInstance(
        instance_id="P3_C1",
        patch_id="P3",
        bbox=bbox,
        area_nuclear=127.0,     # 127.0 / 46.0 = 2.76x
        area_cell=317.4,        # 317.4 / 46.0 = 6.90x (> 6.40, < 7.50)
        nc_ratio=0.40,
        solidity=0.95,
        irregularity_contour=0.05,
        optical_density_mean=0.50,
        chromatin_entropy=3.35,
        has_perinuclear_halo=False,
        num_nuclei=1,
        cellular_maturity="intermediaria",
    )
    rep_hg_wsi = engine.evaluate_slide(
        SlideInputData(
            slide_id="WSI_HG_RELAC",
            microns_per_pixel=0.228,
            measurement_unit="um2",
            rule_profile="upstream_wsi_calibrated",
            calibration_source="external_wsi",
            reference_a_um2=46.0,
            reference_od=0.50,
            reference_entropy=3.35,
            reference_cells_count=20,
            cells=[cell_hg_border_wsi],
            squamous_cellularity_count=8000,
        )
    )
    assert "LSIL" in rep_hg_wsi.interpretation.squamous_findings and "ASC-H" not in rep_hg_wsi.interpretation.squamous_findings

    cell_hg_border_leg = CellInstance(
        instance_id="P4_C1",
        patch_id="P4",
        bbox=bbox,
        area_nuclear=107.6,     # 107.6 / 38.99 = 2.76x
        area_cell=269.0,        # 269.0 / 38.99 = 6.90x (< 7.50)
        nc_ratio=0.40,
        solidity=0.95,
        irregularity_contour=0.05,
        optical_density_mean=0.49,
        chromatin_entropy=3.35,
        has_perinuclear_halo=False,
        num_nuclei=1,
    )
    rep_hg_leg = engine.evaluate_slide(
        SlideInputData(
            slide_id="LEG_HG_RELAC",
            microns_per_pixel=0.228,
            measurement_unit="um2",
            rule_profile="upstream_calibrated",
            cells=[cell_hg_border_leg],
            squamous_cellularity_count=8000,
        )
    )
    assert "ASC-H" in rep_hg_leg.interpretation.squamous_findings

    # (3) Escopo do fuzzy_ratio_area_lsil_t: permanece 3.00 em standard_bethesda mesmo com external_wsi.
    cell_std_border = CellInstance(
        instance_id="STD_C1",
        patch_id="P5",
        bbox=bbox,
        area_nuclear=140.3,     # 140.3 / 46.0 = 3.05x
        area_cell=900.0,
        nc_ratio=0.156,
        solidity=0.96,
        irregularity_contour=0.04,
        optical_density_mean=0.70,   # 0.70 / 0.50 = 1.40x (>= 1.35 hyperchromasia_ratio_lsil_min)
        chromatin_entropy=3.35,
        has_perinuclear_halo=False,
        num_nuclei=1,
        cellular_maturity="intermediaria",
    )
    rep_std = engine.evaluate_slide(
        SlideInputData(
            slide_id="STD_BETHESDA_EXT_WSI",
            microns_per_pixel=0.228,
            measurement_unit="um2",
            rule_profile="standard_bethesda",
            calibration_source="external_wsi",
            reference_a_um2=46.0,
            reference_od=0.50,
            reference_entropy=3.35,
            reference_cells_count=20,
            cells=[cell_std_border],
            squamous_cellularity_count=8000,
        )
    )
    assert "ASC-US" in rep_std.interpretation.squamous_findings and "LSIL" not in rep_std.interpretation.squamous_findings, (
        f"fuzzy_ratio_area_lsil_t vazou para standard_bethesda! Obtido: {rep_std.interpretation.squamous_findings}"
    )
    assert any(r.rule_id == "R5_LOW_GRADE_DOWNGRADE_ASCUS" for r in rep_std.audit_log.rules_fired), (
        "Esperado disparo explícito de R5_LOW_GRADE_DOWNGRADE_ASCUS para comprovar mu_area_lsil < 0.55 em standard_bethesda!"
    )


def test_external_wsi_calibration_preserves_ratios_and_cross_lab_invariance(engine):
    """
    Garante retrocompatibilidade com os aliases da main (`reference_nuclear_area`,
    `reference_optical_density`, `reference_chromatin_entropy`) sob `calibration_source='external_wsi'`,
    preservando a referência WSI enviada e mantendo o diagnóstico estritamente invariante
    sob deslocamento óptico cross-lab (Lab Claro 0.55x vs. CRIC 1.0x vs. Lab Escuro 1.75x).
    """
    base_od_ref = 0.50
    base_a_ref = 750.0
    base_e_ref = 3.35

    def _build_slide(od_factor: float) -> SlideInputData:
        ref_cell = CellInstance(
            instance_id="P_EXT_C1",
            patch_id="P_EXT",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=50, xmax=50),
            area_nuclear=750.0,
            area_cell=18000.0,
            solidity=0.96,
            optical_density_mean=base_od_ref * od_factor,
            chromatin_entropy=base_e_ref,
            iod=750.0 * base_od_ref * od_factor,
        )
        hsil_cell = CellInstance(
            instance_id="P_EXT_C2",
            patch_id="P_EXT",
            bbox=BoundingBox(ymin=60, xmin=60, ymax=110, xmax=110),
            area_nuclear=1100.0,
            area_cell=1550.0,  # N/C = 0.7097
            solidity=0.84,
            optical_density_mean=0.80 * od_factor,  # H_rel = 1.60
            chromatin_entropy=3.40,
            iod=1100.0 * 0.80 * od_factor,
        )
        return SlideInputData(
            slide_id=f"TEST-EXT-WSI-{od_factor}",
            calibration_source="external_wsi",
            reference_nuclear_area=base_a_ref,
            reference_optical_density=base_od_ref * od_factor,
            reference_chromatin_entropy=base_e_ref,
            reference_cells_count=30,
            cells=[ref_cell, hsil_cell],
            squamous_cellularity_count=6000,
        )

    cats_by_lab = []
    for factor in (0.55, 1.00, 1.75):
        rep = engine.evaluate_slide(_build_slide(factor))
        cal = rep.audit_log.calibration
        assert cal.calibration_method == "external_wsi_calibration"
        assert abs(cal.median_optical_density - round(base_od_ref * factor, 2)) <= 0.01
        cats_by_lab.append(rep.interpretation.bethesda_categories)

    assert cats_by_lab[0] == cats_by_lab[1] == cats_by_lab[2] == ["HSIL"]


def test_full_internal_reference_does_not_shrink_to_cric_anchor(engine):
    """
    Garante que quando uma lâmina upstream possui >= min_reference_cells_count células
    intermediárias normais próprias, o Estágio 1 NÃO encolhe OD_ref para a âncora fixa do CRIC (0.49)
    (`cohort_anchor_weight_full == 0.0`).
    """
    light_lab_cells = [
        CellInstance(
            instance_id=f"P_LIGHT_C{i}",
            patch_id="P_LIGHT",
            bbox=BoundingBox(ymin=10, xmin=10, ymax=80, xmax=80),
            area_nuclear=720.0,
            area_cell=20000.0,  # N/C = 0.036 <= 0.08
            solidity=0.96,
            optical_density_mean=0.27,
            chromatin_entropy=3.20,
            iod=720.0 * 0.27,
            cellular_maturity="intermediária",
        )
        for i in range(6)
    ]
    rep = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-FULL-INTERNAL-NO-SHRINK",
            cells=light_lab_cells,
            squamous_cellularity_count=6000,
        )
    )
    cal = rep.audit_log.calibration
    assert cal.calibration_method == "strict_internal_intermediate_reference"
    assert abs(cal.median_optical_density - 0.27) <= 0.01


def test_cric_cv_split_is_disjoint_stratified_and_unsupervised_anchors_leak_free(_engine):
    """
    Verifica que a suíte de validação cruzada CRIC divide estritamente por slide_id (zero overlap),
    representa todas as classes em todos os 5 folds e estima âncoras sem ler rótulos.
    Faz skip gracioso se a base CRIC local não estiver disponível.
    """
    from tests.cric_csv_evaluation.evaluate_cric_csv_benchmark import (
        CANONICAL_CLASSES,
        build_stratified_slide_folds,
        estimate_unsupervised_train_anchors,
        load_matched_cric_dataset,
    )

    root = Path(__file__).resolve().parent.parent
    csv_path = root / "data" / "cric_original_files" / "classifications.csv"
    morf_dir = root / "data" / "cric_morfometry"
    if not csv_path.exists() or not morf_dir.exists() or not any(morf_dir.glob("*.json")):
        print("[SKIPPED: base CRIC ausente]", end=" ")
        return

    dataset = load_matched_cric_dataset(csv_path, morf_dir)
    folds = build_stratified_slide_folds(dataset, n_folds=5, seed=42)
    assert len(folds) == 5
    all_ids = [it["slide_id"] for fl in folds for it in fl]
    assert len(all_ids) == len(dataset) == 400
    assert len(set(all_ids)) == 400

    for fl in folds:
        classes_in_fold = {it["gt_max_cat"] for it in fl}
        assert classes_in_fold == set(CANONICAL_CLASSES)

    # Garante que estimate_unsupervised_train_anchors ignora completamente rótulos (gt_max_cat/cell_gt)
    train_subset = folds[0] + folds[1]
    a1, od1, e1, n1 = estimate_unsupervised_train_anchors(train_subset)
    corrupted = [
        {**it, "gt_max_cat": "CEC", "cell_gt": {k: "CEC" for k in it["cell_gt"]}}
        for it in train_subset
    ]
    a2, od2, e2, n2 = estimate_unsupervised_train_anchors(corrupted)
    assert (a1, od1, e1, n1) == (a2, od2, e2, n2)
    assert n1 > 0


def test_upstream_cec_xai_trace_does_not_emit_diathesis_without_diathesis(engine: BethesdaDeterministicRuleEngine):
    """
    Regressão XAI: CEC no caminho upstream acionado por pleomorfismo bizarro ou morfologia basaloide
    SEM diátese tumoral NÃO deve emitir `rule_id="R2A_BASAL_CEC_DIATHESIS"`; com diátese + macronucléolo,
    deve emitir `R2A_BASAL_CEC_DIATHESIS` e registrar `cec_pathways` fielmente.
    """
    bbox = BoundingBox(xmin=0, ymin=0, xmax=30, ymax=30)

    # 1. CEC bizarro (ar=2.3, circ=0.45, ic=0.15) SEM diátese tumoral
    cell_bizarre = CellInstance(
        instance_id="P1_C1",
        patch_id="P1",
        bbox=bbox,
        area_nuclear=1000.0,
        area_cell=4500.0,
        nc_ratio=0.22,
        solidity=0.85,
        irregularity_contour=0.15,
        circularity=0.45,
        aspect_ratio=2.30,
        solidity_cell=0.90,
        irregularity_contour_cell=0.10,
        optical_density_mean=0.75,
        chromatin_entropy=3.35,
    )
    rep_bizarre = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-CEC-BIZARRE-NODIATH",
            squamous_cellularity_count=8000,
            obscuration_percentage=42.0,
            has_tumor_diathesis=False,
            cells=[cell_bizarre],
        )
    )
    assert "CEC" in rep_bizarre.interpretation.bethesda_categories
    cec_traces_biz = [t for t in rep_bizarre.audit_log.rules_fired if t.rule_id.startswith("R2A_BASAL_CEC")]
    assert len(cec_traces_biz) == 1
    assert cec_traces_biz[0].rule_id == "R2A_BASAL_CEC_KERATINIZING"
    assert cec_traces_biz[0].measured_value["slide_has_tumor_diathesis"] is False
    assert "bizarre_pleomorphic" in cec_traces_biz[0].measured_value["cec_pathways"]

    # 2. CEC basaloide SEM diátese tumoral -> nunca R2A_BASAL_CEC_DIATHESIS
    cell_basaloid = CellInstance(
        instance_id="P2_C1",
        patch_id="P2",
        bbox=bbox,
        area_nuclear=900.0,
        area_cell=4500.0,
        nc_ratio=0.20,
        solidity=0.92,
        irregularity_contour=0.08,
        circularity=0.75,
        aspect_ratio=1.20,
        solidity_cell=0.95,
        irregularity_contour_cell=0.05,
        optical_density_mean=0.75,
        chromatin_entropy=3.35,
    )
    rep_basaloid = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-CEC-BASALOID-NODIATH",
            squamous_cellularity_count=8000,
            obscuration_percentage=42.0,
            has_tumor_diathesis=False,
            cells=[cell_basaloid],
        )
    )
    assert "CEC" in rep_basaloid.interpretation.bethesda_categories
    cec_traces_bas = [t for t in rep_basaloid.audit_log.rules_fired if t.rule_id.startswith("R2A_BASAL_CEC")]
    assert len(cec_traces_bas) == 1
    assert cec_traces_bas[0].rule_id != "R2A_BASAL_CEC_DIATHESIS"
    assert cec_traces_bas[0].measured_value["slide_has_tumor_diathesis"] is False
    assert "basaloid_compact" in cec_traces_bas[0].measured_value["cec_pathways"]

    # 3. CEC com diátese + macronucléolo -> deve emitir R2A_BASAL_CEC_DIATHESIS
    cell_diath = CellInstance(
        instance_id="P3_C1",
        patch_id="P3",
        bbox=bbox,
        area_nuclear=1200.0,
        area_cell=3000.0,
        nc_ratio=0.40,
        solidity=0.85,
        irregularity_contour=0.15,
        optical_density_mean=0.80,
        chromatin_entropy=3.35,
        has_macronucleolus=True,
    )
    rep_diath = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-CEC-DIATHESIS",
            squamous_cellularity_count=8000,
            obscuration_percentage=20.0,
            has_tumor_diathesis=True,
            cells=[cell_diath],
        )
    )
    assert "CEC" in rep_diath.interpretation.bethesda_categories
    cec_traces_d = [t for t in rep_diath.audit_log.rules_fired if t.rule_id.startswith("R2A_BASAL_CEC")]
    assert len(cec_traces_d) == 1
    assert cec_traces_d[0].rule_id == "R2A_BASAL_CEC_DIATHESIS"
    assert "diathesis_macronucleolus" in cec_traces_d[0].measured_value["cec_pathways"]


def test_glandular_origin_nos_word_boundary_no_false_substring_match(engine: BethesdaDeterministicRuleEngine):
    """
    Regressão de substring: `glandular_origin` contendo 'diagnóstico' ou 'mucinoso' NÃO deve
    casar acidentalmente com 'nos' para gerar ADENOCARCINOMA_NOS; enquanto 'NOS' isolado deve casar.
    """
    bbox = BoundingBox(xmin=0, ymin=0, xmax=50, ymax=50)

    def _eval_origin(origin_text: str):
        cl = ClusterInstance(
            cluster_id="CL_ORIG",
            patch_id="P1",
            bbox=bbox,
            num_cells=12,
            is_3d_overlapping=True,
            nuclear_overlapping_ratio=0.55,
            loss_of_honeycomb=True,
            has_marked_nuclear_atypia=True,
            has_macronucleoli=True,
            has_dirty_background_diathesis=True,
            glandular_origin=origin_text,
        )
        return engine.evaluate_slide(
            SlideInputData(
                slide_id=f"TEST-ORIGIN-{origin_text[:10]}",
                squamous_cellularity_count=8000,
                clusters=[cl],
            )
        )

    rep_diag = _eval_origin("diagnóstico reservado")
    assert GlandularBethesdaCategory.ADENOCARCINOMA.value in rep_diag.interpretation.glandular_findings
    assert GlandularBethesdaCategory.ADENOCARCINOMA_NOS.value not in rep_diag.interpretation.glandular_findings

    rep_muc = _eval_origin("mucinoso")
    assert GlandularBethesdaCategory.ADENOCARCINOMA.value in rep_muc.interpretation.glandular_findings
    assert GlandularBethesdaCategory.ADENOCARCINOMA_NOS.value not in rep_muc.interpretation.glandular_findings

    rep_nos = _eval_origin("origem NOS")
    assert GlandularBethesdaCategory.ADENOCARCINOMA_NOS.value in rep_nos.interpretation.glandular_findings


def test_d1_strict_internal_reference_uses_intra_slide_a_ref_for_rel_ac(engine):
    """
    [D1] Quando há referência interna estrita válida (`strict_internal_intermediate_reference`)
    no caminho upstream sem `external_wsi`, `rel_ac` deve usar `a_ref` intra-lâmina (e não
    a constante fixa `750 px²` de coorte).
    """
    ref_cells = [
        CellInstance(
            instance_id=f"D1_P1_C{i+1}",
            patch_id="D1_P1",
            bbox=BoundingBox(ymin=10 * i, xmin=10, ymax=10 * i + 40, xmax=50),
            area_nuclear=1100.0,
            area_cell=16000.0,  # nc = 0.06875 <= 0.08
            solidity=0.96,
            optical_density_mean=0.49,
            chromatin_entropy=3.35,
            cellular_maturity="intermediária",
        )
        for i in range(6)
    ]
    # Célula pequena em relação à âncora intra-lâmina (6000 / 1100 = 5.45 < 7.5 -> ASC-H),
    # mas que escaparia sob a âncora fixa de 750 px² (6000 / 750 = 8.0 >= 7.5).
    target_cell = CellInstance(
        instance_id="D1_P1_C7",
        patch_id="D1_P1",
        bbox=BoundingBox(ymin=100, xmin=100, ymax=180, xmax=180),
        area_nuclear=2200.0,
        area_cell=6000.0,  # nc = 0.3667 >= 0.35
        solidity=0.92,
        optical_density_mean=0.55,
        chromatin_entropy=3.20,
        cellular_maturity="parabasal",
    )
    slide = SlideInputData(
        slide_id="TEST-D1-UNIFIED-AREF",
        measurement_unit="px2",
        rule_profile="upstream_calibrated",
        cells=ref_cells + [target_cell],
        squamous_cellularity_count=8500,
    )
    rep = engine.evaluate_slide(slide)
    assert rep.audit_log.calibration is not None
    assert rep.audit_log.calibration.calibration_method == "strict_internal_intermediate_reference"
    assert rep.audit_log.calibration.median_nuclear_area_um2 == 1100.0
    assert SquamousBethesdaCategory.ASC_H.value in rep.interpretation.squamous_findings


def test_d2_upstream_is_poorly_preserved_no_contradictory_drying_mimic(engine):
    """
    [D2] No caminho upstream, `cell.is_poorly_preserved=True` (borda/sobreposição do extrator)
    não deve emitir o alerta contraditório `R_DIFF_DRYING_ARTIFACT_MIMIC` nem reter falsamente
    células; porém `has_drying_artifact=True` ou `is_qualitatively_insufficient=True` continuam
    acionando retenção via Regra R5. No caminho padrão Bethesda, `is_poorly_preserved=True`
    segue acionando R5 e `R_DIFF_DRYING_ARTIFACT_MIMIC`.
    """
    ref_cells = _get_norm_cells(6)
    # 1. Upstream com `is_poorly_preserved=True` sem dessecamento real
    up_cells = [
        CellInstance(
            instance_id=f"UP_P1_C{i+1}",
            patch_id="UP_P1",
            bbox=BoundingBox(ymin=10 * i, xmin=10, ymax=10 * i + 25, xmax=35),
            area_nuclear=38.0,
            area_cell=600.0,
            solidity=0.95,
            optical_density_mean=0.49,
            is_poorly_preserved=True,
        )
        for i in range(6)
    ]
    rep_up = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-D2-UPSTREAM-POORLY",
            measurement_unit="um2",
            rule_profile="upstream_calibrated",
            cells=up_cells,
            squamous_cellularity_count=8500,
        )
    )
    assert not any(r.rule_id == "R_DIFF_DRYING_ARTIFACT_MIMIC" for r in rep_up.audit_log.rules_fired)

    # 2. Upstream com `is_qualitatively_insufficient=True` -> retido em ASC-H pela Regra R5
    up_insuff = CellInstance(
        instance_id="UP_P1_C7",
        patch_id="UP_P1",
        bbox=BoundingBox(ymin=80, xmin=80, ymax=110, xmax=110),
        area_nuclear=70.0,
        area_cell=110.0,  # N/C = 0.636
        solidity=0.80,
        optical_density_mean=0.80,
        is_poorly_preserved=True,
        is_qualitatively_insufficient=True,
    )
    rep_up_insuff = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-D2-UPSTREAM-INSUFF",
            measurement_unit="um2",
            rule_profile="upstream_calibrated",
            cells=up_cells + [up_insuff],
            squamous_cellularity_count=8500,
        )
    )
    assert SquamousBethesdaCategory.ASC_H.value in rep_up_insuff.interpretation.squamous_findings

    # 3. Caminho padrão Bethesda com `is_poorly_preserved=True` -> R5 + R_DIFF_DRYING_ARTIFACT_MIMIC
    std_hg_poor = [
        CellInstance(
            instance_id=f"STD_HG_{i+1}",
            patch_id="P_STD",
            bbox=BoundingBox(ymin=10 * i, xmin=10, ymax=10 * i + 25, xmax=35),
            area_nuclear=75.0,
            area_cell=110.0,
            solidity=0.80,
            optical_density_mean=1.60,
            is_poorly_preserved=True,
        )
        for i in range(12)
    ]
    rep_std = engine.evaluate_slide(
        SlideInputData(
            slide_id="TEST-D2-STANDARD-POORLY",
            rule_profile="standard_bethesda",
            cells=ref_cells + std_hg_poor,
            squamous_cellularity_count=8500,
        )
    )
    assert SquamousBethesdaCategory.ASC_H.value in rep_std.interpretation.squamous_findings
    assert SquamousBethesdaCategory.HSIL.value not in rep_std.interpretation.squamous_findings
    assert any(r.rule_id == "R_DIFF_DRYING_ARTIFACT_MIMIC" for r in rep_std.audit_log.rules_fired)


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("EXECUTANDO BATERIA DE TESTES DO MOTOR DETERMINÍSTICO BETHESDA")
    print("=" * 80)
    config_path = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"
    eng = BethesdaDeterministicRuleEngine(config_path)

    test_functions = [
        test_stage_0_morphometry_ingestion,
        test_stage_1_internal_calibration_and_invariance,
        test_minimal_morphometric_parameters_derivation,
        test_case_1_revocation_of_cellularity_and_rule_r3,
        test_case_2_normal_unsatisfactory,
        test_rule_r5_confirmed_hsil_with_10_or_more_cells,
        test_rule_r5_single_unequivocal_cell_confirms_hsil,
        test_rule_r5_quantitative_insufficiency_downgrades_to_asch,
        test_rule_r5_qualitative_insufficiency_atypical_metaplasia,
        test_rule_r4_multivalued_squamous_and_glandular,
        test_transformation_zone_reporting_never_blocks,
        test_stage_0_preanalytic_rejection_broken_and_unidentified,
        test_stage_5_dynamic_cellularity_by_specimen_type,
        test_stage_5_endometrial_cells_rule_ge_45,
        test_endometrial_benignity_qualification,
        test_unspecified_specimen_type_fallback_trace,
        test_ancillary_tests_and_post_hysterectomy_qualifiers,
        test_stage_3_differential_warnings_atrophy_and_hpv,
        test_stage_2_squamous_hsil_suspect_invasion_and_cec,
        test_stage_2_glandular_full_spectrum,
        test_adenocarcinoma_specific_origins,
        test_stage_6_canonical_interpretation_block_with_organisms_and_reactive,
        test_organism_and_reactive_in_abnormal_report_narrative,
        # Novos testes específicos da Auditoria Normativa:
        test_audit_item_1_rule_r5_single_unequivocal_no_duplicate_no_asch,
        test_audit_item_2_metrics_derivation_order_in_stage_1,
        test_audit_item_3_glandular_aggregation_determinism_and_tiebreaking,
        test_audit_item_4_qualitative_insufficiency_and_classifier_uncertainty,
        test_audit_item_5_active_differential_exclusions_atrophy_and_drying,
        test_audit_item_6_adequacy_revocation_qualifying_note,
        test_audit_item_7_atypical_endometrial_menstrual_and_other_malignant,
        test_audit_item_8_canonical_blocks_and_inca_mapping_completeness,
        # Testes das 6 Correções Finais de Regressão e Casos de Borda:
        test_fix_1_no_false_positive_atrophy_with_single_parabasal_and_10_hsil,
        test_fix_2_scale_invariance_annotated_intermediate_reference_cells,
        test_fix_3_multinucleated_nc_ratio_calculation,
        test_fix_4_lsil_vs_ascus_borderline_without_classic_hpv_cytopathy,
        test_fix_5_endometrial_cells_ge_45_menstrual_and_endocervical_atypia,
        test_fix_6_glandular_artifact_uncertainty_protection_and_other_malignant_details,
        test_final_5_edge_case_adjustments,
        test_p02_external_wsi_handshake_and_cross_lab_invariance,
        test_p03_squamous_hcg_does_not_trigger_agc_or_ais,
        test_p04_endometrial_atypical_inca_note_no_contradiction,
        test_p14_evaluate_slide_does_not_mutate_input,
        test_p14_thread_pool_concurrent_determinism,
        test_p15_normative_refinements_r4_nc_atrophy_cvod_and_exports,
        test_wsi_calibrated_profile_thresholds_cvod_and_fuzzy_scope,
        test_external_wsi_calibration_preserves_ratios_and_cross_lab_invariance,
        test_full_internal_reference_does_not_shrink_to_cric_anchor,
        test_cric_cv_split_is_disjoint_stratified_and_unsupervised_anchors_leak_free,
        test_upstream_cec_xai_trace_does_not_emit_diathesis_without_diathesis,
        test_glandular_origin_nos_word_boundary_no_false_substring_match,
        test_d1_strict_internal_reference_uses_intra_slide_a_ref_for_rel_ac,
        test_d2_upstream_is_poorly_preserved_no_contradictory_drying_mimic,
    ]

    passed = 0
    for test_fn in test_functions:
        print(f"-> Executando {test_fn.__name__}...", end=" ")
        try:
            test_fn(eng)
            print("OK (Passou)")
            passed += 1
        except Exception as e:
            print(f"FALHOU: {e}")
            raise e

    print("=" * 80)
    print(f"RESULTADO: {passed}/{len(test_functions)} TESTES PASSARAM COM SUCESSO!")
    print("=" * 80 + "\n")
