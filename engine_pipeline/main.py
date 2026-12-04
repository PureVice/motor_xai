"""
Script de Demonstração e Teste do Motor de Regras Determinístico Bethesda (Grupo 1).
Focado estritamente no Subconjunto Mínimo de Morfometria Papanicolau (M1–M8, D1–D10, P1–P10),
sem dependência de metadados clínicos externos ou pré-analíticos.

Executa dois casos sintéticos:
  - Caso 1: Revogação de Celularidade por Atipia Epitelial + Exceção R3 (LSIL + ASC-H)
  - Caso 2: Amostra Normal Insatisfatória (Baixa celularidade e 80% de obscurecimento)
"""

from __future__ import annotations
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import (
    BoundingBox,
    CellInstance,
    SlideInputData,
)


def run_case_1(engine: BethesdaDeterministicRuleEngine) -> None:
    """
    Caso 1: Morfometria com Revogação de Celularidade e Exceção R3
    - Celularidade escassa: 2.500 células (abaixo do limiar normativo de 5.000)
    - População de LSIL clássica (células maduras, A_rel > 3x, coilocitose e multinucleação)
    - 4 células isoladas de alto grau (N/C = 0.73, contorno nuclear irregular Ic = 0.18, Sn = 0.82)
    - 12 células endocervicais/metaplásicas (JEC presente >= 10)
    
    Resultados esperados:
    1. Precedência Crítica: Adequabilidade SATISFATÓRIA (revoga bloqueio por hipocelularidade).
    2. Regra R5: 4 células de alto grau (< 10) são rebaixadas deterministicamente para ASC-H.
    3. Regra R3: LSIL clássica e ASC-H coexistem legitimamente (["LSIL", "ASC-H"]).
    4. Subconjunto Mínimo de Morfometria validado (M1 a M8, D1 a D10).
    5. Tradução INCA completa e log de regras ativadas detalhado.
    """
    print("\n" + "=" * 90)
    print("SIMULAÇÃO - CASO 1: MORFOMETRIA COM REVOGAÇÃO DE CELULARIDADE E EXCEÇÃO R3")
    print("=" * 90)

    # Células intermediárias normais para calibração interna intra-lâmina (A_ref ≈ 35 µm², OD_ref ≈ 1.0, E_ref ≈ 2.5)
    calibration_cells = [
        CellInstance(
            instance_id=f"NORM_{i:02d}",
            patch_id="patch_norm_01",
            bbox=BoundingBox(ymin=100.0 + i*10, xmin=100.0, ymax=140.0 + i*10, xmax=140.0),
            cell_type_annotation="intermediate_squamous",
            is_reference_candidate=True,
            area_nuclear=34.8 + (i % 3) * 0.5,     # M1: An
            solidity=0.96,                          # M2: Sn
            optical_density_mean=1.02,              # M3: ODn
            chromatin_entropy=2.45,                 # M4: En
            area_cell=285.0,                        # M5: Ac
            num_nuclei=1,                           # M6: nn
            solidity_cell=0.96,                     # M8: Sc
        )
        for i in range(8)
    ]

    # População de LSIL clássica (aumento nuclear > 3x, citoplasma maduro, halo perinuclear e multinucleação)
    lsil_cells = [
        CellInstance(
            instance_id=f"LSIL_{i:02d}",
            patch_id="patch_lsil_02",
            bbox=BoundingBox(ymin=300.0 + i*20, xmin=200.0, ymax=360.0 + i*20, xmax=260.0),
            area_nuclear=115.0 + i * 2.0,           # M1: An -> A_rel ≈ 3.3x a 3.9x (> 3.0x)
            solidity=0.92,                          # M2: Sn
            optical_density_mean=1.45,              # M3: ODn
            chromatin_entropy=2.60,                 # M4: En
            area_cell=565.0,                        # M5: Ac -> N/C baixa/moderada (~0.20)
            num_nuclei=2 if (i % 2 == 0) else 1,   # M6: nn (multinucleação frequente em LSIL)
            solidity_cell=0.94,                     # M8: Sc
            has_perinuclear_halo=True,              # D7: Halo perinuclear nítido (coilocitose)
            is_binucleated=(i % 2 == 0),
        )
        for i in range(12)
    ]

    # Subpopulação de 4 células isoladas de alto grau (N/C marcadamente alta, contorno irregular)
    # 4 células < 10 células -> DEVE disparar a Regra R5 para ASC-H
    high_grade_cells = [
        CellInstance(
            instance_id=f"HG_{i:02d}",
            patch_id=f"patch_susp_0{i+1}",
            bbox=BoundingBox(ymin=500.0 + i*30, xmin=400.0, ymax=540.0 + i*30, xmax=440.0),
            area_nuclear=73.0,                      # M1: An
            solidity=0.82,                          # M2: Sn (< 0.88 -> Ic = 0.18 >= 0.12)
            optical_density_mean=1.65,              # M3: ODn (hipercromasia)
            chromatin_entropy=3.10,                 # M4: En (cromatina grosseira)
            area_cell=100.0,                        # M5: Ac reduzida -> N/C = 73/100 = 0.73! (D2)
            num_nuclei=1,                           # M6: nn
            solidity_cell=0.85,                     # M8: Sc
            is_well_preserved=True,
        )
        for i in range(4)
    ]

    case1_input = SlideInputData(
        slide_id="WSI-MORPHO-2026-0042",
        cells=calibration_cells + lsil_cells + high_grade_cells,
        clusters=[],
        squamous_cellularity_count=2500,           # Abaixo do limiar de 5.000!
        obscuration_percentage=30.0,               # Não obscurecida (< 50%)
        transformation_zone_cells_count=12,        # JEC presente (>= 10)
        detected_organisms=["Candida"],
        reactive_changes=["Inflamação"],
    )

    report = engine.evaluate_slide(case1_input)

    # Exibição dos blocos canônicos
    print(f"\n[BLOCO 1] Tipo de Exame: {report.specimen_type}")
    print(f"[BLOCO 2] Adequabilidade: {report.adequacy.status.value}")
    print(f"          - Revogação Aplicada: {report.adequacy.revocation_applied}")
    print(f"          - ZT / JEC: {report.adequacy.transformation_zone_note}")
    gen_cat_str = report.general_categorization.value if report.general_categorization else "Não aplicável"
    print(f"[BLOCO 3] Categorização Geral: {gen_cat_str}")
    print(f"[BLOCO 4] Interpretação / Resultado:")
    print(f"          - Categorias Bethesda: {report.interpretation.bethesda_categories}")
    print(f"          - Nomenclatura INCA:")
    for inca_item in report.interpretation.inca_classification:
        print(f"            * {inca_item}")
    print(f"[BLOCO 5] Revisão Automatizada: {report.ancillary_testing_and_automated_review.automated_review}")
    print(f"[BLOCO 6] Notas Citopatológicas:")
    print(f"          - Organismos: {report.educational_notes.organisms_detected}")
    print(f"          - Alterações Reativas: {report.educational_notes.reactive_changes}")

    print(f"\n[CALIBRAÇÃO INTRA-LÂMINA]")
    calib = report.audit_log.calibration
    print(f"  A_ref={calib.median_nuclear_area_um2} µm² | OD_ref={calib.median_optical_density} | E_ref={calib.median_chromatin_entropy} (usou {calib.reference_cells_count} células)")

    print(f"\n[RASTRO DE AUDITORIA XAI] {report.audit_log.rules_fired_count} regras formais disparadas:")
    for rule in report.audit_log.rules_fired:
        target_info = f"[{rule.target_level} {rule.target_id or ''}]" if rule.target_id else f"[{rule.target_level}]"
        print(f"  -> Estágio {rule.stage} | {rule.rule_id:<32} {target_info:<22} : {rule.description}")


def run_case_2(engine: BethesdaDeterministicRuleEngine) -> None:
    """
    Caso 2: Amostra Normal Insatisfatória
    - Amostra sem atipias neoplásicas (NILM)
    - Baixa celularidade: 3.500 células escamosas (abaixo do limiar de 5.000)
    - Obscurecimento acentuado: 80% da lâmina encoberta por hemácias e exsudato (> 75%)
    
    Resultados esperados:
    1. Bloqueio imediato da amostra como INSATISFATÓRIA PARA AVALIAÇÃO.
    2. Detalhamento dos motivos (celularidade < 5.000 e obscurecimento > 75%).
    3. Interpretação diagnóstica bloqueada.
    """
    print("\n" + "=" * 90)
    print("SIMULAÇÃO - CASO 2: AMOSTRA NORMAL INSATISFATÓRIA (BLOQUEIO POR HIPOCELULARIDADE/OBSCURECIMENTO)")
    print("=" * 90)

    normal_cells = [
        CellInstance(
            instance_id=f"NORM_{i:02d}",
            patch_id="patch_cps_01",
            bbox=BoundingBox(ymin=100.0 + i*15, xmin=100.0, ymax=145.0 + i*15, xmax=145.0),
            cell_type_annotation="intermediate_squamous",
            is_reference_candidate=True,
            area_nuclear=35.0,
            solidity=0.97,
            optical_density_mean=1.0,
            chromatin_entropy=2.5,
            area_cell=355.0,
            num_nuclei=1,
            solidity_cell=0.96,
        )
        for i in range(6)
    ]

    case2_input = SlideInputData(
        slide_id="WSI-NORM-2026-9901",
        cells=normal_cells,
        clusters=[],
        squamous_cellularity_count=3500,           # Abaixo de 5.000!
        obscuration_percentage=80.0,               # Acima de 75%!
        transformation_zone_cells_count=3,         # ZT escassa (< 10)
        reactive_changes=["Inflamação intensa"],
    )

    report = engine.evaluate_slide(case2_input)

    print(f"\n[BLOCO 1] Tipo de Exame: {report.specimen_type}")
    print(f"[BLOCO 2] Adequabilidade: {report.adequacy.status.value}")
    print(f"          - Motivos de Inadequação:")
    for reason in report.adequacy.reasons:
        print(f"            * {reason}")
    print(f"          - ZT / JEC: {report.adequacy.transformation_zone_note}")
    gen_cat_str = report.general_categorization.value if report.general_categorization else "Não aplicável / Não categorizada (amostra insatisfatória)"
    print(f"[BLOCO 3] Categorização Geral: {gen_cat_str}")
    print(f"[BLOCO 4] Interpretação / Resultado:")
    print(f"          - Categorias Bethesda: {report.interpretation.bethesda_categories} (Bloqueada)")
    print(f"          - Nomenclatura INCA:")
    for inca_item in report.interpretation.inca_classification:
        print(f"            * {inca_item}")
    print(f"[BLOCO 5] Revisão Automatizada: {report.ancillary_testing_and_automated_review.automated_review}")
    print(f"[BLOCO 6] Notas Citopatológicas:")
    print(f"          - Alterações Reativas: {report.educational_notes.reactive_changes}")

    print(f"\n[RASTRO DE AUDITORIA XAI] {report.audit_log.rules_fired_count} regras formais disparadas:")
    for rule in report.audit_log.rules_fired:
        target_info = f"[{rule.target_level} {rule.target_id or ''}]" if rule.target_id else f"[{rule.target_level}]"
        print(f"  -> Estágio {rule.stage} | {rule.rule_id:<32} {target_info:<22} : {rule.description}")


def main():
    config_file = ROOT_DIR / "config" / "thresholds.yaml"
    print(f"Carregando configuração determinística: {config_file}")
    engine = BethesdaDeterministicRuleEngine(config_file)

    run_case_1(engine)
    run_case_2(engine)

    print("\n" + "=" * 90)
    print("EXECUÇÃO CONCLUÍDA COM SUCESSO. SUBCONJUNTO MÍNIMO DE MORFOMETRIA INTEGRADO.")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
