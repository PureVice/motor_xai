"""
Testes unitários e parametrizados da Camada E (guidelines/clinical_management.py).
Execução standalone (sem dependência de pytest):
    $env:PYTHONIOENCODING = "utf-8"
    Push-Location engine_pipeline
    python tests/test_clinical_management.py
    Pop-Location
"""

from __future__ import annotations
import ast
import sys
import unittest
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from guidelines.clinical_management import recommend_clinical_management
from schemas.models import (
    AdequacyBlock,
    AdequacyStatus,
    AncillaryReviewBlock,
    AuditLog,
    BethesdaDiagnosticReport,
    EducationalNotesBlock,
    GeneralCategorization,
    GlandularBethesdaCategory,
    InterpretationBlock,
    OtherMalignantBethesdaCategory,
    SquamousBethesdaCategory,
)


def _make_report(
    status: AdequacyStatus = AdequacyStatus.SATISFACTORY,
    categories: Optional[List[str]] = None,
    reasons: Optional[List[str]] = None,
    endometrial_cells_finding: Optional[str] = None,
) -> BethesdaDiagnosticReport:
    """Constrói um BethesdaDiagnosticReport canônico mínimo para testes da Camada E."""
    cats = list(categories) if categories is not None else []
    if status != AdequacyStatus.SATISFACTORY:
        general_cat = None
    elif cats == ["NILM"]:
        general_cat = GeneralCategorization.NEGATIVE
    elif cats == [OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value]:
        general_cat = GeneralCategorization.OTHER
    else:
        general_cat = GeneralCategorization.EPITHELIAL_ABNORMALITY

    return BethesdaDiagnosticReport(
        slide_id="TEST_CM_SLIDE",
        specimen_type="Citologia em Meio Líquido (CML)",
        adequacy=AdequacyBlock(
            status=status,
            reasons=reasons or [],
            transformation_zone_represented=(status == AdequacyStatus.SATISFACTORY),
            transformation_zone_note="JEC avaliada para teste.",
        ),
        general_categorization=general_cat,
        interpretation=InterpretationBlock(
            bethesda_categories=cats,
            endometrial_cells_finding=endometrial_cells_finding,
            summary_narrative=f"Teste: {', '.join(cats) if cats else status.value}",
        ),
        ancillary_testing_and_automated_review=AncillaryReviewBlock(
            automated_review="Teste unitário Camada E."
        ),
        educational_notes=EducationalNotesBlock(),
        audit_log=AuditLog(
            slide_id="TEST_CM_SLIDE",
            calibration=None,
            rules_fired_count=0,
            rules_fired=[],
            execution_timestamp="2026-12-04T00:00:00",
            engine_version="2.2.0",
        ),
    )


def _extract_imports(py_path: Path) -> List[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    modules: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


class TestClinicalManagementLayerE(unittest.TestCase):
    """Bateria completa P0.1: 3 AdequacyStatus, 18 categorias canônicas, parâmetros e fail-safe."""

    def test_layer_e_architectural_decoupling(self) -> None:
        cm_imports = _extract_imports(ROOT_DIR / "guidelines" / "clinical_management.py")
        engine_imports = _extract_imports(ROOT_DIR / "engine" / "rules_engine.py")
        gui_imports = _extract_imports(ROOT_DIR / "gui_server.py")

        for mod in cm_imports:
            self.assertNotIn("rules_engine", mod)
            self.assertNotIn("gui_server", mod)
        for mod in engine_imports + gui_imports:
            self.assertNotIn("clinical_management", mod)
            self.assertNotIn("guidelines", mod)

    def test_all_three_adequacy_statuses(self) -> None:
        # 1. REJECTED antes de qualquer categoria (nunca pode retornar NILM / 3 anos)
        rejected_report = _make_report(
            status=AdequacyStatus.REJECTED,
            categories=[],
            reasons=["Lâmina sem identificação"],
        )
        res_rej = recommend_clinical_management(rejected_report)
        self.assertEqual(res_rej["intervalo"], "Imediato")
        self.assertIn("regularização pré-analítica", res_rej["conduta_imediata"].lower())
        self.assertNotIn("3 anos", res_rej["intervalo"])
        self.assertNotIn("trienal", res_rej["conduta_imediata"].lower())

        # Mesmo que categorias indevidas estejam presentes num laudo rejeitado, adequabilidade prevalece
        rejected_with_cats = _make_report(
            status=AdequacyStatus.REJECTED,
            categories=["NILM"],
            reasons=["Lâmina quebrada"],
        )
        res_rej2 = recommend_clinical_management(rejected_with_cats)
        self.assertEqual(res_rej2["intervalo"], "Imediato")

        # 2. UNSATISFACTORY
        unsat_report = _make_report(
            status=AdequacyStatus.UNSATISFACTORY,
            categories=[],
            reasons=["Celularidade insuficiente"],
        )
        res_unsat = recommend_clinical_management(unsat_report)
        self.assertEqual(res_unsat["intervalo"], "6 a 12 semanas")
        self.assertIn("repetição", res_unsat["conduta_imediata"].lower())
        self.assertNotIn("3 anos", res_unsat["intervalo"])

        # 3. SATISFACTORY (NILM padrão)
        sat_report = _make_report(status=AdequacyStatus.SATISFACTORY, categories=["NILM"])
        res_sat = recommend_clinical_management(sat_report)
        self.assertEqual(res_sat["intervalo"], "3 anos")

    def test_all_18_canonical_categories_parametrized(self) -> None:
        all_canonical = sorted(
            {c.value for c in SquamousBethesdaCategory}
            | {c.value for c in GlandularBethesdaCategory}
            | {c.value for c in OtherMalignantBethesdaCategory}
        )
        self.assertEqual(len(all_canonical), 18)

        expected_expectations = {
            # Urgente (9 categorias)
            SquamousBethesdaCategory.CEC.value: ("Urgente", "oncologia"),
            SquamousBethesdaCategory.HSIL_SUSPECT_INVASION.value: ("Urgente", "oncologia"),
            GlandularBethesdaCategory.AIS.value: ("Urgente", "oncologia"),
            GlandularBethesdaCategory.ADENOCARCINOMA.value: ("Urgente", "oncologia"),
            GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL.value: ("Urgente", "oncologia"),
            GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL.value: ("Urgente", "oncologia"),
            GlandularBethesdaCategory.ADENOCARCINOMA_EXTRAUTERINE.value: ("Urgente", "oncologia"),
            GlandularBethesdaCategory.ADENOCARCINOMA_NOS.value: ("Urgente", "oncologia"),
            OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value: ("Urgente", "oncologia"),
            # Alto Risco (3 categorias)
            SquamousBethesdaCategory.HSIL.value: ("Até 30 dias", "colposcopia"),
            SquamousBethesdaCategory.ASC_H.value: ("Até 30 dias", "colposcopia"),
            GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA.value: ("Até 30 dias", "colposcopia"),
            # Glandular restante (3 categorias)
            GlandularBethesdaCategory.AGC_NOS.value: ("Até 30 dias", "endocervical"),
            GlandularBethesdaCategory.AGC_ENDOCERVICAL.value: ("Até 30 dias", "endocervical"),
            GlandularBethesdaCategory.AGC_ENDOMETRIAL.value: ("Até 30 dias", "endometrial"),
            # Baixo grau, incerteza e negativo (3 categorias)
            SquamousBethesdaCategory.LSIL.value: ("6 meses", "repetição"),
            SquamousBethesdaCategory.ASC_US.value: ("6 a 12 meses", "repetição"),
            SquamousBethesdaCategory.NILM.value: ("3 anos", "trienal"),
        }
        self.assertEqual(set(expected_expectations.keys()), set(all_canonical))

        for category in all_canonical:
            with self.subTest(category=category):
                report = _make_report(AdequacyStatus.SATISFACTORY, [category])
                result = recommend_clinical_management(report)
                exp_interval, exp_keyword = expected_expectations[category]
                self.assertEqual(result["intervalo"], exp_interval)
                self.assertIn(exp_keyword, result["conduta_imediata"].lower())
                if category != SquamousBethesdaCategory.NILM.value:
                    self.assertNotIn("seguimento trienal", result["conduta_imediata"].lower())
                    self.assertNotEqual(result["intervalo"], "3 anos")

    def test_other_malignant_neoplasms_with_detail_suffix(self) -> None:
        report = _make_report(
            AdequacyStatus.SATISFACTORY,
            ["Outras neoplasias malignas: Melanoma cervical"],
        )
        result = recommend_clinical_management(report)
        self.assertEqual(result["intervalo"], "Urgente")
        self.assertIn("oncologia", result["conduta_imediata"].lower())

    def test_high_risk_hsil_under_25_and_category_aliases(self) -> None:
        hsil_report = _make_report(AdequacyStatus.SATISFACTORY, ["HSIL"])
        res_young = recommend_clinical_management(hsil_report, patient_age=22)
        self.assertEqual(res_young["intervalo"], "Até 30 dias")
        self.assertIn("biópsia", res_young["justificativa"].lower())

        for alias, exp_interval in [
            ("Adenocarcinoma in situ (AIS)", "Urgente"),
            ("Adenocarcinoma (endocervical)", "Urgente"),
            ("AGC sem outra especificação (NOS)", "Até 30 dias"),
        ]:
            with self.subTest(alias=alias):
                res = recommend_clinical_management(
                    _make_report(AdequacyStatus.SATISFACTORY, [alias])
                )
                self.assertEqual(res["intervalo"], exp_interval)

    def test_lsil_combinations_history_and_age(self) -> None:
        report = _make_report(AdequacyStatus.SATISFACTORY, ["LSIL"])

        cases = [
            # (previous_abnormal_history, patient_age, expected_interval, expected_substr)
            (False, None, "6 meses", "repetição"),
            (False, 22, "3 anos", "repetição"),
            (False, 25, "6 meses", "repetição"),
            (False, 35, "6 meses", "repetição"),
            (True, None, "Até 60 dias", "colposcopia"),
            (True, 22, "Até 60 dias", "colposcopia"),
            (True, 35, "Até 60 dias", "colposcopia"),
        ]
        for prev_hist, age, exp_int, exp_cond in cases:
            with self.subTest(prev_hist=prev_hist, age=age):
                res = recommend_clinical_management(
                    report,
                    previous_abnormal_history=prev_hist,
                    patient_age=age,
                )
                self.assertEqual(res["intervalo"], exp_int)
                self.assertIn(exp_cond, res["conduta_imediata"].lower())

    def test_ascus_combinations_hpv_history_and_age(self) -> None:
        report = _make_report(AdequacyStatus.SATISFACTORY, ["ASC-US"])

        cases = [
            # (hpv_dna_positive, previous_abnormal_history, patient_age, expected_interval, expected_substr)
            (True, False, None, "Até 60 dias", "colposcopia"),
            (True, False, 27, "Até 60 dias", "colposcopia"),
            (True, True, 35, "Até 60 dias", "colposcopia"),
            (None, True, None, "Até 60 dias", "colposcopia"),
            (False, True, 30, "Até 60 dias", "colposcopia"),
            (None, False, None, "6 a 12 meses", "repetição"),
            (None, False, 22, "3 anos", "repetição"),
            (None, False, 27, "12 meses", "repetição"),
            (None, False, 30, "6 meses", "repetição"),
            (False, False, 27, "12 meses", "repetição"),
            (False, False, 34, "6 meses", "repetição"),
        ]
        for hpv, prev_hist, age, exp_int, exp_cond in cases:
            with self.subTest(hpv=hpv, prev_hist=prev_hist, age=age):
                res = recommend_clinical_management(
                    report,
                    hpv_dna_positive=hpv,
                    previous_abnormal_history=prev_hist,
                    patient_age=age,
                )
                self.assertEqual(res["intervalo"], exp_int)
                self.assertIn(exp_cond, res["conduta_imediata"].lower())

    def test_agc_age_and_endometrial_stratification(self) -> None:
        agc_endo = _make_report(
            AdequacyStatus.SATISFACTORY,
            [GlandularBethesdaCategory.AGC_ENDOCERVICAL.value],
        )
        res_young = recommend_clinical_management(agc_endo, patient_age=28)
        self.assertEqual(res_young["intervalo"], "Até 30 dias")
        self.assertIn("sangramento anormal", res_young["conduta_imediata"].lower())

        res_35 = recommend_clinical_management(agc_endo, patient_age=35)
        self.assertEqual(res_35["intervalo"], "Até 30 dias")
        self.assertIn("investigação endometrial", res_35["conduta_imediata"].lower())

        agc_endometrial = _make_report(
            AdequacyStatus.SATISFACTORY,
            [GlandularBethesdaCategory.AGC_ENDOMETRIAL.value],
        )
        res_endo_young = recommend_clinical_management(agc_endometrial, patient_age=28)
        self.assertIn("investigação endometrial", res_endo_young["conduta_imediata"].lower())

    def test_nilm_history_and_endometrial_note(self) -> None:
        nilm_report = _make_report(AdequacyStatus.SATISFACTORY, ["NILM"])
        res_hist = recommend_clinical_management(nilm_report, previous_abnormal_history=True)
        self.assertEqual(res_hist["intervalo"], "1 ano")
        self.assertIn("anual", res_hist["conduta_imediata"].lower())

        nilm_endo = _make_report(
            AdequacyStatus.SATISFACTORY,
            ["NILM"],
            endometrial_cells_finding="Presença de células endometriais citologicamente benignas em mulher com 48 anos.",
        )
        res_endo = recommend_clinical_management(nilm_endo)
        self.assertEqual(res_endo["intervalo"], "3 anos")
        self.assertIn("endometriais", res_endo["justificativa"].lower())

    def test_multivalued_precedence(self) -> None:
        lsil_asch = _make_report(AdequacyStatus.SATISFACTORY, ["LSIL", "ASC-H"])
        res1 = recommend_clinical_management(lsil_asch)
        self.assertEqual(res1["intervalo"], "Até 30 dias")

        hsil_adeno = _make_report(
            AdequacyStatus.SATISFACTORY,
            ["HSIL", GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL.value],
        )
        res2 = recommend_clinical_management(hsil_adeno)
        self.assertEqual(res2["intervalo"], "Urgente")

    def test_failsafe_never_falls_back_to_nilm(self) -> None:
        empty_sat = _make_report(AdequacyStatus.SATISFACTORY, [])
        with self.assertRaises(ValueError):
            recommend_clinical_management(empty_sat)

        unknown_sat = _make_report(AdequacyStatus.SATISFACTORY, ["CATEGORIA_DESCONHECIDA_XYZ"])
        with self.assertRaises(ValueError):
            recommend_clinical_management(unknown_sat)

        mixed_unknown = _make_report(AdequacyStatus.SATISFACTORY, ["LSIL", "CATEGORIA_INVALIDA"])
        with self.assertRaises(ValueError):
            recommend_clinical_management(mixed_unknown)

        nilm_report = _make_report(AdequacyStatus.SATISFACTORY, ["NILM"])
        for invalid_age in (-1, 121, True):
            with self.subTest(invalid_age=invalid_age):
                with self.assertRaises(ValueError):
                    recommend_clinical_management(nilm_report, patient_age=invalid_age)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestClinicalManagementLayerE)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
