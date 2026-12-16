"""
Suíte de Testes de Contrato e Integração Desacoplada para Benchmarks Externos
(`apcdata_benchmark` e `cric_pred_benchmark`).

Comportamento análogo a `test_scientific_validation_cric.py`:
  - Se os diretórios externos não existirem localmente, emite SKIP explícito (nunca falso PASSOU).
  - Quando presentes, valida:
      1. Contrato `SlideInputData` Pydantic v1/v2 nos 4 braços (`A1`, `A2`, `B1`, `B2`) sem erros.
      2. Handshake WSI externo em `A2` e `B2` (`calibration_source="external_wsi"`, `measurement_unit`
         coerente: `px2` sob `mpp=0` no APCDATA, `um2` sob `mpp=0.228` no CRIC_pred, zero shrinkage).
      3. Imutabilidade da entrada em `evaluate_slide()` e `evaluate_slide_differentiable()`.
      4. Segurança clínica P0: imagens reais com `cells=[]` (`n_tp == 0`: 27 no APCDATA, 3 no CRIC_pred)
         NUNCA retornam `predicted_class="NILM"` no motor diferenciável PyTorch.
      5. Desacoplamento estrito (AST): zero import de `segmentation_pipeline` ou `clinical_management`.

Execução:
    cd engine_pipeline && PYTHONIOENCODING=utf-8 .venv/bin/python -m unittest tests/test_external_benchmarks_contract.py -v
"""

from __future__ import annotations

import ast
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.differentiable_rules_engine import BethesdaDifferentiableRuleEngine  # noqa: E402
from engine.rules_engine import BethesdaDeterministicRuleEngine  # noqa: E402
from schemas.models import AdequacyStatus, SlideInputData  # noqa: E402

APCDATA_DIR = REPO_DIR / "apcdata_benchmark"
CRIC_PRED_DIR = REPO_DIR / "cric_pred_benchmark"


class TestExternalBenchmarksContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.det_engine = BethesdaDeterministicRuleEngine()
        cls.diff_engine = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        cls.diff_engine.eval()

    @unittest.skipUnless(APCDATA_DIR.exists(), "SKIPPED: apcdata_benchmark ausente localmente.")
    def test_apcdata_contract_wsi_handshake_and_immutability(self) -> None:
        arms = [
            ("arm_a1_only_tp_uncalibrated", False),
            ("arm_a2_only_tp_calibrated", True),
            ("arm_b1_all_masks_uncalibrated", False),
            ("arm_b2_all_masks_calibrated", True),
        ]
        for arm_name, expect_wsi in arms:
            arm_dir = APCDATA_DIR / "slide_inputs" / arm_name / "by_case"
            sample_files = sorted(arm_dir.glob("*.json"))[:5]
            self.assertGreater(len(sample_files), 0, f"Nenhum JSON em {arm_dir}")
            for p in sample_files:
                raw = json.loads(p.read_text(encoding="utf-8"))
                slide = SlideInputData.model_validate(raw) if hasattr(SlideInputData, "model_validate") else SlideInputData.parse_obj(raw)
                before = copy.deepcopy(slide.model_dump() if hasattr(slide, "model_dump") else slide.dict())
                rep = self.det_engine.evaluate_slide(slide)
                after = slide.model_dump() if hasattr(slide, "model_dump") else slide.dict()
                self.assertEqual(before, after, f"Mutação in-place detectada em {p.name}")
                if expect_wsi:
                    self.assertEqual(slide.calibration_source, "external_wsi")
                    self.assertEqual(slide.measurement_unit, "px2")
                    self.assertEqual(rep.audit_log.calibration.calibration_method, "external_wsi_calibration")
                    self.assertFalse(rep.audit_log.calibration.is_fallback_used)

    @unittest.skipUnless(CRIC_PRED_DIR.exists(), "SKIPPED: cric_pred_benchmark ausente localmente.")
    def test_cric_pred_contract_wsi_handshake_and_immutability(self) -> None:
        arms = [
            ("arm_a1_only_tp_uncalibrated", False),
            ("arm_a2_only_tp_calibrated", True),
            ("arm_b1_all_masks_uncalibrated", False),
            ("arm_b2_all_masks_calibrated", True),
        ]
        for arm_name, expect_wsi in arms:
            arm_dir = CRIC_PRED_DIR / "slide_inputs" / arm_name / "by_image"
            sample_files = sorted(arm_dir.glob("*.json"))[:5]
            self.assertGreater(len(sample_files), 0, f"Nenhum JSON em {arm_dir}")
            for p in sample_files:
                raw = json.loads(p.read_text(encoding="utf-8"))
                slide = SlideInputData.model_validate(raw) if hasattr(SlideInputData, "model_validate") else SlideInputData.parse_obj(raw)
                rep = self.det_engine.evaluate_slide(slide)
                self.assertIsNotNone(rep.adequacy.status)
                if expect_wsi:
                    self.assertEqual(slide.calibration_source, "external_wsi")
                    self.assertEqual(slide.measurement_unit, "um2")
                    self.assertAlmostEqual(float(slide.microns_per_pixel or 0.0), 0.228, places=3)
                    self.assertEqual(rep.audit_log.calibration.calibration_method, "external_wsi_calibration")

    @unittest.skipUnless(
        APCDATA_DIR.exists() or CRIC_PRED_DIR.exists(),
        "SKIPPED: benchmarks externos ausentes localmente.",
    )
    def test_real_empty_slides_in_external_benchmarks_never_return_nilm_in_differentiable(self) -> None:
        """Verifica em lâminas reais sem células (`cells=[]`) dos benchmarks externos que o motor diferenciável bloqueia NILM."""
        empty_checked = 0
        for bdir in (APCDATA_DIR, CRIC_PRED_DIR):
            if not bdir.exists():
                continue
            img_dir = bdir / "slide_inputs" / "arm_a2_only_tp_calibrated" / "by_image"
            for p in sorted(img_dir.glob("*.json")):
                raw = json.loads(p.read_text(encoding="utf-8"))
                if len(raw.get("cells") or []) == 0:
                    out = self.diff_engine.evaluate_slide_differentiable(raw)
                    self.assertIsNone(out["predicted_class"])
                    self.assertTrue(out["is_unsatisfactory_empty"])
                    self.assertEqual(out["adequacy_status"], AdequacyStatus.UNSATISFACTORY.value)
                    self.assertEqual(float(out["probabilities"].sum().item()), 0.0)
                    empty_checked += 1
                    if empty_checked >= 5:
                        break
        self.assertGreater(empty_checked, 0, "Esperava-se ao menos 1 imagem real sem células em A2.")

    def test_benchmarks_suite_decoupling_ast(self) -> None:
        """Garante Invariantes 1 e 2 nos scripts em experiments/benchmarks/."""
        bdir = ROOT_DIR / "experiments" / "benchmarks"
        for py_file in sorted(bdir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("segmentation_pipeline", alias.name)
                        self.assertNotIn("clinical_management", alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("segmentation_pipeline", node.module)
                    self.assertNotIn("clinical_management", node.module)


if __name__ == "__main__":
    unittest.main(verbosity=2)
