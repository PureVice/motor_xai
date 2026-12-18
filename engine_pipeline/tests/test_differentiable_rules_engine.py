"""
Suíte Completa de Testes Unitários e de Convergência para o Motor de Regras Diferenciável Bethesda.

Execução standalone (sem exigir pytest):
    cd engine_pipeline && PYTHONIOENCODING=utf-8 python3 tests/test_differentiable_rules_engine.py
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.differentiable_rules_engine import (  # noqa: E402
    BethesdaDifferentiableRuleEngine,
    CANONICAL_BETHESDA_CLASSES,
    CELL_FEATURE_NAMES,
    CLASS_TO_INDEX,
    FEATURE_INDEX,
    NUM_CELL_FEATURES,
    fuzzy_and,
    fuzzy_and_many,
    fuzzy_lt,
    fuzzy_not,
    fuzzy_or,
    fuzzy_or_many,
    fuzzy_sigmoid,
    weighted_fuzzy_and,
    weighted_fuzzy_or,
)
from engine.differentiable_trainer import (  # noqa: E402
    DifferentiableTrainingConfig,
    collate_slide_tensors,
    evaluate_slides_and_cells,
    load_cric_csv_tensors,
    load_cric_json_raw_dataset,
    load_mocked_benchmark_tensors,
    prepare_leak_free_cric_fold_tensors,
    train_cell_level,
    train_joint_slide_and_cell,
    train_slide_level,
)
from schemas.models import AdequacyStatus, BoundingBox, CellInstance, SlideInputData  # noqa: E402


def _make_cell_feature_row(**overrides: float) -> torch.Tensor:
    """Cria um vetor celular padrão normal (NILM intermediária) com sobrescritas nomeadas."""
    defaults: Dict[str, float] = {
        "ratio_area_normalized": 1.0,
        "nc_ratio": 0.10,
        "ratio_od_normalized": 1.0,
        "irregularity_contour": 0.03,
        "circularity": 0.92,
        "aspect_ratio": 1.15,
        "irregularity_contour_cell": 0.04,
        "rel_cell_area": 10.0,
        "ratio_entropy_normalized": 1.0,
        "has_perinuclear_halo": 0.0,
        "is_multinucleated": 0.0,
        "has_macronucleolus": 0.0,
        "is_pleomorphic": 0.0,
        "is_unequivocal_high_grade": 0.0,
        "is_orphan_nucleus": 0.0,
        "obscuration_percentage": 10.0,
        "slide_has_tumor_diathesis": 0.0,
        "has_artifact_or_uncertainty": 0.0,
        "is_reparative": 0.0,
    }
    for key, val in overrides.items():
        if key not in FEATURE_INDEX:
            raise KeyError(f"Atributo desconhecido: {key}")
        defaults[key] = float(val)
    return torch.tensor([defaults[name] for name in CELL_FEATURE_NAMES], dtype=torch.float32)


def _build_prototypical_6class_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Constrói um batch sintético canônico com 1 protótipo claro para cada uma das 6 classes Bethesda."""
    rows = [
        # 0: NILM
        _make_cell_feature_row(
            ratio_area_normalized=1.0,
            nc_ratio=0.10,
            ratio_od_normalized=1.0,
            rel_cell_area=10.0,
        ),
        # 1: ASC-US (aumento nuclear limítrofe ~2.7x, sem coilocitose/LSIL pleno)
        _make_cell_feature_row(
            ratio_area_normalized=2.70,
            nc_ratio=0.22,
            ratio_od_normalized=1.18,
            rel_cell_area=11.0,
        ),
        # 2: LSIL (cariomegalia > 3x em citoplasma maduro com coilocitose + binucleação)
        _make_cell_feature_row(
            ratio_area_normalized=3.80,
            nc_ratio=0.28,
            ratio_od_normalized=1.40,
            rel_cell_area=13.5,
            has_perinuclear_halo=1.0,
            is_multinucleated=1.0,
        ),
        # 3: ASC-H (N/C alta >= 0.55 porém contorno regular e normocromia / insuficiência qualitativa)
        _make_cell_feature_row(
            ratio_area_normalized=1.80,
            nc_ratio=0.56,
            ratio_od_normalized=0.95,
            irregularity_contour=0.03,
            rel_cell_area=4.5,
        ),
        # 4: HSIL (N/C acentuada + contorno irregular + hipercromasia intensa, sem diátese/fibra)
        _make_cell_feature_row(
            ratio_area_normalized=2.20,
            nc_ratio=0.70,
            ratio_od_normalized=1.65,
            irregularity_contour=0.18,
            rel_cell_area=4.0,
        ),
        # 5: CEC (N/C alta + pleomorfismo em fibra/girino AR=2.8 + diátese tumoral + macronucléolo)
        _make_cell_feature_row(
            ratio_area_normalized=2.60,
            nc_ratio=0.68,
            ratio_od_normalized=1.70,
            irregularity_contour=0.22,
            circularity=0.40,
            aspect_ratio=2.80,
            irregularity_contour_cell=0.28,
            is_pleomorphic=1.0,
            has_macronucleolus=1.0,
            slide_has_tumor_diathesis=1.0,
            obscuration_percentage=45.0,
        ),
    ]
    x = torch.stack(rows, dim=0)
    y = torch.arange(len(CANONICAL_BETHESDA_CLASSES), dtype=torch.long)
    return x, y


class TestDifferentiableRulesEngine(unittest.TestCase):
    """Testes matemáticos, clínicos, de fluxo de gradiente e de convergência do motor diferenciável."""

    def test_fuzzy_operators_identities_and_gradients(self) -> None:
        a = torch.tensor([0.2, 0.5, 0.8], requires_grad=True)
        b = torch.tensor([0.3, 0.6, 0.9], requires_grad=True)

        # Operadores básicos: A * B, A + B - A * B, 1 - A
        and_ab = fuzzy_and(a, b)
        or_ab = fuzzy_or(a, b)
        not_a = fuzzy_not(a)

        self.assertTrue(torch.allclose(and_ab, a * b))
        self.assertTrue(torch.allclose(or_ab, a + b - a * b))
        self.assertTrue(torch.allclose(not_a, 1.0 - a))

        # Lei de De Morgan exata para t-norma produto / soma probabilística
        lhs = fuzzy_not(fuzzy_or_many([a, b]))
        rhs = fuzzy_and_many([fuzzy_not(a), fuzzy_not(b)])
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-6))

        # Dualidade de De Morgan exata nas versões ponderadas por potência para quaisquer pesos w in (0, 2)
        arb_w = [torch.tensor(0.45), torch.tensor(1.55)]
        w_lhs = fuzzy_not(weighted_fuzzy_or([a, b], arb_w))
        w_rhs = weighted_fuzzy_and([fuzzy_not(a), fuzzy_not(b)], arb_w)
        self.assertTrue(torch.allclose(w_lhs, w_rhs, atol=1e-5))
        # Verifica que predicado falso (~0) permanece ~0 sob w < 1 (sem vazar 1 - w)
        near_zero = torch.tensor([0.0, 0.001])
        high_val = torch.tensor([0.9, 0.9])
        self.assertLess(float(weighted_fuzzy_and([near_zero, high_val], [torch.tensor(0.6), torch.tensor(1.0)]).max().item()), 0.02)
        # Limites exatos das versões ponderadas (w=1 reproduz operador clássico; w=0 elemento neutro)
        ones_w = [torch.tensor(1.0), torch.tensor(1.0)]
        zeros_w = [torch.tensor(0.0), torch.tensor(0.0)]
        self.assertTrue(torch.allclose(weighted_fuzzy_and([a, b], ones_w), and_ab, atol=1e-6))
        self.assertTrue(torch.allclose(weighted_fuzzy_or([a, b], ones_w), or_ab, atol=1e-6))
        self.assertTrue(torch.allclose(weighted_fuzzy_and([a, b], zeros_w), torch.ones_like(a), atol=1e-6))
        self.assertTrue(torch.allclose(weighted_fuzzy_or([a, b], zeros_w), torch.zeros_like(a), atol=1e-6))

        # Predicado sigmoidal contínuo sigmoid((x - t) / T)
        x = torch.tensor([1.0, 2.5, 4.0], requires_grad=True)
        t = torch.tensor(2.5, requires_grad=True)
        temp = torch.tensor(0.5, requires_grad=True)
        mu_gt = fuzzy_sigmoid(x, t, temp)
        mu_lt = fuzzy_lt(x, t, temp)

        self.assertAlmostEqual(float(mu_gt[1].item()), 0.5, places=6)
        self.assertTrue(float(mu_gt[0].item()) < 0.5 < float(mu_gt[2].item()))
        self.assertTrue(torch.allclose(mu_gt + mu_lt, torch.ones_like(mu_gt), atol=1e-6))

        (mu_gt.sum() + and_ab.sum() + or_ab.sum()).backward()
        for tensor in (a, b, x, t, temp):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(float(tensor.grad.abs().sum().item()), 0.0)

    def test_trainable_parameters_and_selective_freezing(self) -> None:
        model = BethesdaDifferentiableRuleEngine(
            profile="standard_bethesda",
            train_attribute_weights=True,
            train_thresholds=True,
            train_temperatures=True,
            train_rule_weights=True,
        )
        param_names = {name for name, p in model.named_parameters() if p.requires_grad}
        expected = {
            "attr_importance_logits",
            "thresholds",
            "raw_temperatures",
            "r5_min_cells_threshold",
            "r5_raw_temperature",
            "rule_class_weights",
            "class_bias",
        }
        self.assertEqual(param_names, expected)

        # Temperaturas permanecem estritamente > 0 mesmo para valores brutos negativos extremos
        with torch.no_grad():
            model.raw_temperatures.fill_(-100.0)
        self.assertTrue((model.temperatures > 0.0).all())

        # Modo de limiares/temperaturas congelados (treinando apenas pesos de atributos)
        frozen_t_model = BethesdaDifferentiableRuleEngine(
            train_attribute_weights=True,
            train_thresholds=False,
            train_temperatures=False,
            train_rule_weights=False,
        )
        t_before = frozen_t_model.thresholds.detach().clone()
        s_before = frozen_t_model.temperatures.detach().clone()
        w_before = frozen_t_model.attribute_weights.detach().clone()

        x, y = _build_prototypical_6class_batch()
        cfg = DifferentiableTrainingConfig(epochs=10, lr=0.1, optimizer_name="adam")
        train_cell_level(frozen_t_model, x, y, config=cfg)

        self.assertTrue(torch.equal(t_before, frozen_t_model.thresholds.detach()))
        self.assertTrue(torch.allclose(s_before, frozen_t_model.temperatures.detach()))
        self.assertFalse(torch.allclose(w_before, frozen_t_model.attribute_weights.detach()))

    def test_zero_shot_clinical_classification_all_6_bethesda_classes(self) -> None:
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        model.eval()
        x, y = _build_prototypical_6class_batch()

        with torch.no_grad():
            out = model(x, return_details=True)
            preds = torch.argmax(out["probabilities"], dim=-1)

        self.assertEqual(out["logits"].shape, (6, 6))
        self.assertTrue(torch.allclose(out["probabilities"].sum(dim=-1), torch.ones(6), atol=1e-5))
        self.assertEqual(preds.tolist(), y.tolist())

    def test_slide_level_aggregation_r5_r3_and_padding_invariance(self) -> None:
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        model.eval()

        nilm_cell = _make_cell_feature_row()
        lsil_cell = _make_cell_feature_row(
            ratio_area_normalized=3.9,
            nc_ratio=0.27,
            ratio_od_normalized=1.42,
            rel_cell_area=13.0,
            has_perinuclear_halo=1.0,
        )
        hg_non_unequiv = _make_cell_feature_row(
            ratio_area_normalized=2.0,
            nc_ratio=0.60,
            ratio_od_normalized=1.48,
            irregularity_contour=0.17,
            rel_cell_area=4.5,
        )
        hg_unequiv = _make_cell_feature_row(
            ratio_area_normalized=2.3,
            nc_ratio=0.74,
            ratio_od_normalized=1.70,
            irregularity_contour=0.20,
            rel_cell_area=4.0,
            is_unequivocal_high_grade=1.0,
        )

        # 1. Regra R5: 2 células de alto grau não-inequívocas (< 10) -> rebaixa para ASC-H
        slide_2_hg = torch.stack([nilm_cell, hg_non_unequiv, hg_non_unequiv], dim=0)
        # 2. Regra R5: 12 células de alto grau (>= 10) -> confirma HSIL
        slide_12_hg = torch.stack([hg_non_unequiv] * 12, dim=0)
        # 3. Regra R5: 1 única célula inequívoca -> confirma HSIL imediatamente
        slide_1_unequiv = torch.stack([nilm_cell, hg_unequiv], dim=0)
        # 4. Regra R3: LSIL + 2 células de alto grau não-inequívocas -> LSIL + ASC-H coexistem!
        slide_r3 = torch.stack([lsil_cell, lsil_cell, hg_non_unequiv], dim=0)

        with torch.no_grad():
            pred_2_hg = int(torch.argmax(model.forward_slides(slide_2_hg)).item())
            pred_12_hg = int(torch.argmax(model.forward_slides(slide_12_hg)).item())
            pred_1_unequiv = int(torch.argmax(model.forward_slides(slide_1_unequiv)).item())

            out_r3 = model.forward_slides(slide_r3, single_label_hierarchy=False, return_details=True)
            ml_probs_r3 = out_r3["multilabel_probabilities"]

        self.assertEqual(pred_2_hg, CLASS_TO_INDEX["ASC-H"])
        self.assertEqual(pred_12_hg, CLASS_TO_INDEX["HSIL"])
        self.assertEqual(pred_1_unequiv, CLASS_TO_INDEX["HSIL"])

        # Na Regra R3 multirrótulo, apenas LSIL e ASC-H devem estar ativos (>= 0.5)
        active_r3 = [
            CANONICAL_BETHESDA_CLASSES[i]
            for i in range(len(CANONICAL_BETHESDA_CLASSES))
            if float(ml_probs_r3[i].item()) >= 0.5
        ]
        self.assertEqual(active_r3, ["LSIL", "ASC-H"])

        # Invariância exata ao padding com máscara
        padded, mask = collate_slide_tensors([slide_2_hg, slide_12_hg])
        with torch.no_grad():
            batched_logits = model.forward_slides(padded, cell_mask=mask)
            single_logits = model.forward_slides(slide_2_hg)
        self.assertTrue(torch.allclose(batched_logits[0], single_logits, atol=1e-6))

    def test_backward_gradient_flow_all_parameters(self) -> None:
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        x, y = _build_prototypical_6class_batch()

        # Testa fluxo celular + fluxo de agregação R5 em nível de lâmina
        hg_borderline = _make_cell_feature_row(
            ratio_area_normalized=2.0,
            nc_ratio=0.58,
            ratio_od_normalized=1.25,
            irregularity_contour=0.15,
            rel_cell_area=4.5,
        )
        slide_borderline_r5 = torch.stack([hg_borderline] * 9, dim=0)
        cell_logits = model(x)
        slide_logits = model.forward_slides(slide_borderline_r5).unsqueeze(0)

        criterion = nn.CrossEntropyLoss()
        loss = criterion(cell_logits, y) + criterion(
            slide_logits,
            torch.tensor([CLASS_TO_INDEX["HSIL"]], dtype=torch.long),
        )
        loss.backward()

        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Gradiente nulo para {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), msg=f"Gradiente não-finito em {name}")
            self.assertGreater(
                float(param.grad.abs().sum().item()),
                0.0,
                msg=f"Gradiente identicamente zero para {name}",
            )

    def test_training_loops_adam_sgd_crossentropy_and_bce(self) -> None:
        # Cria dataset sintético com limiares deslocados para testar adaptação real dos parâmetros
        torch.manual_seed(123)
        x_proto, y_proto = _build_prototypical_6class_batch()
        x_rep = x_proto.repeat(8, 1)
        noise = torch.randn_like(x_rep) * 0.03
        # Mantém indicadores binários sem ruído negativo espúrio
        noise[:, 9:] = 0.0
        x_train = torch.clamp(x_rep + noise, min=0.0)
        y_train = y_proto.repeat(8)

        # 1. CrossEntropyLoss + Adam
        model_adam = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        t_init = model_adam.thresholds.detach().clone()
        hist_adam = train_cell_level(
            model=model_adam,
            train_x=x_train,
            train_y=y_train,
            config=DifferentiableTrainingConfig(
                epochs=25,
                lr=0.04,
                optimizer_name="adam",
                loss_type="cross_entropy",
                batch_size=16,
                seed=42,
            ),
        )
        self.assertLess(hist_adam.train_losses[-1], hist_adam.train_losses[0])
        self.assertGreaterEqual(hist_adam.train_accuracies[-1], 0.95)
        self.assertFalse(torch.allclose(t_init, model_adam.thresholds.detach()))

        # 2. CrossEntropyLoss + SGD
        model_sgd = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        hist_sgd = train_cell_level(
            model=model_sgd,
            train_x=x_train,
            train_y=y_train,
            config=DifferentiableTrainingConfig(
                epochs=25,
                lr=0.05,
                optimizer_name="sgd",
                momentum=0.9,
                loss_type="cross_entropy",
                batch_size=16,
                seed=42,
            ),
        )
        self.assertLess(hist_sgd.train_losses[-1], hist_sgd.train_losses[0])

        # 3. BCEWithLogitsLoss + Adam em nível de lâmina (incluindo coexistência R3)
        mock_data = load_mocked_benchmark_tensors(ROOT_DIR, squamous_only_slides=True)
        model_bce = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        hist_bce = train_slide_level(
            model=model_bce,
            train_slides=mock_data["slide_tensors"],
            train_targets=mock_data["slide_multilabel_targets"],
            config=DifferentiableTrainingConfig(
                epochs=30,
                lr=0.03,
                optimizer_name="adam",
                loss_type="bce_with_logits",
                batch_size=12,
                seed=42,
            ),
        )
        self.assertLess(hist_bce.train_losses[-1], hist_bce.train_losses[0])
        self.assertGreater(hist_bce.epochs[0].grad_norm, 0.0)

    def test_slide_input_immutability_and_cric_oof_training(self) -> None:
        # Verifica imutabilidade de SlideInputData em evaluate_slide_differentiable
        slide = SlideInputData(
            slide_id="TEST_DIFF_IMMUTABLE",
            cells=[
                CellInstance(
                    instance_id="C1",
                    patch_id="P1",
                    bbox=BoundingBox(ymin=0, xmin=0, ymax=20, xmax=20),
                    area_nuclear=36.0,
                    area_cell=320.0,
                    is_reference_candidate=True,
                )
            ],
            squamous_cellularity_count=6000,
        )
        model = BethesdaDifferentiableRuleEngine()
        res = model.evaluate_slide_differentiable(slide)
        self.assertIsNone(slide.cells[0].ratio_area_normalized)
        self.assertEqual(res["predicted_class"], "NILM")
        self.assertEqual(res["probabilities"].shape, (6,))

        # Se CSV do CRIC estiver disponível, valida treino OOF rápido sem leakage
        cric_csv = ROOT_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
        if cric_csv.exists():
            cric = load_cric_csv_tensors(cric_csv)
            self.assertEqual(cric["cell_features"].shape[1], NUM_CELL_FEATURES)
            tr_mask = cric["cell_folds"] != 0
            va_mask = cric["cell_folds"] == 0
            cric_model = BethesdaDifferentiableRuleEngine(profile="upstream_calibrated")
            hist_cric = train_cell_level(
                model=cric_model,
                train_x=cric["cell_features"][tr_mask],
                train_y=cric["cell_targets"][tr_mask],
                val_x=cric["cell_features"][va_mask],
                val_y=cric["cell_targets"][va_mask],
                config=DifferentiableTrainingConfig(
                    epochs=15,
                    lr=0.025,
                    optimizer_name="adam",
                    loss_type="cross_entropy",
                    batch_size=128,
                    seed=42,
                ),
            )
            self.assertLess(hist_cric.train_losses[-1], hist_cric.train_losses[0])
            self.assertIsNotNone(hist_cric.val_losses[-1])

    def test_leak_free_nested_cric_calibration_and_joint_stage3_training(self) -> None:
        """Verifica ausência de data leakage (cegueira a rótulos nas âncoras e disjunção train/dev/test) e treino conjunto R5."""
        morf_dir = ROOT_DIR / "data" / "cric_morfometry"
        cells_csv = ROOT_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
        if not morf_dir.exists() or not cells_csv.exists():
            return

        raw_items = load_cric_json_raw_dataset(ROOT_DIR)
        fold_pack = prepare_leak_free_cric_fold_tensors(raw_items, test_fold=0, dev_fold=1)

        # Corromper 100% dos rótulos NÃO pode alterar nenhum tensor calibrado nem âncora
        corrupted_items = [
            {
                **it,
                "cell_targets": torch.full_like(it["cell_targets"], 5),
                "slide_target": 5,
            }
            for it in raw_items
        ]
        corrupted_pack = prepare_leak_free_cric_fold_tensors(corrupted_items, test_fold=0, dev_fold=1)
        self.assertEqual(fold_pack["unsupervised_train_anchors"], corrupted_pack["unsupervised_train_anchors"])
        self.assertTrue(torch.equal(fold_pack["train"]["flat_cell_features"], corrupted_pack["train"]["flat_cell_features"]))
        self.assertTrue(torch.equal(fold_pack["dev"]["flat_cell_features"], corrupted_pack["dev"]["flat_cell_features"]))
        self.assertTrue(torch.equal(fold_pack["test"]["flat_cell_features"], corrupted_pack["test"]["flat_cell_features"]))

        # Treino conjunto célula pós-R5 + lâmina com seleção de checkpoint apenas em dev_fold=1
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        hist = train_joint_slide_and_cell(
            model=model,
            train_slides=fold_pack["train"]["slides"],
            train_cell_targets=fold_pack["train"]["cell_targets_by_slide"],
            train_slide_targets=fold_pack["train"]["slide_targets"],
            dev_slides=fold_pack["dev"]["slides"],
            dev_cell_targets=fold_pack["dev"]["cell_targets_by_slide"],
            dev_slide_targets=fold_pack["dev"]["slide_targets"],
            config=DifferentiableTrainingConfig(
                epochs=12,
                lr=0.03,
                batch_size=32,
                use_class_weights=True,
                class_weight_power=0.25,
                ordinal_loss_weight=0.35,
                slide_loss_weight=0.35,
                early_stopping_metric="composite",
                seed=42,
            ),
        )
        self.assertIsNotNone(hist.best_epoch)
        test_ev = evaluate_slides_and_cells(
            model,
            fold_pack["test"]["slides"],
            fold_pack["test"]["cell_targets_by_slide"],
            fold_pack["test"]["slide_targets"],
        )
        self.assertGreater(test_ev["cell_s3"]["qwk"], 0.75)

    def test_architectural_invariants_and_decoupling(self) -> None:
        """Garante que os invariantes arquiteturais (Camada E, desacoplamento e motor determinístico puro) permanecem intactos."""
        for rel_path in (
            "engine/differentiable_rules_engine.py",
            "engine/differentiable_trainer.py",
            "engine/rules_engine.py",
        ):
            tree = ast.parse((ROOT_DIR / rel_path).read_text(encoding="utf-8"))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)

            for mod in imports:
                self.assertNotIn("clinical_management", mod)
                self.assertNotIn("guidelines", mod)
                self.assertNotIn("segmentation_pipeline", mod)
            if rel_path == "engine/rules_engine.py":
                for mod in imports:
                    self.assertNotIn("torch", mod)

    def test_rejected_broken_unidentified_and_empty_slides_never_return_nilm(self) -> None:
        """
        Regressão de segurança clínica (Camada A / Tabela A.1 TBS 2014):
        Lâminas rejeitadas (is_rejected, is_broken, sem identificação) ou vazias (cells=[])
        NUNCA podem ser laudadas como 'NILM' por `evaluate_slide_differentiable`.
        """
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        model.eval()
        bbox = BoundingBox(xmin=0, ymin=0, xmax=20, ymax=20)
        normal_cell = CellInstance(
            instance_id="C_NORM_1",
            patch_id="P1",
            bbox=bbox,
            area_nuclear=35.0,
            area_cell=400.0,
            nc_ratio=0.0875,
            solidity=0.96,
            optical_density_mean=1.0,
            chromatin_entropy=2.5,
            cellular_maturity="intermediária",
        )

        # 1. is_rejected=True explícito
        res_rej = model.evaluate_slide_differentiable(
            SlideInputData(
                slide_id="REJ-EXPLICIT",
                squamous_cellularity_count=0,
                is_rejected=True,
                cells=[normal_cell],
            )
        )
        self.assertIsNone(res_rej["predicted_class"])
        self.assertTrue(res_rej["is_rejected"])
        self.assertEqual(res_rej["adequacy_status"], AdequacyStatus.REJECTED.value)
        self.assertEqual(float(res_rej["probabilities"].sum().item()), 0.0)
        self.assertEqual(float(res_rej["slide_rule_degrees"].sum().item()), 0.0)

        # 2. Lâmina quebrada (mesmo contendo células)
        res_broken = model.evaluate_slide_differentiable(
            SlideInputData(
                slide_id="REJ-BROKEN",
                squamous_cellularity_count=8000,
                is_broken=True,
                cells=[normal_cell],
            )
        )
        self.assertIsNone(res_broken["predicted_class"])
        self.assertTrue(res_broken["is_rejected"])
        self.assertEqual(res_broken["adequacy_status"], AdequacyStatus.REJECTED.value)

        # 3. Sem identificação da paciente
        res_unid = model.evaluate_slide_differentiable(
            SlideInputData(
                slide_id="REJ-UNID",
                squamous_cellularity_count=8000,
                has_patient_identification=False,
                cells=[normal_cell],
            )
        )
        self.assertIsNone(res_unid["predicted_class"])
        self.assertTrue(res_unid["is_rejected"])
        self.assertEqual(res_unid["adequacy_status"], AdequacyStatus.REJECTED.value)

        # 4. Lâmina sem células (cells=[]) -> insatisfatória/vazia, nunca NILM
        res_empty = model.evaluate_slide_differentiable(
            SlideInputData(
                slide_id="EMPTY-NO-CELLS",
                squamous_cellularity_count=0,
                cells=[],
            )
        )
        self.assertIsNone(res_empty["predicted_class"])
        self.assertFalse(res_empty["is_rejected"])
        self.assertTrue(res_empty["is_unsatisfactory_empty"])
        self.assertEqual(res_empty["adequacy_status"], AdequacyStatus.UNSATISFACTORY.value)
        self.assertEqual(float(res_empty["probabilities"].sum().item()), 0.0)
        self.assertEqual(res_empty["predicted_classes_multilabel"], [])

    def test_p1_weighted_fuzzy_no_truth_leakage_and_finite_grad(self) -> None:
        """[P1] Predicados falsos (0.0) não vazam ativação em weighted_fuzzy_and/or quando w < 1."""
        z_false = torch.tensor([0.0], dtype=torch.float32)
        z_true = torch.tensor([1.0], dtype=torch.float32)
        w_small = torch.tensor([0.10], requires_grad=True)
        and_out = weighted_fuzzy_and([z_false, z_true], [w_small, torch.tensor(1.0)])
        or_out = weighted_fuzzy_or([z_true, z_false], [w_small, torch.tensor(1.0)])
        self.assertEqual(float(and_out.item()), 0.0)
        self.assertEqual(float(or_out.item()), 1.0)
        (and_out.sum() + or_out.sum()).backward()
        self.assertIsNotNone(w_small.grad)
        self.assertTrue(torch.isfinite(w_small.grad).all())

    def test_p2_large_slide_no_exponential_saturation_with_max_aggregation(self) -> None:
        """[P2] Lâmina com M=300 células NILM permanece NILM e 299 NILM + 1 LSIL prediz LSIL."""
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda", slide_aggregation="max")
        model.eval()
        nilm = _make_cell_feature_row()
        lsil = _make_cell_feature_row(
            ratio_area_normalized=3.9,
            nc_ratio=0.27,
            ratio_od_normalized=1.42,
            rel_cell_area=13.0,
            has_perinuclear_halo=1.0,
        )
        with torch.no_grad():
            out_300 = model.forward_slides(nilm.unsqueeze(0).repeat(300, 1), return_details=True)
            pred_300 = CANONICAL_BETHESDA_CLASSES[int(torch.argmax(out_300["probabilities"]).item())]
            self.assertEqual(pred_300, "NILM")
            self.assertLess(float(out_300["slide_rule_degrees"][CLASS_TO_INDEX["ASC-H"]].item()), 0.05)

            slide_299_1 = torch.cat([nilm.unsqueeze(0).repeat(299, 1), lsil.unsqueeze(0)], dim=0)
            out_299_1 = model.forward_slides(slide_299_1, return_details=True)
            pred_299_1 = CANONICAL_BETHESDA_CLASSES[int(torch.argmax(out_299_1["probabilities"]).item())]
            self.assertEqual(pred_299_1, "LSIL")

    def test_p3_evaluate_slide_differentiable_hierarchy_consistency(self) -> None:
        """[P3] Alinha default single_label_hierarchy=True e expõe predicted_classes_multilabel em R3."""
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        model.eval()
        bbox = BoundingBox(xmin=0, ymin=0, xmax=20, ymax=20)
        lsil_cell = CellInstance(
            instance_id="C_LSIL_1",
            patch_id="P1",
            bbox=bbox,
            area_nuclear=140.0,
            area_cell=520.0,
            nc_ratio=0.27,
            solidity=0.95,
            optical_density_mean=1.42,
            has_perinuclear_halo=True,
            cellular_maturity="intermediária",
        )
        hg_cell = CellInstance(
            instance_id="C_HG_1",
            patch_id="P1",
            bbox=bbox,
            area_nuclear=80.0,
            area_cell=133.0,
            nc_ratio=0.60,
            solidity=0.83,
            optical_density_mean=1.48,
            cellular_maturity="parabasal",
        )
        ref_cells = [
            CellInstance(
                instance_id=f"C_REF_{i}",
                patch_id="P1",
                bbox=bbox,
                area_nuclear=35.0,
                area_cell=400.0,
                nc_ratio=0.0875,
                solidity=0.96,
                optical_density_mean=1.0,
                cellular_maturity="intermediária",
            )
            for i in range(6)
        ]
        slide_r3 = SlideInputData(
            slide_id="TEST-P3-R3",
            rule_profile="standard_bethesda",
            cells=ref_cells + [lsil_cell, lsil_cell, hg_cell],
            squamous_cellularity_count=6000,
        )
        res_single = model.evaluate_slide_differentiable(slide_r3)
        self.assertEqual(res_single["hierarchy_mode"], "single_label_r1_r2")
        self.assertEqual(res_single["predicted_classes_multilabel"], [res_single["predicted_class"]])

        res_multi = model.evaluate_slide_differentiable(slide_r3, single_label_hierarchy=False)
        self.assertEqual(res_multi["hierarchy_mode"], "multilabel_r3")
        self.assertEqual(res_multi["predicted_classes_multilabel"], ["LSIL", "ASC-H"])

    def test_p4_diagonal_head_only_enforces_zero_off_diagonal(self) -> None:
        """[P4] diagonal_head_only=True mantém matriz efetiva estritamente diagonal >= 0.5."""
        model = BethesdaDifferentiableRuleEngine(
            profile="standard_bethesda",
            diagonal_head_only=True,
            train_rule_weights=True,
        )
        x, y = _build_prototypical_6class_batch()
        train_cell_level(model, x, y, config=DifferentiableTrainingConfig(epochs=10, lr=0.05, seed=42))
        w_eff = model.effective_rule_class_weights.detach()
        eye = torch.eye(w_eff.shape[0])
        off_diag_max = float((w_eff * (1.0 - eye)).abs().max().item())
        diag_min = float(torch.diag(w_eff).min().item())
        self.assertEqual(off_diag_max, 0.0)
        self.assertGreaterEqual(diag_min, 0.5)

    def test_p5_joint_trainer_handles_empty_slides_and_early_warmup(self) -> None:
        """[P5] train_joint_slide_and_cell não falha com lâminas vazias e salva best_epoch < 15."""
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
        x_proto, y_proto = _build_prototypical_6class_batch()
        empty_x = torch.zeros((0, NUM_CELL_FEATURES), dtype=torch.float32)
        empty_y = torch.zeros((0,), dtype=torch.long)
        train_slides = [empty_x, empty_x, x_proto, x_proto]
        train_cy = [empty_y, empty_y, y_proto, y_proto]
        train_sy = torch.tensor([0, 0, 5, 5], dtype=torch.long)
        dev_slides = [x_proto]
        dev_cy = [y_proto]
        dev_sy = torch.tensor([5], dtype=torch.long)

        cfg = DifferentiableTrainingConfig(
            epochs=10,
            batch_size=2,
            lr=0.03,
            early_stopping_metric="composite",
            early_stopping_warmup=1,
            seed=42,
        )
        hist = train_joint_slide_and_cell(
            model=model,
            train_slides=train_slides,
            train_cell_targets=train_cy,
            train_slide_targets=train_sy,
            dev_slides=dev_slides,
            dev_cell_targets=dev_cy,
            dev_slide_targets=dev_sy,
            config=cfg,
        )
        self.assertIsNotNone(hist.best_epoch)
        self.assertLessEqual(hist.best_epoch, 10)

    def test_p6_use_obscuration_cec_false_decouples_cec_from_obscuration(self) -> None:
        """[P6] use_obscuration_cec=False torna graus CEC invariantes a obscuration_percentage."""
        model = BethesdaDifferentiableRuleEngine(profile="standard_bethesda", use_obscuration_cec=False)
        model.eval()
        c_low = _make_cell_feature_row(
            ratio_area_normalized=1.5,
            nc_ratio=0.22,
            ratio_od_normalized=1.50,
            irregularity_contour=0.16,
            circularity=0.45,
            aspect_ratio=2.5,
            irregularity_contour_cell=0.25,
            obscuration_percentage=0.0,
        )
        c_high = _make_cell_feature_row(
            ratio_area_normalized=1.5,
            nc_ratio=0.22,
            ratio_od_normalized=1.50,
            irregularity_contour=0.16,
            circularity=0.45,
            aspect_ratio=2.5,
            irregularity_contour_cell=0.25,
            obscuration_percentage=90.0,
        )
        with torch.no_grad():
            r_low, _ = model.compute_cell_rule_degrees(c_low.unsqueeze(0))
            r_high, _ = model.compute_cell_rule_degrees(c_high.unsqueeze(0))
        self.assertTrue(torch.allclose(r_low, r_high, atol=1e-6))


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("EXECUTANDO TESTES DO MOTOR DE REGRAS DIFERENCIÁVEL BETHESDA (PyTorch)")
    print("=" * 80)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDifferentiableRulesEngine)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("=" * 80)
    print(f"RESULTADO: {result.testsRun}/{result.testsRun} TESTES DIFERENCIÁVEIS PASSARAM COM SUCESSO!")
    print("=" * 80 + "\n")
