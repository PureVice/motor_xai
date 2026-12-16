"""
Demonstração Executável do Motor de Regras Diferenciável Bethesda (PyTorch) — Protocolo Estrito Sem Data Leakage.

Execução (Linux / macOS):
    cd engine_pipeline && PYTHONIOENCODING=utf-8 python3 experiments/train_differentiable_rules_demo.py

Execução (Windows PowerShell 5.1):
    $env:PYTHONIOENCODING = "utf-8"; Push-Location engine_pipeline; python experiments/train_differentiable_rules_demo.py; Pop-Location

O script executa e reporta:
  1. Treinamento celular multiclasse (`CrossEntropyLoss` + `Adam`) sobre o benchmark estratificado
     (`DEV_CALIBRATION` -> `TEST_HOLDOUT`).
  2. Treinamento multirrótulo em nível de lâmina (`BCEWithLogitsLoss` + `Adam`), verificando a
     preservação contínua da Regra R3 (`LSIL + ASC-H` em `MOCK_SLIDE_15`).
  3. Quando os 400 JSONs do CRIC estiverem disponíveis localmente, executa validação cruzada
     **5-Fold Aninhada (Nested Train / Inner Dev / Locked Outer Test) 100% livre de data leakage**:
       - Em cada fold externo `k`: `3 folds` para treino, `1 fold` interno (`dev`) para seleção de
         melhor época (*Early Stopping* sem tocar no teste!), e `1 fold` externo (`k`) trancado para avaliação OOF.
       - Âncoras não-supervisionadas `(A_ref, OD_ref, E_ref)` estimadas apenas nos `3 folds` de treino.
       - Inicialização **Padrão Bethesda (`profile='standard_bethesda'`)**: combina referenciais
         da literatura TBS 2014 com priores heurísticos operacionais iniciais (sem treinamento
         supervisionado nos folds de avaliação) + treino conjunto célula pós-Regra R5 + lâmina inteira.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ENGINE_DIR = Path(__file__).resolve().parent.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.differentiable_rules_engine import (  # noqa: E402
    BethesdaDifferentiableRuleEngine,
    CANONICAL_BETHESDA_CLASSES,
)
from engine.differentiable_trainer import (  # noqa: E402
    DifferentiableTrainingConfig,
    collate_slide_tensors,
    compute_multiclass_metrics,
    evaluate_slides_and_cells,
    load_cric_json_raw_dataset,
    load_mocked_benchmark_tensors,
    prepare_leak_free_cric_fold_tensors,
    train_cell_level,
    train_joint_slide_and_cell,
    train_slide_level,
)


def _evaluate_cells(model: BethesdaDifferentiableRuleEngine, x: torch.Tensor, y: torch.Tensor) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(x)
        loss = float(criterion(logits, y).item())
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
    metrics = compute_multiclass_metrics(y.cpu().tolist(), preds)
    metrics["loss"] = round(loss, 4)
    return metrics


def run_demo() -> None:
    print("=" * 88)
    print("DEMONSTRAÇÃO: MOTOR DE REGRAS DIFERENCIÁVEL BETHESDA (Protocolo Estrito Sem Leakage)")
    print("=" * 88)

    # ------------------------------------------------------------------
    # 1. Benchmark Sintético Estratificado (DEV_CALIBRATION -> TEST_HOLDOUT)
    # ------------------------------------------------------------------
    dev_data = load_mocked_benchmark_tensors(ENGINE_DIR, split="DEV_CALIBRATION")
    holdout_data = load_mocked_benchmark_tensors(ENGINE_DIR, split="TEST_HOLDOUT")

    model_std = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
    before_dev = _evaluate_cells(model_std, dev_data["cell_features"], dev_data["cell_targets"])
    before_holdout = _evaluate_cells(model_std, holdout_data["cell_features"], holdout_data["cell_targets"])

    cfg_std = DifferentiableTrainingConfig(
        epochs=60,
        lr=0.03,
        optimizer_name="adam",
        loss_type="cross_entropy",
        batch_size=32,
        anchor_l2_reg=0.01,
        seed=42,
    )
    _ = train_cell_level(
        model=model_std,
        train_x=dev_data["cell_features"],
        train_y=dev_data["cell_targets"],
        config=cfg_std,
    )
    after_dev = _evaluate_cells(model_std, dev_data["cell_features"], dev_data["cell_targets"])
    after_holdout = _evaluate_cells(model_std, holdout_data["cell_features"], holdout_data["cell_targets"])

    print("\n[1] Treino Celular Multiclasse (CrossEntropyLoss + Adam) — Benchmark Estratificado")
    print(
        f"  DEV ({dev_data['cell_features'].shape[0]} células)     | "
        f"Época 0: loss={before_dev['loss']:.4f}, acc={before_dev['accuracy']*100:.2f}%, QWK={before_dev['qwk']:.4f} -> "
        f"Pós-treino: loss={after_dev['loss']:.4f}, acc={after_dev['accuracy']*100:.2f}%, QWK={after_dev['qwk']:.4f}"
    )
    print(
        f"  HOLDOUT ({holdout_data['cell_features'].shape[0]} células) | "
        f"Época 0: loss={before_holdout['loss']:.4f}, acc={before_holdout['accuracy']*100:.2f}%, QWK={before_holdout['qwk']:.4f} -> "
        f"Pós-treino: loss={after_holdout['loss']:.4f}, acc={after_holdout['accuracy']*100:.2f}%, QWK={after_holdout['qwk']:.4f}"
    )

    # ------------------------------------------------------------------
    # 2. Treino Multirrótulo em Nível de Lâmina (BCEWithLogitsLoss + Adam)
    # ------------------------------------------------------------------
    all_slides_data = load_mocked_benchmark_tensors(ENGINE_DIR, split=None, squamous_only_slides=True)
    model_slide = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
    cfg_slide = DifferentiableTrainingConfig(
        epochs=50,
        lr=0.03,
        optimizer_name="adam",
        loss_type="bce_with_logits",
        batch_size=16,
        anchor_l2_reg=0.01,
        seed=42,
    )
    hist_slide = train_slide_level(
        model=model_slide,
        train_slides=all_slides_data["slide_tensors"],
        train_targets=all_slides_data["slide_multilabel_targets"],
        config=cfg_slide,
    )
    print("\n[2] Treino Multirrótulo por Lâmina (BCEWithLogitsLoss + Agregação R1-R5)")
    print(
        f"  Lâminas escamosas (N={len(all_slides_data['slide_tensors'])}) | "
        f"Época 1: loss={hist_slide.train_losses[0]:.4f}, exact_match={hist_slide.train_accuracies[0]*100:.2f}% -> "
        f"Época {cfg_slide.epochs}: loss={hist_slide.train_losses[-1]:.4f}, exact_match={hist_slide.train_accuracies[-1]*100:.2f}%"
    )

    if "MOCK_SLIDE_15" in all_slides_data["slide_ids"]:
        idx15 = all_slides_data["slide_ids"].index("MOCK_SLIDE_15")
        padded15, mask15 = collate_slide_tensors([all_slides_data["slide_tensors"][idx15]])
        with torch.no_grad():
            out15 = model_slide.forward_slides(
                padded15, cell_mask=mask15, single_label_hierarchy=False, return_details=True
            )
            probs15 = out15["multilabel_probabilities"][0].tolist()
        active15 = [
            f"{cls}={probs15[i]:.3f}"
            for i, cls in enumerate(CANONICAL_BETHESDA_CLASSES)
            if probs15[i] >= 0.5
        ]
        print(f"  Verificação Regra R3 (MOCK_SLIDE_15, esperado LSIL + ASC-H): classes ativas (>=0.5) = {active15}")

    # ------------------------------------------------------------------
    # 3. Validação Cruzada 5-Fold Aninhada 100% Sem Leakage na Base Real CRIC
    #    (3 folds Treino | 1 fold Dev Interno p/ Early Stopping | 1 fold Teste Trancado)
    # ------------------------------------------------------------------
    morf_dir = ENGINE_DIR / "data" / "cric_morfometry"
    cric_csv = ENGINE_DIR / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
    if morf_dir.exists() and cric_csv.exists():
        raw_items = load_cric_json_raw_dataset(ENGINE_DIR)
        n_folds = 5

        oof_cell_true, oof_cell_zs, oof_cell_tr = [], [], []
        oof_slide_true, oof_slide_zs, oof_slide_tr = [], [], []
        best_epochs = []
        last_model = None

        for test_fold in range(n_folds):
            dev_fold = (test_fold + 1) % n_folds
            pack = prepare_leak_free_cric_fold_tensors(
                raw_items,
                test_fold=test_fold,
                dev_fold=dev_fold,
            )

            # Parte do perfil inicial standard_bethesda (priores TBS 2014 + heurísticos operacionais, sem treino nos folds)
            model_k = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
            ev_zero = evaluate_slides_and_cells(
                model_k,
                pack["test"]["slides"],
                pack["test"]["cell_targets_by_slide"],
                pack["test"]["slide_targets"],
            )

            cfg_joint = DifferentiableTrainingConfig(
                epochs=80,
                lr=0.03,
                min_lr_ratio=0.10,
                use_cosine_lr=True,
                optimizer_name="adam",
                batch_size=32,
                use_class_weights=True,
                class_weight_power=0.25,
                ordinal_loss_weight=0.35,
                slide_loss_weight=0.35,
                anchor_l2_reg=0.0,
                off_diag_head_l2_reg=0.005,
                early_stopping_metric="composite",
                seed=42 + test_fold,
            )
            hist_k = train_joint_slide_and_cell(
                model=model_k,
                train_slides=pack["train"]["slides"],
                train_cell_targets=pack["train"]["cell_targets_by_slide"],
                train_slide_targets=pack["train"]["slide_targets"],
                dev_slides=pack["dev"]["slides"],
                dev_cell_targets=pack["dev"]["cell_targets_by_slide"],
                dev_slide_targets=pack["dev"]["slide_targets"],
                config=cfg_joint,
            )
            best_epochs.append(hist_k.best_epoch or cfg_joint.epochs)

            # Avaliação única no fold de teste trancado
            ev_trained = evaluate_slides_and_cells(
                model_k,
                pack["test"]["slides"],
                pack["test"]["cell_targets_by_slide"],
                pack["test"]["slide_targets"],
            )

            oof_cell_true.extend(pack["test"]["flat_cell_targets"].tolist())
            oof_cell_zs.extend(ev_zero["cell_preds_s3"])
            oof_cell_tr.extend(ev_trained["cell_preds_s3"])

            oof_slide_true.extend(pack["test"]["slide_targets"].tolist())
            oof_slide_zs.extend(ev_zero["slide_preds"])
            oof_slide_tr.extend(ev_trained["slide_preds"])

            if test_fold == 0:
                fold0_before = ev_zero["cell_s3"]
                fold0_after = ev_trained["cell_s3"]
                last_model = model_k

        m_cell_zs = compute_multiclass_metrics(oof_cell_true, oof_cell_zs)
        m_cell_tr = compute_multiclass_metrics(oof_cell_true, oof_cell_tr)
        m_slide_zs = compute_multiclass_metrics(oof_slide_true, oof_slide_zs)
        m_slide_tr = compute_multiclass_metrics(oof_slide_true, oof_slide_tr)

        print("\n[3] Base Real CRIC Cervix — 5-Fold Nested Out-of-Fold (3 Treino / 1 Dev / 1 Teste Trancado)")
        print("    * Inicialização: standard_bethesda (referenciais TBS 2014 + priores heurísticos operacionais, sem treino nos folds)")
        print("    * Calibração: Âncoras (A_ref, OD_ref, E_ref) não-supervisionadas apenas nos 3 folds de treino")
        print(f"    * Épocas selecionadas pelo Dev interno nos 5 folds: {best_epochs}")
        print(
            f"  [Fold 0 Isolado, N=734 cél.] Zero-Shot Normativo: acc={fold0_before['accuracy']*100:.2f}%, "
            f"Macro-F1={fold0_before['macro_f1']*100:.2f}%, QWK={fold0_before['qwk']:.4f} -> "
            f"Pós-treino: acc={fold0_after['accuracy']*100:.2f}%, "
            f"Macro-F1={fold0_after['macro_f1']*100:.2f}%, QWK={fold0_after['qwk']:.4f}"
        )
        print(
            f"  [5-Fold OOF Celular Pós-R5, N={len(oof_cell_true)}] "
            f"Zero-Shot Normativo: acc={m_cell_zs['accuracy']*100:.2f}%, Macro-F1={m_cell_zs['macro_f1']*100:.2f}%, QWK={m_cell_zs['qwk']:.4f} -> "
            f"Pós-treino: acc={m_cell_tr['accuracy']*100:.2f}%, Macro-F1={m_cell_tr['macro_f1']*100:.2f}%, QWK={m_cell_tr['qwk']:.4f}"
        )
        print(
            f"  [5-Fold OOF por Lâmina,     N={len(oof_slide_true)} ] "
            f"Zero-Shot Normativo: acc={m_slide_zs['accuracy']*100:.2f}%, Macro-F1={m_slide_zs['macro_f1']*100:.2f}%, QWK={m_slide_zs['qwk']:.4f} -> "
            f"Pós-treino: acc={m_slide_tr['accuracy']*100:.2f}%, Macro-F1={m_slide_tr['macro_f1']*100:.2f}%, QWK={m_slide_tr['qwk']:.4f}"
        )

        if last_model is not None:
            summary = last_model.export_learned_parameters()
            print("\n  Amostra de parâmetros interpretáveis aprendidos a partir do Zero-Shot TBS 2014 (Fold 0):")
            for pred_key in ("area_ascus", "area_lsil", "nc_high", "hyper_hsil_primary", "irreg_hsil"):
                info = summary["predicates"][pred_key]
                print(
                    f"    - {pred_key:<18s}: t_init={info['initial_threshold_t']:.3f} -> "
                    f"t_learned={info['learned_threshold_t']:.3f} | "
                    f"T={info['learned_temperature_T']:.3f} | w={info['attribute_weight_w']:.3f}"
                )

    print("\n" + "=" * 88)
    print("DEMONSTRAÇÃO CONCLUÍDA COM SUCESSO.")
    print("=" * 88)


if __name__ == "__main__":
    run_demo()
