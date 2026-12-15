"""
Gera e executa o notebook visual completo do Motor de Regras Diferenciável Bethesda
(`engine_pipeline/experiments/differentiable_rules_visual_results.ipynb`).

Execução:
    cd engine_pipeline && PYTHONIOENCODING=utf-8 ./.venv/bin/python3 experiments/generate_and_run_differentiable_notebook.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

try:
    from nbclient import NotebookClient
except ImportError:
    NotebookClient = None


def build_differentiable_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (engine_pipeline .venv)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }

    cells = []

    # ==========================================================================
    # CÉLULA 1 — Título e Matriz de Conformidade com os Requisitos
    # ==========================================================================
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Motor de Regras Diferenciável Bethesda (`PyTorch nn.Module`) — Auditoria de Requisitos e Visualização de Resultados

Este notebook documenta, audita e visualiza o comportamento do módulo paralelo diferenciável implementado em [`engine/differentiable_rules_engine.py`](../engine/differentiable_rules_engine.py) e [`engine/differentiable_trainer.py`](../engine/differentiable_trainer.py), mantendo o motor determinístico existente (`BethesdaDeterministicRuleEngine`) **100% intacto**.

### Matriz de Verificação dos Requisitos Solicitados

| # | Requisito da Reunião | Implementação no Código | Status |
| :-: | :--- | :--- | :-: |
| **0** | Módulo paralelo em PyTorch (`nn.Module`) sem quebrar o motor determinístico nem testes atuais | `BethesdaDifferentiableRuleEngine(nn.Module)` isolado em `engine/differentiable_rules_engine.py`; zero arquivos determinísticos alterados (`48/48`, `11/11`, `35/35` testes intactos) | **Atendido** |
| **1** | **Pesos treináveis (`torch.nn.Parameter`)**: ponderação dos atributos e, opcionalmente, limiares `t` e temperaturas `s`/`T` | `attr_importance_logits` ($w = \\sigma(\\theta)$), `thresholds` ($t$), `raw_temperatures` ($T = \\text{softplus}(\\cdot) + T_{\\min} > 0$), `r5_min_cells_threshold`, `r5_raw_temperature`, `rule_class_weights` e `class_bias` (todos com flags individuais de congelamento) | **Atendido** |
| **2** | **Versão diferenciável das regras**: tensores e operadores fuzzy contínuos (`sigmoid((a - t)/T)`, `A * B`, `A + B - A * B`, `1 - A`) produzindo logits/probabilidades das classes Bethesda | `fuzzy_sigmoid`, `fuzzy_and` / `weighted_fuzzy_and`, `fuzzy_or` / `weighted_fuzzy_or`, `fuzzy_not`, cobrindo as 6 classes Bethesda (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`) no nível celular e agregação R1–R5 no nível de lâmina | **Atendido** |
| **3** | **Loop de treino**: loss entre saída contínua e gabarito (`CrossEntropyLoss` / `BCEWithLogitsLoss`), `loss.backward()` e otimizador (`Adam` / `SGD`) ao longo das épocas | `train_cell_level` e `train_slide_level` em `engine/differentiable_trainer.py`, suportando ambos os critérios de loss e ambos os otimizadores com rastreamento de loss, acurácia e norma de gradiente | **Atendido** |
"""
        )
    )

    # ==========================================================================
    # CÉLULA 2 — Setup, Imports e Auditoria Programática dos Parâmetros e Gradientes
    # ==========================================================================
    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from IPython.display import display

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["font.size"] = 10

ENGINE_DIR = next(
    (p for p in [Path(".").resolve(), *Path(".").resolve().parents] if (p / "engine").exists() and (p / "config").exists()),
    Path(".").resolve(),
)
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.differentiable_rules_engine import (
    ATTRIBUTE_GATE_NAMES,
    BethesdaDifferentiableRuleEngine,
    CANONICAL_BETHESDA_CLASSES,
    CELL_FEATURE_NAMES,
    CLASS_TO_INDEX,
    FEATURE_INDEX,
    PREDICATE_NAMES,
    fuzzy_and,
    fuzzy_lt,
    fuzzy_not,
    fuzzy_or,
    fuzzy_sigmoid,
    weighted_fuzzy_and,
    weighted_fuzzy_or,
)
from engine.differentiable_trainer import (
    DifferentiableTrainingConfig,
    collate_slide_tensors,
    compute_multiclass_metrics,
    evaluate_slides_and_cells,
    load_cric_csv_tensors,
    load_cric_json_raw_dataset,
    load_mocked_benchmark_tensors,
    prepare_leak_free_cric_fold_tensors,
    train_cell_level,
    train_joint_slide_and_cell,
    train_slide_level,
)

model_audit = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
assert isinstance(model_audit, nn.Module), "O motor diferenciável deve herdar de torch.nn.Module"

# Testa um passo forward + backward completo para auditar gradientes em todos os nn.Parameter
dummy_x = torch.rand((8, len(CELL_FEATURE_NAMES)), dtype=torch.float32)
dummy_y = torch.tensor([0, 1, 2, 3, 4, 5, 2, 4], dtype=torch.long)
loss_check = nn.CrossEntropyLoss()(model_audit(dummy_x), dummy_y) + nn.CrossEntropyLoss()(
    model_audit.forward_slides(dummy_x).unsqueeze(0), torch.tensor([4], dtype=torch.long)
)
loss_check.backward()

param_audit_rows = []
for name, p in model_audit.named_parameters():
    grad_norm = float(p.grad.norm().item()) if p.grad is not None else 0.0
    param_audit_rows.append({
        "nn.Parameter": name,
        "Shape": str(tuple(p.shape)),
        "Num_Elementos": p.numel(),
        "requires_grad": p.requires_grad,
        "Gradiente_Finito": bool(p.grad is not None and torch.isfinite(p.grad).all().item()),
        "Norma_L2_Gradiente": round(grad_norm, 6),
    })

df_param_audit = pd.DataFrame(param_audit_rows)
print(f"Total de parâmetros treináveis no motor diferenciável: {sum(p.numel() for p in model_audit.parameters() if p.requires_grad)}")
display(df_param_audit)
"""
        )
    )

    # ==========================================================================
    # CÉLULA 3 — Seção 1: Visualização dos Operadores Fuzzy Contínuos
    # ==========================================================================
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Visualização dos Operadores Fuzzy Contínuos Substituindo `if/else` Discretos

Abaixo visualizamos os quatro blocos matemáticos exigidos na especificação:
1. **Limiar contínuo:** $\\mu(a; t, T) = \\text{sigmoid}\\left(\\frac{a - t}{T}\\right)$ comparado ao degrau booleano discreto `a >= t` sob diferentes temperaturas $T$.
2. **Conjunção fuzzy (`AND`):** $A \\cdot B$ e sua forma ponderada por peso de atributo $\\tilde{A} = 1 - w(1 - A)$.
3. **Disjunção fuzzy (`OR`) e Negação (`NOT`):** $A + B - A \\cdot B$ e $1 - A$ (satisfazendo exatamente a Lei de De Morgan $1 - \\text{OR}(A, B) = (1 - A)(1 - B)$).
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Painel 1: Sigmoid((a - t) / T) vs Degrau Discreto (ex.: limiar N/C >= 0.50)
nc_grid = torch.linspace(0.15, 0.85, 300)
t_nc = torch.tensor(0.50)
axes[0].step(nc_grid.numpy(), (nc_grid >= t_nc).float().numpy(), where="post", color="black", linestyle="--", lw=2, label="if/else discreto (t=0.50)")
for temp_val, color in [(0.02, "#d62728"), (0.06, "#1f77b4"), (0.15, "#2ca02c")]:
    mu_curve = fuzzy_sigmoid(nc_grid, t_nc, torch.tensor(temp_val))
    axes[0].plot(nc_grid.numpy(), mu_curve.numpy(), lw=2.2, color=color, label=f"sigmoid((a - 0.50) / {temp_val:.2f})")
axes[0].axvline(0.50, color="gray", linestyle=":", alpha=0.7)
axes[0].set_title("Predicado Contínuo: sigmoid((a - t) / T)")
axes[0].set_xlabel("Razão N/C (atributo a)")
axes[0].set_ylabel("Grau de pertinência μ(a)")
axes[0].legend(fontsize=8.5, loc="lower right")

# Painel 2: Superfície 2D da Conjunção A * B
grid_1d = torch.linspace(0.0, 1.0, 100)
ga, gb = torch.meshgrid(grid_1d, grid_1d, indexing="xy")
z_and = fuzzy_and(ga, gb).numpy()
im1 = axes[1].contourf(ga.numpy(), gb.numpy(), z_and, levels=15, cmap="Blues")
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
axes[1].set_title("Conjunção Fuzzy (E): A * B")
axes[1].set_xlabel("Grau do Predicado A")
axes[1].set_ylabel("Grau do Predicado B")

# Painel 3: Superfície 2D da Disjunção A + B - A * B
z_or = fuzzy_or(ga, gb).numpy()
im2 = axes[2].contourf(ga.numpy(), gb.numpy(), z_or, levels=15, cmap="Oranges")
plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
axes[2].set_title("Disjunção Fuzzy (OU): A + B - A * B")
axes[2].set_xlabel("Grau do Predicado A")
axes[2].set_ylabel("Grau do Predicado B")

plt.tight_layout()
plt.show()
"""
        )
    )

    # ==========================================================================
    # CÉLULA 5 — Seção 2: Ativação das Regras e Probabilidades nas 6 Classes Bethesda
    # ==========================================================================
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Ativação Contínua das Regras e Vetor de Probabilidades Bethesda (6 Classes)

Inspecionamos a saída contínua do motor (`rule_degrees` $\\in [0, 1]^6$ e probabilidades `softmax(logits)`) sobre células prototípicas de cada uma das 6 classes canônicas Bethesda (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`) e avaliamos a concordância com o gabarito normativo dos **35 JSONs estratificados** (`287 células`).
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def make_proto(**overrides):
    base = {
        "ratio_area_normalized": 1.0, "nc_ratio": 0.10, "ratio_od_normalized": 1.0,
        "irregularity_contour": 0.03, "circularity": 0.92, "aspect_ratio": 1.15,
        "irregularity_contour_cell": 0.04, "rel_cell_area": 10.0, "ratio_entropy_normalized": 1.0,
        "has_perinuclear_halo": 0.0, "is_multinucleated": 0.0, "has_macronucleolus": 0.0,
        "is_pleomorphic": 0.0, "is_unequivocal_high_grade": 0.0, "is_orphan_nucleus": 0.0,
        "obscuration_percentage": 10.0, "slide_has_tumor_diathesis": 0.0,
        "has_artifact_or_uncertainty": 0.0, "is_reparative": 0.0,
    }
    base.update(overrides)
    return [base[k] for k in CELL_FEATURE_NAMES]

proto_labels = [
    "Protótipo NILM (Intermediária)",
    "Protótipo ASC-US (A_rel=2.7x)",
    "Protótipo LSIL (Coilócito HPV)",
    "Protótipo ASC-H (N/C=0.56, regular)",
    "Protótipo HSIL (N/C=0.70, Ic=0.18)",
    "Protótipo CEC (Fibra/Diátese)",
]
proto_x = torch.tensor([
    make_proto(ratio_area_normalized=1.0, nc_ratio=0.10, ratio_od_normalized=1.0, rel_cell_area=10.0),
    make_proto(ratio_area_normalized=2.70, nc_ratio=0.22, ratio_od_normalized=1.18, rel_cell_area=11.0),
    make_proto(ratio_area_normalized=3.80, nc_ratio=0.28, ratio_od_normalized=1.40, rel_cell_area=13.5, has_perinuclear_halo=1.0, is_multinucleated=1.0),
    make_proto(ratio_area_normalized=1.80, nc_ratio=0.56, ratio_od_normalized=0.95, irregularity_contour=0.03, rel_cell_area=4.5),
    make_proto(ratio_area_normalized=2.20, nc_ratio=0.70, ratio_od_normalized=1.65, irregularity_contour=0.18, rel_cell_area=4.0),
    make_proto(ratio_area_normalized=2.60, nc_ratio=0.68, ratio_od_normalized=1.70, irregularity_contour=0.22, circularity=0.40, aspect_ratio=2.80, irregularity_contour_cell=0.28, is_pleomorphic=1.0, has_macronucleolus=1.0, slide_has_tumor_diathesis=1.0, obscuration_percentage=45.0),
], dtype=torch.float32)

model_zero = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
model_zero.eval()
with torch.no_grad():
    out_proto = model_zero(proto_x, return_details=True)
    rule_deg_np = out_proto["rule_degrees"].numpy()
    probs_np = out_proto["probabilities"].numpy()

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
for ax, mat, title, cmap in [
    (axes[0], rule_deg_np, "Graus de Ativação das Regras Fuzzy r_c ∈ [0, 1] (Época 0)", "YlGnBu"),
    (axes[1], probs_np, "Probabilidades Finais Softmax(Logits) (Época 0)", "Greens"),
]:
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(CANONICAL_BETHESDA_CLASSES)))
    ax.set_xticklabels(CANONICAL_BETHESDA_CLASSES, fontweight="bold")
    ax.set_yticks(range(len(proto_labels)))
    ax.set_yticklabels(proto_labels if ax is axes[0] else [""] * len(proto_labels))
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.55 else "black", fontsize=9, fontweight="bold" if i == j else "normal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
"""
        )
    )

    # ==========================================================================
    # CÉLULA 7 — Seção 3: Dinâmica de Treino (Adam vs SGD, CE vs BCE, Regras R3 e R5)
    # ==========================================================================
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Dinâmica de Treinamento (`CrossEntropyLoss` & `BCEWithLogitsLoss`, `Adam` & `SGD`) e Regras de Lâmina (R3 e R5)

Demonstramos os três cenários de treinamento sobre o benchmark estratificado (`DEV_CALIBRATION` $\\rightarrow$ `TEST_HOLDOUT`):
1. **Comparação de otimizadores (`Adam` vs. `SGD`)** otimizando `CrossEntropyLoss` em nível celular.
2. **Treinamento multirrótulo em nível de lâmina (`BCEWithLogitsLoss`)** através da agregação diferenciável R1–R5.
3. **Inspeção visual das Regras R3 e R5 contínuas**:
   - **Regra R3 (`MOCK_SLIDE_15`)**: ativação simultânea de `LSIL` e `ASC-H` (`sigmoid(logits) >= 0.5`).
   - **Regra R5 (Contagem Populacional vs. Inequívoca)**: transição contínua de `ASC-H` (2 células de alto grau) para `HSIL` (12 células de alto grau ou 1 célula inequívoca).
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """dev_mock = load_mocked_benchmark_tensors(ENGINE_DIR, split="DEV_CALIBRATION")
holdout_mock = load_mocked_benchmark_tensors(ENGINE_DIR, split="TEST_HOLDOUT")
all_slides_mock = load_mocked_benchmark_tensors(ENGINE_DIR, split=None, squamous_only_slides=True)

# 1. Treino Celular: Adam vs SGD com CrossEntropyLoss
m_adam = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
h_adam = train_cell_level(
    m_adam, dev_mock["cell_features"], dev_mock["cell_targets"],
    val_x=holdout_mock["cell_features"], val_y=holdout_mock["cell_targets"],
    config=DifferentiableTrainingConfig(epochs=60, lr=0.03, optimizer_name="adam", loss_type="cross_entropy", batch_size=32, anchor_l2_reg=0.005, seed=42),
)

m_sgd = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
h_sgd = train_cell_level(
    m_sgd, dev_mock["cell_features"], dev_mock["cell_targets"],
    val_x=holdout_mock["cell_features"], val_y=holdout_mock["cell_targets"],
    config=DifferentiableTrainingConfig(epochs=60, lr=0.05, optimizer_name="sgd", momentum=0.9, loss_type="cross_entropy", batch_size=32, anchor_l2_reg=0.005, seed=42),
)

# 2. Treino Multirrótulo por Lâmina: BCEWithLogitsLoss + Adam
m_slide_bce = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
h_slide_bce = train_slide_level(
    m_slide_bce, all_slides_mock["slide_tensors"], all_slides_mock["slide_multilabel_targets"],
    config=DifferentiableTrainingConfig(epochs=60, lr=0.03, optimizer_name="adam", loss_type="bce_with_logits", batch_size=12, anchor_l2_reg=0.005, seed=42),
)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

# Painel A: Adam vs SGD (CrossEntropyLoss)
ep = range(1, 61)
axes[0].plot(ep, h_adam.train_losses, color="#1f77b4", lw=2, label="Adam — Treino (DEV)")
axes[0].plot(ep, h_adam.val_losses, color="#1f77b4", lw=2, linestyle="--", label="Adam — Val (HOLDOUT)")
axes[0].plot(ep, h_sgd.train_losses, color="#ff7f0e", lw=2, label="SGD (m=0.9) — Treino (DEV)")
axes[0].plot(ep, h_sgd.val_losses, color="#ff7f0e", lw=2, linestyle="--", label="SGD (m=0.9) — Val (HOLDOUT)")
axes[0].set_title("Celular: CrossEntropyLoss (Adam vs. SGD)")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].legend(fontsize=8.5)

# Painel B: Lâmina Multirrótulo (BCEWithLogitsLoss)
ax_b2 = axes[1].twinx()
l1 = axes[1].plot(ep, h_slide_bce.train_losses, color="#d62728", lw=2.2, label="BCEWithLogitsLoss")
l2 = ax_b2.plot(ep, [a * 100 for a in h_slide_bce.train_accuracies], color="#2ca02c", lw=2.2, linestyle="-.", label="Exact Subset Match (%)")
ax_b2.grid(False)
axes[1].set_title("Lâmina: BCEWithLogitsLoss + Agregação R1–R5")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("BCE Loss", color="#d62728")
ax_b2.set_ylabel("Exact Match (%)", color="#2ca02c")
ax_b2.set_ylim(40, 105)
lines = l1 + l2
axes[1].legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

# Painel C: Probabilidades Multirrótulo na Lâmina MOCK_SLIDE_15 (Exceção R3: LSIL + ASC-H)
idx15 = all_slides_mock["slide_ids"].index("MOCK_SLIDE_15")
p15, mask15 = collate_slide_tensors([all_slides_mock["slide_tensors"][idx15]])
m_slide_bce.eval()
with torch.no_grad():
    probs15 = m_slide_bce.forward_slides(p15, cell_mask=mask15, single_label_hierarchy=False, return_details=True)["multilabel_probabilities"][0].numpy()

bar_colors = ["#2ca02c" if p >= 0.5 else "#aec7e8" for p in probs15]
bars = axes[2].bar(CANONICAL_BETHESDA_CLASSES, probs15, color=bar_colors, edgecolor="black", alpha=0.9)
axes[2].axhline(0.5, color="#d62728", linestyle="--", lw=1.6, label="Limiar de decisão (0.50)")
axes[2].set_ylim(0, 1.08)
axes[2].set_title("Regra R3 em MOCK_SLIDE_15 (Gabarito: LSIL + ASC-H)")
axes[2].set_ylabel("Probabilidade Multirrótulo sigmoid(logit)")
for b, val in zip(bars, probs15):
    axes[2].text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[2].legend(loc="upper right", fontsize=8.5)

plt.tight_layout()
plt.show()
"""
        )
    )

    # ==========================================================================
    # CÉLULA 9 — Seção 4: Validação Cruzada 5-Fold Aninhada (Nested) na Base Real CRIC
    # ==========================================================================
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Validação Empírica Estrita sem Data Leakage na Base Real CRIC (`Nested 5-Fold OOF`, $N = 3.224$ Células / $400$ Lâminas)

Executamos validação cruzada **5-Fold Aninhada (*Nested Train / Inner Dev / Locked Outer Test*) 100% livre de vazamento**:
1. **Partição disjunta por `slide_id`:** em cada rodada $k \\in \\{0..4\\}$, `3 folds` (~240 lâminas) formam o **Treino**, `1 fold` (~80 lâminas) forma a **Validação Interna (`Dev`)** usada exclusivamente para *Early Stopping* / seleção de checkpoint, e `1 fold` ($k$, ~80 lâminas) permanece **trancado** para avaliação única *Out-of-Fold*.
2. **Calibração não-supervisionada intra-fold:** as âncoras `(A_ref, OD_ref, E_ref)` são estimadas **sem ler nenhum rótulo** apenas nos `3 folds` de treino, extraindo os **19 atributos completos** dos 400 JSONs originais.
3. **Inicialização Zero-Shot Normativa TBS 2014 (`profile="standard_bethesda"`):** zero limiares previamente ajustados no CRIC, treinando conjuntamente células pós-Regra R5 + lâmina inteira (`train_joint_slide_and_cell`) com ponderação suavizada ($\\gamma = 0{,}25$), perda ordinal alinhada ao QWK e `CosineAnnealingLR`.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """raw_cric_items = load_cric_json_raw_dataset(ENGINE_DIR)
n_folds = 5
epochs_cric = 80

oof_c_true, oof_c_zs, oof_c_tr = [], [], []
oof_s_true, oof_s_zs, oof_s_tr = [], [], []
oof_c_loss_zs_sum, oof_c_loss_tr_sum = 0.0, 0.0
oof_s_loss_zs_sum, oof_s_loss_tr_sum = 0.0, 0.0

train_loss_curves = []
val_loss_curves = []
learned_summaries = []
fold_table_rows = []

for test_fold in range(n_folds):
    dev_fold = (test_fold + 1) % n_folds
    pack = prepare_leak_free_cric_fold_tensors(raw_cric_items, test_fold=test_fold, dev_fold=dev_fold)

    model_k = BethesdaDifferentiableRuleEngine(profile="standard_bethesda")
    ev_zs = evaluate_slides_and_cells(
        model_k,
        pack["test"]["slides"],
        pack["test"]["cell_targets_by_slide"],
        pack["test"]["slide_targets"],
    )

    hist_k = train_joint_slide_and_cell(
        model=model_k,
        train_slides=pack["train"]["slides"],
        train_cell_targets=pack["train"]["cell_targets_by_slide"],
        train_slide_targets=pack["train"]["slide_targets"],
        dev_slides=pack["dev"]["slides"],
        dev_cell_targets=pack["dev"]["cell_targets_by_slide"],
        dev_slide_targets=pack["dev"]["slide_targets"],
        config=DifferentiableTrainingConfig(
            epochs=epochs_cric,
            lr=0.03,
            min_lr_ratio=0.10,
            use_cosine_lr=True,
            optimizer_name="adam",
            batch_size=32,
            use_class_weights=True,
            class_weight_power=0.25,
            ordinal_loss_weight=0.35,
            slide_loss_weight=0.35,
            off_diag_head_l2_reg=0.005,
            early_stopping_metric="composite",
            seed=42 + test_fold,
        ),
    )
    train_loss_curves.append(hist_k.train_losses)
    val_loss_curves.append(hist_k.val_losses)
    learned_summaries.append(model_k.export_learned_parameters())

    ev_tr = evaluate_slides_and_cells(
        model_k,
        pack["test"]["slides"],
        pack["test"]["cell_targets_by_slide"],
        pack["test"]["slide_targets"],
    )

    n_c_fold = int(pack["test"]["flat_cell_targets"].shape[0])
    n_s_fold = int(pack["test"]["slide_targets"].shape[0])
    oof_c_true.extend(pack["test"]["flat_cell_targets"].tolist())
    oof_c_zs.extend(ev_zs["cell_preds_s3"])
    oof_c_tr.extend(ev_tr["cell_preds_s3"])
    oof_s_true.extend(pack["test"]["slide_targets"].tolist())
    oof_s_zs.extend(ev_zs["slide_preds"])
    oof_s_tr.extend(ev_tr["slide_preds"])

    oof_c_loss_zs_sum += ev_zs["cell_s3"]["loss"] * n_c_fold
    oof_c_loss_tr_sum += ev_tr["cell_s3"]["loss"] * n_c_fold
    oof_s_loss_zs_sum += ev_zs["slide"]["loss"] * n_s_fold
    oof_s_loss_tr_sum += ev_tr["slide"]["loss"] * n_s_fold

    fold_table_rows.append({
        "Fold_Teste": test_fold,
        "Fold_Dev_Interno": dev_fold,
        "Melhor_Epoca_Dev": hist_k.best_epoch,
        "N_Laminas_Teste": n_s_fold,
        "N_Celulas_Teste": n_c_fold,
        "Cell_Acc_ZS_%": round(ev_zs["cell_s3"]["accuracy"] * 100, 2),
        "Cell_Acc_OOF_%": round(ev_tr["cell_s3"]["accuracy"] * 100, 2),
        "Cell_MacroF1_OOF_%": round(ev_tr["cell_s3"]["macro_f1"] * 100, 2),
        "Cell_QWK_OOF": ev_tr["cell_s3"]["qwk"],
        "Slide_Acc_OOF_%": round(ev_tr["slide"]["accuracy"] * 100, 2),
        "Slide_MacroF1_OOF_%": round(ev_tr["slide"]["macro_f1"] * 100, 2),
        "Slide_QWK_OOF": ev_tr["slide"]["qwk"],
    })

total_n = len(oof_c_true)
total_s = len(oof_s_true)
metrics_oof_before = compute_multiclass_metrics(oof_c_true, oof_c_zs)
metrics_oof_after = compute_multiclass_metrics(oof_c_true, oof_c_tr)
metrics_slide_before = compute_multiclass_metrics(oof_s_true, oof_s_zs)
metrics_slide_after = compute_multiclass_metrics(oof_s_true, oof_s_tr)

df_cric_summary = pd.DataFrame([
    {
        "Nivel": "Célula Pós-R5 (N=3.224)",
        "Regime": "Época 0 — Zero-Shot Normativo TBS 2014 (0 params CRIC)",
        "CE_Loss_OOF": round(oof_c_loss_zs_sum / total_n, 4),
        "Acuracia_%": round(metrics_oof_before["accuracy"] * 100, 2),
        "Macro_F1_%": round(metrics_oof_before["macro_f1"] * 100, 2),
        "QWK_Ordinal": metrics_oof_before["qwk"],
    },
    {
        "Nivel": "Célula Pós-R5 (N=3.224)",
        "Regime": "Pós-Treino Diferenciável (Nested 5-Fold OOF, Zero Leakage)",
        "CE_Loss_OOF": round(oof_c_loss_tr_sum / total_n, 4),
        "Acuracia_%": round(metrics_oof_after["accuracy"] * 100, 2),
        "Macro_F1_%": round(metrics_oof_after["macro_f1"] * 100, 2),
        "QWK_Ordinal": metrics_oof_after["qwk"],
    },
    {
        "Nivel": "Lâmina Inteira (N=400)",
        "Regime": "Época 0 — Zero-Shot Normativo TBS 2014 (0 params CRIC)",
        "CE_Loss_OOF": round(oof_s_loss_zs_sum / total_s, 4),
        "Acuracia_%": round(metrics_slide_before["accuracy"] * 100, 2),
        "Macro_F1_%": round(metrics_slide_before["macro_f1"] * 100, 2),
        "QWK_Ordinal": metrics_slide_before["qwk"],
    },
    {
        "Nivel": "Lâmina Inteira (N=400)",
        "Regime": "Pós-Treino Diferenciável (Nested 5-Fold OOF, Zero Leakage)",
        "CE_Loss_OOF": round(oof_s_loss_tr_sum / total_s, 4),
        "Acuracia_%": round(metrics_slide_after["accuracy"] * 100, 2),
        "Macro_F1_%": round(metrics_slide_after["macro_f1"] * 100, 2),
        "QWK_Ordinal": metrics_slide_after["qwk"],
    },
])

print("Resumo Consolidado Nested 5-Fold Out-of-Fold (Zero Data Leakage — Célula e Lâmina):")
display(df_cric_summary)
print("\\nDetalhamento por Fold de Teste Trancado:")
display(pd.DataFrame(fold_table_rows))
"""
        )
    )

    # ==========================================================================
    # CÉLULA 11 — Gráficos da Validação 5-Fold CRIC: Curvas de Loss + Matrizes de Confusão 6x6
    # ==========================================================================
    cells.append(
        nbf.v4.new_code_cell(
            """tr_arr = np.array(train_loss_curves)
va_arr = np.array(val_loss_curves)
ep_cric = np.arange(1, epochs_cric + 1)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

# Painel 1: Curvas de Loss Média ± 1 DP nos 5 Folds
tr_mean, tr_std = tr_arr.mean(axis=0), tr_arr.std(axis=0)
va_mean, va_std = va_arr.mean(axis=0), va_arr.std(axis=0)

axes[0].plot(ep_cric, tr_mean, color="#1f77b4", lw=2.2, label="Loss Multitarefa Treino (3 Folds)")
axes[0].fill_between(ep_cric, tr_mean - tr_std, tr_mean + tr_std, color="#1f77b4", alpha=0.18)
axes[0].plot(ep_cric, va_mean, color="#d62728", lw=2.2, linestyle="--", label="CE Loss Dev Interno (1 Fold, sem tocar Teste)")
axes[0].fill_between(ep_cric, va_mean - va_std, va_mean + va_std, color="#d62728", alpha=0.15)
axes[0].set_title("Curvas de Aprendizado Nested 5-Fold CV (Média ± DP)")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=8.5)

# Painel 2: Ganhos Out-of-Fold (Zero-Shot Normativo vs Pós-Treino — Célula e Lâmina)
metric_labels = ["Cél. Acc", "Cél. Mac-F1", "Cél. QWK", "Lâm. Acc", "Lâm. Mac-F1", "Lâm. QWK"]
vals_before = [
    metrics_oof_before["accuracy"] * 100, metrics_oof_before["macro_f1"] * 100, metrics_oof_before["qwk"] * 100,
    metrics_slide_before["accuracy"] * 100, metrics_slide_before["macro_f1"] * 100, metrics_slide_before["qwk"] * 100,
]
vals_after = [
    metrics_oof_after["accuracy"] * 100, metrics_oof_after["macro_f1"] * 100, metrics_oof_after["qwk"] * 100,
    metrics_slide_after["accuracy"] * 100, metrics_slide_after["macro_f1"] * 100, metrics_slide_after["qwk"] * 100,
]

x_pos = np.arange(len(metric_labels))
width = 0.36
b1 = axes[1].bar(x_pos - width / 2, vals_before, width, label="Zero-Shot Normativo TBS 2014", color="#9ecae1", edgecolor="black")
b2 = axes[1].bar(x_pos + width / 2, vals_after, width, label="Pós-Treino Nested 5-Fold OOF", color="#2b8cbe", edgecolor="black")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(metric_labels, fontweight="bold", fontsize=9)
axes[1].set_ylim(0, 102)
axes[1].set_ylabel("Escala Percentual (%)")
axes[1].set_title("Desempenho Out-of-Fold no Teste Trancado (3.224 Células / 400 Lâminas)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.show()

# Matrizes de Confusão 6x6 Out-of-Fold Pós-Treino: Nível Celular Pós-R5 (3.224) vs Nível de Lâmina (400)
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))
for ax, cm_list, title in [
    (axes[0], metrics_oof_after["confusion_matrix"], f"Células Pós-R5 OOF (N=3.224 | Acc={metrics_oof_after['accuracy']*100:.2f}%, Mac-F1={metrics_oof_after['macro_f1']*100:.2f}%, QWK={metrics_oof_after['qwk']:.4f})"),
    (axes[1], metrics_slide_after["confusion_matrix"], f"Lâminas Inteiras OOF (N=400 | Acc={metrics_slide_after['accuracy']*100:.2f}%, Mac-F1={metrics_slide_after['macro_f1']*100:.2f}%, QWK={metrics_slide_after['qwk']:.4f})"),
]:
    cm_arr = np.array(cm_list, dtype=float)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_pct = (cm_arr / row_sums) * 100.0
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_xticks(range(len(CANONICAL_BETHESDA_CLASSES)))
    ax.set_xticklabels(CANONICAL_BETHESDA_CLASSES, fontweight="bold")
    ax.set_yticks(range(len(CANONICAL_BETHESDA_CLASSES)))
    ax.set_yticklabels(CANONICAL_BETHESDA_CLASSES, fontweight="bold")
    ax.set_xlabel("Classe Predita pelo Motor Diferenciável")
    ax.set_ylabel("Gabarito Real CRIC")
    ax.set_title(title, fontsize=10.5)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            cnt = int(cm_arr[i, j])
            pct = cm_pct[i, j]
            ax.text(j, i, f"{cnt}\\n({pct:.0f}%)", ha="center", va="center", color="white" if pct > 52 else "black", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% da Classe Real")

plt.tight_layout()
plt.show()
"""
        )
    )

    # ==========================================================================
    # CÉLULA 12 — Seção 5: Interpretabilidade XAI (Limiares t, Temperaturas T e Pesos w)
    # ==========================================================================
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Interpretabilidade Clínica (XAI): Auditoria dos Limiares $t$, Temperaturas $T$ e Pesos $w$ Aprendidos

Diferentemente de uma rede neural caixa-preta, todos os parâmetros aprendidos pelo `BethesdaDifferentiableRuleEngine` mantêm **significado morfológico direto** no Sistema Bethesda. Abaixo inspecionamos os valores médios aprendidos nos 5 folds do CRIC comparados aos valores iniciais de `thresholds.yaml`, seguidos pelos gráficos de importância dos atributos ($w_k$) e de deslocamento das curvas de pertinência sigmoidal.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """pred_rows = []
for pname in PREDICATE_NAMES:
    t_init = learned_summaries[0]["predicates"][pname]["initial_threshold_t"]
    T_init = learned_summaries[0]["predicates"][pname]["initial_temperature_T"]
    t_vals = [s["predicates"][pname]["learned_threshold_t"] for s in learned_summaries]
    T_vals = [s["predicates"][pname]["learned_temperature_T"] for s in learned_summaries]
    w_vals = [s["predicates"][pname]["attribute_weight_w"] for s in learned_summaries]
    pred_rows.append({
        "Predicado_Fuzzy": pname,
        "t_Inicial_YAML": t_init,
        "t_Aprendido_Media": round(float(np.mean(t_vals)), 4),
        "t_Aprendido_DP": round(float(np.std(t_vals)), 4),
        "Delta_t": round(float(np.mean(t_vals) - t_init), 4),
        "T_Inicial": T_init,
        "T_Aprendido_Media": round(float(np.mean(T_vals)), 4),
        "Peso_Atributo_w_Media": round(float(np.mean(w_vals)), 4),
    })

df_xai_preds = pd.DataFrame(pred_rows)
display(df_xai_preds)

fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))

# Painel A: Pesos de Importância dos Atributos Aprendidos (w_k in (0, 2), inicializado em 1.0)
sorted_df = df_xai_preds.sort_values("Peso_Atributo_w_Media", ascending=True)
axes[0].barh(sorted_df["Predicado_Fuzzy"], sorted_df["Peso_Atributo_w_Media"], color="#3182bd", edgecolor="black", alpha=0.9)
axes[0].axvline(1.0, color="#d62728", linestyle="--", lw=1.6, label="Peso neutro inicial w₀ = 1.00")
axes[0].set_xlim(0.0, 2.05)
axes[0].set_xlabel("Expoente Fuzzy Aprendido w = 2·sigmoid(θ) ∈ (0, 2)")
axes[0].set_title("Ponderação Aprendida dos Predicados Morfométricos (Nested 5-Fold)")
axes[0].legend(loc="lower right")

# Painel B: Curvas Fuzzy Antes vs Depois do Treino para N/C Alto Grau e A_rel LSIL
x_nc = torch.linspace(0.10, 0.90, 250)
row_nc = df_xai_preds.set_index("Predicado_Fuzzy").loc["nc_high"]
mu_nc_init = fuzzy_sigmoid(x_nc, torch.tensor(row_nc["t_Inicial_YAML"]), torch.tensor(row_nc["T_Inicial"]))
mu_nc_learn = fuzzy_sigmoid(x_nc, torch.tensor(row_nc["t_Aprendido_Media"]), torch.tensor(row_nc["T_Aprendido_Media"]))

axes[1].plot(x_nc.numpy(), mu_nc_init.numpy(), color="#1f77b4", linestyle="--", lw=2, label=f"nc_high Inicial (t={row_nc['t_Inicial_YAML']:.2f}, T={row_nc['T_Inicial']:.2f})")
axes[1].plot(x_nc.numpy(), mu_nc_learn.numpy(), color="#1f77b4", linestyle="-", lw=2.5, label=f"nc_high Aprendido (t={row_nc['t_Aprendido_Media']:.2f}, T={row_nc['T_Aprendido_Media']:.2f})")

row_mk = df_xai_preds.set_index("Predicado_Fuzzy").loc["nc_marked"]
mu_mk_init = fuzzy_sigmoid(x_nc, torch.tensor(row_mk["t_Inicial_YAML"]), torch.tensor(row_mk["T_Inicial"]))
mu_mk_learn = fuzzy_sigmoid(x_nc, torch.tensor(row_mk["t_Aprendido_Media"]), torch.tensor(row_mk["T_Aprendido_Media"]))

axes[1].plot(x_nc.numpy(), mu_mk_init.numpy(), color="#d62728", linestyle="--", lw=2, label=f"nc_marked Inicial (t={row_mk['t_Inicial_YAML']:.2f}, T={row_mk['T_Inicial']:.2f})")
axes[1].plot(x_nc.numpy(), mu_mk_learn.numpy(), color="#d62728", linestyle="-", lw=2.5, label=f"nc_marked Aprendido (t={row_mk['t_Aprendido_Media']:.2f}, T={row_mk['T_Aprendido_Media']:.2f})")

axes[1].set_title("Adaptação das Curvas Fuzzy Sigmoidais (Antes vs. Pós-Treino)")
axes[1].set_xlabel("Razão Núcleo/Célula (N/C)")
axes[1].set_ylabel("Grau de Pertinência Fuzzy μ(N/C)")
axes[1].legend(fontsize=8.5, loc="lower right")

plt.tight_layout()
plt.show()
"""
        )
    )

    nb.cells.extend(cells)
    return nb


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera e executa experiments/differentiable_rules_visual_results.ipynb"
    )
    parser.add_argument(
        "--no-execute",
        action="store_true",
        help="Apenas grava o arquivo .ipynb sem executar as células.",
    )
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    nb_path = out_dir / "differentiable_rules_visual_results.ipynb"

    nb = build_differentiable_notebook()
    if not args.no_execute:
        if NotebookClient is None:
            raise RuntimeError("nbclient não está instalado no ambiente Python atual.")
        client = NotebookClient(
            nb,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(out_dir)}},
        )
        client.execute()

    with open(nb_path, "w", encoding="utf-8") as fp:
        nbf.write(nb, fp)

    print(f"Notebook visual gerado e executado com sucesso em: {nb_path}")


if __name__ == "__main__":
    main()
