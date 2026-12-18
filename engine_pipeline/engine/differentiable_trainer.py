"""
Loop de Treino, Validação Aninhada sem Vazamento, Perda Ordinal e Adaptadores de Dados
para o Motor de Regras Diferenciável Bethesda.

Implementa:
  - `DifferentiableTrainingConfig` e `TrainingHistory`: configuração com suporte a
    `CrossEntropyLoss`, `BCEWithLogitsLoss`, perda ordinal esperada alinhada ao QWK,
    ponderação suavizada por classe (`(N / (K * n_c)) ** gamma`), regularização simbólica
    fora da diagonal, `CosineAnnealingLR` e *Early Stopping* estritamente em conjunto `dev` interno.
  - `train_cell_level`, `train_slide_level` e `train_joint_slide_and_cell` (treino multitarefa
    combinando células pós-Regra R5 + lâmina inteira).
  - Protocolo 100% anti-leakage para a base real CRIC (`load_cric_json_raw_dataset` +
    `prepare_leak_free_cric_fold_tensors`): estima âncoras não-supervisionadas `(A_ref, OD_ref, E_ref)`
    exclusivamente no subconjunto de treino interno (sem ler rótulos e sem tocar nos folds `dev` ou
    `test`), extraindo os 19 atributos reais dos 400 JSONs de morfometria.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from engine.differentiable_rules_engine import (
    BethesdaDifferentiableRuleEngine,
    CANONICAL_BETHESDA_CLASSES,
    CLASS_TO_INDEX,
    NUM_CELL_FEATURES,
    cell_to_feature_vector,
    encode_bethesda_class_index,
    encode_multilabel_bethesda,
    slide_to_cell_tensor,
)
from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import CellInstance


# ==============================================================================
# ESTRUTURAS DE CONFIGURAÇÃO E HISTÓRICO DE TREINO
# ==============================================================================

@dataclass
class DifferentiableTrainingConfig:
    """Configuração de hiperparâmetros para treino do motor diferenciável."""
    epochs: int = 80
    lr: float = 0.03
    min_lr_ratio: float = 0.10
    use_cosine_lr: bool = True
    weight_decay: float = 0.0
    optimizer_name: str = "adam"                # "adam" ou "sgd"
    momentum: float = 0.9                       # utilizado quando optimizer_name == "sgd"
    loss_type: str = "cross_entropy"            # "cross_entropy" ou "bce_with_logits"
    batch_size: int = 64
    use_class_weights: bool = False             # ponderação suavizada por classe no treino
    class_weight_power: float = 0.30            # expoente gamma in (0, 1] para evitar explosão em classes raras
    ordinal_loss_weight: float = 0.0            # peso da distância quadrática ordinal esperada (alinhada ao QWK)
    slide_loss_weight: float = 0.35             # peso da loss de lâmina no treino conjunto célula+lâmina
    anchor_l2_reg: float = 0.0                  # regularização opcional ||t - t_inicial||^2
    off_diag_head_l2_reg: float = 0.005         # penaliza desvios fora da diagonal em rule_class_weights
    early_stopping_metric: Optional[str] = None # None, "loss" ou "composite" (0.5*MacroF1 + 0.5*QWK no dev interno)
    early_stopping_warmup: int = 3              # Época mínima para salvar checkpoint de Early Stopping
    grad_clip_norm: Optional[float] = 5.0
    seed: int = 42


@dataclass
class EpochMetrics:
    """Métricas registradas ao final de uma época de treinamento."""
    epoch: int
    train_loss: float
    train_accuracy: float
    grad_norm: float
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    val_score: Optional[float] = None


@dataclass
class TrainingHistory:
    """Histórico consolidado ao longo das épocas."""
    epochs: List[EpochMetrics] = field(default_factory=list)
    best_epoch: Optional[int] = None
    best_val_score: Optional[float] = None

    @property
    def train_losses(self) -> List[float]:
        return [e.train_loss for e in self.epochs]

    @property
    def train_accuracies(self) -> List[float]:
        return [e.train_accuracy for e in self.epochs]

    @property
    def val_losses(self) -> List[Optional[float]]:
        return [e.val_loss for e in self.epochs]

    @property
    def val_accuracies(self) -> List[Optional[float]]:
        return [e.val_accuracy for e in self.epochs]


# ==============================================================================
# UTILITÁRIOS DE OTIMIZADOR, LOSS ORDINAL, REGULARIZAÇÃO E MÉTRICAS
# ==============================================================================

def build_optimizer(
    model: nn.Module,
    config: DifferentiableTrainingConfig,
) -> torch.optim.Optimizer:
    """Instancia `Adam` ou `SGD` apenas sobre os `nn.Parameter` com `requires_grad=True`."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("O modelo não possui parâmetros treináveis (requires_grad=True).")

    opt_name = config.optimizer_name.strip().lower()
    if opt_name == "adam":
        return torch.optim.Adam(trainable_params, lr=config.lr, weight_decay=config.weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(
            trainable_params,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"Otimizador não suportado: '{config.optimizer_name}'. Use 'adam' ou 'sgd'.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: DifferentiableTrainingConfig,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    if not config.use_cosine_lr or config.epochs <= 1:
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=float(config.lr) * float(config.min_lr_ratio),
    )


def _compute_total_grad_norm(model: nn.Module) -> float:
    """Calcula a norma L2 total dos gradientes acumulados nos parâmetros treináveis."""
    sq_sum = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            sq_sum += float(p.grad.detach().pow(2).sum().item())
    return math.sqrt(sq_sum)


def _compute_ordinal_distance_loss(
    logits: torch.Tensor,
    targets_idx: torch.Tensor,
    num_classes: int = len(CANONICAL_BETHESDA_CLASSES),
) -> torch.Tensor:
    """
    Perda ordinal diferenciável (distância quadrática esperada normalizada):
        L_ord = mean_i [ sum_k softmax(z_i)_k * ((k - y_i)^2 / (K - 1)^2) ]
    Alinha diretamente o gradiente à severidade clínica ordinal e ao QWK.
    """
    if logits.shape[0] == 0:
        return torch.zeros((), dtype=logits.dtype, device=logits.device)
    probs = F.softmax(logits, dim=-1)
    classes = torch.arange(num_classes, dtype=logits.dtype, device=logits.device).unsqueeze(0)
    y_col = targets_idx.to(dtype=logits.dtype).unsqueeze(1)
    dist_sq = ((classes - y_col) ** 2) / float(max((num_classes - 1) ** 2, 1))
    return (probs * dist_sq).sum(dim=-1).mean()


def _compute_symbolic_regularization(
    model: BethesdaDifferentiableRuleEngine,
    config: DifferentiableTrainingConfig,
) -> torch.Tensor:
    """Regularização interpretável opcional sobre limiares e pesos fora da diagonal."""
    reg = torch.zeros((), dtype=model.thresholds.dtype, device=model.thresholds.device)
    if config.anchor_l2_reg > 0.0:
        anchor_penalty = torch.mean((model.thresholds - model.initial_thresholds) ** 2)
        reg = reg + float(config.anchor_l2_reg) * anchor_penalty
    if config.off_diag_head_l2_reg > 0.0:
        w = model.rule_class_weights
        eye = torch.eye(w.shape[0], dtype=w.dtype, device=w.device)
        off_diag_penalty = torch.mean((w * (1.0 - eye)) ** 2)
        reg = reg + float(config.off_diag_head_l2_reg) * off_diag_penalty
    return reg


def _prepare_targets_and_criterion(
    targets: torch.Tensor,
    loss_type: str,
    use_class_weights: bool,
    num_classes: int,
    device: torch.device,
    class_weight_power: float = 0.30,
) -> Tuple[torch.Tensor, nn.Module]:
    """Prepara os alvos e instancia `CrossEntropyLoss` (com ponderação suavizada) ou `BCEWithLogitsLoss`."""
    lt = loss_type.strip().lower()
    if lt in ("cross_entropy", "ce", "crossentropyloss"):
        if targets.dim() == 2:
            y_proc = torch.argmax(targets, dim=-1).to(dtype=torch.long, device=device)
        else:
            y_proc = targets.to(dtype=torch.long, device=device)

        weight_tensor: Optional[torch.Tensor] = None
        if use_class_weights and y_proc.numel() > 0:
            counts = torch.bincount(y_proc, minlength=num_classes).to(dtype=torch.float32)
            present = counts > 0
            raw_inv = torch.ones_like(counts)
            mean_cnt = float(y_proc.numel()) / float(max(int(present.sum().item()), 1))
            gamma = max(0.05, min(float(class_weight_power), 1.0))
            raw_inv[present] = (mean_cnt / counts[present]).pow(gamma)
            raw_inv = raw_inv / raw_inv.mean()
            weight_tensor = raw_inv.to(device=device)
        return y_proc, nn.CrossEntropyLoss(weight=weight_tensor)

    if lt in ("bce_with_logits", "bce", "bcewithlogitsloss"):
        if targets.dim() == 1:
            y_proc = F.one_hot(targets.to(dtype=torch.long), num_classes=num_classes).to(
                dtype=torch.float32, device=device
            )
        else:
            y_proc = targets.to(dtype=torch.float32, device=device)

        pos_weight: Optional[torch.Tensor] = None
        if use_class_weights and y_proc.numel() > 0:
            pos_counts = y_proc.sum(dim=0)
            neg_counts = float(y_proc.shape[0]) - pos_counts
            pw = torch.ones((num_classes,), dtype=torch.float32)
            mask = pos_counts > 0
            gamma = max(0.05, min(float(class_weight_power), 1.0))
            pw[mask] = torch.clamp((neg_counts[mask] / pos_counts[mask]).pow(gamma), min=0.5, max=5.0)
            pos_weight = pw.to(device=device)
        return y_proc, nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    raise ValueError(
        f"loss_type desconhecido: '{loss_type}'. Use 'cross_entropy' ou 'bce_with_logits'."
    )


def _batch_accuracy(logits: torch.Tensor, targets: torch.Tensor, loss_type: str) -> float:
    """Calcula acurácia multiclasse (argmax) ou acurácia exata por subconjunto (multirrótulo)."""
    if logits.shape[0] == 0:
        return 0.0
    lt = loss_type.strip().lower()
    if lt in ("cross_entropy", "ce", "crossentropyloss"):
        preds = torch.argmax(logits, dim=-1)
        y_idx = targets if targets.dim() == 1 else torch.argmax(targets, dim=-1)
        return float((preds == y_idx).to(dtype=torch.float32).mean().item())

    pred_bits = (torch.sigmoid(logits) >= 0.5).to(dtype=torch.float32)
    true_bits = (targets >= 0.5).to(dtype=torch.float32)
    exact_row_match = (pred_bits == true_bits).all(dim=-1).to(dtype=torch.float32)
    return float(exact_row_match.mean().item())


def collate_slide_tensors(
    slides: Sequence[torch.Tensor],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Agrupa uma lista de tensores celulares de tamanho variável `[(N_i, 19), ...]` em
    um batch com padding `(B, M_max, 19)` e máscara `(B, M_max)`.
    """
    batch_size = len(slides)
    max_cells = max((int(s.shape[0]) for s in slides), default=0)
    padded = torch.zeros((batch_size, max_cells, NUM_CELL_FEATURES), dtype=dtype, device=device)
    mask = torch.zeros((batch_size, max_cells), dtype=dtype, device=device)

    for i, s in enumerate(slides):
        n_i = int(s.shape[0])
        if n_i > 0:
            padded[i, :n_i, :] = s.to(dtype=dtype, device=device)
            mask[i, :n_i] = 1.0
    return padded, mask


def compute_multiclass_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = len(CANONICAL_BETHESDA_CLASSES),
) -> Dict[str, Any]:
    """
    Calcula acurácia, Macro-F1, Quadratic Weighted Kappa (QWK ordinal) e matriz de confusão
    6x6 respeitando a ordem clínica `NILM < ASC-US < LSIL < ASC-H < HSIL < CEC`.
    """
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "qwk": 0.0, "confusion_matrix": []}

    conf = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            conf[t][p] += 1

    correct = sum(conf[i][i] for i in range(num_classes))
    accuracy = correct / float(n)

    f1_list: List[float] = []
    for i in range(num_classes):
        tp = conf[i][i]
        fn = sum(conf[i]) - tp
        fp = sum(conf[r][i] for r in range(num_classes)) - tp
        supp = tp + fn
        if supp == 0 and fp == 0:
            continue
        denom = (2 * tp + fp + fn)
        f1_list.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0

    hist_true = [sum(conf[i]) for i in range(num_classes)]
    hist_pred = [sum(conf[r][j] for r in range(num_classes)) for j in range(num_classes)]
    num_obs = 0.0
    num_exp = 0.0
    max_dist_sq = float((num_classes - 1) ** 2)
    for i in range(num_classes):
        for j in range(num_classes):
            w_ij = ((i - j) ** 2) / max_dist_sq
            num_obs += w_ij * (conf[i][j] / float(n))
            expected_ij = (hist_true[i] * hist_pred[j]) / float(n * n)
            num_exp += w_ij * expected_ij
    qwk = 1.0 - (num_obs / num_exp) if num_exp > 1e-12 else 1.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "qwk": round(qwk, 4),
        "confusion_matrix": conf,
    }


def _compute_validation_score(
    logits: torch.Tensor,
    y_dev: torch.Tensor,
    val_loss: float,
    loss_type: str,
    metric_mode: Optional[str],
) -> Optional[float]:
    if not metric_mode:
        return None
    mode = metric_mode.strip().lower()
    if mode == "loss":
        return -float(val_loss)
    is_ce = loss_type.strip().lower() in ("cross_entropy", "ce", "crossentropyloss")
    if is_ce:
        preds = torch.argmax(logits, dim=-1).detach().cpu().tolist()
        y_list = (y_dev if y_dev.dim() == 1 else torch.argmax(y_dev, dim=-1)).detach().cpu().tolist()
        m = compute_multiclass_metrics(y_list, preds)
        return 0.50 * float(m["macro_f1"]) + 0.50 * float(m["qwk"])
    return _batch_accuracy(logits, y_dev, loss_type)


# ==============================================================================
# LOOPS DE TREINAMENTO (CELULAR, LÂMINA E CONJUNTO CÉLULA PÓS-R5 + LÂMINA)
# ==============================================================================

def train_cell_level(
    model: BethesdaDifferentiableRuleEngine,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    config: Optional[DifferentiableTrainingConfig] = None,
    val_x: Optional[torch.Tensor] = None,
    val_y: Optional[torch.Tensor] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> TrainingHistory:
    """
    Treina o `BethesdaDifferentiableRuleEngine` em nível celular ao longo das épocas.
    Quando `config.early_stopping_metric` é definido e `(val_x, val_y)` é um conjunto `dev`
    interno disjunto do teste final, restaura automaticamente o melhor checkpoint de `dev`.
    """
    cfg = config or DifferentiableTrainingConfig()
    torch.manual_seed(cfg.seed)

    device = model.thresholds.device
    num_classes = len(CANONICAL_BETHESDA_CLASSES)
    is_ce = cfg.loss_type.strip().lower() in ("cross_entropy", "ce", "crossentropyloss")

    x_train_dev = train_x.to(dtype=torch.float32, device=device)
    y_train_dev, criterion = _prepare_targets_and_criterion(
        targets=train_y,
        loss_type=cfg.loss_type,
        use_class_weights=cfg.use_class_weights,
        num_classes=num_classes,
        device=device,
        class_weight_power=cfg.class_weight_power,
    )

    has_val = val_x is not None and val_y is not None and val_x.shape[0] > 0
    if has_val:
        x_val_dev = val_x.to(dtype=torch.float32, device=device)
        y_val_dev, val_criterion = _prepare_targets_and_criterion(
            targets=val_y,
            loss_type=cfg.loss_type,
            use_class_weights=False,
            num_classes=num_classes,
            device=device,
        )

    opt = optimizer or build_optimizer(model, cfg)
    scheduler = _build_scheduler(opt, cfg) if optimizer is None else None
    eff_batch_size = max(1, min(int(cfg.batch_size), int(x_train_dev.shape[0])))
    dataset = TensorDataset(x_train_dev, y_train_dev)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(dataset, batch_size=eff_batch_size, shuffle=True, generator=generator)

    history = TrainingHistory()
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_score = -float("inf")
    best_epoch: Optional[int] = None

    for epoch_idx in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_acc_sum = 0.0
        epoch_samples = 0
        last_grad_norm = 0.0

        for bx, by in loader:
            opt.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            if is_ce and cfg.ordinal_loss_weight > 0.0:
                loss = loss + float(cfg.ordinal_loss_weight) * _compute_ordinal_distance_loss(
                    logits, by, num_classes=num_classes
                )
            loss = loss + _compute_symbolic_regularization(model, cfg)

            loss.backward()
            last_grad_norm = _compute_total_grad_norm(model)
            if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            opt.step()

            bs = int(bx.shape[0])
            epoch_loss_sum += float(loss.detach().item()) * bs
            epoch_acc_sum += _batch_accuracy(logits.detach(), by, cfg.loss_type) * bs
            epoch_samples += bs

        if scheduler is not None:
            scheduler.step()

        mean_train_loss = epoch_loss_sum / max(epoch_samples, 1)
        mean_train_acc = epoch_acc_sum / max(epoch_samples, 1)

        val_loss_val: Optional[float] = None
        val_acc_val: Optional[float] = None
        val_score_val: Optional[float] = None
        if has_val:
            model.eval()
            with torch.no_grad():
                v_logits = model(x_val_dev)
                val_loss_val = float(val_criterion(v_logits, y_val_dev).item())
                val_acc_val = _batch_accuracy(v_logits, y_val_dev, cfg.loss_type)
                val_score_val = _compute_validation_score(
                    v_logits, y_val_dev, val_loss_val, cfg.loss_type, cfg.early_stopping_metric
                )
                if val_score_val is not None and val_score_val > best_score:
                    best_score = val_score_val
                    best_epoch = epoch_idx
                    best_state = copy.deepcopy(model.state_dict())

        history.epochs.append(
            EpochMetrics(
                epoch=epoch_idx,
                train_loss=mean_train_loss,
                train_accuracy=mean_train_acc,
                grad_norm=last_grad_norm,
                val_loss=val_loss_val,
                val_accuracy=val_acc_val,
                val_score=val_score_val,
            )
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        history.best_epoch = best_epoch
        history.best_val_score = round(best_score, 4)

    return history


def train_slide_level(
    model: BethesdaDifferentiableRuleEngine,
    train_slides: Sequence[torch.Tensor],
    train_targets: torch.Tensor,
    config: Optional[DifferentiableTrainingConfig] = None,
    val_slides: Optional[Sequence[torch.Tensor]] = None,
    val_targets: Optional[torch.Tensor] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> TrainingHistory:
    """
    Treina o `BethesdaDifferentiableRuleEngine` diretamente em nível de lâmina inteira
    através da agregação diferenciável R1–R5 (`forward_slides`).
    """
    cfg = config or DifferentiableTrainingConfig()
    torch.manual_seed(cfg.seed)

    device = model.thresholds.device
    num_classes = len(CANONICAL_BETHESDA_CLASSES)
    is_ce = cfg.loss_type.strip().lower() in ("cross_entropy", "ce", "crossentropyloss")

    y_train_dev, criterion = _prepare_targets_and_criterion(
        targets=train_targets,
        loss_type=cfg.loss_type,
        use_class_weights=cfg.use_class_weights,
        num_classes=num_classes,
        device=device,
        class_weight_power=cfg.class_weight_power,
    )

    has_val = val_slides is not None and val_targets is not None and len(val_slides) > 0
    if has_val:
        v_padded, v_mask = collate_slide_tensors(val_slides, device=device)
        y_val_dev, val_criterion = _prepare_targets_and_criterion(
            targets=val_targets,
            loss_type=cfg.loss_type,
            use_class_weights=False,
            num_classes=num_classes,
            device=device,
        )

    opt = optimizer or build_optimizer(model, cfg)
    scheduler = _build_scheduler(opt, cfg) if optimizer is None else None
    n_slides = len(train_slides)
    eff_batch_size = max(1, min(int(cfg.batch_size), n_slides))
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    history = TrainingHistory()
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_score = -float("inf")
    best_epoch: Optional[int] = None

    for epoch_idx in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_slides, generator=generator).tolist()
        epoch_loss_sum = 0.0
        epoch_acc_sum = 0.0
        epoch_samples = 0
        last_grad_norm = 0.0

        for start in range(0, n_slides, eff_batch_size):
            batch_indices = perm[start : start + eff_batch_size]
            batch_slide_list = [train_slides[i] for i in batch_indices]
            by = y_train_dev[batch_indices]
            bx_padded, b_mask = collate_slide_tensors(batch_slide_list, device=device)

            opt.zero_grad()
            logits = model.forward_slides(
                cell_features=bx_padded,
                cell_mask=b_mask,
                single_label_hierarchy=is_ce,
            )
            loss = criterion(logits, by)
            if is_ce and cfg.ordinal_loss_weight > 0.0:
                loss = loss + float(cfg.ordinal_loss_weight) * _compute_ordinal_distance_loss(
                    logits, by, num_classes=num_classes
                )
            loss = loss + _compute_symbolic_regularization(model, cfg)

            loss.backward()
            last_grad_norm = _compute_total_grad_norm(model)
            if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            opt.step()

            bs = len(batch_indices)
            epoch_loss_sum += float(loss.detach().item()) * bs
            epoch_acc_sum += _batch_accuracy(logits.detach(), by, cfg.loss_type) * bs
            epoch_samples += bs

        if scheduler is not None:
            scheduler.step()

        mean_train_loss = epoch_loss_sum / max(epoch_samples, 1)
        mean_train_acc = epoch_acc_sum / max(epoch_samples, 1)

        val_loss_val: Optional[float] = None
        val_acc_val: Optional[float] = None
        val_score_val: Optional[float] = None
        if has_val:
            model.eval()
            with torch.no_grad():
                v_logits = model.forward_slides(
                    cell_features=v_padded,
                    cell_mask=v_mask,
                    single_label_hierarchy=is_ce,
                )
                val_loss_val = float(val_criterion(v_logits, y_val_dev).item())
                val_acc_val = _batch_accuracy(v_logits, y_val_dev, cfg.loss_type)
                val_score_val = _compute_validation_score(
                    v_logits, y_val_dev, val_loss_val, cfg.loss_type, cfg.early_stopping_metric
                )
                if val_score_val is not None and val_score_val > best_score:
                    best_score = val_score_val
                    best_epoch = epoch_idx
                    best_state = copy.deepcopy(model.state_dict())

        history.epochs.append(
            EpochMetrics(
                epoch=epoch_idx,
                train_loss=mean_train_loss,
                train_accuracy=mean_train_acc,
                grad_norm=last_grad_norm,
                val_loss=val_loss_val,
                val_accuracy=val_acc_val,
                val_score=val_score_val,
            )
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        history.best_epoch = best_epoch
        history.best_val_score = round(best_score, 4)

    return history


def evaluate_slides_and_cells(
    model: BethesdaDifferentiableRuleEngine,
    slides: Sequence[torch.Tensor],
    cell_targets: Sequence[torch.Tensor],
    slide_targets: torch.Tensor,
) -> Dict[str, Any]:
    """
    Avalia conjuntamente predições celulares pós-Regra R5 (`cell_stage3_logits`) e
    predições de lâmina (`logits`) sobre uma lista de lâminas, sem tocar em rótulos durante o forward.
    """
    model.eval()
    device = model.thresholds.device
    ce = nn.CrossEntropyLoss()

    all_c_true: List[int] = []
    all_c_pred_s2: List[int] = []
    all_c_pred_s3: List[int] = []
    all_c_logits_s3: List[torch.Tensor] = []
    all_c_targets_t: List[torch.Tensor] = []

    padded, mask = collate_slide_tensors(slides, device=device)
    y_slide_dev = slide_targets.to(dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.forward_slides(
            cell_features=padded,
            cell_mask=mask,
            single_label_hierarchy=True,
            return_details=True,
        )
        slide_logits = out["logits"]
        slide_loss = float(ce(slide_logits, y_slide_dev).item()) if len(slides) > 0 else 0.0
        slide_preds = torch.argmax(slide_logits, dim=-1).cpu().tolist()

        cell_s3_logits_pad = out["cell_stage3_logits"]
        cell_s2_logits_pad = model.rules_to_logits(out["cell_rule_degrees"])

        for i, s_tensor in enumerate(slides):
            n_i = int(s_tensor.shape[0])
            if n_i == 0:
                continue
            y_ci = cell_targets[i].to(dtype=torch.long, device=device)
            logits_s3_i = cell_s3_logits_pad[i, :n_i, :]
            logits_s2_i = cell_s2_logits_pad[i, :n_i, :]
            all_c_logits_s3.append(logits_s3_i)
            all_c_targets_t.append(y_ci)
            all_c_true.extend(y_ci.cpu().tolist())
            all_c_pred_s3.extend(torch.argmax(logits_s3_i, dim=-1).cpu().tolist())
            all_c_pred_s2.extend(torch.argmax(logits_s2_i, dim=-1).cpu().tolist())

        if all_c_logits_s3:
            cat_logits = torch.cat(all_c_logits_s3, dim=0)
            cat_targets = torch.cat(all_c_targets_t, dim=0)
            cell_loss = float(ce(cat_logits, cat_targets).item())
        else:
            cell_loss = 0.0

    cell_s3_metrics = compute_multiclass_metrics(all_c_true, all_c_pred_s3)
    cell_s3_metrics["loss"] = round(cell_loss, 4)
    cell_s2_metrics = compute_multiclass_metrics(all_c_true, all_c_pred_s2)
    slide_metrics = compute_multiclass_metrics(slide_targets.cpu().tolist(), slide_preds)
    slide_metrics["loss"] = round(slide_loss, 4)

    return {
        "cell_s3": cell_s3_metrics,
        "cell_s2": cell_s2_metrics,
        "slide": slide_metrics,
        "cell_preds_s3": all_c_pred_s3,
        "cell_preds_s2": all_c_pred_s2,
        "slide_preds": slide_preds,
    }


def train_joint_slide_and_cell(
    model: BethesdaDifferentiableRuleEngine,
    train_slides: Sequence[torch.Tensor],
    train_cell_targets: Sequence[torch.Tensor],
    train_slide_targets: torch.Tensor,
    config: Optional[DifferentiableTrainingConfig] = None,
    dev_slides: Optional[Sequence[torch.Tensor]] = None,
    dev_cell_targets: Optional[Sequence[torch.Tensor]] = None,
    dev_slide_targets: Optional[torch.Tensor] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> TrainingHistory:
    """
    Treinamento multitarefa diferenciável de ponta a ponta (Estágio 2A + Estágio 3 R5 + Estágio 4):
      - Otimiza conjuntamente a perda celular pós-R5 (`cell_stage3_logits`) e a perda da lâmina (`logits`),
        permitindo aprender simultaneamente os limiares celulares, pesos `w` e o limiar populacional `R5`.
      - Se um conjunto `dev` interno disjunto for fornecido e `early_stopping_metric` estiver ativo,
        seleciona o melhor checkpoint estritamente pelo score em `dev` (zero contato com o teste externo).
    """
    cfg = config or DifferentiableTrainingConfig(
        epochs=80,
        lr=0.025,
        batch_size=32,
        use_class_weights=True,
        class_weight_power=0.25,
        ordinal_loss_weight=0.35,
        slide_loss_weight=0.35,
        early_stopping_metric="composite",
    )
    torch.manual_seed(cfg.seed)

    device = model.thresholds.device
    num_classes = len(CANONICAL_BETHESDA_CLASSES)

    all_train_cells_y = torch.cat([t.to(dtype=torch.long) for t in train_cell_targets if t.numel() > 0], dim=0)
    _, cell_criterion = _prepare_targets_and_criterion(
        targets=all_train_cells_y,
        loss_type="cross_entropy",
        use_class_weights=cfg.use_class_weights,
        num_classes=num_classes,
        device=device,
        class_weight_power=cfg.class_weight_power,
    )
    y_slide_train_dev, slide_criterion = _prepare_targets_and_criterion(
        targets=train_slide_targets,
        loss_type="cross_entropy",
        use_class_weights=cfg.use_class_weights,
        num_classes=num_classes,
        device=device,
        class_weight_power=cfg.class_weight_power,
    )

    has_dev = (
        dev_slides is not None
        and dev_cell_targets is not None
        and dev_slide_targets is not None
        and len(dev_slides) > 0
    )

    opt = optimizer or build_optimizer(model, cfg)
    scheduler = _build_scheduler(opt, cfg) if optimizer is None else None
    n_slides = len(train_slides)
    eff_batch_size = max(1, min(int(cfg.batch_size), n_slides))
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    history = TrainingHistory()
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_score = -float("inf")
    best_epoch: Optional[int] = None

    for epoch_idx in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_slides, generator=generator).tolist()
        epoch_loss_sum = 0.0
        epoch_cell_correct = 0
        epoch_cell_total = 0
        last_grad_norm = 0.0

        for start in range(0, n_slides, eff_batch_size):
            batch_indices = perm[start : start + eff_batch_size]
            b_slides = [train_slides[i] for i in batch_indices]
            b_slide_y = y_slide_train_dev[batch_indices]
            bx_padded, b_mask = collate_slide_tensors(b_slides, device=device)

            opt.zero_grad()
            out = model.forward_slides(
                cell_features=bx_padded,
                cell_mask=b_mask,
                single_label_hierarchy=True,
                return_details=True,
            )
            slide_logits = out["logits"]
            cell_s3_logits_pad = out["cell_stage3_logits"]

            valid_cell_logits: List[torch.Tensor] = []
            valid_cell_y: List[torch.Tensor] = []
            for local_i, global_i in enumerate(batch_indices):
                n_ci = int(train_slides[global_i].shape[0])
                if n_ci > 0:
                    valid_cell_logits.append(cell_s3_logits_pad[local_i, :n_ci, :])
                    valid_cell_y.append(train_cell_targets[global_i].to(dtype=torch.long, device=device))

            if not valid_cell_logits:
                continue

            cat_c_logits = torch.cat(valid_cell_logits, dim=0)
            cat_c_y = torch.cat(valid_cell_y, dim=0)

            loss_cell = cell_criterion(cat_c_logits, cat_c_y)
            loss_slide = slide_criterion(slide_logits, b_slide_y)
            if cfg.ordinal_loss_weight > 0.0:
                loss_cell = loss_cell + float(cfg.ordinal_loss_weight) * _compute_ordinal_distance_loss(
                    cat_c_logits, cat_c_y, num_classes=num_classes
                )
                loss_slide = loss_slide + float(cfg.ordinal_loss_weight) * _compute_ordinal_distance_loss(
                    slide_logits, b_slide_y, num_classes=num_classes
                )

            loss = loss_cell + float(cfg.slide_loss_weight) * loss_slide + _compute_symbolic_regularization(model, cfg)
            loss.backward()
            last_grad_norm = _compute_total_grad_norm(model)
            if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            opt.step()

            n_batch_cells = int(cat_c_y.shape[0])
            epoch_loss_sum += float(loss.detach().item()) * n_batch_cells
            epoch_cell_correct += int((torch.argmax(cat_c_logits.detach(), dim=-1) == cat_c_y).sum().item())
            epoch_cell_total += n_batch_cells

        if scheduler is not None:
            scheduler.step()

        mean_tr_loss = epoch_loss_sum / max(epoch_cell_total, 1)
        mean_tr_acc = epoch_cell_correct / max(epoch_cell_total, 1)

        val_loss_val: Optional[float] = None
        val_acc_val: Optional[float] = None
        val_score_val: Optional[float] = None
        if has_dev and dev_slides is not None and dev_cell_targets is not None and dev_slide_targets is not None:
            dev_ev = evaluate_slides_and_cells(model, dev_slides, dev_cell_targets, dev_slide_targets)
            val_loss_val = float(dev_ev["cell_s3"]["loss"])
            val_acc_val = float(dev_ev["cell_s3"]["accuracy"])
            if cfg.early_stopping_metric:
                mode = cfg.early_stopping_metric.strip().lower()
                if mode == "loss":
                    val_score_val = -val_loss_val
                else:
                    # Usa métricas de baixa variância no dev interno (~645 células + QWK ordinal de lâmina)
                    val_score_val = (
                        0.45 * float(dev_ev["cell_s3"]["macro_f1"])
                        + 0.40 * float(dev_ev["cell_s3"]["qwk"])
                        + 0.15 * float(dev_ev["slide"]["qwk"])
                    )
                min_warmup = min(max(1, int(cfg.early_stopping_warmup)), max(1, cfg.epochs))
                if epoch_idx >= min_warmup and val_score_val > best_score:
                    best_score = val_score_val
                    best_epoch = epoch_idx
                    best_state = copy.deepcopy(model.state_dict())

        history.epochs.append(
            EpochMetrics(
                epoch=epoch_idx,
                train_loss=mean_tr_loss,
                train_accuracy=mean_tr_acc,
                grad_norm=last_grad_norm,
                val_loss=val_loss_val,
                val_accuracy=val_acc_val,
                val_score=val_score_val,
            )
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        history.best_epoch = best_epoch
        history.best_val_score = round(best_score, 4)

    return history


# ==============================================================================
# ADAPTADORES DE DATASET E CALIBRAÇÃO INTRA-FOLD 100% SEM DATA LEAKAGE
# ==============================================================================

def load_mocked_benchmark_tensors(
    engine_dir: Optional[Union[str, Path]] = None,
    split: Optional[str] = None,
    squamous_only_slides: bool = True,
) -> Dict[str, Any]:
    """
    Carrega os 35 JSONs estratificados (`tests/validation/mocked_30_ground_truth.json`)
    e extrai tensores prontos para treino/avaliação em nível celular e de lâmina.
    """
    base_dir = Path(engine_dir) if engine_dir is not None else Path(__file__).resolve().parent.parent
    gt_path = base_dir / "tests" / "validation" / "mocked_30_ground_truth.json"
    gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))

    calibrator = BethesdaDeterministicRuleEngine()
    cell_rows: List[torch.Tensor] = []
    cell_labels: List[int] = []
    cell_slide_ids: List[str] = []

    slide_tensors: List[torch.Tensor] = []
    slide_max_labels: List[int] = []
    slide_multilabel_targets: List[List[float]] = []
    slide_ids: List[str] = []

    glandular_prefixes = ("AGC", "AIS", "ADENOCARCINOMA", "OUTRAS NEOPLASIAS")

    for sample in gt_payload.get("samples", []):
        if split is not None and sample.get("split") != split:
            continue

        exp_slide = sample.get("expected_slide_ground_truth", {})
        if "REJEITADA" in str(exp_slide.get("adequacy_status", "")).upper():
            continue

        cats = list(exp_slide.get("bethesda_categories", []))
        has_glandular = squamous_only_slides and any(
            any(c.upper().startswith(pref) for pref in glandular_prefixes) for c in cats
        )

        slide_json_path = base_dir / sample["file_path"]
        raw_slide = json.loads(slide_json_path.read_text(encoding="utf-8"))
        c_tensor, c_ids = slide_to_cell_tensor(raw_slide, deterministic_calibrator=calibrator)

        cell_gt_map = {
            item["instance_id"]: item["expected_stage2_class"]
            for item in sample.get("expected_cells_ground_truth", [])
        }
        for idx, cid in enumerate(c_ids):
            if cid in cell_gt_map:
                cell_rows.append(c_tensor[idx])
                cell_labels.append(encode_bethesda_class_index(cell_gt_map[cid]))
                cell_slide_ids.append(sample["slide_id"])

        if not (squamous_only_slides and has_glandular):
            ml_vec = encode_multilabel_bethesda(cats)
            max_idx = max((i for i, v in enumerate(ml_vec) if v > 0.5), default=0)
            slide_tensors.append(c_tensor)
            slide_max_labels.append(max_idx)
            slide_multilabel_targets.append(ml_vec)
            slide_ids.append(sample["slide_id"])

    x_cells = (
        torch.stack(cell_rows, dim=0)
        if cell_rows
        else torch.zeros((0, NUM_CELL_FEATURES), dtype=torch.float32)
    )
    y_cells = torch.tensor(cell_labels, dtype=torch.long)

    return {
        "cell_features": x_cells,
        "cell_targets": y_cells,
        "cell_slide_ids": cell_slide_ids,
        "slide_tensors": slide_tensors,
        "slide_max_targets": torch.tensor(slide_max_labels, dtype=torch.long),
        "slide_multilabel_targets": torch.tensor(slide_multilabel_targets, dtype=torch.float32),
        "slide_ids": slide_ids,
    }


def estimate_unsupervised_anchors_from_raw_slides(
    raw_slides: Sequence[Dict[str, Any]],
) -> Tuple[float, float, float, int]:
    """
    Estima as âncoras de coorte `(A_ref, OD_ref, E_ref)` de forma ESTRITAMENTE NÃO-SUPERVISIONADA
    (sem ler nenhum rótulo celular ou de lâmina) apenas sobre as lâminas de treino fornecidas.
    """
    ans: List[float] = []
    ods: List[float] = []
    ents: List[float] = []
    for raw in raw_slides:
        for c in raw.get("cells", []):
            nc = c.get("nc_ratio")
            mat = str(c.get("cellular_maturity") or "").lower().strip()
            if (
                nc is not None
                and float(nc) <= 0.08
                and int(c.get("num_nuclei", 1)) == 1
                and not bool(c.get("has_perinuclear_halo"))
                and float(c.get("solidity", 0.0)) >= 0.92
                and mat not in ("basal", "parabasal", "basal/parabasal")
            ):
                ans.append(float(c["area_nuclear"]))
                ods.append(float(c["optical_density_mean"]))
                ents.append(float(c["chromatin_entropy"]))

    if not ans:
        return 750.0, 0.49, 3.35, 0

    med_a = statistics.median(ans)
    trimmed = [
        (a, o, e)
        for a, o, e in zip(ans, ods, ents)
        if 0.40 * med_a <= a <= 2.00 * med_a
    ]
    if not trimmed:
        trimmed = list(zip(ans, ods, ents))

    return (
        round(statistics.median([x[0] for x in trimmed]), 2),
        round(statistics.median([x[1] for x in trimmed]), 4),
        round(statistics.median([x[2] for x in trimmed]), 4),
        len(trimmed),
    )


def _calibrate_single_raw_slide_with_anchors(
    raw_slide: Dict[str, Any],
    anchors: Tuple[float, float, float],
    ordered_instance_ids: Sequence[str],
    min_ref_cells: int = 5,
    w_full: float = 0.0,
    w_partial: float = 0.70,
) -> torch.Tensor:
    """
    Calibra uma lâmina bruta usando exclusivamente suas próprias células intermediárias normais
    e fallback para as âncoras `anchors` estimadas no subconjunto de treino (zero leakage),
    extraindo todos os 19 atributos reais do JSON.
    """
    anchor_an, anchor_od, anchor_ent = anchors
    min_px = 0.40 * anchor_an
    max_px = 1.60 * anchor_an

    ref_cands = []
    cells_by_id = {c["instance_id"]: c for c in raw_slide.get("cells", [])}
    for c in raw_slide.get("cells", []):
        nc = c.get("nc_ratio")
        mat = str(c.get("cellular_maturity") or "").lower().strip()
        if mat in ("basal", "parabasal", "basal/parabasal"):
            continue
        if (
            c.get("has_perinuclear_halo")
            or int(c.get("num_nuclei", 1)) != 1
            or c.get("has_macronucleolus")
            or c.get("is_pleomorphic")
            or c.get("has_drying_artifact")
            or c.get("is_reparative")
            or c.get("is_atypical_metaplastic")
            or c.get("is_unequivocal_high_grade")
            or c.get("is_abstained")
            or c.get("is_qualitatively_insufficient")
        ):
            continue
        if (
            nc is not None
            and float(nc) <= 0.08
            and min_px <= float(c["area_nuclear"]) <= max_px
            and float(c.get("solidity", 0.0)) >= 0.92
        ):
            ref_cands.append(c)

    if len(ref_cands) >= min_ref_cells:
        med_an = statistics.median([float(c["area_nuclear"]) for c in ref_cands])
        med_od = statistics.median([float(c["optical_density_mean"]) for c in ref_cands])
        med_ent = statistics.median([float(c["chromatin_entropy"]) for c in ref_cands])
        a_ref = (1.0 - w_full) * med_an + w_full * anchor_an
        od_ref = (1.0 - w_full) * med_od + w_full * anchor_od
        e_ref = (1.0 - w_full) * med_ent + w_full * anchor_ent
        px_anchor = max(a_ref, 1.0)
    elif len(ref_cands) >= 1:
        med_an = statistics.median([float(c["area_nuclear"]) for c in ref_cands])
        med_od = statistics.median([float(c["optical_density_mean"]) for c in ref_cands])
        med_ent = statistics.median([float(c["chromatin_entropy"]) for c in ref_cands])
        a_ref = (1.0 - w_partial) * med_an + w_partial * anchor_an
        od_ref = (1.0 - w_partial) * med_od + w_partial * anchor_od
        e_ref = (1.0 - w_partial) * med_ent + w_partial * anchor_ent
        px_anchor = max(a_ref, 1.0)
    else:
        a_ref, od_ref, e_ref = anchor_an, anchor_od, anchor_ent
        px_anchor = max(anchor_an, 1.0)

    a_ref = max(a_ref, 1.0)
    od_ref = max(od_ref, 0.01)
    e_ref = max(e_ref, 0.01)

    obsc_pct = float(raw_slide.get("obscuration_percentage") or 0.0)
    slide_diath = bool(
        raw_slide.get("has_tumor_diathesis")
        or any(cl.get("has_dirty_background_diathesis") for cl in raw_slide.get("clusters", []))
    )
    slide_drying = bool(raw_slide.get("has_drying_artifact"))

    rows: List[List[float]] = []
    for iid in ordered_instance_ids:
        c_dict = dict(cells_by_id[iid])
        # Sobrescreve razões pré-gravadas no JSON bruto pelas razões calibradas exclusivamente intra-fold
        c_dict["ratio_area_normalized"] = float(c_dict["area_nuclear"]) / a_ref
        c_dict["ratio_od_normalized"] = float(c_dict.get("optical_density_mean", 1.0)) / od_ref
        c_dict["ratio_entropy_normalized"] = float(c_dict.get("chromatin_entropy", 2.5)) / e_ref

        if hasattr(CellInstance, "model_validate"):
            cell_obj = CellInstance.model_validate(c_dict)
        else:
            cell_obj = CellInstance.parse_obj(c_dict)

        vec = cell_to_feature_vector(
            cell=cell_obj,
            a_ref=px_anchor,
            area_to_um2=1.0,
            obscuration_percentage=obsc_pct,
            slide_has_tumor_diathesis=slide_diath,
            slide_has_drying_artifact=slide_drying,
        )
        rows.append(vec)

    return torch.tensor(rows, dtype=torch.float32)


def load_cric_json_raw_dataset(
    engine_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Carrega os 400 JSONs completos (`data/cric_morfometry/*.json`) pareados 1-para-1 às
    3.224 células anotadas em `cric_filtered_morphometry_cells.csv` e particionadas pelos
    5 folds disjuntos de `cric_5fold_split.csv`.
    """
    base_dir = Path(engine_dir) if engine_dir is not None else Path(__file__).resolve().parent.parent
    cells_csv = base_dir / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
    splits_csv = base_dir / "tests" / "cric_csv_evaluation" / "results" / "cric_5fold_split.csv"
    morf_dir = base_dir / "data" / "cric_morfometry"

    if not cells_csv.exists() or not morf_dir.exists():
        raise FileNotFoundError(
            f"Base CRIC completa não encontrada (requer {cells_csv} e {morf_dir}/*.json)."
        )

    fold_by_slide: Dict[str, int] = {}
    slide_gt_by_id: Dict[str, str] = {}
    with open(splits_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["slide_id"].strip()
            fold_by_slide[sid] = int(row["fold_id"])
            slide_gt_by_id[sid] = row["cric_gt_max_class"].strip()

    cell_records_by_slide: Dict[str, List[Tuple[str, int]]] = {}
    with open(cells_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["slide_id"].strip()
            iid = row["instance_id"].strip()
            gt_idx = encode_bethesda_class_index(row["cric_canonical_class"])
            cell_records_by_slide.setdefault(sid, []).append((iid, gt_idx))

    items: List[Dict[str, Any]] = []
    for sid in sorted(cell_records_by_slide.keys()):
        json_path = morf_dir / f"{sid}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"JSON da lâmina CRIC não encontrado: {json_path}")
        raw_slide = json.loads(json_path.read_text(encoding="utf-8"))
        ordered_iids = [iid for iid, _ in cell_records_by_slide[sid]]
        cell_y = [gt for _, gt in cell_records_by_slide[sid]]
        slide_y = (
            encode_bethesda_class_index(slide_gt_by_id[sid])
            if sid in slide_gt_by_id
            else max(cell_y)
        )
        items.append({
            "slide_id": sid,
            "fold_id": fold_by_slide[sid],
            "raw_slide": raw_slide,
            "instance_ids": ordered_iids,
            "cell_targets": torch.tensor(cell_y, dtype=torch.long),
            "slide_target": slide_y,
        })
    return items


def prepare_leak_free_cric_fold_tensors(
    raw_items: Sequence[Dict[str, Any]],
    test_fold: int,
    dev_fold: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Prepara os tensores de um fold da validação cruzada CRIC sob protocolo 100% livre de vazamento:
      1. Particiona por `slide_id` em `train` (3 ou 4 folds), `dev` (1 fold interno opcional para
         early stopping / seleção de época) e `test` (`test_fold`, cofre intocado).
      2. Estima as âncoras não-supervisionadas `(A_ref, OD_ref, E_ref)` SOMENTE nos slides de `train`.
      3. Calibra cada lâmina de `train`, `dev` e `test` usando apenas suas próprias células normais
         intermediárias + fallback para as âncoras de `train`.
    """
    if dev_fold is not None and dev_fold == test_fold:
        raise ValueError("dev_fold e test_fold devem ser estritamente distintos.")

    train_items = [
        it for it in raw_items
        if it["fold_id"] != test_fold and (dev_fold is None or it["fold_id"] != dev_fold)
    ]
    dev_items = [it for it in raw_items if dev_fold is not None and it["fold_id"] == dev_fold]
    test_items = [it for it in raw_items if it["fold_id"] == test_fold]

    # Garantia formal de disjunção absoluta de slide_ids
    tr_ids = {it["slide_id"] for it in train_items}
    dv_ids = {it["slide_id"] for it in dev_items}
    te_ids = {it["slide_id"] for it in test_items}
    assert tr_ids.isdisjoint(te_ids) and dv_ids.isdisjoint(te_ids) and tr_ids.isdisjoint(dv_ids)

    a_ref, od_ref, e_ref, n_ref = estimate_unsupervised_anchors_from_raw_slides(
        [it["raw_slide"] for it in train_items]
    )
    anchors = (a_ref, od_ref, e_ref)

    def _pack_split(split_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        slides_t: List[torch.Tensor] = []
        cells_y_list: List[torch.Tensor] = []
        slide_y_list: List[int] = []
        sids: List[str] = []
        for it in split_items:
            st = _calibrate_single_raw_slide_with_anchors(
                raw_slide=it["raw_slide"],
                anchors=anchors,
                ordered_instance_ids=it["instance_ids"],
            )
            slides_t.append(st)
            cells_y_list.append(it["cell_targets"])
            slide_y_list.append(int(it["slide_target"]))
            sids.append(it["slide_id"])
        flat_x = (
            torch.cat(slides_t, dim=0)
            if slides_t
            else torch.zeros((0, NUM_CELL_FEATURES), dtype=torch.float32)
        )
        flat_y = (
            torch.cat(cells_y_list, dim=0)
            if cells_y_list
            else torch.zeros((0,), dtype=torch.long)
        )
        return {
            "slides": slides_t,
            "cell_targets_by_slide": cells_y_list,
            "slide_targets": torch.tensor(slide_y_list, dtype=torch.long),
            "flat_cell_features": flat_x,
            "flat_cell_targets": flat_y,
            "slide_ids": sids,
        }

    return {
        "unsupervised_train_anchors": {
            "a_ref_px2": a_ref,
            "od_ref": od_ref,
            "e_ref": e_ref,
            "n_ref_cells": n_ref,
        },
        "train": _pack_split(train_items),
        "dev": _pack_split(dev_items),
        "test": _pack_split(test_items),
    }


def load_cric_csv_tensors(
    cells_csv_path: Optional[Union[str, Path]] = None,
    split_csv_path: Optional[Union[str, Path]] = None,
    enrich_from_jsons: bool = True,
) -> Dict[str, Any]:
    """
    Carrega `cric_filtered_morphometry_cells.csv` (3.224 células / 400 lâminas) e
    `cric_5fold_split.csv`. Quando `enrich_from_jsons=True` e `data/cric_morfometry/*.json`
    estiver presente localmente, preenche os atributos completos de forma e fundo a partir
    dos JSONs originais da lâmina (para avaliação sem vazamento de âncoras entre folds,
    prefira `load_cric_json_raw_dataset` + `prepare_leak_free_cric_fold_tensors`).
    """
    base_dir = Path(__file__).resolve().parent.parent
    default_cells = (
        base_dir
        / "tests"
        / "cric_csv_evaluation"
        / "results"
        / "cric_filtered_morphometry_cells.csv"
    )
    default_splits = (
        base_dir
        / "tests"
        / "cric_csv_evaluation"
        / "results"
        / "cric_5fold_split.csv"
    )
    c_path = Path(cells_csv_path) if cells_csv_path is not None else default_cells
    s_path = Path(split_csv_path) if split_csv_path is not None else default_splits
    morf_dir = base_dir / "data" / "cric_morfometry"

    if not c_path.exists():
        raise FileNotFoundError(f"Arquivo CSV do CRIC não encontrado: {c_path}")

    fold_by_slide: Dict[str, int] = {}
    slide_gt_by_id: Dict[str, str] = {}
    if s_path.exists():
        with open(s_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sid = row["slide_id"].strip()
                fold_by_slide[sid] = int(row["fold_id"])
                slide_gt_by_id[sid] = row["cric_gt_max_class"].strip()

    json_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    features_list: List[List[float]] = []
    targets_list: List[int] = []
    engine_s2_targets: List[int] = []
    slide_ids_per_cell: List[str] = []
    folds_per_cell: List[int] = []

    cells_grouped_by_slide: Dict[str, List[List[float]]] = {}
    max_class_by_slide: Dict[str, int] = {}

    with open(c_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["slide_id"].strip()
            iid = row["instance_id"].strip()
            an = float(row["area_nuclear"])
            ac = float(row["area_cell"]) if row.get("area_cell") not in (None, "") else 0.0
            ratio_area = float(row["ratio_area_normalized"])
            nc = float(row["nc_ratio"]) if row.get("nc_ratio") not in (None, "") else 0.0
            ratio_od = float(row["ratio_od_normalized"])
            sol = float(row["solidity"])
            ic = float(row["irregularity_contour"])
            halo = 1.0 if str(row["has_perinuclear_halo"]).strip().lower() == "true" else 0.0
            nn_cnt = int(float(row["num_nuclei"]))

            implied_a_ref = (an / ratio_area) if ratio_area > 1e-6 else 750.0
            rel_cell_area = (ac / implied_a_ref) if (ac > 0 and implied_a_ref > 0) else 10.0
            is_orphan = 1.0 if ac <= 0.0 else 0.0

            circ = min(1.0, max(0.3, sol))
            ar = 1.2
            ic_cell = 0.05
            ratio_ent = 1.0
            obsc_pct = 0.0
            diath = 0.0

            if enrich_from_jsons and morf_dir.exists():
                if sid not in json_cache:
                    jp = morf_dir / f"{sid}.json"
                    if jp.exists():
                        raw_j = json.loads(jp.read_text(encoding="utf-8"))
                        json_cache[sid] = {
                            "meta": raw_j,
                            "cells": {c["instance_id"]: c for c in raw_j.get("cells", [])},
                        }
                    else:
                        json_cache[sid] = None
                cached = json_cache[sid]
                if cached and iid in cached["cells"]:
                    cj = cached["cells"][iid]
                    mj = cached["meta"]
                    if cj.get("circularity") is not None:
                        circ = float(cj["circularity"])
                    if cj.get("aspect_ratio") is not None:
                        ar = float(cj["aspect_ratio"])
                    if cj.get("irregularity_contour_cell") is not None:
                        ic_cell = float(cj["irregularity_contour_cell"])
                    elif cj.get("solidity_cell") is not None:
                        ic_cell = max(0.0, 1.0 - float(cj["solidity_cell"]))
                    if cj.get("ratio_entropy_normalized") is not None:
                        ratio_ent = float(cj["ratio_entropy_normalized"])
                    obsc_pct = float(mj.get("obscuration_percentage") or 0.0)
                    diath = 1.0 if mj.get("has_tumor_diathesis") else 0.0

            feat_vec = [
                ratio_area,
                nc,
                ratio_od,
                ic,
                circ,
                ar,
                ic_cell,
                rel_cell_area,
                ratio_ent,
                halo,
                1.0 if nn_cnt > 1 else 0.0,
                0.0,
                0.0,
                0.0,
                is_orphan,
                obsc_pct,
                diath,
                0.0,
                0.0,
            ]

            gt_idx = encode_bethesda_class_index(row["cric_canonical_class"])
            s2_idx = encode_bethesda_class_index(row["engine_stage2_cell_class"])

            features_list.append(feat_vec)
            targets_list.append(gt_idx)
            engine_s2_targets.append(s2_idx)
            slide_ids_per_cell.append(sid)
            folds_per_cell.append(fold_by_slide.get(sid, 0))

            cells_grouped_by_slide.setdefault(sid, []).append(feat_vec)
            max_class_by_slide[sid] = max(max_class_by_slide.get(sid, 0), gt_idx)

    ordered_slide_ids = sorted(cells_grouped_by_slide.keys())
    slide_tensors = [
        torch.tensor(cells_grouped_by_slide[sid], dtype=torch.float32) for sid in ordered_slide_ids
    ]
    slide_targets = [
        encode_bethesda_class_index(slide_gt_by_id[sid])
        if sid in slide_gt_by_id
        else max_class_by_slide[sid]
        for sid in ordered_slide_ids
    ]
    slide_folds = [fold_by_slide.get(sid, 0) for sid in ordered_slide_ids]

    return {
        "cell_features": torch.tensor(features_list, dtype=torch.float32),
        "cell_targets": torch.tensor(targets_list, dtype=torch.long),
        "engine_stage2_targets": torch.tensor(engine_s2_targets, dtype=torch.long),
        "cell_slide_ids": slide_ids_per_cell,
        "cell_folds": torch.tensor(folds_per_cell, dtype=torch.long),
        "slide_ids": ordered_slide_ids,
        "slide_tensors": slide_tensors,
        "slide_targets": torch.tensor(slide_targets, dtype=torch.long),
        "slide_folds": torch.tensor(slide_folds, dtype=torch.long),
    }
