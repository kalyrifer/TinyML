"""Knowledge distillation для seq-моделей.

Стандартный distillation (Hinton 2015) сделан под классификацию:
softmax-логиты учителя → soft targets для ученика.  У нас задача —
регрессия (ΔT), поэтому используем «регрессионный» distillation:

* Loss = α · MSE(student, true_y) + (1−α) · MSE(student, teacher_y),
  с маскированием по ``mask`` (только реальные таймстепы).

Студент выбирается с заведомо меньшим количеством параметров (узкие
каналы / меньше блоков).  Тренируется на тех же train-окнах, что и
учитель, на тех же стандартизованных признаках.

Этот модуль реализует *обучающий цикл* — потому что без обучения
distillation не имеет смысла; функции возвращают модель и историю
лосса.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .utils import CompactTCN, masked_mse


@dataclass
class DistillationConfig:
    """Гиперпараметры distillation-обучения.

    ``device``: ``"auto"`` (по умолчанию) — CUDA, если доступна, иначе CPU;
    можно явно передать ``"cpu"`` или ``"cuda"``.
    """

    alpha: float = 0.5            # вес true-loss vs teacher-loss
    epochs: int = 60
    lr: float = 5e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    log_every: int = 10
    seed: int = 0
    device: str = "auto"


@dataclass
class DistillationHistory:
    """История лосса по эпохам — удобно для построения графика."""

    train_total: list[float] = field(default_factory=list)
    train_true: list[float] = field(default_factory=list)
    train_distill: list[float] = field(default_factory=list)


def build_compact_student(
    n_features: int,
    *,
    channels: int = 12,
    dilations: tuple[int, ...] = (1, 2, 4),
    dropout: float = 0.05,
) -> CompactTCN:
    """Маленький TCN-ученик: ≈ 3-4 раза меньше учителя по параметрам."""

    return CompactTCN(
        n_features=n_features,
        channels=channels,
        kernel=3,
        dilations=dilations,
        dropout=dropout,
    )


def train_with_distillation(
    student: nn.Module,
    teacher: nn.Module,
    *,
    x_train: torch.Tensor,        # (N, T, F) нормированные
    y_train: torch.Tensor,        # (N, T) — нормированный ΔT (taргет)
    mask_train: torch.Tensor,     # (N, T)
    config: DistillationConfig | None = None,
    progress: Callable[[int, dict], None] | None = None,
) -> DistillationHistory:
    """Обучает `student` методом knowledge distillation.

    Параметры
    ---------
    student, teacher: оба должны принимать вход (B, T, F) и возвращать
        тензор (B, T, 1).  Учитель уже обучен и заморожен.
    x_train / y_train / mask_train: тензоры train-окон в нормированном
        пространстве (тех же масштабов, что использовал учитель).
    config: гиперпараметры; если None — используются дефолты.
    progress: опциональный колбек ``(epoch, metrics_dict) → None``.
    """

    if config is None:
        config = DistillationConfig()

    torch.manual_seed(config.seed)
    if config.device == "auto":
        from .device import pick_device
        device = pick_device()
    else:
        device = torch.device(config.device)

    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = student.to(device).train()

    optim = torch.optim.AdamW(
        student.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    ds = TensorDataset(x_train, y_train, mask_train)
    dl = DataLoader(ds, batch_size=config.batch_size, shuffle=True, drop_last=False)
    history = DistillationHistory()

    for epoch in range(config.epochs):
        epoch_total = epoch_true = epoch_dist = 0.0
        n_steps = 0
        for xb, yb, mb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)
            with torch.no_grad():
                t_pred = teacher(xb).squeeze(-1)
            s_pred = student(xb)

            l_true = masked_mse(s_pred, yb, mb)
            l_dist = masked_mse(s_pred, t_pred, mb)
            loss = config.alpha * l_true + (1.0 - config.alpha) * l_dist

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

            epoch_total += float(loss.detach())
            epoch_true += float(l_true.detach())
            epoch_dist += float(l_dist.detach())
            n_steps += 1

        epoch_total /= max(n_steps, 1)
        epoch_true /= max(n_steps, 1)
        epoch_dist /= max(n_steps, 1)

        history.train_total.append(epoch_total)
        history.train_true.append(epoch_true)
        history.train_distill.append(epoch_dist)

        if progress is not None and (epoch % config.log_every == 0 or epoch == config.epochs - 1):
            progress(epoch, {
                "total": epoch_total,
                "true": epoch_true,
                "distill": epoch_dist,
            })

    return history


__all__ = [
    "DistillationConfig",
    "DistillationHistory",
    "build_compact_student",
    "train_with_distillation",
]
