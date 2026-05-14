"""Low-rank factorization (SVD) для сжатия весовых матриц нейросетей.

Идея: каждую матрицу весов ``W ∈ ℝ^{a × b}`` раскладываем сингулярным
разложением и оставляем только ``r`` главных компонент::

    W ≈ U[:, :r] · diag(σ₁…σᵣ) · V[:r, :]

Хранить нужно только ``U' = U[:, :r] · diag(σ)^{1/2}`` (a × r) и
``V' = diag(σ)^{1/2} · V[:r, :]`` (r × b).  Эквивалентное число
параметров: ``r·(a + b)`` вместо ``a·b``.

Для ``nn.Conv1d(in_ch, out_ch, kernel_size=K)`` матрица весов имеет
форму ``(out_ch, in_ch * K)`` — мы разворачиваем ядро в 2D, делаем SVD,
а потом складываем обратно в два слоя Conv1d (kernel=K→1×K и 1×1).

API модуля:
  * :func:`apply_low_rank_factorization` — in-place заменяет ``Linear``
    и ``Conv1d`` на low-rank аппроксимации, параметризованные рангом ``r``.
  * :func:`low_rank_size_bytes` — оценка размера сжатой модели.
  * :func:`finetune_low_rank` — fine-tuning после SVD-truncation.
"""

from __future__ import annotations

import copy
import io
from collections import OrderedDict
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


# =====================================================================
# SVD-факторизация для Linear / Conv1d
# =====================================================================

class _LowRankLinear(nn.Module):
    """Замена ``nn.Linear(in, out)`` на ``Linear(in, r) → Linear(r, out)`` (без биаса в первом)."""

    def __init__(self, U: torch.Tensor, V: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        # U: (out, r),  V: (r, in)
        r = U.shape[1]
        in_f = V.shape[1]
        out_f = U.shape[0]
        self.fc1 = nn.Linear(in_f, r, bias=False)
        self.fc2 = nn.Linear(r, out_f, bias=bias is not None)
        self.fc1.weight = nn.Parameter(V)
        self.fc2.weight = nn.Parameter(U)
        if bias is not None:
            self.fc2.bias = nn.Parameter(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


class _LowRankConv1d(nn.Module):
    """Замена ``Conv1d(in_ch, out_ch, K)`` двумя Conv1d:
    ``Conv1d(in_ch, r, K)`` → ``Conv1d(r, out_ch, 1)``."""

    def __init__(
        self,
        U: torch.Tensor,
        V: torch.Tensor,
        bias: torch.Tensor | None,
        kernel_size: int,
        dilation: int,
        padding: int,
    ):
        super().__init__()
        r = U.shape[1]
        in_ch = V.shape[1] // kernel_size
        out_ch = U.shape[0]
        self.conv1 = nn.Conv1d(in_ch, r, kernel_size=kernel_size,
                               dilation=dilation, padding=padding, bias=False)
        self.conv2 = nn.Conv1d(r, out_ch, kernel_size=1, bias=bias is not None)
        # V: (r, in_ch*K) → (r, in_ch, K)
        self.conv1.weight = nn.Parameter(V.view(r, in_ch, kernel_size))
        # U: (out_ch, r) → (out_ch, r, 1)
        self.conv2.weight = nn.Parameter(U.unsqueeze(-1))
        if bias is not None:
            self.conv2.bias = nn.Parameter(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


def _compute_rank(weight: torch.Tensor, *, energy: float = 0.95) -> int:
    """Определяет оптимальный ранг по порогу объяснённой дисперсии (энергии).

    Ранг r выбирается так, чтобы ``sum(σ[:r]²) / sum(σ²) ≥ energy``,
    но не меньше 1.
    """
    W = weight.detach().float()
    if W.ndim > 2:
        W = W.view(W.shape[0], -1)
    S = torch.linalg.svdvals(W)
    cum_energy = torch.cumsum(S ** 2, dim=0) / (S ** 2).sum()
    r = int((cum_energy >= energy).nonzero(as_tuple=False)[0].item()) + 1 if (cum_energy >= energy).any() else S.numel()
    return max(1, r)


def _truncated_svd(W: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Возвращает U (a, r) и V (r, b) — truncated SVD."""
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    sqrt_s = S[:r].sqrt()
    U_r = U[:, :r] * sqrt_s.unsqueeze(0)
    V_r = Vh[:r] * sqrt_s.unsqueeze(1)
    return U_r.to(W.dtype), V_r.to(W.dtype)


# =====================================================================
# Основной API
# =====================================================================

def apply_low_rank_factorization(
    model: nn.Module,
    *,
    energy: float = 0.95,
    min_size: int = 64,
    _parent_name: str = "",
) -> nn.Module:
    """Рекурсивно заменяет ``nn.Linear`` и ``nn.Conv1d`` слои на low-rank
    аналоги (SVD truncation по порогу энергии).

    Параметры
    ---------
    model
        PyTorch-модель.  **Модифицируется in-place** (но внутренние модули
        заменяются новыми — оригинальные не портятся).
    energy
        Доля объяснённой дисперсии: ``sum(σ[:r]²) / sum(σ²) ≥ energy``.
        Чем выше — тем меньше сжатие, но лучше качество.
    min_size
        Минимальное ``numel()`` матрицы весов, чтобы вообще пытаться
        факторизовать.  Мелкие слои (BN, bias, head с 1 нейроном) не
        имеет смысла трогать.

    Возвращает ту же модель.
    """

    model_copy = copy.deepcopy(model).cpu().eval()
    _replace_children(model_copy, energy=energy, min_size=min_size, parent_name="")
    return model_copy


def _replace_children(module: nn.Module, *, energy: float, min_size: int, parent_name: str) -> None:
    # MultiheadAttention и TransformerEncoderLayer используют «fast-path»
    # инференс, который читает атрибуты ``.weight`` напрямую (не через
    # ``forward``).  Наши `_LowRankLinear` это сломают, поэтому такие
    # модули и их потомков не трогаем.
    if isinstance(module, (nn.MultiheadAttention, nn.TransformerEncoderLayer,
                            nn.TransformerDecoderLayer, nn.TransformerEncoder,
                            nn.TransformerDecoder)):
        return
    for name, child in list(module.named_children()):
        full_name = f"{parent_name}.{name}" if parent_name else name
        if isinstance(child, (nn.MultiheadAttention, nn.TransformerEncoderLayer,
                              nn.TransformerDecoderLayer, nn.TransformerEncoder,
                              nn.TransformerDecoder)):
            continue
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_size:
            W = child.weight.detach()
            r = _compute_rank(W, energy=energy)
            if r < min(W.shape):
                U, V = _truncated_svd(W.view(W.shape[0], -1), r)
                new_mod = _LowRankLinear(U, V, child.bias.detach() if child.bias is not None else None)
                setattr(module, name, new_mod)
        elif isinstance(child, nn.Conv1d) and child.weight.numel() >= min_size:
            W = child.weight.detach()
            out_ch, in_ch, K = W.shape
            W_2d = W.view(out_ch, in_ch * K)
            r = _compute_rank(W_2d, energy=energy)
            if r < min(W_2d.shape):
                U, V = _truncated_svd(W_2d, r)
                new_mod = _LowRankConv1d(
                    U, V,
                    bias=child.bias.detach() if child.bias is not None else None,
                    kernel_size=K,
                    dilation=child.dilation[0],
                    padding=child.padding[0],
                )
                setattr(module, name, new_mod)
        elif isinstance(child, (nn.GRU, nn.LSTM, nn.RNN)):
            # Факторизуем внутренние weight_ih / weight_hh (они — обычные
            # Parameter-тензоры, не nn.Linear).  Мы заменяем их in-place
            # truncated-SVD-аппроксимацией (одной матрицей меньшего
            # эффективного ранга).
            with torch.no_grad():
                for pname, param in list(child.named_parameters(recurse=False)):
                    if pname.startswith(("weight_ih", "weight_hh")) and param.numel() >= min_size:
                        W = param.detach().float()
                        r = _compute_rank(W, energy=energy)
                        if r < min(W.shape):
                            U, V = _truncated_svd(W, r)
                            param.copy_((U @ V).to(param.dtype))
        else:
            _replace_children(child, energy=energy, min_size=min_size, parent_name=full_name)


def low_rank_size_bytes(model: nn.Module) -> int:
    """Реальный размер модели в байтах (через ``torch.save``)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


__all__ = [
    "apply_low_rank_factorization",
    "low_rank_size_bytes",
]
