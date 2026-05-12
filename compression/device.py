"""Утилиты выбора и работы с torch-устройством (CPU / CUDA / MPS).

Один центральный «детектор», на который опираются все остальные модули
:mod:`compression`.  Идея простая:

* По умолчанию (``prefer="auto"``) — берём CUDA, если она доступна;
  иначе пробуем MPS (Apple Silicon); иначе CPU.
* Можно явно передать ``prefer="cpu"`` или ``prefer="cuda"`` —
  пригождается, когда мы хотим *принудительно* что-то посчитать
  на CPU (например, INT8-квантование через FBGEMM/QNNPACK
  работает только на CPU).
* :func:`describe_device` возвращает удобную строку для печати
  в notebook'ах («CUDA: NVIDIA GeForce RTX 4070 (8 GB)»).
"""

from __future__ import annotations

import torch


def pick_device(prefer: str = "auto") -> torch.device:
    """Выбирает оптимальное torch-устройство.

    Параметры
    ---------
    prefer:
        ``"auto"`` (по умолчанию) — CUDA → MPS → CPU.
        ``"cuda"`` — явный CUDA, если он доступен, иначе CPU.
        ``"mps"`` — явный Apple Silicon, иначе CPU.
        ``"cpu"`` — всегда CPU (нужно для INT8-квантования).
    """

    prefer = (prefer or "auto").lower()
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if prefer == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device | str | None = None) -> str:
    """Удобная строка для печати в notebook'ах.

    Примеры:
      * "CPU"
      * "CUDA: NVIDIA GeForce RTX 4070 (8.0 GB)"
      * "MPS: Apple Silicon"
    """

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        try:
            total = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
            return f"CUDA: {name} ({total:.1f} GB)"
        except Exception:
            return f"CUDA: {name}"
    if device.type == "mps":
        return "MPS: Apple Silicon"
    return "CPU"


def xgb_device_kwargs(device: torch.device | str | None = None) -> dict:
    """Возвращает kwargs для `XGBRegressor`, чтобы он использовал GPU,
    если выбранное torch-устройство — CUDA.

    XGBoost ≥ 2.0 поддерживает GPU через параметр ``device='cuda'``
    (вместо устаревших ``tree_method='gpu_hist'``).  Если CUDA нет —
    возвращает пустой dict, чтобы XGBoost остался на CPU.
    """

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        # XGBoost принимает строку 'cuda' или 'cuda:N'.
        return {"device": f"cuda:{idx}"}
    return {}


__all__ = ["pick_device", "describe_device", "xgb_device_kwargs"]
