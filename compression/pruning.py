"""Magnitude-based pruning seq-моделей.

В этом модуле:
* :func:`apply_global_magnitude_pruning` — глобальное (по всем
  выбранным слоям сразу) обнуление весов с наименьшей абсолютной
  величиной.  Это предпочтительный вариант, потому что он
  сравнивает относительный «вклад» весов между слоями и не
  обрезает один маленький слой непропорционально сильно.
* :func:`apply_layerwise_magnitude_pruning` — порайонное pruning
  (для случаев, когда хочется одинаковую sparsity в каждом слое).
* :func:`measure_sparsity` — сколько весов реально занулено.
* :func:`make_pruning_permanent` — удаляет ``weight_orig`` /
  ``weight_mask`` и оставляет уже прореженные веса в state_dict;
  без этого ``torch.save`` сохранил бы и оригинал, и маску, что
  увеличило бы размер файла.
* :func:`compressed_size_bytes` — сколько занимали бы веса, если бы
  их хранили в sparse-формате (CSR/COO) после pruning, чтобы
  получить честную оценку размера.
* :func:`finetune_pruned_model` — короткое до-обучение, которое
  «лечит» падение качества после агрессивного pruning.  Без
  fine-tuning > 30 % sparsity обычно сильно ломает регрессию;
  с ним можно дойти до 70-80 %.

Pruning — это сжатие *в потенциале*: чтобы реально получить ускорение,
нужны разрежённые ядра (sparse matmul) или экспорт в формат,
поддерживающий sparse weights (например, TFLite custom kernels или
ONNX-runtime с sparseml-плагинами).  В рамках tinyML мы фиксируем
sparsity и теоретический размер, фактическая выгода зависит от
выбранного runtime.
"""

from __future__ import annotations

import copy
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune

from .utils import masked_mse


def _collect_layers(
    model: nn.Module,
    layer_types: tuple[type, ...],
) -> list[tuple[nn.Module, str]]:
    """Возвращает список ``(module, parameter_name)`` для pruning."""

    targets: list[tuple[nn.Module, str]] = []
    for module in model.modules():
        if isinstance(module, layer_types):
            for pname in ("weight",):
                if hasattr(module, pname):
                    targets.append((module, pname))
    return targets


def apply_global_magnitude_pruning(
    model: nn.Module,
    *,
    amount: float,
    layer_types: tuple[type, ...] = (nn.Linear, nn.Conv1d),
    permanent: bool = True,
) -> nn.Module:
    """Глобальное magnitude-pruning: ``amount`` ∈ (0, 1) — доля занулённых весов.

    Возвращает копию модели; оригинал не трогается.
    """

    if not 0.0 < amount < 1.0:
        raise ValueError("`amount` must be in (0, 1)")

    model = copy.deepcopy(model)
    parameters_to_prune = _collect_layers(model, layer_types)
    if not parameters_to_prune:
        raise ValueError("no prunable parameters found")

    torch_prune.global_unstructured(
        parameters_to_prune,
        pruning_method=torch_prune.L1Unstructured,
        amount=amount,
    )
    if permanent:
        for module, pname in parameters_to_prune:
            torch_prune.remove(module, pname)
    return model


def apply_layerwise_magnitude_pruning(
    model: nn.Module,
    *,
    amount: float,
    layer_types: tuple[type, ...] = (nn.Linear, nn.Conv1d),
    permanent: bool = True,
) -> nn.Module:
    """Послойный magnitude-pruning."""

    if not 0.0 < amount < 1.0:
        raise ValueError("`amount` must be in (0, 1)")

    model = copy.deepcopy(model)
    targets = _collect_layers(model, layer_types)
    if not targets:
        raise ValueError("no prunable parameters found")
    for module, pname in targets:
        torch_prune.l1_unstructured(module, name=pname, amount=amount)
        if permanent:
            torch_prune.remove(module, pname)
    return model


def measure_sparsity(
    model: nn.Module,
    *,
    layer_types: tuple[type, ...] = (nn.Linear, nn.Conv1d),
) -> dict[str, float]:
    """Сколько весов в targeted-слоях занулено.

    Возвращает: ``{"total": float, "<layer-name>": float, ...}``.
    """

    out: dict[str, float] = {}
    total_zero = 0
    total = 0
    for name, module in model.named_modules():
        if isinstance(module, layer_types) and hasattr(module, "weight"):
            w = module.weight
            zero = int((w == 0).sum())
            n = int(w.numel())
            total_zero += zero
            total += n
            out[name] = zero / max(n, 1)
    out["total"] = total_zero / max(total, 1)
    return out


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """Удаляет временные `weight_orig` / `weight_mask` буферы из модели.

    Бывает полезно, если pruning применяли с `permanent=False` —
    эта функция «фиксирует» нули в `weight` и убирает маски.
    """

    for module in model.modules():
        for name in list(module._forward_pre_hooks.keys()):  # type: ignore[attr-defined]
            try:
                torch_prune.remove(module, "weight")
            except ValueError:
                # параметр уже не зашит pruning-hook'ом
                pass
            break
    return model


def compressed_size_bytes(model: nn.Module) -> dict[str, int]:
    """Оценка размера модели после pruning при разных схемах хранения.

    * ``dense_fp32`` — исходный размер (numel * 4) — нули хранятся.
    * ``sparse_csr_fp32`` — оценка sparse-CSR: ненулевые float32 +
      8-байтные индексы (col + ptr).  Реалистичная оценка для weight
      tensors, у которых sparsity ≥ 50 %.
    * ``dense_int8`` — то же, что ``dense_fp32 / 4``, но без учёта sparsity:
      pruning + int8 → 4× от sparse_csr можно получить дополнительно.
    """

    dense_fp32 = 0
    sparse_csr_fp32 = 0
    dense_int8 = 0

    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)) and hasattr(module, "weight"):
            w = module.weight
            n = w.numel()
            nz = int((w != 0).sum())
            dense_fp32 += n * 4
            dense_int8 += n
            # CSR-оценка: nz * 4 (float32) + nz * 4 (col idx) + (nrows + 1) * 4 (row ptr)
            nrows = w.shape[0]
            sparse_csr_fp32 += nz * 4 + nz * 4 + (nrows + 1) * 4
        else:
            # Биасы и BN — храним dense, всё равно мало
            for p in module.parameters(recurse=False):
                n = p.numel()
                dense_fp32 += n * 4
                dense_int8 += n * 4
                sparse_csr_fp32 += n * 4

    return {
        "dense_fp32_bytes": dense_fp32,
        "sparse_csr_fp32_bytes": sparse_csr_fp32,
        "dense_int8_bytes": dense_int8,
    }


def finetune_pruned_model(
    model: nn.Module,
    *,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    mask_train: torch.Tensor,
    x_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    mask_val: torch.Tensor | None = None,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    pruned_layers: tuple[type, ...] = (nn.Linear, nn.Conv1d),
    log_every: int = 10,
    device: torch.device | str | None = None,
) -> dict[str, list[float]]:
    """Дообучает прореженную модель, **держа маски нулей**.

    Идея: после ``torch_prune.remove`` маска уже «вшита» в веса
    (нули вместо обрезанных весов).  При обучении градиент будет
    их разморозить, поэтому мы зануляем градиенты на тех же
    позициях после каждого backward — это эквивалентно ручному
    sparse-обучению.

    Если ``device`` указан (или удалось определить по параметрам модели),
    модель и тензоры переносятся на это устройство (``cuda``/`cpu`).
    """

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    if not isinstance(device, torch.device):
        device = torch.device(device)
    model = model.to(device)
    x_train = x_train.to(device); y_train = y_train.to(device); mask_train = mask_train.to(device)
    if x_val is not None:
        x_val = x_val.to(device); y_val = y_val.to(device); mask_val = mask_val.to(device)

    targets = _collect_layers(model, pruned_layers)
    masks = {id(module.weight): (module.weight != 0).float() for module, _ in targets}

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = masked_mse(model(x_train), y_train, mask_train)
        loss.backward()
        # Замораживаем нули: умножаем gradient на маску.
        for module, _ in targets:
            if module.weight.grad is not None:
                module.weight.grad.mul_(masks[id(module.weight)])
        opt.step()
        # На всякий случай — проверим, что нули остались нулями (Adam с WD
        # может сдвинуть их через `weight_decay`, поэтому домножаем).
        with torch.no_grad():
            for module, _ in targets:
                module.weight.mul_(masks[id(module.weight)])

        history["train"].append(float(loss.item()))
        if x_val is not None:
            model.eval()
            with torch.no_grad():
                val_loss = float(masked_mse(model(x_val), y_val, mask_val).item())
            history["val"].append(val_loss)

        if log_every and (epoch == 1 or epoch == epochs or epoch % log_every == 0):
            tail = ""
            if history["val"]:
                tail = f" | val {history['val'][-1]:.4f}"
            print(f"finetune ep {epoch:3d} | train {loss.item():.4f}{tail}")

    return history


__all__ = [
    "apply_global_magnitude_pruning",
    "apply_layerwise_magnitude_pruning",
    "measure_sparsity",
    "make_pruning_permanent",
    "compressed_size_bytes",
    "finetune_pruned_model",
]
