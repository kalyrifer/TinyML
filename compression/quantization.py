"""Пост-тренировочное квантование seq-моделей.

В состав входят:
* :func:`apply_dynamic_quantization` — динамическое INT8 квантование
  линейных слоёв (Linear / Conv1d) — простейший вариант, который
  реально экономит память и ускоряет инференс CPU без калибровки;
* :func:`apply_static_quantization` — статическое INT8 квантование
  (нужна калибровочная выборка).  В нашем сетапе у моделей много
  каузальных свёрток с padding и BN, поэтому базовый flow `prepare → calibrate
  → convert` приходится оборачивать в обвязку (см. реализацию).

Замечания.
^^^^^^^^^^^

PyTorch quantization для Conv1d на CPU поддерживается через FBGEMM/qnnpack.
Для нашего масштаба моделей (≈26k параметров) основной выигрыш от
квантования — **не скорость, а размер**: 32-битные float-веса заменяются
на 8-битные, что даёт ≈4× уменьшение размера на диске.

Если ваш target — действительно микроконтроллер, то уже после получения
квантованной модели разумно экспортировать её в TFLite или ONNX-runtime —
здесь мы только демонстрируем сам процесс PTQ и считаем, на сколько падает
качество.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.ao.quantization import quantize_dynamic


def apply_dynamic_quantization(
    model: nn.Module,
    *,
    layer_types: tuple[type, ...] = (nn.Linear, nn.Conv1d),
) -> nn.Module:
    """Динамическое INT8 квантование (без калибровки).

    Хорошо подходит для моделей с большим вкладом Linear-слоёв
    (Transformer, head, GRU).  Для чисто-свёрточных архитектур
    (`CompactTCN`) даёт меньшее ускорение, но всё равно уменьшает
    размер state_dict.
    """

    model = copy.deepcopy(model).eval()
    qmodel = quantize_dynamic(model, set(layer_types), dtype=torch.qint8)
    return qmodel


# --- симуляция статического квантования ---------------------------------

def _quantize_per_tensor(t: torch.Tensor) -> torch.Tensor:
    """Симметричное INT8-квантование одного тензора.

    Возвращает тензор того же dtype (float32), но со значениями,
    округлёнными до уровня 256 шагов от ``-max`` до ``+max``.  Это
    *симуляция* — в памяти модель остаётся float32, но точность весов
    эквивалентна INT8.  Удобно для замера качества PTQ без головной
    боли с FBGEMM/qnnpack.
    """

    max_abs = t.detach().abs().max()
    if max_abs.item() < 1e-12:
        return t.detach().clone()
    scale = max_abs / 127.0
    q = torch.round(t.detach() / scale).clamp(-127, 127)
    return (q * scale).to(t.dtype)


def apply_static_quantization_simulated(
    model: nn.Module,
    *,
    layer_types: tuple[type, ...] = (nn.Linear, nn.Conv1d),
) -> nn.Module:
    """Симулированное статическое INT8 квантование (только веса).

    Для каждого targeted-слоя округляет ``weight`` до 256-шаговой сетки
    (симметрично, per-tensor).  Биас оставляем в float32 (это стандарт
    в TFLite/ONNX-runtime).

    Эта функция возвращает обычный ``nn.Module`` — никакого нового
    backend не нужно, поэтому сравнивать инференс честно с FP32-моделью
    можно по точности.  Отдельно через
    :func:`apply_dynamic_quantization` можно получить «настоящий»
    INT8-инференс через ``torch.ao.quantization``.
    """

    qmodel = copy.deepcopy(model).eval()
    for module in qmodel.modules():
        if isinstance(module, layer_types) and hasattr(module, "weight"):
            with torch.no_grad():
                module.weight.copy_(_quantize_per_tensor(module.weight))
    return qmodel


def quantization_size_breakdown(
    model: nn.Module,
    *,
    int_layers: tuple[type, ...] = (nn.Linear, nn.Conv1d),
) -> dict[str, int]:
    """Сколько байт займёт state_dict, если веса targeted-слоёв перевести
    в INT8 (а биасы оставить FP32).  Возвращает оценочные размеры в байтах.
    """

    fp32_total = 0
    int8_total = 0
    for module in model.modules():
        if not list(module.children()):  # leaf
            for name, t in module.named_parameters(recurse=False):
                n = t.numel()
                fp32_total += n * 4
                if isinstance(module, int_layers) and name == "weight":
                    int8_total += n
                else:
                    int8_total += n * 4
    return {"fp32_bytes": fp32_total, "quantized_bytes": int8_total}


__all__ = [
    "apply_dynamic_quantization",
    "apply_static_quantization_simulated",
    "quantization_size_breakdown",
]
