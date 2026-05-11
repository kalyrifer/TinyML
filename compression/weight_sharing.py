"""Weight sharing через k-means кластеризацию (Han et al., Deep Compression).

Каждый weight tensor выбранного слоя кодируется N кластерами:
* центры кластеров (N float32 чисел) — таблица значений;
* индекс ближайшего центра для каждого элемента — целое от 0 до N−1.

Если N = 16, индекс умещается в 4 бита; для линейного слоя
с N_w параметрами это даёт ≈ 8× компрессии относительно FP32
(плюс константная таблица в N float32).

Эта реализация *симулирует* weight sharing: мы заменяем веса на
ближайшие центроиды (значит, инференс проходит через обычный
``nn.Linear`` / ``nn.Conv1d`` — ничего не ломаем), а отдельно
считаем эффективный размер модели.

В реальном tinyML-runtime после weight-sharing нужно бы экспортировать
индексы + таблицу в формат типа TFLite-Quantized или GGUF; здесь мы
только демонстрируем сам метод и его влияние на качество.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans


@dataclass
class WeightSharingResult:
    """Подробная информация о результате weight-sharing для одного слоя."""

    layer_name: str
    n_weights: int
    n_clusters: int
    bits_per_weight: float    # log2(n_clusters) — индексное представление
    fp32_bytes: int           # исходный размер
    indexed_bytes: int        # ceil(bits_per_weight) * n_weights / 8 + n_clusters * 4

    def compression_ratio(self) -> float:
        return self.fp32_bytes / max(self.indexed_bytes, 1)


def _cluster_tensor(weight: torch.Tensor, n_clusters: int, *, seed: int = 0) -> torch.Tensor:
    """Возвращает тензор той же формы, где каждый элемент заменён ближайшим
    центроидом k-means.

    Малые тензоры (≤ ``n_clusters`` уникальных значений) возвращаются как есть.
    """

    flat = weight.detach().cpu().numpy().reshape(-1, 1)
    n = flat.shape[0]
    k = min(n_clusters, max(2, n))
    if n <= k:
        return weight.detach().clone()
    # инициализация по линейной сетке min..max — сходится за 1-2 итерации
    lo, hi = float(flat.min()), float(flat.max())
    init = np.linspace(lo, hi, k).reshape(-1, 1)
    km = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed)
    km.fit(flat)
    centers = km.cluster_centers_.flatten()
    labels = km.labels_
    new_w = centers[labels].reshape(weight.shape)
    return torch.tensor(new_w, dtype=weight.dtype)


def apply_weight_sharing(
    model: nn.Module,
    *,
    n_clusters: int = 16,
    layer_types: tuple[type, ...] = (nn.Linear, nn.Conv1d),
    seed: int = 0,
) -> tuple[nn.Module, list[WeightSharingResult]]:
    """Применяет weight sharing к выбранным слоям.

    Возвращает модифицированную копию модели и список
    :class:`WeightSharingResult` по каждому слою.
    """

    model = copy.deepcopy(model).eval()
    results: list[WeightSharingResult] = []

    for name, module in model.named_modules():
        if not isinstance(module, layer_types) or not hasattr(module, "weight"):
            continue
        w = module.weight
        n = w.numel()
        new_w = _cluster_tensor(w, n_clusters, seed=seed)
        with torch.no_grad():
            module.weight.copy_(new_w)

        bits = math.log2(n_clusters)
        indexed_bytes = int(math.ceil(bits * n / 8)) + n_clusters * 4
        results.append(WeightSharingResult(
            layer_name=name,
            n_weights=n,
            n_clusters=n_clusters,
            bits_per_weight=bits,
            fp32_bytes=n * 4,
            indexed_bytes=indexed_bytes,
        ))

    return model, results


def total_compression_size(results: list[WeightSharingResult]) -> dict[str, int]:
    """Сколько байт вместо обычных FP32 нужно для всех weight-shared слоёв."""

    fp32 = sum(r.fp32_bytes for r in results)
    indexed = sum(r.indexed_bytes for r in results)
    return {"fp32_bytes": fp32, "indexed_bytes": indexed}


__all__ = [
    "WeightSharingResult",
    "apply_weight_sharing",
    "total_compression_size",
]
