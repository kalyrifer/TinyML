"""Общие утилиты для compression-экспериментов.

Здесь:
* `CompactTCN` / `CompactGRU` — те же архитектуры, что в ноутбуках 4.2,
  переопределённые модулем (нужны для дистилляции и pruning, чтобы
  можно было создавать компактных «студентов»);
* `count_parameters` — сумма обучаемых параметров;
* `measure_state_dict_size` / `measure_storage_bytes` — реальный размер
  ``state_dict`` в байтах (через сериализацию ``torch.save``);
* `evaluate_seq_model` — RMSE / MAE / R² на val или test, выраженных
  в исходных °C;
* `benchmark_inference` — время одного forward по test-батчу;
* :func:`prepare_seq_dataset` / :func:`train_or_load_teacher` —
  сборка ссылочного train / val / test и обучение / кэширование
  «учителя» (CompactTCN), который используется во всех compression-ноутбуках.

Все utility-функции рассчитаны на ``torch`` CPU-инференс — это
правильный таргет для tinyML-сетапа: квантованные / sparsified модели
ускоряются именно на CPU.
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from models.data_loader import (
    DEFAULT_TEST_EXPERIMENTS,
    DEFAULT_VAL_EXPERIMENTS,
    HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
    add_initial_temperature,
    discover_experiments,
    fit_t_inf_lookup,
    load_dataset,
    split_by_experiment_3way,
)
from models.seq_data import (
    FeatureScaler,
    SequenceBatch,
    build_sequences,
    flatten_predictions,
)


# --- архитектуры --------------------------------------------------------

class CausalConv1d(nn.Module):
    """Каузальный 1-D Conv (без утечки в будущее) — как в `4_2_cnn.ipynb`."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


def _build_norm(channels: int, norm: str) -> nn.Module:
    """Слой нормализации для Conv1d-feature-карт ``(B, C, T)``.

    * ``"batch"`` — `nn.BatchNorm1d` (как в оригинальной модели 4.2).
    * ``"layer"`` — `nn.GroupNorm(num_groups=1, channels)`, что для
      Conv1d эквивалентно LayerNorm по каналам и времени *для каждого
      сэмпла*.  На нашей задаче train-батч = 27 секвенций (одна
      эпоха = один батч), поэтому статистики BatchNorm считаются по
      *всем* train-точкам сразу и при инференсе на val/test модель
      получает плохо откалиброванные running stats.  GroupNorm/LayerNorm
      этого недостатка лишены — нормализация считается per-sample.
    """

    if norm == "batch":
        return nn.BatchNorm1d(channels)
    if norm == "layer":
        return nn.GroupNorm(num_groups=1, num_channels=channels)
    raise ValueError(f"unknown norm {norm!r}; ожидается 'batch' или 'layer'")


class TCNBlock(nn.Module):
    """Residual TCN блок (две каузальные свёртки + norm + ReLU + Dropout).

    ``norm``: ``"batch"`` (оригинал) или ``"layer"`` (стабильнее на
    нашем «один train-батч на эпоху» режиме).
    """

    def __init__(self, channels: int, kernel: int, dilation: int,
                 dropout: float, norm: str = "batch"):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel, dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.norm1 = _build_norm(channels, norm)
        self.norm2 = _build_norm(channels, norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h


class CompactTCN(nn.Module):
    """Та же архитектура, что в `notebooks/4_2_cnn.ipynb`.

    Параметры по умолчанию повторяют CNN/TCN из раздела 4.2; через
    ``norm`` и ``dilations`` можно подключить более устойчивые варианты
    (GroupNorm/LayerNorm + расширенные dilations 1·2·4·8·16, см.
    `build_baseline_tcn` и `CNNHandler`).
    """

    def __init__(
        self,
        n_features: int,
        channels: int = 32,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.1,
        norm: str = "batch",
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.channels = channels
        self.dilations = tuple(dilations)
        self.kernel = kernel
        self.dropout = dropout
        self.norm = norm

        self.input_proj = nn.Conv1d(n_features, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TCNBlock(channels, kernel, d, dropout, norm=norm) for d in dilations]
        )
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) → (B, F, T)
        x = x.transpose(1, 2)
        h = self.input_proj(x)
        for b in self.blocks:
            h = b(h)
        out = self.head(h)
        return out.transpose(1, 2)  # (B, T, 1)


def build_baseline_tcn(n_features: int) -> CompactTCN:
    """Базовая конфигурация (та же, что в `4_2_cnn.ipynb`)."""

    return CompactTCN(n_features=n_features, channels=32, kernel=3,
                      dilations=(1, 2, 4, 8), dropout=0.1, norm="batch")


# --- архитектура по умолчанию ------------------------------------------

@dataclass
class BaselineModels:
    """Контейнер для подготовленных к экспериментам моделей."""

    teacher: CompactTCN
    n_features: int
    feature_scaler: FeatureScaler


# --- размер модели ------------------------------------------------------

def count_parameters(model: nn.Module, only_trainable: bool = False) -> int:
    """Сумма параметров (по умолчанию — все, включая `track_running_stats` BN)."""

    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def measure_state_dict_size(state_dict: dict) -> dict[str, int]:
    """Возвращает байты по dtype.

    Считаем «теоретический» размер: ``numel * element_size`` каждого тензора.
    Это размер чисел *в памяти*, без оверхеда формата.  В качестве
    «реального» сравнения с .pth-файлом используется
    :func:`measure_storage_bytes`.
    """

    by_dtype: dict[str, int] = {}
    for v in state_dict.values():
        if isinstance(v, torch.Tensor):
            n = v.numel() * v.element_size()
            by_dtype[str(v.dtype)] = by_dtype.get(str(v.dtype), 0) + n
    return by_dtype


def measure_storage_bytes(model: nn.Module) -> int:
    """Реальный размер модели в байтах при сохранении через ``torch.save``."""

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


# --- benchmark ----------------------------------------------------------

@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    x: torch.Tensor,
    *,
    n_warmup: int = 3,
    n_iter: int = 10,
    device: torch.device | str | None = None,
) -> float:
    """Среднее время одного forward (секунды) на выбранном устройстве.

    Если ``device`` не указан, берётся ``device`` первого параметра модели.
    Для CUDA-устройства используется ``torch.cuda.synchronize`` вокруг
    замера, чтобы получить честное время вместо асинхронного launch'а.
    """

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    if not isinstance(device, torch.device):
        device = torch.device(device)

    model = model.to(device)
    x = x.to(device)
    model.eval()
    for _ in range(n_warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) / n_iter


# --- метрики ------------------------------------------------------------

def _rmse_mae_r2(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE / MAE / R² по двум 1D-массивам в °C (с обработкой ss_tot ≈ 0)."""
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan")
    mae = float(np.mean(np.abs(err))) if err.size else float("nan")
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float("nan") if ss_tot < 1e-9 else 1.0 - ss_res / ss_tot
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _metrics_with_no_imm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exp_id: np.ndarray,
    *,
    exclude: tuple[str, ...] = HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
) -> dict[str, dict[str, float]]:
    """Возвращает ``{"all": {...}, "no_imm": {...}}`` — те же RMSE/MAE/R²,
    но для второго ключа исключены точки экспериментов из ``exclude``."""

    full = _rmse_mae_r2(y_true, y_pred)
    if not exclude or exp_id.size == 0:
        return {"all": full, "no_imm": full}
    keep = ~np.isin(exp_id, list(exclude))
    if not keep.any():
        return {"all": full, "no_imm": {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}}
    sub = _rmse_mae_r2(y_true[keep], y_pred[keep])
    return {"all": full, "no_imm": sub}


@torch.no_grad()
def evaluate_seq_model(
    model: nn.Module,
    norm_batch_x: torch.Tensor,
    norm_batch_mask: torch.Tensor,
    raw_batch: SequenceBatch,
    scaler: FeatureScaler,
    *,
    exclude_experiments: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Считает RMSE / MAE / R² в исходных °C.

    Параметры
    ---------
    norm_batch_x: тензор (N, T, F) — *стандартизованные* признаки;
    norm_batch_mask: маска (N, T) (для расчёта masked-MSE и игнорирования
                     паддинга в финальной плоской выборке);
    raw_batch: исходный SequenceBatch (нужен для t0 и для конверсии
               предсказанной ΔT в T);
    scaler: тот же FeatureScaler, который использовался при обучении.
    exclude_experiments: если задано — возвращает словарь с двумя
                          ключами ``"all"`` и ``"no_imm"`` (тот же набор
                          точек, но без указанных экспериментов).  Если
                          None — поведение прежнее: возвращается обычный
                          плоский словарь ``{"rmse", "mae", "r2"}``.

    Тензоры автоматически переносятся на устройство модели (``cuda``/`cpu`).
    """

    model.eval()
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    norm_batch_x = norm_batch_x.to(model_device)
    pred_norm = model(norm_batch_x).squeeze(-1).cpu().numpy()
    delta_t_pred = scaler.inverse_y(pred_norm) * raw_batch.mask
    y_true, y_pred, exp_id, _ = flatten_predictions(raw_batch, delta_t_pred)
    if exclude_experiments is None:
        return _rmse_mae_r2(y_true, y_pred)
    return _metrics_with_no_imm(y_true, y_pred, exp_id, exclude=tuple(exclude_experiments))


# --- masked MSE (для обучения) ------------------------------------------

def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Маскированный MSE по реальным таймстепам."""

    diff = (pred.squeeze(-1) - target) ** 2
    diff = diff * mask
    n = mask.sum().clamp(min=1)
    return diff.sum() / n


# --- iter helpers -------------------------------------------------------

def iter_named_modules(model: nn.Module, types: tuple[type, ...]) -> Iterable[tuple[str, nn.Module]]:
    """Удобный итератор по ``named_modules`` с фильтром по типу."""

    for name, mod in model.named_modules():
        if isinstance(mod, types):
            yield name, mod


# --- подготовка данных и обучение референс-модели -----------------------

@dataclass
class SeqSplits:
    """Готовые тензоры train / val / test для compression-ноутбуков.

    * ``train_seq`` / ``val_seq`` / ``test_seq`` — :class:`SequenceBatch`
      с raw-фичами (нужны для конвертации ΔT → T).
    * ``train_n`` / ``val_n`` / ``test_n`` — те же батчи, нормированные
      :class:`FeatureScaler`-ом.
    * ``scaler`` — обученный (на train) скейлер.
    * ``feature_names`` — список имён v3-фич (для отладки).
    """

    train_seq: SequenceBatch
    val_seq: SequenceBatch
    test_seq: SequenceBatch
    train_n: SequenceBatch
    val_n: SequenceBatch
    test_n: SequenceBatch
    scaler: FeatureScaler
    feature_names: list[str]

    @property
    def n_features(self) -> int:
        return self.train_seq.x.shape[-1]


def prepare_seq_dataset(
    *,
    downsample_hz: float = 2.0,
    target_hz: float = 1.0,
    seed: int = 42,
) -> SeqSplits:
    """Воспроизводит подготовку, которую делают ноутбуки 4.2.

    1. Загружает все доступные эксперименты (после фильтрации
       ``BROKEN_EXPERIMENTS``) с даунсэмплом до ``downsample_hz``;
    2. Делит на train / val / test по DEFAULT_*_EXPERIMENTS;
    3. Считает ``t0_C`` для каждого эксперимента;
    4. Обучает T_inf-регрессор СТРОГО на train;
    5. Собирает последовательности с шагом 1/``target_hz`` секунд,
       используя v3-фичи;
    6. Стандартизует фичи и таргет по train.
    """

    np.random.seed(seed)
    torch.manual_seed(seed)

    experiments = discover_experiments()
    df = load_dataset(experiments, downsample_hz=downsample_hz)
    train_df, val_df, test_df = split_by_experiment_3way(df)
    train_df, val_df, test_df = add_initial_temperature(
        train_df, val_df, test_df, reference=df
    )

    t_inf_lookup = fit_t_inf_lookup(train_df)
    train_seq = build_sequences(train_df, target_hz=target_hz, t_inf_lookup=t_inf_lookup)
    val_seq = build_sequences(val_df, target_hz=target_hz, t_inf_lookup=t_inf_lookup)
    test_seq = build_sequences(test_df, target_hz=target_hz, t_inf_lookup=t_inf_lookup)

    scaler = FeatureScaler.fit(train_seq)
    train_n = scaler.transform(train_seq)
    val_n = scaler.transform(val_seq)
    test_n = scaler.transform(test_seq)

    return SeqSplits(
        train_seq=train_seq,
        val_seq=val_seq,
        test_seq=test_seq,
        train_n=train_n,
        val_n=val_n,
        test_n=test_n,
        scaler=scaler,
        feature_names=list(train_seq.feature_names),
    )


def _to_tensors(batch: SequenceBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(batch.x),
        torch.tensor(batch.y),
        torch.tensor(batch.mask),
    )


def train_compact_tcn(
    splits: SeqSplits,
    *,
    epochs: int = 200,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 30,
    seed: int = 42,
    log_every: int = 25,
    channels: int = 32,
    dilations: tuple[int, ...] = (1, 2, 4, 8),
    dropout: float = 0.1,
    norm: str = "batch",
    device: torch.device | str | None = None,
) -> tuple[CompactTCN, dict[str, list[float]]]:
    """Обучает CompactTCN на ``splits`` с теми же гиперпараметрами,
    что в `notebooks/4_2_cnn.ipynb` (Adam + cosine LR + early stopping).

    Если ``device`` не указан — используется CUDA, если доступна,
    иначе CPU (через :func:`compression.device.pick_device`).
    """

    from .device import pick_device

    torch.manual_seed(seed)
    np.random.seed(seed)

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)

    X_tr, y_tr, m_tr = _to_tensors(splits.train_n)
    X_va, y_va, m_va = _to_tensors(splits.val_n)
    X_tr = X_tr.to(device); y_tr = y_tr.to(device); m_tr = m_tr.to(device)
    X_va = X_va.to(device); y_va = y_va.to(device); m_va = m_va.to(device)

    model = CompactTCN(
        n_features=splits.n_features,
        channels=channels,
        kernel=3,
        dilations=tuple(dilations),
        dropout=dropout,
        norm=norm,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_val = float("inf")
    best_state: dict | None = None
    bad = 0

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = masked_mse(model(X_tr), y_tr, m_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = masked_mse(model(X_va), y_va, m_va).item()
        train_hist.append(float(loss.item()))
        val_hist.append(float(val_loss))

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if log_every and (epoch == 1 or epoch == epochs or epoch % log_every == 0):
            print(f"epoch {epoch:3d} | train {loss.item():.4f} | val {val_loss:.4f} | best {best_val:.4f}")
        if bad >= patience:
            print(f"early stop at epoch {epoch} (val не улучшался {patience} эпох)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"train": train_hist, "val": val_hist}


def train_or_load_teacher(
    splits: SeqSplits,
    cache_path: str | Path,
    *,
    force_retrain: bool = False,
    **train_kwargs,
) -> CompactTCN:
    """Возвращает обученный CompactTCN: либо из кеша, либо обучает заново.

    Кеш — обычный ``state_dict``-файл, который пишется через ``torch.save``.
    Сравнение по фичам: при изменении набора признаков (`n_features`)
    кешированная модель будет отброшена и обучена заново.
    """

    cache_path = Path(cache_path)
    n_features = splits.n_features
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_retrain:
        try:
            state = torch.load(cache_path, map_location="cpu", weights_only=True)
            # weight матрица input_proj должна быть (channels, n_features, 1).
            ip_w = state.get("input_proj.weight")
            if ip_w is not None and ip_w.shape[1] == n_features:
                model = build_baseline_tcn(n_features=n_features)
                model.load_state_dict(state)
                model.eval()
                print(f"teacher загружен из {cache_path}")
                return model
            else:
                print(f"кеш {cache_path} не подходит по форме — переобучаем")
        except Exception as e:  # pragma: no cover
            print(f"не удалось загрузить кеш {cache_path}: {e!r} — переобучаем")

    print(f"обучаем teacher (CompactTCN), кеш будет сохранён в {cache_path}")
    model, _hist = train_compact_tcn(splits, **train_kwargs)
    torch.save(model.state_dict(), cache_path)
    return model


__all__ = [
    "CausalConv1d",
    "TCNBlock",
    "CompactTCN",
    "BaselineModels",
    "SeqSplits",
    "build_baseline_tcn",
    "count_parameters",
    "measure_state_dict_size",
    "measure_storage_bytes",
    "benchmark_inference",
    "evaluate_seq_model",
    "_metrics_with_no_imm",
    "_rmse_mae_r2",
    "masked_mse",
    "iter_named_modules",
    "prepare_seq_dataset",
    "train_compact_tcn",
    "train_or_load_teacher",
]


# Sanity: подсказка про NaN в R² для low-variance сценариев.
assert math.isnan(float("nan"))
