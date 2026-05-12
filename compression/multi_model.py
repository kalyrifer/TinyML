"""Сжатие всех 5 моделей курсовой работы единым API.

Этот модуль расширяет ``compression`` так, чтобы все четыре метода
(квантование / pruning / distillation / weight sharing) можно было
применить **к каждой из 5 моделей раздела 4**:

* **Linear Regression** (`4_1_linear_regression.ipynb`) — `sklearn`
  Pipeline `(PolynomialFeatures degree=2) + StandardScaler + Ridge`.
* **XGBoost** (`4_1_xgboost.ipynb`) — `xgb.XGBRegressor` (3000 деревьев,
  early-stopping на val).
* **GRU** (`4_2_gru.ipynb`) — `LayerNorm + GRU(hidden=32) + Linear(32→1)`.
* **CNN/TCN** (`4_2_cnn.ipynb`) — `CompactTCN(channels=32, dilations=1·2·4·8)`.
* **Transformer** (`4_2_transformer.ipynb`) — `Linear(F→32) + sinusoidal PE
  + 2× TransformerEncoderLayer(d=32, h=4, ff=64) + Linear(32→1)`.

Дизайн модуля — «хэндлеры»: один класс :class:`BaseModelHandler` на каждую
модель.  Каждый хэндлер умеет:

* :meth:`prepare` — обучить (или подтянуть из кеша ``outputs/compression/<name>/``)
  baseline-модель.
* :meth:`baseline_metrics` — посчитать ``params / size / val_rmse / test_rmse /
  inference_ms`` для baseline.
* :meth:`compress_quantization` / :meth:`compress_pruning` /
  :meth:`compress_distillation` / :meth:`compress_weight_sharing` —
  применить соответствующий метод сжатия и вернуть те же метрики +
  ``compression_ratio`` относительно baseline.

Все методы возвращают одинаковый словарь :data:`CompressionResult` —
это позволяет в `notebooks/5_5_compression_comparison.ipynb` собрать
единую таблицу 5 × 4 и общие графики.

**Замечание про «несжимаемые» комбинации.**  Не все методы естественно
ложатся на все архитектуры.  Например, классический PTQ INT8 имеет смысл
только для нейросетей с `Linear` / `Conv` слоями; weight sharing
естественен для любых вещественных весов; pruning для XGBoost сводится
к «обрезанию» лишних деревьев.  Для каждой модели мы выбираем
*аналогичный* по идее приём, а в комментариях честно отмечаем, где это
действительно «сжатие в духе оригинального метода», а где — его
сводный эквивалент.
"""

from __future__ import annotations

import copy
import io
import math
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from models.data_loader import build_feature_matrix_v3, fit_t_inf_lookup
from models.plotting import regression_metrics

from .device import describe_device, pick_device, xgb_device_kwargs
from .distillation import DistillationConfig, train_with_distillation
from .pruning import (
    apply_global_magnitude_pruning,
    compressed_size_bytes,
    finetune_pruned_model,
    measure_sparsity,
)
from .quantization import (
    apply_dynamic_quantization,
    apply_static_quantization_simulated,
    quantization_size_breakdown,
)
from .utils import (
    CompactTCN,
    SeqSplits,
    benchmark_inference,
    count_parameters,
    evaluate_seq_model,
    masked_mse,
    measure_storage_bytes,
    train_compact_tcn,
)
from .weight_sharing import apply_weight_sharing, total_compression_size


# =====================================================================
# Общие архитектуры seq-моделей (повторяют 4_2_*.ipynb)
# =====================================================================

class CompactGRU(nn.Module):
    """То же, что в `notebooks/4_2_gru.ipynb` (`hidden=32`, 1 слой)."""

    def __init__(self, n_features: int, hidden: int = 32, num_layers: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        self.n_features = n_features
        self.hidden = hidden
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(n_features)
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        out, _ = self.gru(x)
        return self.head(out)


class _SinusoidalPE(nn.Module):
    """Sinusoidal positional encoding (как в `4_2_transformer.ipynb`)."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CompactTransformer(nn.Module):
    """То же, что в `notebooks/4_2_transformer.ipynb` (d_model=32, 2 слоя)."""

    def __init__(self, n_features: int, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, dim_ff: int = 64, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.proj = nn.Linear(n_features, d_model)
        self.pe = _SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x)
        h = self.pe(h)
        kpm = None
        if mask is not None:
            kpm = (mask == 0)
        h = self.encoder(h, src_key_padding_mask=kpm)
        return self.head(h)


# =====================================================================
# Унифицированный результат сжатия
# =====================================================================

@dataclass
class CompressionResult:
    """Универсальный набор метрик после применения метода сжатия.

    Поля заполняются так, чтобы все 5 моделей и 4 метода можно было
    свести в одну таблицу.
    """

    model_name: str             # "linear_regression", "xgboost", ...
    method: str                 # "baseline", "quantization", "pruning", ...
    variant: str = ""           # "int8_static", "k=16", "amount=0.7", ...
    n_params: int = 0           # обучаемых параметров (или признаков для LR/XGB)
    size_bytes: int = 0         # эффективный размер модели на диске
    baseline_size_bytes: int = 0
    val_rmse: float = float("nan")
    val_mae: float = float("nan")
    val_r2: float = float("nan")
    test_rmse: float = float("nan")
    test_mae: float = float("nan")
    test_r2: float = float("nan")
    inference_ms: float = float("nan")  # среднее время forward по test, мс
    extra: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    @property
    def compression_ratio(self) -> float:
        if self.size_bytes <= 0 or self.baseline_size_bytes <= 0:
            return float("nan")
        return self.baseline_size_bytes / self.size_bytes

    def to_row(self) -> dict[str, Any]:
        return {
            "model":            self.model_name,
            "method":           self.method,
            "variant":          self.variant,
            "n_params":         self.n_params,
            "size_kb":          self.size_bytes / 1024,
            "baseline_size_kb": self.baseline_size_bytes / 1024,
            "compression_x":    self.compression_ratio,
            "val_rmse":         self.val_rmse,
            "val_mae":          self.val_mae,
            "val_r2":           self.val_r2,
            "test_rmse":        self.test_rmse,
            "test_mae":         self.test_mae,
            "test_r2":          self.test_r2,
            "inference_ms":     self.inference_ms,
            "note":             self.note,
        }


# =====================================================================
# Подготовка табличных (LR / XGBoost) фичей
# =====================================================================

@dataclass
class TabularSplits:
    """Готовые v3-фичи + ΔT-таргет на train / val / test для LR и XGBoost."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray            # ΔT (то, что предсказывает модель)
    y_val: np.ndarray
    y_test: np.ndarray
    t0_train: np.ndarray           # стартовая T для каждого ряда (нужна для метрик)
    t0_val: np.ndarray
    t0_test: np.ndarray
    y_train_T: np.ndarray          # истинная T (= ΔT + t0); метрики считаем в T
    y_val_T: np.ndarray
    y_test_T: np.ndarray
    feature_names: list[str]


def prepare_tabular_dataset(
    train_df,
    val_df,
    test_df,
) -> TabularSplits:
    """Считает v3-фичи и ΔT-таргет, как `4_1_*.ipynb`.

    Параметры
    ---------
    train_df / val_df / test_df: уже разрезанные DataFrame с колонкой
        `t0_C` (см. `add_initial_temperature`).  Эта функция строит
        v3-фичи (`build_feature_matrix_v3` с `fit_t_inf_lookup`, обученным
        строго на ``train_df``) и возвращает массивы для sklearn.
    """

    t_inf_lookup = fit_t_inf_lookup(train_df)

    X_train_df = build_feature_matrix_v3(train_df, t_inf_lookup)
    X_val_df   = build_feature_matrix_v3(val_df,   t_inf_lookup)
    X_test_df  = build_feature_matrix_v3(test_df,  t_inf_lookup)

    return TabularSplits(
        X_train=X_train_df.values,
        X_val=X_val_df.values,
        X_test=X_test_df.values,
        y_train=train_df['temperature_C'].values - train_df['t0_C'].values,
        y_val=val_df['temperature_C'].values - val_df['t0_C'].values,
        y_test=test_df['temperature_C'].values - test_df['t0_C'].values,
        t0_train=train_df['t0_C'].values.astype(float),
        t0_val=val_df['t0_C'].values.astype(float),
        t0_test=test_df['t0_C'].values.astype(float),
        y_train_T=train_df['temperature_C'].values.astype(float),
        y_val_T=val_df['temperature_C'].values.astype(float),
        y_test_T=test_df['temperature_C'].values.astype(float),
        feature_names=list(X_train_df.columns),
    )


# =====================================================================
# Базовый класс хэндлера
# =====================================================================

class BaseModelHandler:  # type: ignore[no-redef]
    """Базовый хэндлер: общий интерфейс для всех 5 моделей.

    Конкретный наследник переопределяет:
      * :meth:`_train_baseline` — обучает baseline-модель.
      * :meth:`evaluate` — считает val/test метрики переданной модели.
      * :meth:`measure_size_bytes` — реальный размер модели на диске.
      * :meth:`count_params` — число параметров (или признаков).
      * :meth:`measure_inference_ms` — среднее время одного forward.
      * Методы ``compress_*`` (по умолчанию возвращают «N/A» — наследник
        переопределяет нужные).

    Хэндлер кеширует baseline-модель в ``cache_dir`` через ``torch.save``
    / ``pickle.dumps`` (выбор за наследником).  Кеширование позволяет
    запускать ноутбуки 5.x повторно за единицы секунд.
    """

    name: str
    label: str

    def __init__(self, cache_dir: Path, *, device: torch.device | str | None = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if device is None:
            device = pick_device()
        if not isinstance(device, torch.device):
            device = torch.device(device)
        self.device: torch.device = device
        self._baseline: Any = None

    # --- интерфейс «обязателен для наследника» --------------------

    def _train_baseline(self) -> Any:
        raise NotImplementedError

    def _load_cached(self) -> Any | None:
        return None  # большинство наследников переопределит

    def _save_cached(self, model: Any) -> None:
        return None

    def evaluate(self, model: Any) -> dict[str, dict[str, float]]:
        """Возвращает ``{"val": {...}, "test": {...}}`` метрик в °C."""

        raise NotImplementedError

    def measure_size_bytes(self, model: Any) -> int:
        raise NotImplementedError

    def count_params(self, model: Any) -> int:
        raise NotImplementedError

    def measure_inference_ms(self, model: Any) -> float:
        raise NotImplementedError

    # --- baseline -------------------------------------------------

    def prepare(self, *, force_retrain: bool = False) -> Any:
        """Загружает (или обучает) baseline-модель и кеширует."""

        if self._baseline is not None and not force_retrain:
            return self._baseline
        if not force_retrain:
            cached = self._load_cached()
            if cached is not None:
                self._baseline = cached
                return cached
        model = self._train_baseline()
        self._save_cached(model)
        self._baseline = model
        return model

    def baseline_metrics(self) -> CompressionResult:
        model = self.prepare()
        metrics = self.evaluate(model)
        size = self.measure_size_bytes(model)
        return CompressionResult(
            model_name=self.name,
            method="baseline",
            variant="fp32",
            n_params=self.count_params(model),
            size_bytes=size,
            baseline_size_bytes=size,
            val_rmse=metrics["val"]["rmse"],
            val_mae=metrics["val"]["mae"],
            val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"],
            test_mae=metrics["test"]["mae"],
            test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(model),
            note="исходная модель из раздела 4",
        )

    # --- compression API (наследники переопределяют) --------------

    def compress_quantization(self, **kw) -> CompressionResult:
        return self._na_result("quantization", "не применимо для этого типа модели")

    def compress_pruning(self, **kw) -> CompressionResult:
        return self._na_result("pruning", "не применимо для этого типа модели")

    def compress_distillation(self, **kw) -> CompressionResult:
        return self._na_result("distillation", "не применимо для этого типа модели")

    def compress_weight_sharing(self, **kw) -> CompressionResult:
        return self._na_result("weight_sharing", "не применимо для этого типа модели")

    # --- helpers --------------------------------------------------

    def _na_result(self, method: str, note: str) -> CompressionResult:
        return CompressionResult(
            model_name=self.name,
            method=method,
            variant="—",
            note=note,
        )

    def _baseline_size(self) -> int:
        return self.measure_size_bytes(self.prepare())


# =====================================================================
# Хэндлер: общий для PyTorch seq-моделей (GRU / CNN / Transformer)
# =====================================================================

class SeqTorchHandler(BaseModelHandler):
    """Базовый хэндлер для PyTorch seq-моделей, обучающихся на
    последовательностях (`SeqSplits`).

    Конкретный наследник переопределяет :meth:`_build_model` и
    при необходимости :meth:`_train_baseline` (по умолчанию — Adam +
    cosine LR + early stopping, как в `4_2_*.ipynb`).
    """

    def __init__(self, name: str, label: str, cache_dir: Path,
                 splits: SeqSplits, *,
                 device: torch.device | str | None = None):
        super().__init__(cache_dir, device=device)
        self.name = name
        self.label = label
        self.splits = splits

    # --- архитектура / обучение -----------------------------------

    def _build_model(self) -> nn.Module:
        raise NotImplementedError

    def _train_kwargs(self) -> dict[str, Any]:
        """Гиперпараметры обучения (epochs / lr / patience).  Можно
        переопределить в наследнике."""

        return dict(epochs=200, lr=3e-3, weight_decay=1e-4, patience=30,
                    log_every=0)

    def _train_baseline(self) -> nn.Module:
        """Обучение через стандартный цикл `train_seq_model` на ``self.device``."""

        model = self._build_model()
        train_seq_model(
            model,
            self.splits,
            device=self.device,
            **self._train_kwargs(),
        )
        return model

    # --- кеш ------------------------------------------------------

    def _cache_path(self) -> Path:
        return self.cache_dir / f"{self.name}_baseline.pth"

    def _load_cached(self) -> nn.Module | None:
        path = self._cache_path()
        if not path.exists():
            return None
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return None
        model = self._build_model()
        try:
            model.load_state_dict(state)
        except RuntimeError:
            return None
        model.eval()
        return model.to(self.device)

    def _save_cached(self, model: nn.Module) -> None:
        # сериализуем всегда с CPU, чтобы кеш был безболезненный при любом железе
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                   self._cache_path())

    # --- метрики --------------------------------------------------

    def _tensors(self, split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if split == "train":
            n = self.splits.train_n
        elif split == "val":
            n = self.splits.val_n
        elif split == "test":
            n = self.splits.test_n
        else:
            raise ValueError(split)
        return (
            torch.tensor(n.x).to(self.device),
            torch.tensor(n.y).to(self.device),
            torch.tensor(n.mask).to(self.device),
        )

    def evaluate(self, model: nn.Module) -> dict[str, dict[str, float]]:
        X_va, _, M_va = self._tensors("val")
        X_te, _, M_te = self._tensors("test")
        return {
            "val":  evaluate_seq_model(model, X_va, M_va, self.splits.val_seq,  self.splits.scaler),
            "test": evaluate_seq_model(model, X_te, M_te, self.splits.test_seq, self.splits.scaler),
        }

    def measure_size_bytes(self, model: nn.Module) -> int:
        return measure_storage_bytes(model)

    def count_params(self, model: nn.Module) -> int:
        return count_parameters(model)

    def measure_inference_ms(self, model: nn.Module) -> float:
        """Инференс мерим на устройстве модели.

        Квантованные модели (`quantize_dynamic`) живут на CPU — ими меряем на CPU.
        Остальные модели переводим на ``self.device`` (CUDA, если выбрана).
        """

        if _is_quantized(model):
            device = torch.device("cpu")
        else:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = self.device
            if device.type == "cpu":
                device = self.device  # явно переводим на выбранное устройство
        X_te, _, _ = self._tensors("test")
        return benchmark_inference(model, X_te, n_warmup=3, n_iter=10, device=device) * 1000.0

    # --- сжатие ---------------------------------------------------

    def compress_quantization(self, *, mode: str = "static_sim") -> CompressionResult:
        """``mode='dynamic'`` — `quantize_dynamic` (работает для
        Linear/GRU; для чистого CNN ничего не меняет);
        ``mode='static_sim'`` — округление весов Conv1d/Linear к INT8 (per-tensor).

        Для режима ``dynamic`` baseline принудительно переводится на CPU —
        PyTorch INT8-квантование (FBGEMM/QNNPACK) работает только на CPU.
        """

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        if mode == "dynamic":
            qm = apply_dynamic_quantization(copy.deepcopy(baseline).cpu())
            size = measure_storage_bytes(qm)
            variant = "dynamic_int8"
            note = "torch.ao.quantization.quantize_dynamic (Linear+GRU) — инференс CPU"
        elif mode == "static_sim":
            qm = apply_static_quantization_simulated(baseline).to(self.device)
            br = quantization_size_breakdown(baseline)
            # «эффективный» размер — теоретический int8-state_dict
            size = br["quantized_bytes"]
            variant = "simulated_int8"
            note = "симулированное per-tensor INT8 (веса Conv1d/Linear)"
        else:
            raise ValueError(mode)

        metrics = self.evaluate(qm)
        return CompressionResult(
            model_name=self.name,
            method="quantization",
            variant=variant,
            n_params=self.count_params(qm),
            size_bytes=size,
            baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"],
            val_mae=metrics["val"]["mae"],
            val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"],
            test_mae=metrics["test"]["mae"],
            test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(qm),
            note=note,
        )

    def compress_pruning(
        self,
        *,
        amount: float = 0.7,
        finetune_epochs: int = 60,
    ) -> CompressionResult:
        """Глобальное magnitude-pruning + fine-tune.  Размер считаем по
        sparse-CSR-кодировке (см. ``compressed_size_bytes``)."""

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        pruned = apply_global_magnitude_pruning(baseline, amount=amount).to(self.device)

        X_tr, Y_tr, M_tr = self._tensors("train")
        X_va, Y_va, M_va = self._tensors("val")

        if finetune_epochs > 0:
            finetune_pruned_model(
                pruned,
                x_train=X_tr, y_train=Y_tr, mask_train=M_tr,
                x_val=X_va,   y_val=Y_va,   mask_val=M_va,
                epochs=finetune_epochs, log_every=0,
                device=self.device,
            )

        sp = measure_sparsity(pruned)["total"]
        sizes = compressed_size_bytes(pruned)
        # Эффективный размер — sparse-CSR (рабочая оценка для tinyML-runtime).
        size = sizes["sparse_csr_fp32_bytes"]

        metrics = self.evaluate(pruned)
        return CompressionResult(
            model_name=self.name,
            method="pruning",
            variant=f"global_amount={amount:.2f}",
            n_params=self.count_params(pruned),
            size_bytes=size,
            baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"],
            val_mae=metrics["val"]["mae"],
            val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"],
            test_mae=metrics["test"]["mae"],
            test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(pruned),
            extra={"sparsity": sp,
                   "dense_fp32_bytes": sizes["dense_fp32_bytes"],
                   "dense_int8_bytes": sizes["dense_int8_bytes"]},
            note=f"sparsity={sp*100:.0f}% (+ {finetune_epochs} epochs fine-tune)",
        )

    def _build_student(self) -> nn.Module:
        """Студент по-умолчанию — TCN с урезанными каналами.

        Можно переопределить (например, для GRU использовать `CompactGRU`
        c меньшим `hidden`).
        """

        from .distillation import build_compact_student

        return build_compact_student(self.splits.n_features,
                                     channels=12, dilations=(1, 2, 4))

    def compress_distillation(
        self,
        *,
        alpha: float = 0.5,
        epochs: int = 120,
        lr: float = 5e-3,
        batch_size: int = 8,
    ) -> CompressionResult:
        """Дистилляция учителя → компактный студент.

        Студент строится через :meth:`_build_student` (обычно — `CompactTCN`
        с меньшим числом каналов).  Учитель — текущая baseline-модель.
        """

        teacher = self.prepare()
        baseline_size = self.measure_size_bytes(teacher)

        student = self._build_student().to(self.device)
        teacher = teacher.to(self.device)

        X_tr, Y_tr, M_tr = self._tensors("train")
        config = DistillationConfig(
            alpha=alpha, epochs=epochs, lr=lr, batch_size=batch_size,
            log_every=0, seed=42,
            device=str(self.device),
        )
        train_with_distillation(
            student, teacher,
            x_train=X_tr, y_train=Y_tr, mask_train=M_tr,
            config=config,
        )

        size = measure_storage_bytes(student)
        metrics = self.evaluate(student)
        student_params = count_parameters(student)
        return CompressionResult(
            model_name=self.name,
            method="distillation",
            variant=f"student_α={alpha}",
            n_params=student_params,
            size_bytes=size,
            baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"],
            val_mae=metrics["val"]["mae"],
            val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"],
            test_mae=metrics["test"]["mae"],
            test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(student),
            extra={"alpha": alpha, "teacher_params": self.count_params(teacher)},
            note=f"студент {student_params} параметров vs teacher {self.count_params(teacher)}",
        )

    def compress_weight_sharing(self, *, k: int = 16) -> CompressionResult:
        """Weight sharing через k-means по весам всех Linear/Conv1d."""

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        # k-means работает на sklearn (CPU), поэтому временно вынимаем веса на CPU,
        # а после кластеризации возвращаем на self.device.
        baseline_cpu = copy.deepcopy(baseline).cpu()
        ws_model, infos = apply_weight_sharing(baseline_cpu, n_clusters=k, seed=0)
        ws_model = ws_model.to(self.device)
        sizes = total_compression_size(infos)
        # Эффективный размер — индексы + таблица центроидов.  Биас / BN
        # остаются float32, но они малы.
        size = sizes["indexed_bytes"]
        if size <= 0:
            size = baseline_size  # fallback (не должно срабатывать)

        metrics = self.evaluate(ws_model)
        return CompressionResult(
            model_name=self.name,
            method="weight_sharing",
            variant=f"k={k}",
            n_params=self.count_params(ws_model),
            size_bytes=size,
            baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"],
            val_mae=metrics["val"]["mae"],
            val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"],
            test_mae=metrics["test"]["mae"],
            test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(ws_model),
            extra={"k_clusters": k,
                   "bits_per_weight": math.log2(k),
                   "fp32_bytes": sizes["fp32_bytes"]},
            note=f"{int(math.log2(k))} bits/вес",
        )


# --- общий цикл обучения seq-моделей -----------------------------------

def train_seq_model(
    model: nn.Module,
    splits: SeqSplits,
    *,
    epochs: int = 200,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 30,
    log_every: int = 0,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> dict[str, list[float]]:
    """Обучение seq-модели той же схемой, что в `4_2_*.ipynb`:
    Adam + cosine LR + early stopping по val.  Сохраняет лучший state_dict.

    Если ``device`` не указан — CUDA, если доступна, иначе CPU.
    """

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to(device)
    X_tr = torch.tensor(splits.train_n.x).to(device)
    Y_tr = torch.tensor(splits.train_n.y).to(device)
    M_tr = torch.tensor(splits.train_n.mask).to(device)
    X_va = torch.tensor(splits.val_n.x).to(device)
    Y_va = torch.tensor(splits.val_n.y).to(device)
    M_va = torch.tensor(splits.val_n.mask).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state: dict | None = None
    bad = 0
    train_hist: list[float] = []
    val_hist: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = masked_mse(model(X_tr), Y_tr, M_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(masked_mse(model(X_va), Y_va, M_va).item())
        train_hist.append(float(loss.item()))
        val_hist.append(val_loss)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if log_every and (epoch == 1 or epoch == epochs or epoch % log_every == 0):
            print(f"  ep {epoch:3d} | train {loss.item():.4f} | val {val_loss:.4f}")
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"train": train_hist, "val": val_hist}


# --- helpers для определения квантованных моделей --------------------

def _is_quantized(model: nn.Module) -> bool:
    """True, если в модели есть хотя бы один квантованный слой из `torch.ao.nn.quantized`.

    Такие модули лежат в пространстве имён ``torch.ao.nn.quantized.*`` —
    этого достаточно, чтобы отличить «настоящее» INT8-квантование от обычных fp-весов.
    """

    for m in model.modules():
        mod_name = type(m).__module__ or ""
        if mod_name.startswith("torch.ao.nn.quantized") or mod_name.startswith("torch.nn.quantized"):
            return True
    return False


# --- helpers для квантования GRU --------------------------------------

def _seq_quantize_static_with_gru(model: nn.Module) -> nn.Module:
    """Симулированное INT8: округляет до 256-шаговой сетки веса всех
    `nn.Linear`, `nn.Conv1d`, а также внутренние `weight_ih_*` /
    `weight_hh_*` любых `nn.GRU`/`nn.LSTM` (которые сами не являются
    `nn.Linear`, но содержат основной массив параметров)."""

    qm = copy.deepcopy(model).eval()
    for module in qm.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)) and hasattr(module, "weight"):
            with torch.no_grad():
                module.weight.copy_(_quantize_per_tensor_torch(module.weight))
        elif isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
            with torch.no_grad():
                for name, p in module.named_parameters(recurse=False):
                    if name.startswith(("weight_ih", "weight_hh")):
                        p.copy_(_quantize_per_tensor_torch(p))
    return qm


def _quantize_per_tensor_torch(t: torch.Tensor) -> torch.Tensor:
    max_abs = t.detach().abs().max()
    if float(max_abs.item()) < 1e-12:
        return t.detach().clone()
    scale = max_abs / 127.0
    q = torch.round(t.detach() / scale).clamp(-127, 127)
    return (q * scale).to(t.dtype)


def _seq_size_with_gru_int8(model: nn.Module) -> int:
    """Оценка размера, если `Linear/Conv1d/GRU/LSTM/RNN.weight_*` хранить
    в INT8, а биасы и нормы — в FP32."""

    int8_total = 0
    for module in model.modules():
        if not list(module.children()):  # leaf
            int_layer = isinstance(module, (nn.Linear, nn.Conv1d))
            recurrent = isinstance(module, (nn.GRU, nn.LSTM, nn.RNN))
            for name, t in module.named_parameters(recurse=False):
                n = t.numel()
                if int_layer and name == "weight":
                    int8_total += n
                elif recurrent and name.startswith(("weight_ih", "weight_hh")):
                    int8_total += n
                else:
                    int8_total += n * 4
    return int8_total


def _cluster_tensor_kmeans(weight: torch.Tensor, *, k: int, seed: int = 0) -> torch.Tensor:
    """k-means кластеризация одного тензора: возвращает тензор той же
    формы с каждым элементом, заменённым на ближайший центроид."""

    from sklearn.cluster import KMeans

    flat = weight.detach().cpu().numpy().reshape(-1, 1)
    n = flat.shape[0]
    eff_k = min(k, max(2, n))
    if n <= eff_k:
        return weight.detach().clone()
    lo, hi = float(flat.min()), float(flat.max())
    init = np.linspace(lo, hi, eff_k).reshape(-1, 1)
    km = KMeans(n_clusters=eff_k, init=init, n_init=1, random_state=seed)
    km.fit(flat)
    new_w = km.cluster_centers_.flatten()[km.labels_].reshape(weight.shape)
    return torch.tensor(new_w, dtype=weight.dtype)


def _prune_recurrent_weights(model: nn.Module, *, amount: float) -> int:
    """Глобальное magnitude pruning для `nn.GRU/LSTM/RNN.weight_*`-тензоров.

    Возвращает число занулённых элементов.  Изменяет ``model`` in-place.
    """

    targets: list[tuple[nn.Module, str, torch.Tensor]] = []
    for module in model.modules():
        if isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
            for name, p in module.named_parameters(recurse=False):
                if name.startswith(("weight_ih", "weight_hh")):
                    targets.append((module, name, p))
    if not targets:
        return 0
    all_w = torch.cat([t.detach().abs().flatten() for _, _, t in targets])
    total = int(all_w.numel())
    k = int(amount * total)
    if k <= 0:
        return 0
    threshold = torch.kthvalue(all_w, k).values.item()
    zeroed = 0
    with torch.no_grad():
        for module, name, p in targets:
            mask = (p.abs() > threshold).float()
            p.mul_(mask)
            zeroed += int((mask == 0).sum().item())
    return zeroed


# =====================================================================
# Конкретные seq-хэндлеры
# =====================================================================

class GRUHandler(SeqTorchHandler):
    """GRU из `4_2_gru.ipynb`."""

    def __init__(self, cache_dir: Path, splits: SeqSplits, *,
                 device: torch.device | str | None = None):
        super().__init__("gru", "GRU (hidden=32)", cache_dir, splits, device=device)

    def _build_model(self) -> nn.Module:
        return CompactGRU(n_features=self.splits.n_features, hidden=32, num_layers=1)

    def _train_kwargs(self) -> dict[str, Any]:
        # те же гиперпараметры, что в `4_2_gru.ipynb`
        return dict(epochs=250, lr=5e-3, weight_decay=1e-4, patience=40, log_every=0)

    def _build_student(self) -> nn.Module:
        # ученик GRU — тот же CompactGRU, но с hidden=12 (~ 4x меньше параметров)
        return CompactGRU(n_features=self.splits.n_features, hidden=12, num_layers=1)

    def compress_quantization(self, *, mode: str = "dynamic") -> CompressionResult:
        """Для GRU выгоднее `quantize_dynamic` с `(nn.Linear, nn.GRU)` —
        иначе `static_sim` не трогает внутренние веса `nn.GRU` (это
        парам-тензоры `weight_ih_l0/weight_hh_l0`, а не `nn.Linear`).
        """

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        if mode == "dynamic":
            # quantize_dynamic работает только на CPU — явно переводим бэйзлайн
            qm = apply_dynamic_quantization(copy.deepcopy(baseline).cpu(),
                                            layer_types=(nn.Linear, nn.GRU))
            size = measure_storage_bytes(qm)
            variant = "dynamic_int8(Linear+GRU)"
            note = "quantize_dynamic для всех Linear и nn.GRU — инференс CPU"
        else:
            # симулированный INT8 — для head Linear; nn.GRU обрабатываем вручную
            qm = _seq_quantize_static_with_gru(baseline).to(self.device)
            size = _seq_size_with_gru_int8(qm)
            variant = "simulated_int8(+GRU manual)"
            note = "симулированное INT8 для Linear+Conv1d+nn.GRU.weight_*"

        metrics = self.evaluate(qm)
        return CompressionResult(
            model_name=self.name, method="quantization", variant=variant,
            n_params=self.count_params(qm),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(qm),
            note=note,
        )

    def compress_pruning(
        self,
        *,
        amount: float = 0.7,
        finetune_epochs: int = 60,
    ) -> CompressionResult:
        """Pruning для GRU: глобальное magnitude pruning для Linear/Conv1d
        и **отдельно** для `nn.GRU.weight_*`-тензоров (стандартная
        функция не охватывает рекуррентные веса)."""

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        pruned = apply_global_magnitude_pruning(baseline, amount=amount).to(self.device)
        zeroed_extra = _prune_recurrent_weights(pruned, amount=amount)

        X_tr, Y_tr, M_tr = self._tensors("train")
        X_va, Y_va, M_va = self._tensors("val")

        if finetune_epochs > 0:
            # Замораживаем нули и для Linear/Conv1d (через
            # `finetune_pruned_model`), и для рекуррентных весов
            # — добавляем дополнительные «маски» вручную после finetune.
            recurrent_masks: dict[int, torch.Tensor] = {}
            for module in pruned.modules():
                if isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
                    for name, p in module.named_parameters(recurse=False):
                        if name.startswith(("weight_ih", "weight_hh")):
                            recurrent_masks[id(p)] = (p != 0).float()

            from .pruning import finetune_pruned_model as _finetune
            _finetune(
                pruned,
                x_train=X_tr, y_train=Y_tr, mask_train=M_tr,
                x_val=X_va,   y_val=Y_va,   mask_val=M_va,
                epochs=finetune_epochs, log_every=0,
                device=self.device,
            )
            # Перезанулим рекуррентные нули после finetune (Linear/Conv1d
            # сохраняются автоматически за счёт masking в `_finetune`).
            with torch.no_grad():
                for module in pruned.modules():
                    if isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
                        for name, p in module.named_parameters(recurse=False):
                            if id(p) in recurrent_masks:
                                p.mul_(recurrent_masks[id(p)])

        # Sparsity
        sp = measure_sparsity(pruned)["total"]
        sizes = compressed_size_bytes(pruned)
        # добавим размер рекуррентных весов (sparse-CSR)
        rec_nnz = 0
        rec_total = 0
        for module in pruned.modules():
            if isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
                for name, p in module.named_parameters(recurse=False):
                    if name.startswith(("weight_ih", "weight_hh")):
                        rec_total += int(p.numel())
                        rec_nnz += int((p != 0).sum().item())
                    else:
                        rec_total += int(p.numel())
                        rec_nnz += int((p != 0).sum().item())  # bias всегда нулей не пруним
        # CSR-оценка для рекуррентных: nnz*8 + nnz*4 (col idx) + ~rows*4
        rec_extra_bytes = rec_nnz * 8 + 4 * 64  # очень грубо

        size = sizes["sparse_csr_fp32_bytes"] + rec_extra_bytes

        metrics = self.evaluate(pruned)
        return CompressionResult(
            model_name=self.name, method="pruning",
            variant=f"global_amount={amount:.2f}+gru",
            n_params=self.count_params(pruned),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(pruned),
            extra={"sparsity": sp,
                   "recurrent_zeroed": zeroed_extra,
                   "dense_fp32_bytes": sizes["dense_fp32_bytes"]},
            note=f"sparsity={sp*100:.0f}% Linear/Conv1d + {zeroed_extra} нулей в nn.GRU "
                 f"(+ {finetune_epochs} epochs fine-tune)",
        )

    def compress_weight_sharing(self, *, k: int = 16) -> CompressionResult:
        """Для GRU `apply_weight_sharing` не трогает `nn.GRU.weight_*`
        (они не входят в `Linear/Conv1d`).  Делаем k-means по этим
        тензорам вручную + по head Linear через стандартную функцию.
        """

        import math as _m
        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        # k-means через sklearn (CPU); переводим на CPU на время кластеризации.
        baseline_cpu = copy.deepcopy(baseline).cpu()
        # 1) k-means по head Linear (стандартная функция)
        ws_model, std_infos = apply_weight_sharing(baseline_cpu, n_clusters=k, seed=0)
        # 2) k-means по weight_ih_*/weight_hh_* у nn.GRU/LSTM/RNN
        extra_n_weights = 0
        for module in ws_model.modules():
            if isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
                with torch.no_grad():
                    for name, p in module.named_parameters(recurse=False):
                        if name.startswith(("weight_ih", "weight_hh")):
                            new = _cluster_tensor_kmeans(p, k=k, seed=0)
                            p.copy_(new)
                            extra_n_weights += int(p.numel())

        # эффективный размер
        std_sizes = total_compression_size(std_infos)
        bits = _m.log2(k)
        size_extra = int(_m.ceil(bits * extra_n_weights / 8)) + (k * 4 if extra_n_weights else 0)
        size = std_sizes["indexed_bytes"] + size_extra

        ws_model = ws_model.to(self.device)
        metrics = self.evaluate(ws_model)
        return CompressionResult(
            model_name=self.name, method="weight_sharing", variant=f"k={k}",
            n_params=self.count_params(ws_model),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(ws_model),
            extra={"k_clusters": k, "bits_per_weight": bits,
                   "gru_weights_clustered": extra_n_weights},
            note=f"{int(bits)} bits/вес (head Linear + nn.GRU.weight_*)",
        )


class CNNHandler(SeqTorchHandler):
    """1D CNN / TCN из `4_2_cnn.ipynb` — главная модель раздела."""

    def __init__(self, cache_dir: Path, splits: SeqSplits, *,
                 device: torch.device | str | None = None):
        super().__init__("cnn", "CNN/TCN (32ch, dilations 1·2·4·8)",
                         cache_dir, splits, device=device)

    def _build_model(self) -> nn.Module:
        return CompactTCN(n_features=self.splits.n_features, channels=32,
                          kernel=3, dilations=(1, 2, 4, 8), dropout=0.1)

    def _train_kwargs(self) -> dict[str, Any]:
        return dict(epochs=300, lr=3e-3, weight_decay=1e-4, patience=30, log_every=0)

    def _train_baseline(self) -> nn.Module:
        """CNN — переиспользуем готовый `train_compact_tcn` на ``self.device``."""

        model, _ = train_compact_tcn(self.splits, device=self.device, **self._train_kwargs())
        return model


class TransformerHandler(SeqTorchHandler):
    """Transformer из `4_2_transformer.ipynb`."""

    def __init__(self, cache_dir: Path, splits: SeqSplits, *,
                 device: torch.device | str | None = None):
        super().__init__("transformer", "Transformer (d=32, 2 layers, 4 heads)",
                         cache_dir, splits, device=device)

    def _build_model(self) -> nn.Module:
        return CompactTransformer(n_features=self.splits.n_features,
                                  d_model=32, n_heads=4, n_layers=2,
                                  dim_ff=64, dropout=0.1)

    def _train_kwargs(self) -> dict[str, Any]:
        return dict(epochs=150, lr=1e-3, weight_decay=1e-4, patience=30, log_every=0)

    def _build_student(self) -> nn.Module:
        # ученик — Transformer с d_model=16, 1 слой, 2 головы (~ 4x меньше)
        return CompactTransformer(n_features=self.splits.n_features,
                                  d_model=16, n_heads=2, n_layers=1,
                                  dim_ff=32, dropout=0.1)


# =====================================================================
# Linear Regression handler (sklearn Pipeline)
# =====================================================================

def _ridge_coef(model) -> np.ndarray:
    """Возвращает 1D-массив весов Ridge внутри Pipeline."""
    return model.named_steps['ridge'].coef_


def _set_ridge_coef(model, new_coef: np.ndarray) -> None:
    model.named_steps['ridge'].coef_ = new_coef.astype(float)


def _lr_predict_T(model, X: np.ndarray, t0: np.ndarray) -> np.ndarray:
    return model.predict(X) + t0


def _eval_tabular(y_true_T: np.ndarray, y_pred_T: np.ndarray) -> dict[str, float]:
    m = regression_metrics(y_true_T, y_pred_T)
    return {"rmse": float(m["rmse"]), "mae": float(m["mae"]), "r2": float(m["r2"])}


def _quantize_array_int8(arr: np.ndarray) -> np.ndarray:
    """Симуляция INT8: round-to-grid по `max(|arr|)`."""
    a = np.asarray(arr, dtype=float).copy()
    max_abs = np.max(np.abs(a))
    if max_abs < 1e-12:
        return a
    scale = max_abs / 127.0
    q = np.round(a / scale).clip(-127, 127)
    return q * scale


def _kmeans_share_1d(values: np.ndarray, *, k: int, seed: int = 0) -> np.ndarray:
    """k-means по 1D-массиву (для весов Ridge или листьев XGBoost)."""

    from sklearn.cluster import KMeans

    a = np.asarray(values, dtype=float).reshape(-1, 1)
    n = a.shape[0]
    if n <= k or np.unique(a).size <= k:
        return a.flatten()
    lo, hi = float(a.min()), float(a.max())
    init = np.linspace(lo, hi, k).reshape(-1, 1)
    km = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed)
    km.fit(a)
    return km.cluster_centers_.flatten()[km.labels_]


class LinearRegressionHandler(BaseModelHandler):
    """Linear Regression (Ridge + degree-2 polynomial expansion).

    Адаптация четырёх методов сжатия:
      * **quantization**: симулированное INT8 для коэффициентов Ridge.
      * **pruning**: обнуление коэффициентов с наименьшей |w|.  Это
        фактически *feature selection* — но идея «убрать мелкие веса»
        ровно та же, что в magnitude pruning нейросетей.
      * **distillation**: тренируем «студента» Ridge **без полиномиального
        расширения** (только базовые v3-фичи) с soft-таргетом — выходом
        учителя.  Студент в ~ 10× компактнее по числу признаков.
      * **weight sharing**: k-means по `ridge.coef_`.
    """

    name = "linear_regression"
    label = "Linear Regression (Ridge α=10000, v3 + poly2)"

    def __init__(self, cache_dir: Path, tab: TabularSplits, *, alpha: float = 10000.0):
        super().__init__(cache_dir)
        self.tab = tab
        self.alpha = alpha

    # --- baseline ----------------------------------

    def _build_pipeline(self, *, alpha: float | None = None, degree: int = 2):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        a = alpha if alpha is not None else self.alpha
        steps = []
        if degree >= 2:
            steps.append(('poly', PolynomialFeatures(degree=degree, include_bias=False)))
        steps += [('scaler', StandardScaler()), ('ridge', Ridge(alpha=a))]
        return Pipeline(steps)

    def _train_baseline(self):
        pipe = self._build_pipeline()
        pipe.fit(self.tab.X_train, self.tab.y_train)
        return pipe

    def _cache_path(self) -> Path:
        return self.cache_dir / f"{self.name}_baseline.pkl"

    def _load_cached(self):
        path = self._cache_path()
        if not path.exists():
            return None
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            return None

    def _save_cached(self, model) -> None:
        self._cache_path().write_bytes(pickle.dumps(model))

    # --- метрики -----------------------------------

    def evaluate(self, model) -> dict[str, dict[str, float]]:
        return {
            "val":  _eval_tabular(self.tab.y_val_T,
                                  _lr_predict_T(model, self.tab.X_val,  self.tab.t0_val)),
            "test": _eval_tabular(self.tab.y_test_T,
                                  _lr_predict_T(model, self.tab.X_test, self.tab.t0_test)),
        }

    def measure_size_bytes(self, model) -> int:
        coef = _ridge_coef(model)
        n_coef = int(coef.size)
        # коэффициенты + intercept(8) + scaler.mean_(8 * n_coef) + scaler.scale_(8 * n_coef)
        return n_coef * 8 + 8

    def count_params(self, model) -> int:
        return int(_ridge_coef(model).size)

    def measure_inference_ms(self, model) -> float:
        X = self.tab.X_test
        t0 = self.tab.t0_test
        _ = model.predict(X[:100]) + t0[:100]  # warmup
        t0_t = time.perf_counter()
        n_iter = 10
        for _ in range(n_iter):
            _ = model.predict(X) + t0
        return (time.perf_counter() - t0_t) / n_iter * 1000.0

    # --- сжатие ------------------------------------

    def _clone_with_new_coef(self, new_coef: np.ndarray):
        baseline = self.prepare()
        clone = copy.deepcopy(baseline)
        _set_ridge_coef(clone, new_coef)
        return clone

    def compress_quantization(self, **kw) -> CompressionResult:
        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        coef = _ridge_coef(baseline)
        new_coef = _quantize_array_int8(coef)
        qm = self._clone_with_new_coef(new_coef)
        size = int(coef.size) + 8  # 1 байт/вес + intercept
        metrics = self.evaluate(qm)
        return CompressionResult(
            model_name=self.name, method="quantization", variant="simulated_int8",
            n_params=int(coef.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(qm),
            note="round-to-INT8 коэффициенты Ridge (per-tensor)",
        )

    def compress_pruning(self, *, amount: float = 0.7, **kw) -> CompressionResult:
        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        coef = _ridge_coef(baseline).copy()
        n = coef.size
        k_zero = int(amount * n)
        if k_zero >= n:
            k_zero = n - 1
        # обнуляем k_zero наименьших по |w|
        idx_sorted = np.argsort(np.abs(coef))
        coef[idx_sorted[:k_zero]] = 0.0
        pm = self._clone_with_new_coef(coef)
        sparsity = float(np.mean(coef == 0))
        nnz = int(np.sum(coef != 0))
        # CSR-оценка: nnz * 8 (float64) + nnz * 4 (col idx) + intercept(8)
        size = nnz * 12 + 8
        metrics = self.evaluate(pm)
        return CompressionResult(
            model_name=self.name, method="pruning", variant=f"global_amount={amount:.2f}",
            n_params=int(coef.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(pm),
            extra={"sparsity": sparsity, "nnz": nnz},
            note=f"обнулили {sparsity*100:.0f}% коэффициентов с наименьшим |w|",
        )

    def compress_distillation(self, **kw) -> CompressionResult:
        """«Студент» — Ridge **без** poly-расширения (degree=1).  В
        ~ N× меньше параметров (N = размер polynomial expansion)."""

        teacher = self.prepare()
        baseline_size = self.measure_size_bytes(teacher)

        # soft-targets от учителя
        y_train_soft = teacher.predict(self.tab.X_train)

        student = self._build_pipeline(alpha=1.0, degree=1)
        student.fit(self.tab.X_train, y_train_soft)

        size = self.measure_size_bytes(student)
        metrics = self.evaluate(student)
        return CompressionResult(
            model_name=self.name, method="distillation",
            variant="student_linear_no_poly",
            n_params=int(_ridge_coef(student).size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(student),
            extra={"teacher_params": int(_ridge_coef(teacher).size)},
            note="студент — Ridge без полиномиального расширения, обучен на soft-таргетах",
        )

    def compress_weight_sharing(self, *, k: int = 16, **kw) -> CompressionResult:
        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        coef = _ridge_coef(baseline)
        new_coef = _kmeans_share_1d(coef, k=k, seed=0)
        wm = self._clone_with_new_coef(new_coef)
        n = int(coef.size)
        bits = math.log2(k)
        size = int(math.ceil(bits * n / 8)) + k * 8 + 8  # индексы + таблица + intercept
        metrics = self.evaluate(wm)
        return CompressionResult(
            model_name=self.name, method="weight_sharing", variant=f"k={k}",
            n_params=n,
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(wm),
            extra={"k_clusters": k, "bits_per_weight": bits},
            note=f"{int(bits)} bits/вес (k-means по `ridge.coef_`)",
        )


# =====================================================================
# XGBoost handler
# =====================================================================

class XGBoostHandler(BaseModelHandler):
    """XGBoost-регрессор из `4_1_xgboost.ipynb`.

    Адаптация четырёх методов сжатия:
      * **quantization**: INT8 для всех leaf-values во всех деревьях.
      * **pruning**: оставляем только первые N лучших деревьев
        (``best_iteration``-prefix) — это полностью **аналогично**
        magnitude-pruning, потому что поздние деревья имеют всё
        меньший вклад в residual.
      * **distillation**: тренируем компактный XGBoost (`max_depth=2`,
        ``n_estimators=300``) на soft-таргетах учителя.
      * **weight sharing**: k-means по всем leaf-values.
    """

    name = "xgboost"
    label = "XGBoost (depth=3, λ=30, 3000 деревьев + ES)"

    def __init__(self, cache_dir: Path, tab: TabularSplits, *,
                 device: torch.device | str | None = None):
        super().__init__(cache_dir, device=device)
        self.tab = tab

    # --- baseline ----------------------------------

    def _build_baseline_xgb(self):
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=3000,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=30.0,
            gamma=2.0,
            min_child_weight=80,
            random_state=42,
            n_jobs=-1,
            tree_method='hist',
            eval_metric='rmse',
            early_stopping_rounds=80,
            **xgb_device_kwargs(self.device),
        )

    def _train_baseline(self):
        model = self._build_baseline_xgb()
        model.fit(self.tab.X_train, self.tab.y_train,
                  eval_set=[(self.tab.X_train, self.tab.y_train),
                            (self.tab.X_val,   self.tab.y_val)],
                  verbose=False)
        return model

    def _cache_path(self) -> Path:
        return self.cache_dir / f"{self.name}_baseline.json"

    def _load_cached(self):
        path = self._cache_path()
        if not path.exists():
            return None
        try:
            import xgboost as xgb
            model = xgb.XGBRegressor()
            model.load_model(str(path))
            return model
        except Exception:
            return None

    def _save_cached(self, model) -> None:
        model.save_model(str(self._cache_path()))

    # --- метрики -----------------------------------

    def _predict_T(self, model, X: np.ndarray, t0: np.ndarray, *,
                   iteration_range: tuple[int, int] | None = None) -> np.ndarray:
        if iteration_range is not None:
            preds = model.predict(X, iteration_range=iteration_range)
        else:
            preds = model.predict(X)
        return preds + t0

    def evaluate(self, model) -> dict[str, dict[str, float]]:
        return {
            "val":  _eval_tabular(self.tab.y_val_T,
                                  self._predict_T(model, self.tab.X_val,  self.tab.t0_val)),
            "test": _eval_tabular(self.tab.y_test_T,
                                  self._predict_T(model, self.tab.X_test, self.tab.t0_test)),
        }

    def measure_size_bytes(self, model) -> int:
        """Размер модели — длина её raw-сериализации."""
        try:
            booster = model.get_booster()
            raw = booster.save_raw('ubj')  # компактный binary формат
            return len(bytes(raw))
        except Exception:
            buf = io.BytesIO()
            pickle.dump(model, buf)
            return len(buf.getvalue())

    def count_params(self, model) -> int:
        """Количество «параметров» — число leaf-значений во всех деревьях."""
        leaves = self._collect_leaves(model)
        return int(leaves.size)

    def measure_inference_ms(self, model) -> float:
        X = self.tab.X_test
        t0 = self.tab.t0_test
        _ = self._predict_T(model, X[:100], t0[:100])
        t0_t = time.perf_counter()
        n_iter = 10
        for _ in range(n_iter):
            _ = self._predict_T(model, X, t0)
        return (time.perf_counter() - t0_t) / n_iter * 1000.0

    # --- helpers для деревьев ----------------------

    def _collect_leaves(self, model) -> np.ndarray:
        """Все leaf-значения из всех деревьев booster'а."""
        df = model.get_booster().trees_to_dataframe()
        leaves = df.loc[df['Feature'] == 'Leaf', 'Gain'].astype(float).values
        return leaves

    def _replace_leaves(self, model, new_leaves: np.ndarray):
        """Возвращает «обёртку» вокруг модели, которая при `predict`
        выдаёт сумму базового предсказания и корректировки
        ``(new_leaf − orig_leaf)`` для каждого выбранного листа.

        Поскольку публичный API XGBoost не даёт «чистого» способа
        переписать leaf-значения внутри booster'а (раньше можно было
        через текстовый дамп `model_to_string`/`load_model`, но в
        свежих версиях формат `"json"` / `"ubj"` уже бинарный), мы
        делаем эквивалент:

            new_pred(x) = orig_pred(x) + Σ_t (new_leaf[t, leaf_idx(x,t)]
                                              − orig_leaf[t, leaf_idx(x,t)])

        Это арифметически точно эквивалентно тому, как если бы листья
        в самом дереве были заменены, и даёт честные метрики.
        """

        booster = model.get_booster()
        df = booster.trees_to_dataframe()
        leaf_df = df.loc[df['Feature'] == 'Leaf'].reset_index(drop=True)
        if int(leaf_df.shape[0]) != int(new_leaves.size):
            raise ValueError(
                f"несовпадение числа листьев: {leaf_df.shape[0]} != {new_leaves.size}"
            )

        orig = np.asarray(leaf_df['Gain'].astype(float).values, dtype=float)
        new = np.asarray(new_leaves, dtype=float)
        tree_ids = leaf_df['Tree'].astype(int).values
        node_ids = leaf_df['Node'].astype(int).values

        clone = copy.deepcopy(model)
        n_trees = int(tree_ids.max()) + 1 if tree_ids.size else 0
        max_node = int(node_ids.max()) + 1 if node_ids.size else 0
        # diff_table[tree_id, node_id] = new − orig (для остальных позиций = 0)
        diff_table = np.zeros((n_trees, max_node), dtype=float)
        diff_table[tree_ids, node_ids] = new - orig
        clone._leaf_diff_table = diff_table
        clone._n_trees = n_trees
        clone.predict = _xgb_predict_with_leaf_diff.__get__(clone, type(clone))
        return clone

    # --- сжатие ------------------------------------

    def compress_quantization(self, **kw) -> CompressionResult:
        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        leaves = self._collect_leaves(baseline)
        new_leaves = _quantize_array_int8(leaves)
        qm = self._replace_leaves(baseline, new_leaves)
        # Эффективный размер: оригинальные деревья хранят leaf'ы как
        # float32; в INT8 размер ≈ baseline_size * (1 - 0.75 * leaf_fraction).
        # Считаем экономию точно: число листьев * (4 - 1) байт.
        bytes_saved = int(leaves.size) * 3
        size = max(baseline_size - bytes_saved, baseline_size // 4)
        metrics = self.evaluate(qm)
        return CompressionResult(
            model_name=self.name, method="quantization", variant="simulated_int8",
            n_params=int(leaves.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(qm),
            note="round-to-INT8 leaf-значений во всех деревьях",
        )

    def compress_pruning(self, *, keep_ratio: float = 0.3, **kw) -> CompressionResult:
        """«Pruning» для XGBoost = оставить только первые
        ``keep_ratio * n_trees`` деревьев (бустер от `best_iteration`).
        Поздние деревья содержат меньший вклад — это прямой аналог
        magnitude pruning.
        """

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        n_trees = baseline.best_iteration + 1 if baseline.best_iteration is not None else baseline.n_estimators
        k_keep = max(1, int(keep_ratio * n_trees))
        # Создадим «обрезанный» bbooster через `iteration_range`.
        clone = copy.deepcopy(baseline)
        clone._pruned_iter = (0, k_keep)
        clone.predict = _xgb_predict_with_iter.__get__(clone, type(clone))

        # Эффективный размер: пропорционально доле сохранённых деревьев.
        size = max(int(baseline_size * (k_keep / max(n_trees, 1))), 256)
        metrics = self.evaluate(clone)
        return CompressionResult(
            model_name=self.name, method="pruning",
            variant=f"trees_kept={k_keep}/{n_trees}",
            n_params=self.count_params(baseline) * k_keep // max(n_trees, 1),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(clone),
            extra={"n_trees_kept": k_keep, "n_trees_total": int(n_trees)},
            note=f"оставлено {k_keep}/{n_trees} деревьев (магнитудо-аналог)",
        )

    def compress_distillation(self, **kw) -> CompressionResult:
        """Студент — компактный XGBoost (`max_depth=2`, `n_estimators=300`)
        на soft-таргетах учителя."""

        import xgboost as xgb

        teacher = self.prepare()
        baseline_size = self.measure_size_bytes(teacher)

        y_train_soft = teacher.predict(self.tab.X_train)

        student = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=20.0,
            gamma=1.0,
            min_child_weight=40,
            random_state=42,
            n_jobs=-1,
            tree_method='hist',
            eval_metric='rmse',
            **xgb_device_kwargs(self.device),
        )
        student.fit(self.tab.X_train, y_train_soft, verbose=False)

        size = self.measure_size_bytes(student)
        metrics = self.evaluate(student)
        return CompressionResult(
            model_name=self.name, method="distillation",
            variant="student_depth2_n300",
            n_params=self.count_params(student),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(student),
            extra={"teacher_params": self.count_params(teacher)},
            note=f"студент: depth=2, 300 деревьев, обучен на teacher.predict(X_train)",
        )

    def compress_weight_sharing(self, *, k: int = 16, **kw) -> CompressionResult:
        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        leaves = self._collect_leaves(baseline)
        new_leaves = _kmeans_share_1d(leaves, k=k, seed=0)
        wm = self._replace_leaves(baseline, new_leaves)
        n = int(leaves.size)
        bits = math.log2(k)
        # Эффективный размер: индексы + таблица + структура деревьев (≈ 2 байта на узел).
        structure_bytes = baseline_size - n * 4   # эстимация: «структурные» байты
        if structure_bytes < 0:
            structure_bytes = baseline_size // 2
        size = int(math.ceil(bits * n / 8)) + k * 4 + structure_bytes
        metrics = self.evaluate(wm)
        return CompressionResult(
            model_name=self.name, method="weight_sharing", variant=f"k={k}",
            n_params=n,
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            inference_ms=self.measure_inference_ms(wm),
            extra={"k_clusters": k, "bits_per_weight": bits},
            note=f"{int(bits)} bits/leaf (k-means по всем листам всех деревьев)",
        )


# --- helpers для XGBoost-подмены predict --------------------------------

def _xgb_predict_with_leaf_diff(self, X, *args, **kwargs):
    """Подменённый `predict` для XGBoost-моделей с подменёнными листьями.

    Возвращает ``orig_pred(X) + Σ_t diff_table[t, leaf_idx(X, t)]``.
    Реализация полностью векторизованная.

    Важная тонкость: `XGBRegressor.predict` (sklearn-обёртка) при наличии
    early stopping использует ``iteration_range=(0, best_iteration+1)``,
    а `booster.predict()` — все деревья.  Чтобы baseline и компресс
    давали сравнимые числа, всегда работаем с одним и тем же диапазоном
    деревьев — берём его из ``best_iteration`` модели.
    """

    import xgboost as xgb

    booster = self.get_booster()
    dmat = xgb.DMatrix(X)
    best_iter = getattr(self, 'best_iteration', None)
    if best_iter is not None:
        iter_range = (0, int(best_iter) + 1)
    else:
        iter_range = (0, booster.num_boosted_rounds())
    orig_pred = np.asarray(booster.predict(dmat, iteration_range=iter_range), dtype=float)
    leaf_idx = np.asarray(booster.predict(dmat, pred_leaf=True,
                                          iteration_range=iter_range), dtype=int)

    diff_table = self._leaf_diff_table  # (n_trees, max_node)
    used_trees = leaf_idx.shape[1]
    # На случай, если diff_table уже её хранит только для всех деревьев,
    # а мы взяли префикс — это нормально: лишних столбцов больше, чем рядов.
    tree_ax = np.arange(used_trees)
    correction = diff_table[tree_ax[np.newaxis, :], leaf_idx[:, :used_trees]].sum(axis=1)
    return orig_pred + correction


def _xgb_predict_with_iter(self, X, *args, **kwargs):
    """Подменённый `predict`: использует только `iteration_range`-prefix
    деревьев."""

    booster = self.get_booster()
    iter_range = getattr(self, '_pruned_iter', None)
    if iter_range is None:
        return booster.predict(_xgb_dmatrix(X))
    return booster.predict(_xgb_dmatrix(X), iteration_range=iter_range)


def _xgb_dmatrix(X):
    import xgboost as xgb
    return xgb.DMatrix(X)


# =====================================================================
# Регистр всех 5 моделей
# =====================================================================

def build_all_handlers(
    *,
    cache_dir: Path,
    seq_splits: SeqSplits,
    tab_splits: TabularSplits,
    device: torch.device | str | None = None,
) -> list[BaseModelHandler]:
    """Удобный конструктор: возвращает список из 5 хэндлеров в фиксированном
    порядке (LR → XGBoost → GRU → CNN → Transformer).

    ``device``: устройство для seq-моделей (``"auto"``/``"cuda"``/``"cpu"``).
    Если не указано — автоматически CUDA при наличии, иначе CPU.  XGBoost
    также переключается на CUDA, если выбранный device — CUDA.  Linear
    Regression (sklearn) всегда работает на CPU.
    """

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)

    cache_dir = Path(cache_dir)
    return [
        LinearRegressionHandler(cache_dir, tab_splits),
        XGBoostHandler(cache_dir, tab_splits, device=device),
        GRUHandler(cache_dir, seq_splits, device=device),
        CNNHandler(cache_dir, seq_splits, device=device),
        TransformerHandler(cache_dir, seq_splits, device=device),
    ]


__all__ = [
    "CompactGRU",
    "CompactTransformer",
    "CompressionResult",
    "TabularSplits",
    "prepare_tabular_dataset",
    "train_seq_model",
    "BaseModelHandler",
    "SeqTorchHandler",
    "GRUHandler",
    "CNNHandler",
    "TransformerHandler",
    "LinearRegressionHandler",
    "XGBoostHandler",
    "build_all_handlers",
]
