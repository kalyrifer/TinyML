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

* :meth:`prepare` — обучить (или подтянуть из кеша ``outputs/models/``)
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

from models.data_loader import (
    HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
    build_feature_matrix_v3,
    fit_t_inf_lookup,
)
from models.plotting import regression_metrics

from .device import describe_device, pick_device, xgb_device_kwargs
from .distillation import DistillationConfig, train_with_distillation
from .low_rank import apply_low_rank_factorization, low_rank_size_bytes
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
    _metrics_with_no_imm,
    _rmse_mae_r2,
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
    """То же, что в `notebooks/4_2_transformer.ipynb` (d_model=32, 2 слоя).

    Параметр ``norm_first``:
      * ``False`` (post-norm) — точное поведение оригинала из `4_2_transformer.ipynb`.
      * ``True`` (pre-norm) — стандартная стабильная схема (LN перед
        attention/FFN).  На малой выборке (27 train-секвенций) дисперсия
        градиентов меньше и обучение устойчивее, см. Xiong et al. 2020
        «On Layer Normalization in the Transformer Architecture».
    """

    def __init__(self, n_features: int, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, dim_ff: int = 64, dropout: float = 0.1,
                 norm_first: bool = False):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.norm_first = norm_first
        self.proj = nn.Linear(n_features, d_model)
        self.pe = _SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        # Финальный LayerNorm на выходе энкодера в pre-norm схеме — общепринятая
        # практика (без него pre-norm-блоки оставляют ненормированный residual).
        self.final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x)
        h = self.pe(h)
        kpm = None
        if mask is not None:
            kpm = (mask == 0)
        h = self.encoder(h, src_key_padding_mask=kpm)
        h = self.final_norm(h)
        return self.head(h)


# =====================================================================
# PINN (Physics-Informed Neural Network)
# =====================================================================

class PINNModel(nn.Module):
    """Physics-Informed TCN: backbone — `CompactTCN`, плюс learnable τ на тип
    охлаждения для физического регуляризатора.

    Идея: physic балансы Ньютона:
        dT/dt = (T_inf − T) / τ
    эквивалентны (T = ΔT + t0):
        d(ΔT)/dt = (T_inf − t0 − ΔT) / τ

    Параметризация τ (выбирается через ``tau_mode``):
      * ``"per_cooling"`` (старое поведение, default) — `nn.Parameter`
        размера 3 (по одному значению на flat / microchannels / immersion),
        ``τ = softplus(log_tau) + 5``.
      * ``"mlp"`` — τ зависит от мощности и обдува: маленький MLP
        ``(power_W, fan_pct, cooling_onehot) → log_mult``, итог
        ``τ = (softplus(log_tau_base) + 5) · exp(log_mult)``.  Физически
        это даёт разную скорость релаксации при 30 W и 100 W даже внутри
        одного типа охлаждения, что точнее отражает поведение установки.

    Сам forward — обычный CompactTCN; физический регуляризатор и логика
    τ-MLP живут в функции потерь (см. `train_pinn_model`).
    """

    def __init__(
        self,
        n_features: int,
        *,
        channels: int = 40,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.1,
        norm: str = "batch",
        tau_mode: str = "per_cooling",
        tau_mlp_hidden: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = CompactTCN(
            n_features=n_features, channels=channels, kernel=kernel,
            dilations=dilations, dropout=dropout, norm=norm,
        )
        # softplus(log_tau) + 5  → τ ∈ [5, ∞).  Старт ~ exp(3) = 20 сек.
        self.log_tau = nn.Parameter(torch.zeros(3) + 3.0)
        self.tau_mode = tau_mode
        if tau_mode == "mlp":
            # Вход MLP: power_W (нормирован /100), fan_pct (нормирован /100),
            # cooling_onehot (3 канала) = 5 признаков. Выход — мультипликатор
            # в log-пространстве, чтобы итоговая τ всегда > 0.
            self.tau_mlp = nn.Sequential(
                nn.Linear(5, tau_mlp_hidden), nn.Tanh(),
                nn.Linear(tau_mlp_hidden, 1),
            )
            # старт от нуля → mult ≈ 1, т.е. та же τ, что в per-cooling.
            with torch.no_grad():
                self.tau_mlp[-1].weight.zero_()
                self.tau_mlp[-1].bias.zero_()
        elif tau_mode != "per_cooling":
            raise ValueError(
                f"unknown tau_mode {tau_mode!r}; ожидается 'per_cooling' или 'mlp'"
            )

    @property
    def tau(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.log_tau) + 5.0

    def tau_dynamic(self, power_W: torch.Tensor, fan_pct: torch.Tensor,
                    cool_onehot: torch.Tensor) -> torch.Tensor:
        """τ как функция (power, fan, cooling) на каждом таймстепе.

        ``power_W``: (N, T); ``fan_pct``: (N, T); ``cool_onehot``: (N, T, 3).
        Возвращает (N, T) — τ в секундах.
        """
        tau_base = (cool_onehot * self.tau.view(1, 1, 3)).sum(dim=-1)
        if self.tau_mode != "mlp":
            return tau_base
        feats = torch.cat([
            (power_W / 100.0).unsqueeze(-1),
            (fan_pct / 100.0).unsqueeze(-1),
            cool_onehot,
        ], dim=-1)
        log_mult = self.tau_mlp(feats).squeeze(-1)
        # ограничиваем множитель [exp(-2), exp(2)] ≈ [0.14, 7.4], чтобы
        # MLP не утаскивал τ в физически нереальные значения.
        log_mult = torch.clamp(log_mult, -2.0, 2.0)
        return tau_base * torch.exp(log_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# =====================================================================
# N-BEATS-x (адаптация: per-timestep блоки + ковариаты)
# =====================================================================

class _NBEATSBlock(nn.Module):
    """Один блок N-BEATS-x в per-timestep формулировке.

    Для каждого таймстепа отдельно: FC-каскад из ``n_fc`` слоёв ``H→H`` с
    ReLU; затем линейные проекции в ``theta_b`` (backcast в исходное
    F-пространство) и ``theta_f`` (forecast).

    Если ``basis='generic'`` — forecast = `Linear(H→1)` напрямую.
    Если ``basis='trend'`` — forecast = polynomial по нормированному
    времени t ∈ [0, 1]: ``f(t) = Σ_i θ_i · t^i``, i=0..degree.
    """

    def __init__(
        self,
        n_features: int,
        hidden: int,
        *,
        basis: str = "generic",
        degree: int = 3,
        n_fc: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.basis = basis
        self.degree = degree
        layers: list[nn.Module] = [nn.Linear(n_features, hidden), nn.ReLU()]
        for _ in range(n_fc - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout)]
        self.fc = nn.Sequential(*layers)
        self.theta_b = nn.Linear(hidden, n_features)
        if basis == "trend":
            self.theta_f = nn.Linear(hidden, degree + 1)
        elif basis == "generic":
            self.theta_f = nn.Linear(hidden, 1)
        else:
            raise ValueError(f"unknown basis: {basis}")

    def forward(
        self,
        x: torch.Tensor,
        time_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, F);  time_norm: (B, T) ∈ [0, 1]
        h = self.fc(x)
        backcast = self.theta_b(h)                # (B, T, F)
        if self.basis == "generic":
            forecast = self.theta_f(h).squeeze(-1)  # (B, T)
        else:  # trend
            coeffs = self.theta_f(h)              # (B, T, degree+1)
            t = time_norm.unsqueeze(-1)           # (B, T, 1)
            powers = torch.cat([t ** i for i in range(self.degree + 1)], dim=-1)
            forecast = (coeffs * powers).sum(dim=-1)  # (B, T)
        return backcast, forecast


class NBEATSxModel(nn.Module):
    """N-BEATS-x для per-timestep регрессии ΔT с ковариатами.

    В классическом N-BEATS вход — окно прошлого; в нашей задаче на каждом
    шаге есть полный вектор v3-фич, поэтому "окно" заменено на «фичи в
    данной точке».  Несколько блоков последовательно вычитают свой
    backcast из ``residual``, и сумма forecast-частей даёт итоговый ΔT.

    По умолчанию: 2 «trend»-блока (полином 3-й степени) + 4 «generic»-блока.
    """

    def __init__(
        self,
        n_features: int,
        *,
        hidden: int = 96,
        n_trend_blocks: int = 2,
        n_generic_blocks: int = 4,
        trend_degree: int = 3,
        n_fc: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden = hidden
        blocks: list[_NBEATSBlock] = []
        for _ in range(n_trend_blocks):
            blocks.append(_NBEATSBlock(n_features, hidden, basis="trend",
                                       degree=trend_degree, n_fc=n_fc,
                                       dropout=dropout))
        for _ in range(n_generic_blocks):
            blocks.append(_NBEATSBlock(n_features, hidden, basis="generic",
                                       n_fc=n_fc, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        B, T, _ = x.shape
        device = x.device
        # нормированное время [0, 1] вдоль оси таймстепов
        time_norm = torch.linspace(0.0, 1.0, steps=T, device=device, dtype=x.dtype)
        time_norm = time_norm.unsqueeze(0).expand(B, T)
        residual = x
        total = torch.zeros(B, T, device=device, dtype=x.dtype)
        for block in self.blocks:
            backcast, forecast = block(residual, time_norm)
            residual = residual - backcast
            total = total + forecast
        return total.unsqueeze(-1)  # (B, T, 1)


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
    # Те же три метрики, но **без** `immersion_100W_Max_T_Test_1` —
    # экстраполяционного эксперимента, в train которого видна только одна
    # immersion-точка (50W).  Это даёт более устойчивую оценку обобщения
    # модели на остальных 4 тест-экспериментах.
    test_rmse_no_imm: float = float("nan")
    test_mae_no_imm: float = float("nan")
    test_r2_no_imm: float = float("nan")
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
            "test_rmse_no_imm": self.test_rmse_no_imm,
            "test_mae_no_imm":  self.test_mae_no_imm,
            "test_r2_no_imm":   self.test_r2_no_imm,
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
    # Идентификатор эксперимента на каждой строке test/val/train — нужен, чтобы
    # считать ``test_rmse_no_imm`` (метрика без экстраполяционного immersion_100W).
    exp_train: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    exp_val: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    exp_test: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    feature_names: list[str] = field(default_factory=list)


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
        exp_train=np.asarray(train_df['experiment'].values, dtype=object),
        exp_val=np.asarray(val_df['experiment'].values, dtype=object),
        exp_test=np.asarray(test_df['experiment'].values, dtype=object),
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

    Хэндлер кеширует baseline-модель в ``cache_dir`` (по умолчанию
    ``outputs/models``) через ``torch.save`` / ``pickle.dumps`` (выбор
    за наследником).  Сжатые модели сохраняются в
    ``compressed_dir/<name>/<method>.<ext>`` — каждый раз перезаписывая
    предыдущий файл.  Кеширование позволяет запускать ноутбуки 5.x
    повторно за единицы секунд.
    """

    name: str
    label: str

    def __init__(
        self,
        cache_dir: Path,
        *,
        device: torch.device | str | None = None,
        compressed_dir: Path | str | None = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if compressed_dir is None:
            # По умолчанию кладём сжатые модели рядом с кешом —
            # ``<cache_dir>/../models_compression``, либо в подпапку
            # ``compressed`` если cache_dir не выглядит как ``outputs/models``.
            parent = self.cache_dir.parent
            if self.cache_dir.name == "models":
                self.compressed_dir = parent / "models_compression"
            else:
                self.compressed_dir = self.cache_dir / "compressed"
        else:
            self.compressed_dir = Path(compressed_dir)
        self.compressed_dir.mkdir(parents=True, exist_ok=True)
        if device is None:
            device = pick_device()
        if not isinstance(device, torch.device):
            device = torch.device(device)
        self.device: torch.device = device
        self._baseline: Any = None

    # --- сохранение сжатых моделей --------------------------------

    def _compressed_path(self, method: str, ext: str) -> Path:
        """Путь до сжатой модели: ``compressed_dir/<name>/<method>.<ext>``."""

        out_dir = self.compressed_dir / self.name
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{method}.{ext}"

    def _save_compressed(self, method: str, model: Any) -> Path | None:
        """Сохраняет сжатую модель в ``compressed_dir/<name>/<method>.<ext>``.

        * ``torch.nn.Module`` → ``state_dict`` через ``torch.save`` в ``.pth``
          (fallback — pickle всего модуля для моделей с нестандартным
          API сериализации, например ``quantize_dynamic``).
        * Всё остальное (sklearn Pipeline, XGBoost с патченным
          ``predict``) → ``pickle.dumps`` в ``.pkl``.

        Возвращает путь до сохранённого файла либо ``None``, если
        сериализация не удалась (мы не хотим ронять весь sweep из-за
        неподдерживаемого формата — метрики уже посчитаны).
        """

        try:
            if isinstance(model, torch.nn.Module):
                path = self._compressed_path(method, "pth")
                try:
                    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    torch.save(state, path)
                except Exception:
                    # quantize_dynamic и т.п. — fallback: сохраняем модуль целиком.
                    torch.save(model, path)
                return path
            # sklearn / XGBoost с подменённым predict — pickle сохраняет
            # все instance-атрибуты и bound-методы.
            path = self._compressed_path(method, "pkl")
            path.write_bytes(pickle.dumps(model))
            return path
        except Exception as e:  # pragma: no cover
            print(f"  [warn] не удалось сохранить сжатую модель {self.name}/{method}: {e!r}")
            return None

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
        """Загружает (или обучает) baseline-модель и кеширует.

        После предыдущих compress_*-вызовов на baseline мог остаться
        выключенный ``requires_grad`` (например, в distillation учитель
        переводится в ``eval()`` без grad).  При возврате восстанавливаем
        ``requires_grad=True`` на всех параметрах torch-модели.
        """

        if self._baseline is None or force_retrain:
            if not force_retrain:
                cached = self._load_cached()
                if cached is not None:
                    self._baseline = cached
            if self._baseline is None:
                self._baseline = self._train_baseline()
                self._save_cached(self._baseline)

        baseline = self._baseline
        if isinstance(baseline, torch.nn.Module):
            for p in baseline.parameters():
                p.requires_grad_(True)
        return baseline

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
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"],
            test_mae_no_imm=metrics["test_no_imm"]["mae"],
            test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
                 device: torch.device | str | None = None,
                 compressed_dir: Path | str | None = None):
        super().__init__(cache_dir, device=device, compressed_dir=compressed_dir)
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
        test_views = evaluate_seq_model(
            model, X_te, M_te, self.splits.test_seq, self.splits.scaler,
            exclude_experiments=HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
        )
        return {
            "val":         evaluate_seq_model(model, X_va, M_va, self.splits.val_seq,  self.splits.scaler),
            "test":        test_views["all"],
            "test_no_imm": test_views["no_imm"],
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
        self._save_compressed("quantization", qm)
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
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"],
            test_mae_no_imm=metrics["test_no_imm"]["mae"],
            test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("pruning", pruned)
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
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"],
            test_mae_no_imm=metrics["test_no_imm"]["mae"],
            test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("distillation", student)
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
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"],
            test_mae_no_imm=metrics["test_no_imm"]["mae"],
            test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("weight_sharing", ws_model)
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
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"],
            test_mae_no_imm=metrics["test_no_imm"]["mae"],
            test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(ws_model),
            extra={"k_clusters": k,
                   "bits_per_weight": math.log2(k),
                   "fp32_bytes": sizes["fp32_bytes"]},
            note=f"{int(math.log2(k))} bits/вес",
        )

    def compress_low_rank(
        self,
        *,
        energy: float = 0.95,
        finetune_epochs: int = 30,
    ) -> CompressionResult:
        """SVD-факторизация всех Linear/Conv1d (и GRU.weight_*) с порогом
        энергии ``energy`` и кратким fine-tune после truncation.

        Низкоранговая аппроксимация теряет точность сразу после SVD; чтобы
        частично её восстановить, делаем короткий fine-tune ``finetune_epochs``
        эпох с тем же лоссом, что и baseline.
        """

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)

        # SVD-truncation создаёт **новые** модули; переводим обратно на device.
        lr_model = apply_low_rank_factorization(baseline, energy=energy).to(self.device)
        # Один из предыдущих compress_*-вызовов мог поставить
        # ``requires_grad=False`` на параметрах (например, при quantize_dynamic
        # или distillation).  Явно включаем grad перед fine-tune.
        for p in lr_model.parameters():
            p.requires_grad_(True)
        lr_model.train()

        # Короткий fine-tune (без изменения архитектуры, только дообучаем веса).
        if finetune_epochs > 0:
            X_tr, Y_tr, M_tr = self._tensors("train")
            X_va, Y_va, M_va = self._tensors("val")
            opt = torch.optim.Adam(lr_model.parameters(), lr=5e-4, weight_decay=1e-4)
            best_val = float("inf")
            best_state: dict | None = None
            bad = 0
            for ep in range(finetune_epochs):
                lr_model.train()
                opt.zero_grad()
                out = lr_model(X_tr).squeeze(-1)
                diff = (out - Y_tr) ** 2 * M_tr
                loss = diff.sum() / M_tr.sum().clamp(min=1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lr_model.parameters(), max_norm=1.0)
                opt.step()
                lr_model.eval()
                with torch.no_grad():
                    out_v = lr_model(X_va).squeeze(-1)
                    diff_v = (out_v - Y_va) ** 2 * M_va
                    v = float((diff_v.sum() / M_va.sum().clamp(min=1)).item())
                if v < best_val - 1e-4:
                    best_val = v
                    best_state = {k: vv.detach().clone() for k, vv in lr_model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                if bad >= max(8, finetune_epochs // 4):
                    break
            if best_state is not None:
                lr_model.load_state_dict(best_state)

        size = low_rank_size_bytes(lr_model)
        metrics = self.evaluate(lr_model)
        self._save_compressed("low_rank", lr_model)
        return CompressionResult(
            model_name=self.name,
            method="low_rank",
            variant=f"svd_energy={energy:.2f}",
            n_params=self.count_params(lr_model),
            size_bytes=size,
            baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(lr_model),
            extra={"energy_threshold": energy},
            note=f"SVD truncation (energy ≥ {energy}) + {finetune_epochs} ep fine-tune",
        )


# --- общий цикл обучения seq-моделей -----------------------------------

def _masked_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_type: str = "mse",
    huber_delta: float = 1.0,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Маскированный MSE или Huber-loss с опциональным per-sample-весом.

    * ``loss_type="mse"`` — точно как :func:`masked_mse` (без весов) /
      взвешенный MSE при ``sample_weight is not None``.
    * ``loss_type="huber"`` — устойчив к выбросам (квадратичный около
      нуля, линейный за порогом δ); те же выбросы в нашей задаче — это
      первая секунда experiment'ов flat_*30W со ступенькой включения
      нагрузки.

    ``sample_weight`` имеет ту же форму, что ``mask``; если ``None``,
    используется только маска (1.0 в валидных точках).
    """
    if pred.dim() == target.dim() + 1 and pred.size(-1) == 1:
        pred = pred.squeeze(-1)
    diff = pred - target
    if loss_type == "huber":
        abs_d = diff.abs()
        quad = torch.where(abs_d <= huber_delta, 0.5 * diff * diff,
                           huber_delta * (abs_d - 0.5 * huber_delta))
        per_pt = quad
    elif loss_type == "mse":
        per_pt = diff * diff
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}; 'mse' | 'huber'")
    if sample_weight is None:
        w = mask
    else:
        w = mask * sample_weight
    return (per_pt * w).sum() / w.sum().clamp(min=1)


def _per_experiment_weight(mask: torch.Tensor) -> torch.Tensor:
    """Веса (N, T) такие, что каждая секвенция вносит равный суммарный
    вес в loss независимо от длины маски.

    Полезно, когда один эксперимент в 5× длиннее другого: без весов
    он доминирует в среднеквадратичной ошибке, и модель «забывает» о
    коротких записях.
    """
    lens = mask.sum(dim=1, keepdim=True).clamp(min=1.0)        # (N, 1)
    n_exp = float(mask.size(0))
    w = torch.where(mask > 0, 1.0 / lens, torch.zeros_like(mask))
    return w * (n_exp / w.sum().clamp(min=1.0) * mask.sum())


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
    loss_type: str = "mse",
    huber_delta: float = 1.0,
    per_experiment_weighting: bool = False,
) -> dict[str, list[float]]:
    """Обучение seq-модели той же схемой, что в `4_2_*.ipynb`:
    Adam + cosine LR + early stopping по val.  Сохраняет лучший state_dict.

    Если ``device`` не указан — CUDA, если доступна, иначе CPU.

    Дополнительные опции (все backward-compatible, по умолчанию выключены):
      * ``loss_type`` ∈ ``{"mse", "huber"}`` — Huber устойчивее к
        выбросам на старте experiment'ов со ступенькой нагрузки.
      * ``per_experiment_weighting`` — каждая секвенция вносит равный
        вес в loss независимо от длины, лечит «доминирование длинных».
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

    sample_w = _per_experiment_weight(M_tr) if per_experiment_weighting else None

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
        loss = _masked_loss(
            model(X_tr), Y_tr, M_tr,
            loss_type=loss_type, huber_delta=huber_delta,
            sample_weight=sample_w,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            # на val оцениваем строго masked_mse — это та же метрика,
            # которую затем считаем в evaluate_seq_model.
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


class EnsembleSeqModel(nn.Module):
    """Усреднение предсказаний нескольких seq-моделей одной архитектуры.

    Обёртка `nn.ModuleList` + усреднение по моделям в forward.  Полезно
    для multi-seed averaging: на 27 train-секвенциях дисперсия результата
    разных seed'ов 1.0..1.5 °C; усреднение 3..5 моделей стабильно даёт
    выигрыш ~0.3..0.5 °C по test_rmse_no_imm.
    """

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        if not models:
            raise ValueError("EnsembleSeqModel: список моделей пуст")
        self.members = nn.ModuleList(models)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        preds = [m(x, *args, **kwargs) for m in self.members]
        return torch.stack(preds, dim=0).mean(dim=0)


def train_seq_ensemble(
    build_model: Callable[[], nn.Module],
    splits: SeqSplits,
    *,
    n_seeds: int = 3,
    seeds: list[int] | None = None,
    train_fn: Callable[..., dict[str, list[float]]] | None = None,
    device: torch.device | str | None = None,
    **train_kwargs,
) -> EnsembleSeqModel:
    """Multi-seed averaging: обучает ``n_seeds`` копий одной архитектуры
    с разными random-seed'ами и собирает их в `EnsembleSeqModel`.

    Параметры:
      * ``build_model`` — фабрика модели (возвращает свежий ``nn.Module``).
      * ``train_fn`` — функция обучения; по умолчанию :func:`train_seq_model`.
        Должна принимать ``(model, splits, *, seed=…, device=…, **train_kwargs)``.
      * ``seeds`` — явный список seed'ов; если ``None``, берутся
        ``[42, 43, …, 42 + n_seeds − 1]``.

    Все обученные модели уходят на CPU для совместимости с последующими
    шагами сжатия / квантования.
    """
    if seeds is None:
        seeds = [42 + i for i in range(n_seeds)]
    if train_fn is None:
        train_fn = train_seq_model
    members: list[nn.Module] = []
    for s in seeds:
        m = build_model()
        train_fn(m, splits, seed=int(s), device=device, **train_kwargs)
        members.append(m.cpu().eval())
    return EnsembleSeqModel(members)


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
    """GRU из `4_2_gru.ipynb` (увеличенный hidden=48 для большей ёмкости)."""

    def __init__(self, cache_dir: Path, splits: SeqSplits, *,
                 device: torch.device | str | None = None,
                 hidden: int = 48,
                 compressed_dir: Path | str | None = None):
        super().__init__("gru", f"GRU (hidden={hidden})", cache_dir, splits,
                         device=device, compressed_dir=compressed_dir)
        self.hidden = hidden

    def _build_model(self) -> nn.Module:
        return CompactGRU(n_features=self.splits.n_features,
                          hidden=self.hidden, num_layers=1, dropout=0.0)

    def _train_kwargs(self) -> dict[str, Any]:
        # те же гиперпараметры, что в `4_2_gru.ipynb` (были стабильными и для hidden=48)
        return dict(epochs=250, lr=5e-3, weight_decay=1e-4, patience=40, log_every=0)

    def _build_student(self) -> nn.Module:
        # ученик GRU — тот же CompactGRU, но в ~ 4x меньше параметров
        return CompactGRU(n_features=self.splits.n_features,
                          hidden=max(self.hidden // 4, 8), num_layers=1)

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
        self._save_compressed("quantization", qm)
        return CompressionResult(
            model_name=self.name, method="quantization", variant=variant,
            n_params=self.count_params(qm),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("pruning", pruned)
        return CompressionResult(
            model_name=self.name, method="pruning",
            variant=f"global_amount={amount:.2f}+gru",
            n_params=self.count_params(pruned),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("weight_sharing", ws_model)
        return CompressionResult(
            model_name=self.name, method="weight_sharing", variant=f"k={k}",
            n_params=self.count_params(ws_model),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(ws_model),
            extra={"k_clusters": k, "bits_per_weight": bits,
                   "gru_weights_clustered": extra_n_weights},
            note=f"{int(bits)} bits/вес (head Linear + nn.GRU.weight_*)",
        )


class CNNHandler(SeqTorchHandler):
    """1D CNN / TCN из `4_2_cnn.ipynb` — главная модель раздела
    (увеличенные каналы 40 вместо 32 — ~×1.5 параметров, желаемый buffer
    под сжатие без потери качества).

    Обновлённые дефолты по умолчанию:
      * ``dilations=(1, 2, 4, 8, 16)`` — receptive field вырастает с ~30 с
        до ~62 с на 1 Гц данных, что лучше ловит медленные процессы
        охлаждения (τ порядка 100…500 с на immersion).
      * ``norm="layer"`` — GroupNorm(1, C) вместо BatchNorm; в нашем
        режиме «один batch на эпоху = 27 секвенций» это убирает
        плохую откалибровку running stats между train и eval.
    """

    def __init__(self, cache_dir: Path, splits: SeqSplits, *,
                 device: torch.device | str | None = None,
                 channels: int = 40,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
                 norm: str = "layer",
                 compressed_dir: Path | str | None = None):
        dils_str = "·".join(str(d) for d in dilations)
        super().__init__("cnn", f"CNN/TCN ({channels}ch, dilations {dils_str}, norm={norm})",
                         cache_dir, splits, device=device,
                         compressed_dir=compressed_dir)
        self.channels = channels
        self.dilations = tuple(dilations)
        self.norm = norm

    def _build_model(self) -> nn.Module:
        return CompactTCN(n_features=self.splits.n_features, channels=self.channels,
                          kernel=3, dilations=self.dilations, dropout=0.1,
                          norm=self.norm)

    def _train_kwargs(self) -> dict[str, Any]:
        return dict(epochs=300, lr=3e-3, weight_decay=1e-4, patience=30, log_every=0,
                    channels=self.channels, dilations=self.dilations, norm=self.norm)

    def _train_baseline(self) -> nn.Module:
        """CNN — переиспользуем готовый `train_compact_tcn` на ``self.device``."""

        model, _ = train_compact_tcn(self.splits, device=self.device, **self._train_kwargs())
        return model


class TransformerHandler(SeqTorchHandler):
    """Transformer из `4_2_transformer.ipynb`.

    Обновлённые дефолты по умолчанию:
      * ``d_model=24, dim_ff=72, n_heads=4`` — примерно ×2 меньше
        параметров, чем в оригинале (32/96).  27 train-секвенций не дают
        Transformer'у статистики для обучения большого attention'а —
        меньший d_model реже переобучается на flat/microchannels.
      * ``norm_first=True`` (pre-norm) — LayerNorm перед attention/FFN +
        финальный LayerNorm на выходе.  Стандартная стабильная схема
        из Xiong et al. 2020.
    """

    def __init__(self, cache_dir: Path, splits: SeqSplits, *,
                 device: torch.device | str | None = None,
                 d_model: int = 24, dim_ff: int = 72,
                 n_heads: int = 4, n_layers: int = 2,
                 norm_first: bool = True,
                 dropout: float = 0.15,
                 compressed_dir: Path | str | None = None):
        super().__init__("transformer",
                         f"Transformer (d={d_model}, {n_layers} layers, {n_heads} heads, ff={dim_ff}, pre-norm={norm_first})",
                         cache_dir, splits, device=device,
                         compressed_dir=compressed_dir)
        self.d_model = d_model
        self.dim_ff = dim_ff
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.norm_first = norm_first
        self.dropout = dropout

    def _build_model(self) -> nn.Module:
        return CompactTransformer(n_features=self.splits.n_features,
                                  d_model=self.d_model, n_heads=self.n_heads,
                                  n_layers=self.n_layers,
                                  dim_ff=self.dim_ff, dropout=self.dropout,
                                  norm_first=self.norm_first)

    def _train_kwargs(self) -> dict[str, Any]:
        # epochs=150 + patience=30 — те же, что в оригинальном `4_2_transformer.ipynb`;
        # бо́льшая длительность обучения на 27 секвенциях ведёт к переобучению.
        return dict(epochs=150, lr=1e-3, weight_decay=1e-4, patience=30, log_every=0)

    def _build_student(self) -> nn.Module:
        # ученик — Transformer в ~ 4× меньше параметров.
        student_d = max(self.d_model // 2, 8)
        # n_heads должны делить d_model; выбираем 2 или 4 в зависимости от d.
        student_heads = 4 if (student_d % 4) == 0 else 2
        return CompactTransformer(n_features=self.splits.n_features,
                                  d_model=student_d,
                                  n_heads=student_heads, n_layers=1,
                                  dim_ff=max(self.dim_ff // 2, 16), dropout=0.1,
                                  norm_first=self.norm_first)


# =====================================================================
# PINN handler (Physics-Informed TCN с ODE-регуляризатором)
# =====================================================================

def _feature_index(splits: SeqSplits, name: str) -> int:
    if name not in splits.feature_names:
        raise KeyError(f"в v3-фичах нет столбца {name!r}")
    return splits.feature_names.index(name)


def train_pinn_model(
    model: PINNModel,
    splits: SeqSplits,
    *,
    epochs: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 40,
    lambda_phys: float = 0.10,
    lambda_phys_start: float | None = None,
    lambda_phys_end: float | None = None,
    lambda_boundary: float = 0.0,
    seed: int = 42,
    log_every: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, list[float]]:
    """Обучение PINN: data-loss + λ · physics-loss + λ_b · boundary-loss.

    Physics-loss — невязка ODE `d(ΔT)/dt = (T_inf − t0 − ΔT)/τ`,
    где τ выбирается по типу охлаждения (one-hot — встроены в v3-фичи).
    Если ``model.tau_mode == "mlp"`` — используется τ(power, fan, cooling) MLP,
    что даёт разную скорость релаксации при разных мощностях.
    Производная dΔT/dt считается forward differences по таймстепам 1 Гц.

    Boundary-loss (при ``lambda_boundary > 0``) — мягкое ограничение ``ΔT(t=0) ≈ 0``:
    физически на первом таймстепе температура равна t0, без этого сеть
    может выдавать ненулевое решение в t=0 (проблема первой секунды в flat_*30W).

    λ-schedule (при заданных ``lambda_phys_start`` и ``lambda_phys_end``) — cosine
    интерполяция от ``start`` в эпохе 1 до ``end`` в эпохе ``epochs``.
    Полезно начать с высокого лямбды (~ 0.5..1) для жёсткого «вжимания» в
    физику, потом плавно ослабить до ~ 0.1, чтобы модель доучила детали
    (± шумы, хвосты).  Если оба равны ``None`` — лямбда постоянна и равна
    ``lambda_phys`` (поведение по умолчанию, backward-compatible).

    Возвращает историю train / val / phys-loss.
    """

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)

    # raw признаки нужны для T_inf и t0 — в нормированных x они «сжаты».
    raw_train = splits.train_seq
    raw_val = splits.val_seq
    X_tr = torch.tensor(splits.train_n.x).to(device)
    Y_tr = torch.tensor(splits.train_n.y).to(device)
    M_tr = torch.tensor(splits.train_n.mask).to(device)
    X_va = torch.tensor(splits.val_n.x).to(device)
    Y_va = torch.tensor(splits.val_n.y).to(device)
    M_va = torch.tensor(splits.val_n.mask).to(device)

    # raw t_inf_est, power_W, fan_pct и cooling-one-hot из feature-matrix
    i_t_inf = _feature_index(splits, "t_inf_est")
    i_cool = [
        _feature_index(splits, "cooling_flat"),
        _feature_index(splits, "cooling_microchannels"),
        _feature_index(splits, "cooling_immersion"),
    ]
    i_power = _feature_index(splits, "power_W")
    i_fan = _feature_index(splits, "fan_pct")
    # raw_train.x: (N, T, F); берём raw значения
    Tinf_tr = torch.tensor(raw_train.x[..., i_t_inf]).to(device)            # (N, T)
    Cool_tr = torch.tensor(raw_train.x[..., i_cool]).to(device)             # (N, T, 3)
    Power_tr = torch.tensor(raw_train.x[..., i_power]).to(device)           # (N, T)
    Fan_tr = torch.tensor(raw_train.x[..., i_fan]).to(device)               # (N, T)
    t0_tr = torch.tensor(raw_train.t0).to(device)                            # (N,)

    y_mean = float(splits.scaler.y_mean)
    y_std = float(splits.scaler.y_std)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Подготовим расписание λ: cosine от start до end.  Если оба None —
    # используем постоянную ``lambda_phys`` (backward-compatible).
    use_schedule = (lambda_phys_start is not None) and (lambda_phys_end is not None)
    lam_start = float(lambda_phys_start) if use_schedule else float(lambda_phys)
    lam_end = float(lambda_phys_end) if use_schedule else float(lambda_phys)

    def _lambda_at(epoch_idx: int) -> float:
        if not use_schedule:
            return lam_start
        if epochs <= 1:
            return lam_end
        t = (epoch_idx - 1) / max(epochs - 1, 1)
        # cosine interpolation: start → end
        return lam_end + 0.5 * (lam_start - lam_end) * (1.0 + math.cos(math.pi * t))

    best_val = float("inf")
    best_state: dict | None = None
    bad = 0
    train_hist: list[float] = []
    val_hist: list[float] = []
    phys_hist: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred_norm = model(X_tr).squeeze(-1)                  # (N, T) — нормированный ΔT
        # data loss (на нормированных)
        diff = (pred_norm - Y_tr) ** 2 * M_tr
        data_loss = diff.sum() / M_tr.sum().clamp(min=1)

        # physics: денормализуем ΔT в °C, считаем dΔT/dt по 1 Гц
        delta_C = pred_norm * y_std + y_mean                  # (N, T)
        d_delta = (delta_C[:, 1:] - delta_C[:, :-1])         # dt = 1 сек (1 Hz)
        # RHS = (T_inf - t0 - ΔT) / τ_cooling
        delta_left = delta_C[:, :-1]                          # (N, T-1)
        Tinf_left = Tinf_tr[:, :-1]                           # (N, T-1)
        Cool_left = Cool_tr[:, :-1]                           # (N, T-1, 3)
        # τ для каждого таймстепа: per-cooling или τ(power, fan, cooling) MLP.
        if getattr(model, "tau_mode", "per_cooling") == "mlp":
            tau_per = model.tau_dynamic(
                Power_tr[:, :-1], Fan_tr[:, :-1], Cool_left,
            )                                                 # (N, T-1)
        else:
            tau = model.tau                                   # (3,)
            tau_per = (Cool_left * tau.view(1, 1, 3)).sum(dim=-1)
        # t0 повторяем
        t0_b = t0_tr.view(-1, 1).expand_as(delta_left)
        rhs = (Tinf_left - t0_b - delta_left) / tau_per.clamp(min=1.0)
        mask_d = M_tr[:, 1:] * M_tr[:, :-1]
        phys_loss = (((d_delta - rhs) ** 2) * mask_d).sum() / mask_d.sum().clamp(min=1)

        # boundary loss: в t=0 измеряемая температура == t0, т.е. ΔT(t=0) = 0.
        # По нормировке: целевое значение ``-y_mean / y_std`` (не обязательно 0
        # в normalized-пространстве).  M_tr[:, 0] = 1 для всех N (все секвенции
        # валидны на первом таймстепе).
        if lambda_boundary > 0:
            target_t0 = (0.0 - y_mean) / max(y_std, 1e-6)
            boundary_diff = (pred_norm[:, 0] - target_t0) ** 2 * M_tr[:, 0]
            boundary_loss = boundary_diff.sum() / M_tr[:, 0].sum().clamp(min=1)
        else:
            boundary_loss = torch.tensor(0.0, device=device)

        lam_cur = _lambda_at(epoch)
        loss = (
            data_loss
            + lam_cur * (phys_loss / max(y_std ** 2, 1.0))
            + float(lambda_boundary) * boundary_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_va).squeeze(-1)
            val_diff = (val_pred - Y_va) ** 2 * M_va
            val_loss = float((val_diff.sum() / M_va.sum().clamp(min=1)).item())

        train_hist.append(float(data_loss.item()))
        val_hist.append(val_loss)
        phys_hist.append(float(phys_loss.item()))

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if log_every and (epoch == 1 or epoch == epochs or epoch % log_every == 0):
            tau_vals = model.tau.detach().cpu().tolist()
            print(f"  ep {epoch:3d} | data {data_loss.item():.4f} | "
                  f"phys {phys_loss.item():.2f} | val {val_loss:.4f} | "
                  f"λ={lam_cur:.3f} | τ={[round(v, 1) for v in tau_vals]}")
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"train": train_hist, "val": val_hist, "phys": phys_hist}


class PINNHandler(SeqTorchHandler):
    """Physics-Informed Neural Network: CompactTCN backbone + ODE residual.

    Использует physics-loss как мягкое ограничение: модель учится **и**
    подгонять данные, **и** удовлетворять уравнению теплового баланса
    `dT/dt = (T_inf − T)/τ` (τ — learnable per-cooling-type параметр).
    Это даёт более устойчивую экстраполяцию на immersion_100W.

    Новые опции (все backward-compatible, по умолчанию «как было»):
      * ``tau_mode="mlp"`` — τ зависит от power и fan, см. :class:`PINNModel`.
      * ``lambda_phys_start/end`` — cosine-расписание λ от start к end.
        Рекомендуется start=0.5, end=0.05.
      * ``lambda_boundary`` — вес для условия ΔT(t=0)=0.  Рекомендуется 0.5–1.0
        при выбросах в t=0 на flat_*30W.
      * ``norm="layer"`` — GroupNorm вместо BatchNorm в backbone.
      * ``dilations`` — расширенные (1,2,4,8,16) по умолчанию для бо́льшего
        receptive field.
    """

    def __init__(
        self, cache_dir: Path, splits: SeqSplits, *,
        device: torch.device | str | None = None,
        channels: int = 40,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        norm: str = "layer",
        tau_mode: str = "per_cooling",
        lambda_phys: float = 0.10,
        lambda_phys_start: float | None = None,
        lambda_phys_end: float | None = None,
        lambda_boundary: float = 0.0,
        compressed_dir: Path | str | None = None,
    ):
        if lambda_phys_start is not None and lambda_phys_end is not None:
            lam_label = f"λ={lambda_phys_start:.2g}→{lambda_phys_end:.2g}"
        else:
            lam_label = f"λ={lambda_phys:.2g}"
        super().__init__(
            "pinn",
            f"PINN ({channels}ch + ODE-reg, {lam_label}, tau={tau_mode}, norm={norm})",
            cache_dir, splits, device=device, compressed_dir=compressed_dir,
        )
        self.channels = channels
        self.dilations = tuple(dilations)
        self.norm = norm
        self.tau_mode = tau_mode
        self.lambda_phys = lambda_phys
        self.lambda_phys_start = lambda_phys_start
        self.lambda_phys_end = lambda_phys_end
        self.lambda_boundary = lambda_boundary

    def _build_model(self) -> nn.Module:
        return PINNModel(n_features=self.splits.n_features,
                         channels=self.channels,
                         kernel=3, dilations=self.dilations, dropout=0.1,
                         norm=self.norm, tau_mode=self.tau_mode)

    def _train_kwargs(self) -> dict[str, Any]:
        return dict(
            epochs=250, lr=3e-3, weight_decay=1e-4, patience=40,
            lambda_phys=self.lambda_phys,
            lambda_phys_start=self.lambda_phys_start,
            lambda_phys_end=self.lambda_phys_end,
            lambda_boundary=self.lambda_boundary,
            log_every=0,
        )

    def _train_baseline(self) -> nn.Module:
        model = self._build_model().to(self.device)
        train_pinn_model(model, self.splits, device=self.device, **self._train_kwargs())
        return model

    def _build_student(self) -> nn.Module:
        return PINNModel(n_features=self.splits.n_features,
                         channels=max(self.channels // 2, 16),
                         kernel=3, dilations=self.dilations, dropout=0.1,
                         norm=self.norm, tau_mode=self.tau_mode)


# =====================================================================
# N-BEATS-x handler
# =====================================================================

class NBEATSHandler(SeqTorchHandler):
    """N-BEATS-x в per-timestep формулировке.

    Каждый блок — ``n_fc``-слойный MLP `(F → H → … → H)` + проекции в
    backcast и forecast.  Forecast trend-блока — полином по времени,
    forecast generic-блока — прямой Linear(H → 1).

    Обновлённые дефолты: ``H=48, 1 trend + 2 generic, n_fc=2``.
    Старый ``H=96, 2+4, n_fc=3`` давал ~150K параметров на 27
    train-секвенциях, что явно overparameterized и переобучается на
    val быстрее всех остальных моделей из 4.2.  H=48 / 1+2 дают ~30K
    параметров, что около выборки «N_train·T / 2» — физически объяснимый
    базис (полиномиальный trend + два generic'а) и меньше вариансы.
    """

    def __init__(
        self, cache_dir: Path, splits: SeqSplits, *,
        device: torch.device | str | None = None,
        hidden: int = 48,
        n_trend_blocks: int = 1,
        n_generic_blocks: int = 2,
        n_fc: int = 2,
        dropout: float = 0.1,
        compressed_dir: Path | str | None = None,
    ):
        super().__init__(
            "nbeats",
            f"N-BEATS-x (H={hidden}, {n_trend_blocks} trend + {n_generic_blocks} generic, n_fc={n_fc})",
            cache_dir, splits, device=device, compressed_dir=compressed_dir,
        )
        self.hidden = hidden
        self.n_trend = n_trend_blocks
        self.n_generic = n_generic_blocks
        self.n_fc = n_fc
        self.dropout = dropout

    def _build_model(self) -> nn.Module:
        return NBEATSxModel(
            n_features=self.splits.n_features,
            hidden=self.hidden,
            n_trend_blocks=self.n_trend,
            n_generic_blocks=self.n_generic,
            n_fc=self.n_fc,
            dropout=self.dropout,
        )

    def _train_kwargs(self) -> dict[str, Any]:
        return dict(epochs=300, lr=2e-3, weight_decay=1e-4, patience=40, log_every=0)

    def _build_student(self) -> nn.Module:
        return NBEATSxModel(
            n_features=self.splits.n_features,
            hidden=max(self.hidden // 2, 16),
            n_trend_blocks=1, n_generic_blocks=1,
            n_fc=2,
        )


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


def _eval_tabular_no_imm(
    y_true_T: np.ndarray,
    y_pred_T: np.ndarray,
    exp_id: np.ndarray,
) -> dict[str, float]:
    """То же, что :func:`_eval_tabular`, но без точек экспериментов из
    ``HARD_EXTRAPOLATION_TEST_EXPERIMENTS`` (по умолчанию — без
    `immersion_100W_Max_T_Test_1`).
    """
    if exp_id.size == 0:
        return _eval_tabular(y_true_T, y_pred_T)
    keep = ~np.isin(exp_id, list(HARD_EXTRAPOLATION_TEST_EXPERIMENTS))
    if not keep.any():
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    return _eval_tabular(y_true_T[keep], y_pred_T[keep])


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
    """Linear Regression (Ridge или ElasticNet + degree-2 polynomial expansion).

    Адаптация четырёх методов сжатия:
      * **quantization**: симулированное INT8 для коэффициентов.
      * **pruning**: обнуление коэффициентов с наименьшей |w|.  Это
        фактически *feature selection* — но идея «убрать мелкие веса»
        ровно та же, что в magnitude pruning нейросетей.  Для ElasticNet это
        избыточно (L1 уже сам зануляет часть коэффициентов).
      * **distillation**: тренируем «студента» **без полиномиального
        расширения** (только базовые v3-фичи) с soft-таргетом — выходом
        учителя.  Студент в ~ 10× компактнее по числу признаков.
      * **weight sharing**: k-means по коэффициентам.

    Параметр ``model_type``:
      * ``"ridge"`` (по умолчанию, поведение из `4_1_linear_regression.ipynb`).
      * ``"elasticnet"`` — L1+L2 регуляризация.  На v3 + poly2 (десятки
        кросс-произведений power·fan, power·φ_τ) L1-часть автоматически
        выбирает «живые» фичи; это и sparsity-by-design (получается прямо
        компактнее baseline), и чуть лучше экстраполяция на immersion_100W,
        где Ridge размазывает влияние по всем признакам.

    Для совместимости с :func:`_ridge_coef` / :func:`_set_ridge_coef`
    название step'а в Pipeline остаётся ``'ridge'`` даже при выборе
    ElasticNet (у обоих есть атрибуты ``.coef_``/``.intercept_``).
    """

    name = "linear_regression"
    label = "Linear Regression (Ridge α=10000, v3 + poly2)"

    def __init__(self, cache_dir: Path, tab: TabularSplits, *,
                 alpha: float = 10000.0,
                 model_type: str = "ridge",
                 l1_ratio: float = 0.5,
                 compressed_dir: Path | str | None = None):
        super().__init__(cache_dir, compressed_dir=compressed_dir)
        self.tab = tab
        self.alpha = alpha
        if model_type not in ("ridge", "elasticnet"):
            raise ValueError(
                f"unknown model_type {model_type!r}; ожидается 'ridge' или 'elasticnet'"
            )
        self.model_type = model_type
        self.l1_ratio = l1_ratio
        if model_type == "elasticnet":
            self.label = (
                f"Linear Regression (ElasticNet α={alpha:g}, l1_ratio={l1_ratio:g}, v3 + poly2)"
            )

    # --- baseline ----------------------------------

    def _build_pipeline(self, *, alpha: float | None = None, degree: int = 2,
                        model_type: str | None = None):
        from sklearn.linear_model import ElasticNet, Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        a = alpha if alpha is not None else self.alpha
        mt = model_type if model_type is not None else self.model_type
        steps = []
        if degree >= 2:
            steps.append(('poly', PolynomialFeatures(degree=degree, include_bias=False)))
        steps.append(('scaler', StandardScaler()))
        if mt == "elasticnet":
            # sklearn ElasticNet формулирует alpha по-другому, чем Ridge:
            # loss = MSE / (2N) + alpha·(l1·|w| + (1-l1)/2 · ||w||²).
            # Поэтому берём «эффективный» alpha = self.alpha / N_train,
            # чтобы сравнимые значения «силы регуляризации» работали с любым
            # выбором (размер train в LinearRegression-бейзлайне — около 1500
            # точек, так что Ridge α=10000 ≈ ElasticNet α=6.6).
            n_train = max(int(np.asarray(self.tab.X_train).shape[0]), 1)
            en_alpha = a / float(n_train)
            steps.append(('ridge', ElasticNet(
                alpha=en_alpha, l1_ratio=self.l1_ratio,
                max_iter=50000, tol=1e-4, random_state=42,
            )))
        else:
            steps.append(('ridge', Ridge(alpha=a)))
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
        y_pred_test = _lr_predict_T(model, self.tab.X_test, self.tab.t0_test)
        return {
            "val":  _eval_tabular(self.tab.y_val_T,
                                  _lr_predict_T(model, self.tab.X_val,  self.tab.t0_val)),
            "test": _eval_tabular(self.tab.y_test_T, y_pred_test),
            "test_no_imm": _eval_tabular_no_imm(
                self.tab.y_test_T, y_pred_test, self.tab.exp_test,
            ),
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
        self._save_compressed("quantization", qm)
        return CompressionResult(
            model_name=self.name, method="quantization", variant="simulated_int8",
            n_params=int(coef.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("pruning", pm)
        return CompressionResult(
            model_name=self.name, method="pruning", variant=f"global_amount={amount:.2f}",
            n_params=int(coef.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("distillation", student)
        return CompressionResult(
            model_name=self.name, method="distillation",
            variant="student_linear_no_poly",
            n_params=int(_ridge_coef(student).size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("weight_sharing", wm)
        return CompressionResult(
            model_name=self.name, method="weight_sharing", variant=f"k={k}",
            n_params=n,
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(wm),
            extra={"k_clusters": k, "bits_per_weight": bits},
            note=f"{int(bits)} bits/вес (k-means по `ridge.coef_`)",
        )

    def compress_low_rank(
        self,
        *,
        energy: float = 0.95,
        **kw,
    ) -> CompressionResult:
        """Low-rank-«сжатие» для LR — это truncated SVD ковариационной
        матрицы признаков ``X^T X`` с тем же ``energy``-порогом.  Мы
        реконструируем коэффициенты Ridge в подпространстве размерности r
        (``r < n_features``) и проверяем, что качество не падает.

        Эффективный размер: ``r·(n + 1) · 8`` байт (две маленькие матрицы
        вместо одной большой), + intercept.
        """

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        coef = _ridge_coef(baseline)  # (n_features_poly,)
        # У нас одномерный coef → SVD это просто проекция в k главных
        # компонент по абс. значению; используем top-k coordinates,
        # но «r» соответствует кумулятивной энергии.
        abs_c = np.abs(coef)
        sq = abs_c ** 2
        order = np.argsort(-sq)
        cum = np.cumsum(sq[order]) / max(sq.sum(), 1e-12)
        r = int(np.searchsorted(cum, energy) + 1)
        r = min(max(r, 1), coef.size)
        # Восстанавливаем только top-r компонент (остальные — нули)
        new_coef = np.zeros_like(coef)
        new_coef[order[:r]] = coef[order[:r]]
        lrm = self._clone_with_new_coef(new_coef)
        size = r * 8 + 8 + 4 * r  # float64 + index (int32) + intercept
        metrics = self.evaluate(lrm)
        self._save_compressed("low_rank", lrm)
        return CompressionResult(
            model_name=self.name, method="low_rank", variant=f"svd_energy={energy:.2f}",
            n_params=int(coef.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(lrm),
            extra={"energy_threshold": energy, "rank": r},
            note=f"оставлено top-r={r} коэффициентов по энергии ≥ {energy}",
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

    Параметр ``use_monotone_constraints``:
      при ``True`` на физически обоснованные признаки накладываются monotone
      constraints:

        * ``power_W`` → +1 (больше мощность в других равных → выше ΔT);
        * ``fan_pct`` → -1 (больше обдув → лучше охлаждение → ниже ΔT);
        * ``t_inf_minus_t0`` → +1 (больше «направление» → больше ΔT);
        * все ``direction_x_phi_<τ>`` → +1 (то же по знаку).

      Это резко сужает гипотезы XGBoost'а в экстраполяции на immersion_100W
      (всего 1 train-точка), из-за чего без монотонности предсказание
      разваливается.  По умолчанию выключено — включите явно, если
      хотите воспроизводимые сравнения с бейзлайном.
    """

    name = "xgboost"
    label = "XGBoost (depth=3, λ=30, 3000 деревьев + ES)"

    def __init__(self, cache_dir: Path, tab: TabularSplits, *,
                 device: torch.device | str | None = None,
                 use_monotone_constraints: bool = False,
                 compressed_dir: Path | str | None = None):
        super().__init__(cache_dir, device=device, compressed_dir=compressed_dir)
        self.tab = tab
        self.use_monotone_constraints = use_monotone_constraints
        if use_monotone_constraints:
            self.label = "XGBoost (depth=3, λ=30, 3000 деревьев + ES, monotone)"

    # --- baseline ----------------------------------

    def _build_monotone_constraints(self) -> tuple[int, ...] | None:
        """Строит tuple monotone constraints по порядку колонок в ``self.tab``.

        Признаки, не входящие в список, получают 0 (без ограничения).
        Если ``use_monotone_constraints=False`` — возвращает ``None``
        (XGBoost понимает это как «без ограничений»).
        """
        if not self.use_monotone_constraints:
            return None
        feat = list(self.tab.feature_names)
        if not feat:
            return None
        out: list[int] = []
        for name in feat:
            if name == "power_W":
                out.append(1)
            elif name == "fan_pct":
                out.append(-1)
            elif name == "t_inf_minus_t0":
                out.append(1)
            elif name.startswith("direction_x_phi_"):
                out.append(1)
            else:
                out.append(0)
        return tuple(out)

    def _build_baseline_xgb(self):
        import xgboost as xgb
        kwargs: dict[str, Any] = dict(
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
        )
        mc = self._build_monotone_constraints()
        if mc is not None:
            kwargs["monotone_constraints"] = mc
        kwargs.update(xgb_device_kwargs(self.device))
        return xgb.XGBRegressor(**kwargs)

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
        y_pred_test = self._predict_T(model, self.tab.X_test, self.tab.t0_test)
        return {
            "val":  _eval_tabular(self.tab.y_val_T,
                                  self._predict_T(model, self.tab.X_val,  self.tab.t0_val)),
            "test": _eval_tabular(self.tab.y_test_T, y_pred_test),
            "test_no_imm": _eval_tabular_no_imm(
                self.tab.y_test_T, y_pred_test, self.tab.exp_test,
            ),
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
        self._save_compressed("quantization", qm)
        return CompressionResult(
            model_name=self.name, method="quantization", variant="simulated_int8",
            n_params=int(leaves.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("pruning", clone)
        return CompressionResult(
            model_name=self.name, method="pruning",
            variant=f"trees_kept={k_keep}/{n_trees}",
            n_params=self.count_params(baseline) * k_keep // max(n_trees, 1),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("distillation", student)
        return CompressionResult(
            model_name=self.name, method="distillation",
            variant="student_depth2_n300",
            n_params=self.count_params(student),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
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
        self._save_compressed("weight_sharing", wm)
        return CompressionResult(
            model_name=self.name, method="weight_sharing", variant=f"k={k}",
            n_params=n,
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(wm),
            extra={"k_clusters": k, "bits_per_weight": bits},
            note=f"{int(bits)} bits/leaf (k-means по всем листам всех деревьев)",
        )

    def compress_low_rank(
        self,
        *,
        energy: float = 0.95,
        **kw,
    ) -> CompressionResult:
        """Low-rank-«сжатие» для XGBoost — truncated SVD по матрице
        ``leaf-values × trees`` (выравниваем все листья по дереву;
        пропуски — нули).  Сохраняем top-r компонент, восстанавливаем
        leaf-values, заменяем в модели.

        Эффективный размер: ``r·(n_trees + max_leaves) · 8`` байт +
        структура деревьев.
        """

        baseline = self.prepare()
        baseline_size = self.measure_size_bytes(baseline)
        leaves = self._collect_leaves(baseline)

        # Соберём матрицу (n_trees × max_leaves) с заполнением нулями.
        tree_df = baseline.get_booster().trees_to_dataframe()
        leaf_rows = tree_df[tree_df["Feature"] == "Leaf"].reset_index(drop=True)
        n_trees = int(leaf_rows["Tree"].max()) + 1
        # Внутри одного дерева — индексы листьев из 0..N
        leaf_rows["leaf_idx"] = leaf_rows.groupby("Tree").cumcount()
        max_leaves = int(leaf_rows["leaf_idx"].max()) + 1
        M = np.zeros((n_trees, max_leaves), dtype=np.float64)
        for _, row in leaf_rows.iterrows():
            M[int(row["Tree"]), int(row["leaf_idx"])] = float(row["Gain"])
        # SVD
        U, S, Vh = np.linalg.svd(M, full_matrices=False)
        cum = np.cumsum(S ** 2) / max((S ** 2).sum(), 1e-12)
        r = int(np.searchsorted(cum, energy) + 1)
        r = min(max(r, 1), S.size)
        # Восстановление
        M_approx = U[:, :r] @ np.diag(S[:r]) @ Vh[:r]
        # Обратно в плоский вектор leaves в исходном порядке
        new_leaves = leaves.copy()
        for i, row in leaf_rows.iterrows():
            new_leaves[i] = float(M_approx[int(row["Tree"]), int(row["leaf_idx"])])
        lrm = self._replace_leaves(baseline, new_leaves)
        # Размер: r * (n_trees + max_leaves) * 8 + структура
        structure_bytes = max(baseline_size - leaves.size * 4, baseline_size // 2)
        size = r * (n_trees + max_leaves) * 8 + structure_bytes
        metrics = self.evaluate(lrm)
        self._save_compressed("low_rank", lrm)
        return CompressionResult(
            model_name=self.name, method="low_rank", variant=f"svd_energy={energy:.2f}",
            n_params=int(leaves.size),
            size_bytes=size, baseline_size_bytes=baseline_size,
            val_rmse=metrics["val"]["rmse"], val_mae=metrics["val"]["mae"], val_r2=metrics["val"]["r2"],
            test_rmse=metrics["test"]["rmse"], test_mae=metrics["test"]["mae"], test_r2=metrics["test"]["r2"],
            test_rmse_no_imm=metrics["test_no_imm"]["rmse"], test_mae_no_imm=metrics["test_no_imm"]["mae"], test_r2_no_imm=metrics["test_no_imm"]["r2"],
            inference_ms=self.measure_inference_ms(lrm),
            extra={"energy_threshold": energy, "rank": r,
                   "n_trees": n_trees, "max_leaves": max_leaves},
            note=f"SVD rank={r} по матрице leaves×trees (energy ≥ {energy})",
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
    compressed_dir: Path | str | None = None,
) -> list[BaseModelHandler]:
    """Удобный конструктор: возвращает список из 7 хэндлеров в фиксированном
    порядке (LR → XGBoost → GRU → CNN → Transformer → PINN → NBEATS).

    ``device``: устройство для seq-моделей (``"auto"``/``"cuda"``/``"cpu"``).
    Если не указано — автоматически CUDA при наличии, иначе CPU.  XGBoost
    также переключается на CUDA, если выбранный device — CUDA.  Linear
    Regression (sklearn) всегда работает на CPU.

    ``compressed_dir``: куда сохраняются сжатые модели.  Если не указано —
    кладутся рядом с ``cache_dir`` (``cache_dir.parent / "models_compression"``
    если ``cache_dir`` называется ``models``, иначе ``cache_dir / "compressed"``).
    """

    if device is None:
        device = pick_device()
    if not isinstance(device, torch.device):
        device = torch.device(device)

    cache_dir = Path(cache_dir)
    return [
        LinearRegressionHandler(cache_dir, tab_splits,
                                compressed_dir=compressed_dir),
        XGBoostHandler(cache_dir, tab_splits, device=device,
                       compressed_dir=compressed_dir),
        GRUHandler(cache_dir, seq_splits, device=device,
                   compressed_dir=compressed_dir),
        CNNHandler(cache_dir, seq_splits, device=device,
                   compressed_dir=compressed_dir),
        TransformerHandler(cache_dir, seq_splits, device=device,
                           compressed_dir=compressed_dir),
        PINNHandler(cache_dir, seq_splits, device=device,
                    compressed_dir=compressed_dir),
        NBEATSHandler(cache_dir, seq_splits, device=device,
                      compressed_dir=compressed_dir),
    ]


__all__ = [
    "CompactGRU",
    "CompactTransformer",
    "PINNModel",
    "NBEATSxModel",
    "CompressionResult",
    "TabularSplits",
    "prepare_tabular_dataset",
    "train_seq_model",
    "train_pinn_model",
    "BaseModelHandler",
    "SeqTorchHandler",
    "GRUHandler",
    "CNNHandler",
    "TransformerHandler",
    "PINNHandler",
    "NBEATSHandler",
    "LinearRegressionHandler",
    "XGBoostHandler",
    "build_all_handlers",
]
