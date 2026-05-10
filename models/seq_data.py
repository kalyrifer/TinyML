"""Подготовка данных для современных компактных моделей (GRU / CNN / Transformer).

В отличие от линейной регрессии и XGBoost, у которых вход — отдельная строка,
здесь мы превращаем датасет в последовательности «один эксперимент = одна
последовательность».  Каждый эксперимент даунсэмплится до фиксированной частоты
(по умолчанию 1 Гц), для каждого таймстепа собираются:

  * физически осмысленные признаки v2 (см. ``build_feature_matrix_v2``):
    ``power_W, fan_pct, t0_C, log_time, phi_τ, cooling_*, power_x_*, ...``,
  * целевая величина — остаточная температура ``ΔT = T − T0``.

Последовательности разной длины упаковываются в общий тензор с маской.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_loader import build_feature_matrix_v2, build_feature_matrix_v3


@dataclass
class SequenceBatch:
    """Тензоры одного «батча» последовательностей.

    Все массивы — numpy-формы; в ноутбуках они оборачиваются в torch.tensor.
    """

    x: np.ndarray            # (N, T, F)  входные признаки
    y: np.ndarray            # (N, T)     ΔT = T − T0
    mask: np.ndarray         # (N, T)     1 — реальный таймстеп, 0 — паддинг
    t0: np.ndarray           # (N,)       начальная температура каждого эксперимента
    time_s: np.ndarray       # (N, T)     время в секундах (для построения графиков)
    experiments: list[str]   # имена экспериментов в порядке оси N
    feature_names: list[str] # имена столбцов оси F


def _downsample_one_hz(df_exp: pd.DataFrame, target_hz: float) -> pd.DataFrame:
    """Берёт первую строку из каждого временного бакета 1/target_hz секунд."""
    if target_hz <= 0:
        return df_exp.reset_index(drop=True)
    bucket = (df_exp["time_s"].astype(float).values * target_hz).astype(int)
    return df_exp.assign(_b=bucket).groupby("_b", as_index=False).first().drop(columns="_b")


def build_sequences(
    df: pd.DataFrame,
    target_hz: float = 1.0,
    feature_columns: list[str] | None = None,
    t_inf_lookup=None,
) -> SequenceBatch:
    """Превращает «длинный» DataFrame в батч последовательностей.

    Параметры
    ---------
    df
        Уже разделённый набор (например, train / val / test).
    target_hz
        До какой частоты даунсэмплить каждый эксперимент.  При 1 Гц
        самая длинная запись (~830 с) даёт ~830 таймстепов — этого хватает
        для GRU / CNN / Transformer и не упирается в память.
    feature_columns
        Если задано, отбираем именно эти столбцы (порядок сохраняется).
        Иначе берутся все столбцы из ``build_feature_matrix_v2`` (v2)
        или ``build_feature_matrix_v3`` (v3, если задан ``t_inf_lookup``).
    t_inf_lookup
        Если передан ``TInfLookup`` (см. ``data_loader.fit_t_inf_lookup``),
        используется ``build_feature_matrix_v3`` вместо v2.  Это добавляет
        симметричные direction-фичи `(T_inf_est − t0) · phi_τ`, которые
        одинаково хорошо описывают и нагрев, и остывание.  ``T_inf_est``
        оценивается отдельным регрессором только по train-данным.
    """
    if "experiment" not in df.columns:
        raise ValueError("ожидается колонка 'experiment' в df")
    if "t0_C" not in df.columns:
        raise ValueError(
            "ожидается колонка 't0_C' (вызовите add_initial_temperature заранее)"
        )

    seqs_x: list[np.ndarray] = []
    seqs_y: list[np.ndarray] = []
    seqs_t: list[np.ndarray] = []
    t0_values: list[float] = []
    exp_names: list[str] = []

    feature_names_ref: list[str] | None = None

    for exp_name, group in df.groupby("experiment", sort=True):
        group = group.sort_values("time_s").reset_index(drop=True)
        ds = _downsample_one_hz(group, target_hz=target_hz).reset_index(drop=True)
        if len(ds) < 2:
            continue

        if t_inf_lookup is not None:
            feats = build_feature_matrix_v3(ds, t_inf_lookup)
        else:
            feats = build_feature_matrix_v2(ds)
        if feature_columns is not None:
            feats = feats[feature_columns]
        if feature_names_ref is None:
            feature_names_ref = list(feats.columns)

        x = feats.values.astype(np.float32)                      # (T, F)
        t0 = float(ds["t0_C"].iloc[0])
        y = (ds["temperature_C"].astype(float).values - t0).astype(np.float32)  # ΔT
        time_s = ds["time_s"].astype(float).values.astype(np.float32)

        seqs_x.append(x)
        seqs_y.append(y)
        seqs_t.append(time_s)
        t0_values.append(t0)
        exp_names.append(str(exp_name))

    if not seqs_x:
        raise RuntimeError("ни одной последовательности не построено")

    n_seq = len(seqs_x)
    max_len = max(len(s) for s in seqs_x)
    assert feature_names_ref is not None
    n_feat = len(feature_names_ref)

    x_pad = np.zeros((n_seq, max_len, n_feat), dtype=np.float32)
    y_pad = np.zeros((n_seq, max_len), dtype=np.float32)
    t_pad = np.zeros((n_seq, max_len), dtype=np.float32)
    mask = np.zeros((n_seq, max_len), dtype=np.float32)

    for i, (xi, yi, ti) in enumerate(zip(seqs_x, seqs_y, seqs_t)):
        L = len(xi)
        x_pad[i, :L] = xi
        y_pad[i, :L] = yi
        t_pad[i, :L] = ti
        mask[i, :L] = 1.0

    return SequenceBatch(
        x=x_pad,
        y=y_pad,
        mask=mask,
        t0=np.array(t0_values, dtype=np.float32),
        time_s=t_pad,
        experiments=exp_names,
        feature_names=feature_names_ref,
    )


@dataclass
class FeatureScaler:
    """Простая стандартизация признаков по обучающей выборке.

    Целевая величина ``ΔT`` тоже масштабируется: модель учится предсказывать
    (ΔT − μ_y) / σ_y, потом обратно умножается.  Это критично для устойчивости
    обучения нейросетей на разнородных по масштабу признаках (time_s ~ 100,
    fan_pct ~ 50, phi ∈ [0, 1] и т.д.).
    """

    feature_mean: np.ndarray
    feature_std: np.ndarray
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, batch: SequenceBatch) -> "FeatureScaler":
        # Усредняем только по «реальным» таймстепам (где mask == 1).
        m = batch.mask.astype(bool)
        x_flat = batch.x[m]                  # (N_real, F)
        y_flat = batch.y[m]                  # (N_real,)

        feature_mean = x_flat.mean(axis=0)
        feature_std = x_flat.std(axis=0)
        feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)

        y_mean = float(y_flat.mean())
        y_std = float(y_flat.std())
        if y_std < 1e-6:
            y_std = 1.0

        return cls(
            feature_mean=feature_mean.astype(np.float32),
            feature_std=feature_std.astype(np.float32),
            y_mean=y_mean,
            y_std=y_std,
        )

    def transform(self, batch: SequenceBatch) -> SequenceBatch:
        x_norm = (batch.x - self.feature_mean) / self.feature_std
        y_norm = (batch.y - self.y_mean) / self.y_std
        # Нули в паддинге всё равно умножаются на ноль маской при обучении;
        # для надёжности всё-таки обнулим их обратно.
        x_norm = x_norm * batch.mask[..., None]
        y_norm = y_norm * batch.mask
        return SequenceBatch(
            x=x_norm.astype(np.float32),
            y=y_norm.astype(np.float32),
            mask=batch.mask,
            t0=batch.t0,
            time_s=batch.time_s,
            experiments=batch.experiments,
            feature_names=batch.feature_names,
        )

    def inverse_y(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.y_std + self.y_mean


def flatten_predictions(
    batch: SequenceBatch,
    delta_t_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Превращает (N, T)-предсказания обратно в плоский вид по экспериментам.

    Возвращает: y_true_C, y_pred_C, exp_id (строковый массив длины N_real),
    time_s_flat — все по реальным (не паддинговым) таймстепам.
    """
    m = batch.mask.astype(bool)
    n_seq = batch.x.shape[0]

    t0_seq = batch.t0[:, None]                                # (N, 1)
    y_true_full = batch.y + t0_seq                            # ΔT + t0  →  T
    y_pred_full = delta_t_pred + t0_seq                       # ΔT_pred + t0  →  T_pred

    y_true = y_true_full[m]
    y_pred = y_pred_full[m]
    time_s_flat = batch.time_s[m]

    # exp_id того же размера, что и y_true
    exp_repeat = np.repeat(np.array(batch.experiments), batch.mask.sum(axis=1).astype(int))
    return y_true.astype(np.float64), y_pred.astype(np.float64), exp_repeat, time_s_flat.astype(np.float64)


def to_long_dataframe(
    batch: SequenceBatch,
    delta_t_pred: np.ndarray,
) -> pd.DataFrame:
    """Удобный «длинный» DataFrame для plotting.plot_per_experiment."""
    y_true, y_pred, exp_id, time_s = flatten_predictions(batch, delta_t_pred)
    return pd.DataFrame(
        {
            "experiment": exp_id,
            "time_s": time_s,
            "temperature_C": y_true,
            "pred_C": y_pred,
        }
    )
