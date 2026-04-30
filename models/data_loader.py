"""
Загрузка данных тепловых экспериментов из папки `dataset/`.

Каждый CSV-файл в подпапках содержит запись инфракрасной (IR) камеры:
колонки `frame, abstime, reltime, <camera_col>:max` — где 4-я колонка — это
максимальная температура базовой пластины в градусах Цельсия.

Этот модуль:
  * проходит по всем подпапкам `dataset/`,
  * по имени файла извлекает мощность нагрева (W), долю мощности вентилятора (%)
    и тип охлаждения (`flat`, `microchannels`, `immersion`),
  * собирает единый pandas.DataFrame со столбцами
        time_s, temperature_C, power_W, fan_pct, cooling_type, experiment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Корень репозитория = на один уровень выше модуля.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"

FLAT_DIR = DATASET_DIR / "Base_plate_temperature_from_IR_water_flat"
MC_DIR = DATASET_DIR / "Base_plate_temperature_from_IR_water_microchannels"
IMMERSION_DIRS = [
    DATASET_DIR / "Immersion_cooler_50W_water_flat",
    DATASET_DIR / "Immersion_cooler_100W_water_flat",
]


@dataclass
class ExperimentMeta:
    """Метаданные одного эксперимента."""

    experiment: str        # уникальное имя (например, "flat_50W_Fan_50")
    csv_path: Path         # путь к csv
    cooling_type: str      # "flat" | "microchannels" | "immersion"
    power_W: float         # мощность нагрева, Ватт
    fan_pct: float         # мощность вентилятора, %


_FLAT_RE = re.compile(
    r"Max_T_(?P<power>\d+(?:_\d+)?)_?W_(?P<rest>(?:No_Fan|Fan_\d+|fan_\d+))",
    re.IGNORECASE,
)
_MC_RE = re.compile(r"MaxT_(?P<power>\d+)W_MC_F(?P<fan>\d+)")
_IMM_RE = re.compile(r"(?P<power>\d+)W_Max_T_Test_\d+")


def _parse_power(token: str) -> float:
    """Превращает '83_5' в 83.5, '50' в 50.0."""
    return float(token.replace("_", "."))


def _parse_flat(csv_path: Path) -> ExperimentMeta:
    stem = csv_path.stem  # без .csv
    match = _FLAT_RE.match(stem)
    if not match:
        raise ValueError(f"Не удалось распарсить имя {csv_path}")
    power = _parse_power(match.group("power"))
    rest = match.group("rest").lower()
    if rest == "no_fan":
        fan_pct = 0.0
    else:
        # Fan_50 / fan_100
        fan_pct = float(rest.split("_")[1])
    return ExperimentMeta(
        experiment=f"flat_{stem.replace('Max_T_', '')}",
        csv_path=csv_path,
        cooling_type="flat",
        power_W=power,
        fan_pct=fan_pct,
    )


def _parse_mc(csv_path: Path) -> ExperimentMeta:
    stem = csv_path.stem
    match = _MC_RE.match(stem)
    if not match:
        raise ValueError(f"Не удалось распарсить имя {csv_path}")
    return ExperimentMeta(
        experiment=f"mc_{stem.replace('MaxT_', '')}",
        csv_path=csv_path,
        cooling_type="microchannels",
        power_W=float(match.group("power")),
        fan_pct=float(match.group("fan")),
    )


def _parse_immersion(csv_path: Path) -> ExperimentMeta:
    stem = csv_path.stem
    match = _IMM_RE.match(stem)
    if not match:
        raise ValueError(f"Не удалось распарсить имя {csv_path}")
    return ExperimentMeta(
        experiment=f"immersion_{stem}",
        csv_path=csv_path,
        cooling_type="immersion",
        power_W=float(match.group("power")),
        fan_pct=0.0,  # в иммерсионном охладителе вентилятора нет
    )


def discover_experiments() -> list[ExperimentMeta]:
    """Возвращает метаданные всех экспериментов в `dataset/`."""
    experiments: list[ExperimentMeta] = []

    if FLAT_DIR.is_dir():
        for path in sorted(FLAT_DIR.glob("Max_T_*.csv")):
            experiments.append(_parse_flat(path))

    if MC_DIR.is_dir():
        for path in sorted(MC_DIR.glob("MaxT_*.csv")):
            experiments.append(_parse_mc(path))

    for imm_dir in IMMERSION_DIRS:
        if imm_dir.is_dir():
            for path in sorted(imm_dir.glob("*W_Max_T_Test_*.csv")):
                experiments.append(_parse_immersion(path))

    return experiments


def _read_single_csv(meta: ExperimentMeta, downsample_hz: float | None) -> pd.DataFrame:
    """Читает один CSV и приводит его к единой схеме столбцов."""
    df = pd.read_csv(meta.csv_path)
    # 3-я колонка (index 2) — это reltime в секундах,
    # 4-я колонка (index 3) — максимальная температура в °C.
    if df.shape[1] < 4:
        raise ValueError(f"Неожиданная схема CSV {meta.csv_path}")
    out = pd.DataFrame(
        {
            "time_s": df.iloc[:, 2].astype(float).values,
            "temperature_C": df.iloc[:, 3].astype(float).values,
        }
    )
    out = out.dropna()
    out = out[out["time_s"] >= 0].copy()

    # Опциональный даунсэмплинг до фиксированной частоты, чтобы датасет
    # не разрастался до миллионов точек.
    if downsample_hz is not None and len(out) > 0:
        bucket = (out["time_s"] * downsample_hz).astype(int)
        out = out.groupby(bucket, as_index=False).first()

    out["power_W"] = meta.power_W
    out["fan_pct"] = meta.fan_pct
    out["cooling_type"] = meta.cooling_type
    out["experiment"] = meta.experiment
    return out[
        ["time_s", "temperature_C", "power_W", "fan_pct", "cooling_type", "experiment"]
    ]


def load_dataset(
    experiments: Iterable[ExperimentMeta] | None = None,
    downsample_hz: float | None = None,
) -> pd.DataFrame:
    """Собирает единый DataFrame со всеми экспериментами.

    Параметры
    ---------
    experiments
        Итерируемый набор `ExperimentMeta`. Если None — берутся все.
    downsample_hz
        Если задано — временной ряд даунсэмплится до этой частоты
        (Гц). По умолчанию (None) возвращается исходный временной
        ряд в полном разрешении (~50 Гц) — это «все данные» (~1.3 млн строк).
    """
    if experiments is None:
        experiments = discover_experiments()

    frames = [_read_single_csv(m, downsample_hz=downsample_hz) for m in experiments]
    if not frames:
        raise RuntimeError("Не найдено ни одного эксперимента в dataset/")
    df = pd.concat(frames, ignore_index=True)
    return df


# Списки val/test экспериментов: для каждого типа охлаждения
# берём репрезентативные режимы. Итого: 28 train + 5 val + 6 test = 39.
DEFAULT_TEST_EXPERIMENTS: tuple[str, ...] = (
    # flat: разные режимы вентилятора и мощности
    "flat_30W_No_Fan",
    "flat_50W_Fan_50",
    "flat_80W_Fan_100",
    # microchannels: средняя и высокая мощность
    "mc_60W_MC_F100",
    "mc_100W_MC_F100",
    # immersion: одна из двух полных записей
    "immersion_100W_Max_T_Test_1",
)

DEFAULT_VAL_EXPERIMENTS: tuple[str, ...] = (
    # flat: режимы «промежуточные» по мощности
    "flat_20W_Fan_50",
    "flat_70W_Fan_100",
    # microchannels
    "mc_30W_MC_F100",
    "mc_80W_MC_F100",
    # immersion в val не включаем: всего две записи (50W, 100W),
    # 100W уже в test, 50W оставляем в train, чтобы модель видела хотя бы
    # один immersion-эксперимент при обучении.
)


def split_by_experiment(
    df: pd.DataFrame,
    test_experiments: Iterable[str] = DEFAULT_TEST_EXPERIMENTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит датасет так, чтобы целые эксперименты попали в test (а не строки)."""
    test_set = set(test_experiments)
    is_test = df["experiment"].isin(test_set)
    train_df = df.loc[~is_test].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)

    missing = test_set - set(test_df["experiment"].unique())
    if missing:
        raise ValueError(
            f"Тестовые эксперименты отсутствуют в датасете: {sorted(missing)}"
        )
    return train_df, test_df


def split_by_experiment_3way(
    df: pd.DataFrame,
    test_experiments: Iterable[str] = DEFAULT_TEST_EXPERIMENTS,
    val_experiments: Iterable[str] = DEFAULT_VAL_EXPERIMENTS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Трёхчастное деление по экспериментам: train / val / test.

    Целые эксперименты попадают в ровно одну из выборок.
    val_experiments и test_experiments не должны пересекаться.
    """
    test_set = set(test_experiments)
    val_set = set(val_experiments)
    if test_set & val_set:
        raise ValueError(
            "val_experiments и test_experiments пересекаются: "
            f"{sorted(test_set & val_set)}"
        )

    is_test = df["experiment"].isin(test_set)
    is_val = df["experiment"].isin(val_set)
    train_df = df.loc[~is_test & ~is_val].reset_index(drop=True)
    val_df = df.loc[is_val].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)

    for name, expected, actual_df in (
        ("val", val_set, val_df),
        ("test", test_set, test_df),
    ):
        missing = expected - set(actual_df["experiment"].unique())
        if missing:
            raise ValueError(
                f"{name}-эксперименты отсутствуют в датасете: {sorted(missing)}"
            )
    return train_df, val_df, test_df


FEATURE_COLUMNS_NUMERIC = ("time_s", "power_W", "fan_pct")
COOLING_TYPES = ("flat", "microchannels", "immersion")


def add_initial_temperature(
    *frames: pd.DataFrame,
    reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, ...]:
    """Добавляет в каждый DataFrame столбец `t0_C` — начальную
    температуру эксперимента (среднее за первые ~0.5 с записи).

    Чтобы при обучении/валидации/тестировании использовались одинаковые
    значения для имяки эксперимента, «reference» можно передать явно
    (например, «reference=полный df»).
    Если reference=None — объединяем все переданные frames.

    Примечание: t0_C берётся из первых кадров самого этого эксперимента,
    в том числе для валидационного и тестового. Это физически осмысленный
    «начальный вход»: реальный замер температуры при старте записи (это не утечка
    будущего: это информация, которая известна в момент включения камеры).
    """
    if reference is None:
        reference = pd.concat(frames, ignore_index=True)
    # Среднее по первым 0.5 с эксперимента — устойчивее к шуму, чем одиночный кадр.
    early = reference[reference["time_s"] <= 0.5]
    fallback = reference.sort_values("time_s").groupby("experiment")["temperature_C"].first()
    t0 = early.groupby("experiment")["temperature_C"].mean() if len(early) else fallback
    # Если у эксперимента нет ранних кадров — берём самый первый.
    t0 = t0.combine_first(fallback).astype(float).rename("t0_C")

    out: list[pd.DataFrame] = []
    for f in frames:
        merged = f.merge(t0, left_on="experiment", right_index=True, how="left")
        out.append(merged)
    return tuple(out)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Превращает DataFrame в матрицу признаков:
      * базовые числовые: time_s, power_W, fan_pct,
      * (опционально) t0_C — если колонка присутствует,
      * log_time = log1p(time_s) — помогает линейным моделям ловить насыщение,
      * one-hot для cooling_type.
    """
    features = df[list(FEATURE_COLUMNS_NUMERIC)].copy()
    if "t0_C" in df.columns:
        features["t0_C"] = df["t0_C"].astype(float).values
    features["log_time"] = np.log1p(df["time_s"].astype(float).values)
    for ct in COOLING_TYPES:
        features[f"cooling_{ct}"] = (df["cooling_type"] == ct).astype(float)
    return features
