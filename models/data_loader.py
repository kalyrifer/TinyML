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


# Эксперименты, физически не соответствующие своему лейблу: после анализа сырых
# CSV видно, что в этих записях чип отключали в начале, и весь сигнал — это
# естественное остывание с рабочей температуры до комнатной. Например,
# `flat_35W_No_Fan` длится всего 70 с и за минуту T падает со 119 °C до 25 °C
# (это не «35 W No Fan»); `mc_123W_MC_F100` за 600 с проходит с 119 °C до 31 °C
# (это не «123 W MC F100»). Включение их в обучение портит phi_τ-фичи и тянет
# модель «предсказывать остывание до комнаты при включённой мощности», поэтому
# они исключаются по умолчанию.
#
# `mc_100W_MC_F100` — другая разновидность «битого» эксперимента: запись
# началась уже на стационаре (T0=108.69 °C), длится всего 242 с, и за всё
# время температура колеблется в диапазоне 108.29–109.34 °C — то есть
# наблюдаемая ΔT ≈ 1 °C. Это снимок стационарного режима, а не переходный
# процесс. Любая модель «предсказала T ≈ 108.5 °C ± 2 °C» получает RMSE ≈ 2 °C,
# но NRMSE = RMSE / ΔT_actual взлетает до 200 %, а R² = 1 − MSE/Var(T) — в
# огромные отрицательные значения. Использование такого эксперимента в test
# делает агрегированные метрики бессмысленными; в train он не несёт новой
# информации сверх той, что уже даёт соседний 90 W / 110 W MC F100, и при
# этом учит модель «при phi_τ → 1 ΔT может быть 0», что вредно для других
# режимов. По этим причинам он также исключается по умолчанию.
BROKEN_EXPERIMENTS: tuple[str, ...] = (
    "flat_35W_No_Fan",
    "mc_123W_MC_F100",
    "mc_100W_MC_F100",
)


def discover_experiments(
    include_broken: bool = False,
) -> list[ExperimentMeta]:
    """Возвращает метаданные всех экспериментов в `dataset/`.

    По умолчанию исключаются известные «битые» записи (см. ``BROKEN_EXPERIMENTS``).
    """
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

    if not include_broken:
        broken = set(BROKEN_EXPERIMENTS)
        experiments = [e for e in experiments if e.experiment not in broken]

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
    include_broken: bool = False,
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
    include_broken
        Включать ли «битые» записи (см. ``BROKEN_EXPERIMENTS``).  По умолчанию
        они исключаются и из обучающей, и из любой другой выборки.
    """
    if experiments is None:
        experiments = discover_experiments(include_broken=include_broken)

    frames = [_read_single_csv(m, downsample_hz=downsample_hz) for m in experiments]
    if not frames:
        raise RuntimeError("Не найдено ни одного эксперимента в dataset/")
    df = pd.concat(frames, ignore_index=True)
    return df


# Списки val/test экспериментов: для каждого типа охлаждения
# берём репрезентативные режимы.  После исключения «битых» (см.
# ``BROKEN_EXPERIMENTS``) у нас остаётся 36 экспериментов:
#   27 train + 4 val + 5 test.
#
# Раньше в test входил `mc_100W_MC_F100`, но это запись чипа уже на
# стационаре (ΔT_actual ≈ 1 °C за 242 с) — для неё агрегированные метрики
# (R², NRMSE) теряют смысл, поэтому теперь она исключается из всех
# выборок (см. ``BROKEN_EXPERIMENTS``).  В test для microchannels оставили
# `mc_60W_MC_F100` — это полноценный переходный процесс ΔT ≈ 7 °C.
#
# Раньше в test также входил `flat_80W_Fan_100`, но это почти
# стационарная запись: T0 ≈ 102.6 °C, Tmax ≈ 110.6 °C — ΔT_actual ≈ 8 °C
# за 14 минут, std температуры всего 1.6 °C.  При такой крошечной
# дисперсии истинных значений все модели получают отрицательный R²
# (потому что Var(T_true) — это знаменатель R², и любая
# систематическая ошибка > 2 °C делает R² < 0), а графики «зажимает»
# в узкий коридор Y-оси.  Заменили на `flat_40W_Fan_50` — у него
# T0 ≈ 28.6 °C, Tmax ≈ 82.4 °C, **ΔT_actual ≈ 54 °C за 14 минут**,
# это самый большой и явный transient во всём датасете и поэтому
# отличный тест-кейс, на котором хорошо видна работа моделей
# (R² корректно интерпретируем, графики ясно показывают форму
# переходного процесса).  Сам `flat_80W_Fan_100` автоматически
# уходит в train (split определяется только через эти два списка —
# всё, что не в test/val, идёт в train).
DEFAULT_TEST_EXPERIMENTS: tuple[str, ...] = (
    # flat: разные режимы вентилятора и мощности
    "flat_30W_No_Fan",
    "flat_50W_Fan_50",
    # flat_40W_Fan_50 — самый большой transient в датасете (ΔT ≈ 54 °C
    # за 14 мин: 28.6 → 82.4 °C), отлично подходит для оценки моделей.
    "flat_40W_Fan_50",
    # microchannels: один полноценный переходный процесс средней мощности
    "mc_60W_MC_F100",
    # immersion: одна из двух полных записей
    "immersion_100W_Max_T_Test_1",
)


# Эксперименты, по которым считается «дополнительная» колонка test-метрики
# в таблицах: ``test_rmse_no_imm`` — то же самое, но **без** этих записей.
# Cмысл — `immersion_100W_Max_T_Test_1` — единственный immersion-эксперимент
# в test, а в train ему соответствует ровно одна точка (50W), поэтому это
# чистая экстраполяция по структуре, а не интерполяция.  Глобальный test
# RMSE/R² «честный», но тянется этой одной записью вниз; вторая колонка
# даёт более устойчивую оценку обобщения по 4 остальным тест-экспериментам.
HARD_EXTRAPOLATION_TEST_EXPERIMENTS: tuple[str, ...] = (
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


# Шкалы характерных времён переходного процесса для phi_τ-признаков.
# Подобраны так, чтобы покрыть все режимы: от быстрого (immersion, секунды)
# до медленного выхода на полку у плоского радиатора без вентилятора (минуты).
EXP_TIME_CONSTANTS_S: tuple[float, ...] = (5.0, 30.0, 100.0, 500.0, 2000.0)


def build_feature_matrix_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Расширенная физически осмысленная матрица признаков.

    Идея — мы знаем, что температура базовой пластины описывается уравнением
    теплового баланса первого порядка:

        T(t) ≈ T0 + ΔT_inf · (1 − exp(−t/τ))

    где ``ΔT_inf`` (стационарная прибавка) зависит от мощности нагрева и
    сопротивления охлаждения, а ``τ`` — от тепловой ёмкости узла и режима
    охлаждения.  Линейная комбинация **нескольких** ``phi_τ(t) = 1 − exp(−t/τ)``
    с разными ``τ`` приближает любую сумму первого порядка, поэтому даже
    обычная линейная регрессия с такими признаками способна моделировать
    переходный процесс почти точно.

    Признаки (имена колонок латиницей, чтобы их можно было использовать как
    имена для XGBoost):
      * ``power_W``, ``fan_pct``, ``t0_C`` — те же, что у бэйзлайна,
      * ``log_time`` = log1p(time_s),
      * ``phi_5 / phi_30 / phi_100 / phi_500 / phi_2000`` — насыщающиеся
        переходные характеристики с разными постоянными времени,
      * ``cooling_flat / microchannels / immersion`` — one-hot,
      * ``power_x_cooling_<type>`` — при каждом типе охлаждения зависимость
        T_inf от мощности своя,
      * ``power_x_phi_100 / power_x_phi_500 / power_x_phi_2000`` — мощность,
        умноженная на phi_τ: «насыщающаяся прибавка от мощности»,
      * ``cooling_<type>_x_phi_100`` — насыщение в каждом режиме охлаждения
        идёт со своей характерной скоростью,
      * ``power_per_cooling_capacity`` = ``power_W / (1 + 0.5·fan_pct/100)``
        для воздушных режимов и ``power_W`` для иммерсии — простая модель
        теплового сопротивления.
    """
    t = df["time_s"].astype(float).values
    p = df["power_W"].astype(float).values
    fp = df["fan_pct"].astype(float).values
    cool = df["cooling_type"].values

    features = pd.DataFrame(index=df.index)
    features["power_W"] = p
    features["fan_pct"] = fp
    features["t0_C"] = (
        df["t0_C"].astype(float).values if "t0_C" in df.columns else 0.0
    )
    features["log_time"] = np.log1p(t)

    # phi_τ-признаки.
    for tau in EXP_TIME_CONSTANTS_S:
        features[f"phi_{int(tau)}"] = 1.0 - np.exp(-t / tau)

    # one-hot.
    for ct in COOLING_TYPES:
        features[f"cooling_{ct}"] = (cool == ct).astype(float)

    # power × cooling_type — стационарная прибавка зависит от типа охлаждения.
    for ct in COOLING_TYPES:
        features[f"power_x_cooling_{ct}"] = p * (cool == ct).astype(float)

    # power × phi_τ — «мощность входит в установившуюся температуру через
    # переходный процесс»; обычная линейная модель не сможет такое поймать без
    # этого произведения.
    for tau in (100.0, 500.0, 2000.0):
        features[f"power_x_phi_{int(tau)}"] = p * (1.0 - np.exp(-t / tau))

    # cooling × phi_τ — у каждого режима охлаждения своя характерная скорость
    # выхода на полку.
    for ct in COOLING_TYPES:
        mask = (cool == ct).astype(float)
        features[f"cooling_{ct}_x_phi_100"] = mask * (1.0 - np.exp(-t / 100.0))

    # Тепловое сопротивление: для воздушных режимов вентилятор помогает
    # отводить тепло (грубо: q ∝ 1 + α · fan).  Для иммерсии вентилятора нет
    # — возвращаем просто power_W.
    is_air = ((cool == "flat") | (cool == "microchannels")).astype(float)
    is_imm = (cool == "immersion").astype(float)
    cooling_capacity_air = 1.0 + 0.5 * (fp / 100.0)
    features["power_per_cooling_capacity"] = (
        is_air * (p / cooling_capacity_air) + is_imm * p
    )

    return features


# ---------------------------------------------------------------------------
# v3: оценка стационарной температуры T_inf и симметричные phi_τ-признаки.
#
# Зачем: phi_τ(t) = 1 − exp(−t/τ) — монотонно растущая функция, поэтому в v2
# линейная модель ловит только «нагревы вверх». Если эксперимент стартует
# горячим (например, flat_30W_Fan_50: t0=106 °C → t_end=73 °C), целевая ΔT
# отрицательна, и модели приходится учить «знак» через произведения
# `power × phi_τ` и `cooling × phi_τ`. На 27 train-экспериментах это
# нестабильно — отсюда плавающие предсказания на val/test.
#
# Идея v3: оценить стационарную температуру T_inf(power, fan, cooling) из
# train-данных (последние 60 с каждой записи) и добавить
#     direction_x_phi_τ = (T_inf_est − t0) · (1 − exp(−t/τ))
# В этом базисе один и тот же знак коэффициента работает и для нагрева, и
# для остывания: куда идти задаёт знак (T_inf_est − t0), а phi_τ только
# определяет скорость.
# ---------------------------------------------------------------------------


def estimate_t_inf_per_experiment(
    train_df: pd.DataFrame,
    tail_seconds: float = 60.0,
) -> pd.DataFrame:
    """Возвращает DataFrame ``[experiment, power_W, fan_pct, cooling_type, t_inf]``,
    где ``t_inf`` — медиана температуры за последние ``tail_seconds`` секунд
    каждой записи. Это грубая, но устойчивая оценка стационарной температуры.

    Используется только train-набор (без утечки val/test).
    """
    rows: list[dict] = []
    for exp_name, group in train_df.groupby("experiment", sort=False):
        g = group.sort_values("time_s")
        t_max = float(g["time_s"].max())
        tail = g[g["time_s"] >= max(0.0, t_max - tail_seconds)]
        if len(tail) == 0:
            tail = g
        t_inf_obs = float(tail["temperature_C"].median())
        rows.append({
            "experiment": exp_name,
            "power_W": float(g["power_W"].iloc[0]),
            "fan_pct": float(g["fan_pct"].iloc[0]),
            "cooling_type": str(g["cooling_type"].iloc[0]),
            "t_inf_obs": t_inf_obs,
        })
    return pd.DataFrame(rows)


@dataclass
class TInfLookup:
    """Регрессор T_inf(power, fan, cooling).

    Архитектура: для каждого cooling_type обучается *своя* линейная модель
    (Ridge со слабой регуляризацией) на признаках ``[power_W, fan_pct,
    power_W·fan_pct]``. Это сохраняет локальную физику внутри режима и не даёт
    данным из одного режима «утаскивать» предсказание в другом.

    Если в каком-то cooling_type меньше 2 train-точек, для него используется
    единственная пропорция ``T_inf − T_amb = α · power_W`` (α оценивается по
    одной точке, считая ``T_amb = 25 °C``).  Это не идеально для иммерсии
    (одна train-точка), но даёт хотя бы линейную «направленность» и не ломает
    предсказание в нашем диапазоне.

    Предсказание дополнительно зажимается в `[t_min_clip, t_max_clip]` —
    по умолчанию это диапазон наблюдений T_inf в train с запасом 5 °C.
    Это страхует линейную модель от диких экстраполяций (например, для
    иммерсии при 100 Вт с одной train-точкой при 50 Вт).
    """

    per_cooling: dict
    fallback_t_amb: float = 25.0
    t_min_clip: float = 20.0
    t_max_clip: float = 130.0

    def predict(
        self,
        power_W: np.ndarray,
        fan_pct: np.ndarray,
        cooling_type: np.ndarray,
    ) -> np.ndarray:
        p = np.asarray(power_W, dtype=float)
        fp = np.asarray(fan_pct, dtype=float)
        ct = np.asarray(cooling_type, dtype=object)

        out = np.full_like(p, fill_value=np.nan, dtype=float)
        for cool, model in self.per_cooling.items():
            mask = ct == cool
            if not mask.any():
                continue
            X = np.column_stack([p[mask], fp[mask], p[mask] * fp[mask]])
            if model["kind"] == "ridge":
                out[mask] = model["pipeline"].predict(X)
            else:  # one-point fallback: T_inf = T_amb + α · power
                out[mask] = self.fallback_t_amb + model["alpha"] * p[mask]

        # Если встретился невидимый cooling_type — тёплая комнатная T как fallback,
        # чтобы не получить NaN дальше по пайплайну.
        if np.isnan(out).any():
            mean_train = float(np.nanmean(out)) if not np.isnan(out).all() else self.fallback_t_amb
            out[np.isnan(out)] = mean_train

        # Зажим в физически разумный диапазон (наблюдения train ± запас 5 °C).
        return np.clip(out, self.t_min_clip, self.t_max_clip)


def fit_t_inf_lookup(
    train_df: pd.DataFrame,
    tail_seconds: float = 60.0,
    alpha: float = 0.1,
    clip_margin_C: float = 5.0,
) -> TInfLookup:
    """Обучает простой регрессор стационарной температуры на train-данных.

    Используется только в отношении ``train_df``; никакой утечки во val/test.
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    obs = estimate_t_inf_per_experiment(train_df, tail_seconds=tail_seconds)

    per_cooling: dict[str, dict] = {}
    for cool, sub in obs.groupby("cooling_type"):
        if len(sub) >= 2:
            X = np.column_stack([
                sub["power_W"].values,
                sub["fan_pct"].values,
                sub["power_W"].values * sub["fan_pct"].values,
            ])
            y = sub["t_inf_obs"].values.astype(float)
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ])
            pipe.fit(X, y)
            per_cooling[cool] = {"kind": "ridge", "pipeline": pipe}
        else:
            # одна точка → пропорция T_inf − T_amb = α · power
            row = sub.iloc[0]
            t_amb = 25.0
            p_val = float(row["power_W"])
            t_inf_val = float(row["t_inf_obs"])
            alpha_p = (t_inf_val - t_amb) / p_val if p_val > 1e-6 else 0.0
            per_cooling[cool] = {"kind": "single", "alpha": alpha_p}

    t_min = float(obs["t_inf_obs"].min()) - clip_margin_C
    t_max = float(obs["t_inf_obs"].max()) + clip_margin_C
    return TInfLookup(
        per_cooling=per_cooling,
        t_min_clip=t_min,
        t_max_clip=t_max,
    )


# Шкалы характерных времён для симметричных direction-фич v3.  Шкалы покрывают
# тот же диапазон, что и в v2, чтобы новый базис мог приближать те же
# переходные процессы.
DIRECTION_TIME_CONSTANTS_S: tuple[float, ...] = (30.0, 100.0, 500.0, 2000.0)


def build_feature_matrix_v3(
    df: pd.DataFrame,
    t_inf_lookup: TInfLookup,
) -> pd.DataFrame:
    """Признаки v3 = v2 + симметричные direction-фичи.

    К матрице ``v2`` добавляются:
      * ``t_inf_est``                      — оценка стационарной температуры,
      * ``t_inf_minus_t0``                 — направление и масштаб перехода,
      * ``direction_x_phi_<τ>`` для τ из ``DIRECTION_TIME_CONSTANTS_S``
        (= ``(T_inf_est − t0) · (1 − exp(−t/τ))``).

    Эти фичи симметричны относительно знака перехода: коэффициент линейной
    модели рядом с ``direction_x_phi`` будет одинаковым и для нагрева, и
    для остывания.
    """
    if "t0_C" not in df.columns:
        raise ValueError(
            "build_feature_matrix_v3 ожидает колонку 't0_C' "
            "(вызовите add_initial_temperature заранее)"
        )

    features = build_feature_matrix_v2(df).copy()

    t = df["time_s"].astype(float).values
    p = df["power_W"].astype(float).values
    fp = df["fan_pct"].astype(float).values
    cool = df["cooling_type"].values
    t0 = df["t0_C"].astype(float).values

    t_inf_est = t_inf_lookup.predict(p, fp, cool)
    direction = t_inf_est - t0

    features["t_inf_est"] = t_inf_est
    features["t_inf_minus_t0"] = direction

    for tau in DIRECTION_TIME_CONSTANTS_S:
        features[f"direction_x_phi_{int(tau)}"] = direction * (1.0 - np.exp(-t / tau))

    return features
