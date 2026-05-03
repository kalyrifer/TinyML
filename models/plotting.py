"""Утилиты для построения графиков и метрик качества моделей."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Если у эксперимента истинный размах температуры меньше этого порога (°C),
# его R² по определению неустойчив (R² = 1 − MSE / Var(T)) и легко уходит в
# огромные отрицательные числа от любой ошибки порядка нескольких градусов.
# Для таких экспериментов главные метрики — RMSE и MAE в °C.
LOW_VARIANCE_DELTA_T_C: float = 10.0


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Считает базовый набор метрик: RMSE, MAE, R²."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def regression_metrics_extended(y_true, y_pred) -> dict[str, float]:
    """Расширенные метрики: RMSE, MAE, R², NRMSE, ΔT_actual.

    ``NRMSE = RMSE / ΔT_actual`` — RMSE, нормированная на истинный размах
    температуры (`max(T) − min(T)`).  Хорошо различает «3 °C на 86 °C прогреве»
    (~3.5 %) и «3 °C на 8 °C прогреве» (~37 %).

    Если ΔT_actual меньше ``LOW_VARIANCE_DELTA_T_C``, выставляется флаг
    ``low_variance=True`` — в таких экспериментах R² ненадёжен и его не стоит
    показывать как основную метрику.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    delta = float(np.nanmax(y_true) - np.nanmin(y_true))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "nrmse": float(rmse / delta) if delta > 1e-6 else float("nan"),
        "delta_t": delta,
        "low_variance": bool(delta < LOW_VARIANCE_DELTA_T_C),
    }


def plot_per_experiment(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    output_dir: Path,
    model_label: str,
) -> list[Path]:
    """Для каждого тестового эксперимента рисует график t vs температура.

    Сохраняет PNG-файлы в `output_dir/<experiment>.png` и возвращает
    список путей.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = test_df.copy().reset_index(drop=True)
    df["pred_C"] = np.asarray(y_pred, dtype=float)

    saved: list[Path] = []
    for exp_name, group in df.groupby("experiment", sort=True):
        group = group.sort_values("time_s")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(
            group["time_s"], group["temperature_C"],
            color="tab:blue", linewidth=1.6,
            label="Реальная температура",
        )
        ax.plot(
            group["time_s"], group["pred_C"],
            color="tab:red", linewidth=1.6, linestyle="--",
            label=f"Предсказание ({model_label})",
        )

        m = regression_metrics_extended(group["temperature_C"], group["pred_C"])
        # Для экспериментов с малой вариативностью (ΔT < LOW_VARIANCE_DELTA_T_C)
        # R² по определению неустойчив и может уходить в большие отрицательные
        # значения от шума 1–2 °C — поэтому показываем только RMSE/MAE/NRMSE.
        if m["low_variance"]:
            stats = (
                f"RMSE={m['rmse']:.2f} °C, MAE={m['mae']:.2f} °C, "
                f"NRMSE={m['nrmse']:.2f} (ΔT={m['delta_t']:.1f} °C, R² не показан)"
            )
        else:
            stats = (
                f"RMSE={m['rmse']:.2f} °C, MAE={m['mae']:.2f} °C, "
                f"NRMSE={m['nrmse']:.3f}, R²={m['r2']:.3f}"
            )
        title = f"{exp_name} — {model_label}\n{stats}"
        ax.set_title(title)
        ax.set_xlabel("Время, t (с)")
        ax.set_ylabel("Температура, T (°C)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()

        out_path = output_dir / f"{exp_name}.png"
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        saved.append(out_path)
    return saved


def plot_overall_parity(
    y_true,
    y_pred,
    output_path: Path,
    model_label: str,
) -> Path:
    """Сводный «scatter» по всему тесту: предсказанное vs реальное."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_true, y_pred, s=8, alpha=0.4, color="tab:purple")
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.2,
            label="y = x (идеал)")

    m = regression_metrics(y_true, y_pred)
    ax.set_title(
        f"{model_label}: предсказание vs реальная температура\n"
        f"RMSE={m['rmse']:.2f} °C, MAE={m['mae']:.2f} °C, R²={m['r2']:.3f}"
    )
    ax.set_xlabel("Реальная температура, °C")
    ax.set_ylabel("Предсказанная температура, °C")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path
