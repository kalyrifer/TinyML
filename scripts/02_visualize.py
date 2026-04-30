"""Generate every figure for section 3.2 from the processed parquet files.

Reads ``data/processed/all_series_resampled.parquet`` and the saved splits,
writes PNGs to ``reports/figures/``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from scipy.signal import welch  # noqa: E402
from statsmodels.tsa.stattools import acf, pacf  # noqa: E402

from src.data.plotting import apply_style  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
FIG_DIR = REPO_ROOT / "reports" / "figures"

REPRESENTATIVE_SID = (
    "Base_plate_temperature_from_IR_water_flat__Max_T_60W_Fan_100"
)


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.relative_to(REPO_ROOT)}")


def _power_color(power_w: float | None, vmin: float, vmax: float) -> tuple:
    if power_w is None or math.isnan(power_w):
        return (0.5, 0.5, 0.5, 1.0)
    norm = Normalize(vmin=vmin, vmax=vmax)
    return cm.viridis(norm(power_w))


def fig_overview_all_series(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    sids = list(summary["series_id"])
    n = len(sids)
    cols = 5
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 1.9), sharex=False)
    axes = axes.ravel()
    for ax, sid in zip(axes, sids):
        sub = df.loc[df["series_id"] == sid]
        ax.plot(sub["reltime"], sub["temperature_c"], lw=0.6)
        meta = summary.loc[summary["series_id"] == sid].iloc[0]
        title = f"{meta['power_w']}W / {meta['fan']}"
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Все температурные ряды (raw, °C vs reltime)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "01_overview_all_series.png")


def fig_overlay_per_group(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    powers = summary["power_w"].dropna()
    pmin, pmax = float(powers.min()), float(powers.max())
    for group, gsum in summary.groupby("experiment_group"):
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        for _, row in gsum.sort_values("power_w").iterrows():
            sub = df.loc[df["series_id"] == row["series_id"]]
            ax.plot(
                sub["reltime"],
                sub["temperature_c"],
                lw=0.7,
                color=_power_color(row["power_w"], pmin, pmax),
                label=f"{row['power_w']}W / {row['fan']}",
            )
        ax.set_title(f"Серии в группе: {group}")
        ax.set_xlabel("reltime, с")
        ax.set_ylabel("Температура, °C")
        ax.legend(fontsize=7, ncol=2, loc="upper right")
        sm = cm.ScalarMappable(norm=Normalize(pmin, pmax), cmap="viridis")
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Мощность, Вт", pad=0.02)
        safe = group.replace("/", "_")
        fig.tight_layout()
        _save(fig, f"02_overlay_{safe}.png")


def fig_steady_state_vs_power(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    rows: list[dict] = []
    for _, meta in summary.iterrows():
        sub = df.loc[df["series_id"] == meta["series_id"]]
        if sub.empty:
            continue
        tail = sub.iloc[-max(1, len(sub) // 10) :]
        rows.append(
            {
                "experiment_group": meta["experiment_group"],
                "fan": meta["fan"],
                "surface": meta["surface"],
                "coolant": meta["coolant"],
                "power_w": meta["power_w"],
                "t_steady_c": float(tail["temperature_c"].mean()),
            }
        )
    steady = pd.DataFrame(rows).dropna(subset=["power_w"])
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    markers = {"flat": "o", "microchannels": "s"}
    fan_colors = {"no_fan": "#d62728", "fan_50": "#ff7f0e", "fan_100": "#1f77b4"}
    for (surface, fan), grp in steady.groupby(["surface", "fan"]):
        ax.scatter(
            grp["power_w"],
            grp["t_steady_c"],
            marker=markers.get(surface, "x"),
            color=fan_colors.get(fan, "#2ca02c"),
            label=f"{surface} / {fan}",
            s=55,
            edgecolors="black",
            linewidths=0.4,
        )
    for _, r in steady.iterrows():
        if r["coolant"] == "HFE-7100":
            ax.annotate("HFE", (r["power_w"], r["t_steady_c"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Мощность нагрева, Вт")
    ax.set_ylabel("Стационарная температура (среднее по последним 10%), °C")
    ax.set_title("Стационарная температура vs мощность")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    _save(fig, "03_steady_state_vs_power.png")


def fig_temperature_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.hist(df["temperature_c"], bins=120, color="#1f77b4", alpha=0.8)
    ax.set_xlabel("Температура, °C")
    ax.set_ylabel("Число точек")
    ax.set_title("Распределение всех измерений температуры")
    fig.tight_layout()
    _save(fig, "04_temperature_hist.png")


def fig_box_by_group(df: pd.DataFrame) -> None:
    groups = sorted(df["experiment_group"].unique())
    data = [df.loc[df["experiment_group"] == g, "temperature_c"].values for g in groups]
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.boxplot(data, tick_labels=[g[:30] + "…" if len(g) > 30 else g for g in groups], showfliers=False)
    ax.set_ylabel("Температура, °C")
    ax.set_title("Распределение температуры по экспериментальным группам")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    fig.tight_layout()
    _save(fig, "05_temperature_box_by_group.png")


def _representative_series(df: pd.DataFrame) -> pd.DataFrame:
    sub = df.loc[df["series_id"] == REPRESENTATIVE_SID].sort_values("reltime")
    if sub.empty:
        sub = df.loc[df["series_id"] == df["series_id"].iloc[0]].sort_values("reltime")
    return sub.reset_index(drop=True)


def fig_smoothing(series: pd.DataFrame) -> None:
    t = series["reltime"].to_numpy()
    y = series["temperature_c"].to_numpy()
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.05
    win_1s = max(1, int(round(1.0 / dt)))
    win_10s = max(1, int(round(10.0 / dt)))
    s1 = pd.Series(y).rolling(win_1s, min_periods=1, center=True).mean().to_numpy()
    s10 = pd.Series(y).rolling(win_10s, min_periods=1, center=True).mean().to_numpy()
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.plot(t, y, lw=0.5, color="0.6", label="raw")
    ax.plot(t, s1, lw=1.2, color="#1f77b4", label=f"скользящее среднее, окно 1 с ({win_1s})")
    ax.plot(t, s10, lw=1.4, color="#d62728", label=f"скользящее среднее, окно 10 с ({win_10s})")
    ax.set_xlabel("reltime, с")
    ax.set_ylabel("Температура, °C")
    ax.set_title(f"Сглаживание ряда {REPRESENTATIVE_SID}")
    ax.legend()
    fig.tight_layout()
    _save(fig, "06_representative_smoothing.png")


def fig_diff(series: pd.DataFrame) -> None:
    t = series["reltime"].to_numpy()
    y = series["temperature_c"].to_numpy()
    dy = np.diff(y)
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.5), sharex=True)
    axes[0].plot(t, y, lw=0.6)
    axes[0].set_ylabel("T, °C")
    axes[0].set_title(f"Сырой ряд и его первая разность — {REPRESENTATIVE_SID}")
    axes[1].plot(t[1:], dy, lw=0.4, color="#d62728")
    axes[1].set_xlabel("reltime, с")
    axes[1].set_ylabel("ΔT за шаг")
    fig.tight_layout()
    _save(fig, "07_representative_diff.png")


def fig_acf_pacf(series: pd.DataFrame) -> None:
    y = series["temperature_c"].to_numpy()
    n_lags = min(200, len(y) // 4)
    a = acf(y, nlags=n_lags, fft=True)
    p = pacf(y, nlags=n_lags, method="ywm")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.5))
    axes[0].vlines(range(len(a)), 0, a)
    axes[0].axhline(0, color="black", lw=0.5)
    axes[0].set_title(f"ACF, lag до {n_lags}")
    axes[1].vlines(range(len(p)), 0, p, color="#d62728")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_title(f"PACF, lag до {n_lags}")
    for ax in axes:
        ax.set_xlabel("lag")
    fig.suptitle(f"Автокорреляция — {REPRESENTATIVE_SID}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "08_representative_acf_pacf.png")


def fig_psd(series: pd.DataFrame) -> None:
    t = series["reltime"].to_numpy()
    y = series["temperature_c"].to_numpy()
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.05
    fs = 1.0 / dt
    nperseg = min(4096, len(y))
    f, p = welch(y - y.mean(), fs=fs, nperseg=nperseg)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.semilogy(f, p)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("PSD")
    ax.set_title(f"Спектр Welch — {REPRESENTATIVE_SID} (fs≈{fs:.1f} Гц)")
    fig.tight_layout()
    _save(fig, "09_representative_psd.png")


def fig_coolant_comparison(df: pd.DataFrame) -> None:
    pairs = [
        ("Immersion_cooler_50W_water_flat__50W_Max_T_Test_1", "water"),
        ("Immersion_cooler_50W_HFE-7100_flat__HFE_50W_Max_T", "HFE-7100"),
    ]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for sid, label in pairs:
        sub = df.loc[df["series_id"] == sid].sort_values("reltime")
        if sub.empty:
            continue
        ax.plot(sub["reltime"], sub["temperature_c"], lw=0.8, label=label)
    ax.set_xlabel("reltime, с")
    ax.set_ylabel("Температура, °C")
    ax.set_title("Иммерсионное охлаждение 50 Вт: вода vs HFE-7100")
    ax.legend()
    fig.tight_layout()
    _save(fig, "10_coolant_comparison_50W.png")


def fig_split_distribution(summary: pd.DataFrame, split_map: dict[str, str]) -> None:
    summary = summary.copy()
    summary["split"] = summary["series_id"].map(split_map)
    pivot = summary.pivot_table(
        index="experiment_group", columns="split", values="series_id", aggfunc="count", fill_value=0
    ).reindex(columns=["train", "val", "test"], fill_value=0)
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    pivot.plot(kind="bar", stacked=True, ax=ax, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.set_ylabel("Число серий")
    ax.set_title("Распределение серий по train/val/test и группам")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    ax.legend(title="split")
    fig.tight_layout()
    _save(fig, "11_split_distribution.png")


def fig_within_series_split_example(
    df: pd.DataFrame, boundaries: dict[str, dict[str, list[float]]]
) -> None:
    sid = REPRESENTATIVE_SID if REPRESENTATIVE_SID in boundaries else next(iter(boundaries))
    sub = df.loc[df["series_id"] == sid].sort_values("reltime")
    bnd = boundaries[sid]
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.plot(sub["reltime"], sub["temperature_c"], lw=0.6, color="black")
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
    ymin, ymax = ax.get_ylim()
    for name, (a, b) in bnd.items():
        ax.axvspan(a, b, alpha=0.15, color=colors[name], label=name)
    ax.set_xlabel("reltime, с")
    ax.set_ylabel("Температура, °C")
    ax.set_title(f"Within-series split (последние 30%) — {sid}")
    handles, labels = ax.get_legend_handles_labels()
    seen: dict[str, object] = {}
    for h, lbl in zip(handles, labels):
        seen.setdefault(lbl, h)
    ax.legend(seen.values(), seen.keys(), loc="upper right")
    fig.tight_layout()
    _save(fig, "12_within_series_split_example.png")


def fig_heatmap_power_fan(summary: pd.DataFrame, df: pd.DataFrame) -> None:
    rows = []
    for _, meta in summary.iterrows():
        sub = df.loc[df["series_id"] == meta["series_id"]]
        if sub.empty:
            continue
        tail = sub.iloc[-max(1, len(sub) // 10) :]
        rows.append(
            {
                "power_w": meta["power_w"],
                "fan": meta["fan"],
                "experiment_group": meta["experiment_group"],
                "t_steady_c": float(tail["temperature_c"].mean()),
            }
        )
    flat = pd.DataFrame(rows)
    flat = flat.loc[flat["experiment_group"] == "Base_plate_temperature_from_IR_water_flat"]
    if flat.empty:
        return
    pivot = flat.pivot_table(index="power_w", columns="fan", values="t_steady_c", aggfunc="mean")
    pivot = pivot.reindex(columns=["no_fan", "fan_50", "fan_100"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="magma", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{p:g} W" for p in pivot.index])
    ax.set_xlabel("Вентилятор")
    ax.set_ylabel("Мощность")
    ax.set_title("Стационарная T (плоская поверхность, вода)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, label="°C")
    fig.tight_layout()
    _save(fig, "13_heatmap_power_fan.png")


def main() -> None:
    apply_style()
    print(f"[1/4] Reading processed data from {PROCESSED_DIR} ...")
    df = pd.read_parquet(PROCESSED_DIR / "all_series_resampled.parquet")
    summary = pd.read_csv(PROCESSED_DIR / "series_summary.csv")
    split_raw = json.loads((SPLITS_DIR / "series_split.json").read_text())
    split_map: dict[str, str] = {sid: name for name, sids in split_raw.items() for sid in sids}
    boundaries = json.loads((SPLITS_DIR / "within_series_split.json").read_text())
    print(f"      df rows={len(df):,}, series={summary.shape[0]}")

    print("[2/4] Per-series and overlay plots ...")
    fig_overview_all_series(df, summary)
    fig_overlay_per_group(df, summary)

    print("[3/4] Aggregate / distribution / heatmap plots ...")
    fig_steady_state_vs_power(df, summary)
    fig_temperature_distribution(df)
    fig_box_by_group(df)
    fig_split_distribution(summary, split_map)
    fig_heatmap_power_fan(summary, df)
    fig_coolant_comparison(df)

    print("[4/4] Time-series-analysis plots on representative series ...")
    rep = _representative_series(df)
    fig_smoothing(rep)
    fig_diff(rep)
    fig_acf_pacf(rep)
    fig_psd(rep)
    fig_within_series_split_example(df, boundaries)
    print("Done.")


if __name__ == "__main__":
    main()
