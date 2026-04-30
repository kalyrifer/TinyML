"""Cleaning, optional resampling and normalisation utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Scaler:
    """Simple fit/transform container for both z-score and min-max scaling."""

    method: str  # "zscore" or "minmax"
    mean: float
    std: float
    min: float
    max: float
    fit_on: str  # description of which split was used to fit

    def transform(self, x: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self.method == "zscore":
            if self.std == 0:
                return arr - self.mean
            return (arr - self.mean) / self.std
        if self.method == "minmax":
            rng = self.max - self.min
            if rng == 0:
                return np.zeros_like(arr)
            return (arr - self.min) / rng
        raise ValueError(f"Unknown method: {self.method}")

    def inverse_transform(self, x: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self.method == "zscore":
            return arr * self.std + self.mean
        if self.method == "minmax":
            return arr * (self.max - self.min) + self.min
        raise ValueError(f"Unknown method: {self.method}")

    def to_dict(self) -> dict:
        return asdict(self)


def fit_scaler(values: np.ndarray, method: str, fit_on: str) -> Scaler:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Cannot fit scaler on empty array")
    return Scaler(
        method=method,
        mean=float(arr.mean()),
        std=float(arr.std(ddof=0)),
        min=float(arr.min()),
        max=float(arr.max()),
        fit_on=fit_on,
    )


def save_scalers(scalers: dict[str, Scaler], path: Path) -> None:
    payload = {name: s.to_dict() for name, s in scalers.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def load_scalers(path: Path) -> dict[str, Scaler]:
    payload = json.loads(path.read_text())
    return {name: Scaler(**cfg) for name, cfg in payload.items()}


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate (series_id, reltime) rows, keeping the first."""
    return df.drop_duplicates(subset=["series_id", "reltime"], keep="first")


def resample_uniform(
    df: pd.DataFrame, dt_seconds: float = 0.05
) -> pd.DataFrame:
    """Resample each series onto a uniform ``dt_seconds`` grid via linear interp.

    Keeps metadata columns. Adds an ``is_resampled`` flag (always True for the
    output).
    """
    out_chunks: list[pd.DataFrame] = []
    meta_cols = [
        "experiment_group",
        "cooling_mode",
        "surface",
        "coolant",
        "power_w",
        "fan",
        "file",
    ]
    for sid, grp in df.groupby("series_id", sort=False):
        grp = grp.dropna(subset=["reltime", "temperature_c"]).sort_values("reltime")
        if grp.empty:
            continue
        t0 = float(grp["reltime"].iloc[0])
        t1 = float(grp["reltime"].iloc[-1])
        if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
            continue
        new_t = np.arange(t0, t1, dt_seconds)
        if new_t.size == 0:
            continue
        new_temp = np.interp(new_t, grp["reltime"].to_numpy(), grp["temperature_c"].to_numpy())
        chunk = pd.DataFrame(
            {
                "series_id": sid,
                "reltime": new_t,
                "temperature_c": new_temp,
                "is_resampled": True,
            }
        )
        for c in meta_cols:
            chunk[c] = grp[c].iloc[0]
        out_chunks.append(chunk)
    return pd.concat(out_chunks, ignore_index=True)


def add_normalised_columns(
    df: pd.DataFrame, scalers: dict[str, Scaler]
) -> pd.DataFrame:
    """Add ``temperature_norm`` (zscore) and ``temperature_minmax`` columns."""
    out = df.copy()
    if "zscore" in scalers:
        out["temperature_norm"] = scalers["zscore"].transform(df["temperature_c"])
    if "minmax" in scalers:
        out["temperature_minmax"] = scalers["minmax"].transform(df["temperature_c"])
    return out
