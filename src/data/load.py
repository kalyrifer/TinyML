"""Load raw IR temperature CSVs from `dataset/` into a single tidy DataFrame.

The repository ships 40 CSV files split across 5 experiment groups. Each file
holds a single time series of base-plate / immersion-cooler temperature
recorded by an IR camera. File and directory names encode the experiment
metadata (cooling mode, surface, coolant, power, fan setting).

This module parses every CSV, extracts metadata and returns a long-format
DataFrame plus a per-series summary table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATASET_DIRS: tuple[str, ...] = (
    "Base_plate_temperature_from_IR_water_flat",
    "Base_plate_temperature_from_IR_water_microchannels",
    "Immersion_cooler_100W_water_flat",
    "Immersion_cooler_50W_water_flat",
    "Immersion_cooler_50W_HFE-7100_flat",
)

POWER_RE = re.compile(r"(\d+(?:[._]\d+)?)[_\s]*W(?:[._]|$|\b)", re.IGNORECASE)
FAN_RE = re.compile(r"(no[_-]?fan|fan[_-]?\d+|F\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class SeriesMeta:
    series_id: str
    file: str
    experiment_group: str
    cooling_mode: str
    surface: str
    coolant: str
    power_w: float | None
    fan: str


def _classify_dir(group: str) -> tuple[str, str, str]:
    """Return (cooling_mode, surface, coolant) inferred from the group dir."""
    g = group.lower()
    cooling_mode = "immersion" if g.startswith("immersion") else "base_plate"
    surface = "microchannels" if "microchannel" in g else "flat"
    coolant = "HFE-7100" if "hfe" in g else "water"
    return cooling_mode, surface, coolant


def _parse_power(name: str) -> float | None:
    m = POWER_RE.search(name)
    if not m:
        return None
    raw = m.group(1).replace("_", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_fan(name: str) -> str:
    m = FAN_RE.search(name)
    if not m:
        return "unspecified"
    token = m.group(1).lower().replace("-", "_")
    if "no" in token:
        return "no_fan"
    digits = re.search(r"\d+", token)
    if not digits:
        return "unspecified"
    pct = int(digits.group(0))
    if token.startswith("f"):  # 'F100'
        return f"fan_{pct}"
    return f"fan_{pct}"


def _series_id(group: str, file_stem: str) -> str:
    return f"{group}__{file_stem}"


def _meta_for(csv_path: Path, dataset_root: Path) -> SeriesMeta:
    rel = csv_path.relative_to(dataset_root)
    group = rel.parts[0]
    cooling_mode, surface, coolant = _classify_dir(group)
    fname = csv_path.stem
    return SeriesMeta(
        series_id=_series_id(group, fname),
        file=str(rel),
        experiment_group=group,
        cooling_mode=cooling_mode,
        surface=surface,
        coolant=coolant,
        power_w=_parse_power(fname),
        fan=_parse_fan(fname),
    )


def _read_one(csv_path: Path) -> pd.DataFrame:
    """Read a single CSV, normalising the temperature column name.

    A few CSVs in the dataset contain trailing empty columns (``Unnamed: X``)
    that we drop before validating the schema.
    """
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != 4:
        raise ValueError(
            f"Unexpected column count {df.shape[1]} in {csv_path}: {list(df.columns)}"
        )
    df.columns = ["frame", "abstime", "reltime", "temperature_c"]
    df["frame"] = df["frame"].astype("int64")
    df["abstime"] = pd.to_datetime(df["abstime"], errors="coerce", utc=False, format="mixed")
    df["reltime"] = df["reltime"].astype("float64")
    df["temperature_c"] = df["temperature_c"].astype("float64")
    return df


def discover_csvs(dataset_root: Path) -> list[Path]:
    paths: list[Path] = []
    for sub in DATASET_DIRS:
        d = dataset_root / sub
        if not d.exists():
            continue
        paths.extend(sorted(d.glob("*.csv")))
    return paths


def load_all(dataset_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every CSV under ``dataset_root`` into one long DataFrame.

    Returns
    -------
    long_df : DataFrame with columns
        [series_id, frame, abstime, reltime, temperature_c,
         experiment_group, cooling_mode, surface, coolant, power_w, fan, file]
    summary : DataFrame with one row per series_id holding length, duration,
              mean dt, min/max/mean temperature.
    """
    csvs = discover_csvs(dataset_root)
    if not csvs:
        raise FileNotFoundError(f"No CSV files found under {dataset_root}")

    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    for path in csvs:
        meta = _meta_for(path, dataset_root)
        df = _read_one(path)
        df.insert(0, "series_id", meta.series_id)
        for k, v in meta.__dict__.items():
            if k == "series_id":
                continue
            df[k] = v
        frames.append(df)

        dt = df["reltime"].diff().dropna()
        summaries.append(
            {
                "series_id": meta.series_id,
                "experiment_group": meta.experiment_group,
                "cooling_mode": meta.cooling_mode,
                "surface": meta.surface,
                "coolant": meta.coolant,
                "power_w": meta.power_w,
                "fan": meta.fan,
                "n_samples": int(len(df)),
                "duration_s": float(df["reltime"].iloc[-1] - df["reltime"].iloc[0]),
                "mean_dt_s": float(dt.mean()) if len(dt) else float("nan"),
                "min_dt_s": float(dt.min()) if len(dt) else float("nan"),
                "max_dt_s": float(dt.max()) if len(dt) else float("nan"),
                "t_min_c": float(df["temperature_c"].min()),
                "t_max_c": float(df["temperature_c"].max()),
                "t_mean_c": float(df["temperature_c"].mean()),
                "file": meta.file,
            }
        )

    long_df = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(summaries).sort_values(
        ["experiment_group", "power_w", "fan"]
    ).reset_index(drop=True)
    return long_df, summary
