"""Build the processed dataset for sections 3.1.

Steps:
1. Read every CSV under ``dataset/`` into a single long DataFrame.
2. Deduplicate rows.
3. Build a uniform 50 ms grid via linear interpolation (saved alongside the
   raw, irregular series).
4. Compute z-score and min-max scalers on the *training* split only and store
   their parameters.
5. Add ``temperature_norm`` / ``temperature_minmax`` columns.
6. Persist series-level and within-series train/val/test splits.
7. Save an example windowed array (input_len=128, horizon=1) for sanity.

Artifacts are written to ``data/processed/`` and ``data/splits/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.data.load import load_all  # noqa: E402
from src.data.preprocess import (  # noqa: E402
    add_normalised_columns,
    deduplicate,
    fit_scaler,
    resample_uniform,
    save_scalers,
)
from src.data.split import (  # noqa: E402
    save_series_split,
    save_within_series_split,
    stratified_series_split,
    within_series_split,
)
from src.data.windows import make_windows  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

RESAMPLE_DT = 0.05  # seconds (20 Hz)
SEED = 42


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading CSVs from {DATASET_DIR} ...")
    long_df, summary = load_all(DATASET_DIR)
    print(f"      {len(summary)} series, {len(long_df):,} total rows")

    print("[2/7] Deduplicating ...")
    long_df = deduplicate(long_df)

    print(f"[3/7] Resampling to a uniform {RESAMPLE_DT * 1000:.0f} ms grid ...")
    resampled = resample_uniform(long_df, dt_seconds=RESAMPLE_DT)
    print(f"      resampled rows: {len(resampled):,}")

    print("[4/7] Computing series-level train/val/test split ...")
    split_map = stratified_series_split(summary, seed=SEED)
    counts = {k: 0 for k in ("train", "val", "test")}
    for v in split_map.values():
        counts[v] += 1
    print(f"      series counts: {counts}")
    save_series_split(split_map, SPLITS_DIR / "series_split.json")

    print("[5/7] Fitting scalers on training data only ...")
    train_ids = {sid for sid, name in split_map.items() if name == "train"}
    train_temps = resampled.loc[
        resampled["series_id"].isin(train_ids), "temperature_c"
    ].to_numpy()
    scalers = {
        "zscore": fit_scaler(train_temps, method="zscore", fit_on="train_series"),
        "minmax": fit_scaler(train_temps, method="minmax", fit_on="train_series"),
    }
    save_scalers(scalers, PROCESSED_DIR / "scaler.json")
    print(
        "      zscore: mean={:.3f}, std={:.3f} ; minmax: [{:.3f}, {:.3f}]".format(
            scalers["zscore"].mean,
            scalers["zscore"].std,
            scalers["minmax"].min,
            scalers["minmax"].max,
        )
    )

    print("[6/7] Writing parquet files ...")
    raw_with_norm = add_normalised_columns(long_df, scalers)
    resampled_with_norm = add_normalised_columns(resampled, scalers)
    raw_with_norm["split"] = raw_with_norm["series_id"].map(split_map)
    resampled_with_norm["split"] = resampled_with_norm["series_id"].map(split_map)

    raw_with_norm.to_parquet(
        PROCESSED_DIR / "all_series_long.parquet", index=False
    )
    resampled_with_norm.to_parquet(
        PROCESSED_DIR / "all_series_resampled.parquet", index=False
    )
    summary.to_csv(PROCESSED_DIR / "series_summary.csv", index=False)

    print("[7/7] Computing within-series splits & example windows ...")
    boundaries = within_series_split(resampled_with_norm)
    save_within_series_split(boundaries, SPLITS_DIR / "within_series_split.json")

    example_sid = summary.iloc[0]["series_id"]
    example_series = resampled_with_norm.loc[
        resampled_with_norm["series_id"] == example_sid
    ].sort_values("reltime")
    X, y = make_windows(
        example_series, value_col="temperature_norm", input_len=128, horizon=1
    )
    np.savez_compressed(
        SPLITS_DIR / "example_windows.npz",
        X=X,
        y=y,
        series_id=np.array([example_sid]),
        input_len=np.array([128]),
        horizon=np.array([1]),
    )
    print(f"      example windows for {example_sid}: X={X.shape}, y={y.shape}")
    print("Done.")


if __name__ == "__main__":
    main()
