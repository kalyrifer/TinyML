"""Train / validation / test splitting strategies for the temperature dataset.

Two complementary splits are produced:

* **Series-level split** — entire series are assigned to one of {train, val,
  test}, stratified by ``(experiment_group, fan)`` so every regime appears in
  the training set when possible. Used when models are trained on whole series
  and evaluated on unseen experimental conditions.
* **Within-series split** — for every series the last ``test_frac`` of points
  (by ``reltime``) is reserved as a hold-out, and an additional ``val_frac``
  before that becomes validation. Used for one-step / multi-step ahead
  forecasting where the model sees the early part of a series at training
  time and must extrapolate forward.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

SplitMap = dict[str, str]  # series_id -> "train" | "val" | "test"


def stratified_series_split(
    summary: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> SplitMap:
    """Assign each series to train/val/test, stratified by group+fan.

    For tiny strata (fewer than 3 series) we fall back to: first sample to
    train, second to val, third to test, additional samples cycle.
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train+val+test must sum to 1")

    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    for _, row in summary.iterrows():
        key = (str(row["experiment_group"]), str(row["fan"]))
        by_stratum[key].append(str(row["series_id"]))

    split_map: SplitMap = {}
    for key, sids in by_stratum.items():
        sids = list(sids)
        rng.shuffle(sids)
        n = len(sids)
        if n == 1:
            split_map[sids[0]] = "train"
            continue
        if n == 2:
            split_map[sids[0]] = "train"
            split_map[sids[1]] = "val"
            continue
        n_train = max(1, int(round(n * train_frac)))
        n_val = max(1, int(round(n * val_frac)))
        n_train = min(n_train, n - 2)
        n_val = min(n_val, n - n_train - 1)
        for i, sid in enumerate(sids):
            if i < n_train:
                split_map[sid] = "train"
            elif i < n_train + n_val:
                split_map[sid] = "val"
            else:
                split_map[sid] = "test"
    return split_map


def within_series_split(
    long_df: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> dict[str, dict[str, list[float]]]:
    """For each series, return time-based split boundaries on ``reltime``.

    Returns
    -------
    mapping : ``{series_id: {"train": [t0, t_train_end],
                             "val":   [t_train_end, t_val_end],
                             "test":  [t_val_end, t1]}}``
    """
    out: dict[str, dict[str, list[float]]] = {}
    for sid, grp in long_df.groupby("series_id", sort=False):
        t = grp["reltime"]
        t0 = float(t.iloc[0])
        t1 = float(t.iloc[-1])
        span = t1 - t0
        t_val_start = t0 + span * (1.0 - val_frac - test_frac)
        t_test_start = t0 + span * (1.0 - test_frac)
        out[str(sid)] = {
            "train": [t0, t_val_start],
            "val": [t_val_start, t_test_start],
            "test": [t_test_start, t1],
        }
    return out


def save_series_split(split_map: SplitMap, path: Path) -> None:
    by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sid, name in split_map.items():
        by_split[name].append(sid)
    for v in by_split.values():
        v.sort()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(by_split, indent=2))


def save_within_series_split(
    boundaries: dict[str, dict[str, list[float]]], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(boundaries, indent=2, sort_keys=True))


def load_series_split(path: Path) -> SplitMap:
    raw = json.loads(path.read_text())
    out: SplitMap = {}
    for name, sids in raw.items():
        for sid in sids:
            out[sid] = name
    return out
