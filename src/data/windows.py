"""Sliding-window utility for sequence-to-one forecasting.

This is preparatory work for chapter 4 (model development). We expose a single
``make_windows`` helper used in 3.1 only to verify the pipeline is consistent
end-to-end (an example windowed array is saved alongside the splits).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_windows(
    series: pd.DataFrame,
    value_col: str = "temperature_norm",
    input_len: int = 128,
    horizon: int = 1,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) sliding windows for a single sorted-by-time series.

    Parameters
    ----------
    series : DataFrame with ``value_col`` already sorted in time.
    input_len : window length.
    horizon : prediction horizon (number of steps ahead for ``y``).
    stride : step between consecutive windows.
    """
    values = series[value_col].to_numpy(dtype=np.float32)
    n = values.size
    n_windows = max(0, (n - input_len - horizon) // stride + 1)
    if n_windows <= 0:
        return (
            np.empty((0, input_len), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    starts = np.arange(0, n_windows * stride, stride, dtype=np.int64)
    X = np.stack([values[s : s + input_len] for s in starts], axis=0)
    y = np.stack([values[s + input_len + horizon - 1] for s in starts], axis=0)
    return X.astype(np.float32), y.astype(np.float32)
