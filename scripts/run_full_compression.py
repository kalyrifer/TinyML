"""Полный прогон 7 моделей × 5 методов сжатия с записью CSV.

Запускает:
  * baseline-обучение (или загружает из кэша) каждой из 7 моделей
    (Linear, XGBoost, GRU(48), CNN/TCN(40), Transformer(48), PINN, N-BEATS);
  * каждый из 5 методов сжатия (quantization, pruning, distillation,
    weight_sharing, low_rank);
  * сохраняет полную таблицу в ``outputs/compression/comparison/metrics.csv``
    с **двумя** колонками test-RMSE / MAE / R²: «по всем 5 тест-эксп.»
    и «без `immersion_100W_Max_T_Test_1`».

Usage::

    python scripts/run_full_compression.py [--quick]

``--quick`` — короткий smoke-run без распиливания всех методов
(используется для CI и быстрой валидации).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from compression import prepare_seq_dataset  # noqa: E402
from compression.multi_model import (  # noqa: E402
    LinearRegressionHandler,
    XGBoostHandler,
    GRUHandler,
    CNNHandler,
    TransformerHandler,
    PINNHandler,
    NBEATSHandler,
    prepare_tabular_dataset,
)
from models.data_loader import (  # noqa: E402
    add_initial_temperature,
    discover_experiments,
    load_dataset,
    split_by_experiment_3way,
)


def main(quick: bool = False) -> None:
    # Baseline-модели (после обучения в разделе 4) хранятся в
    # ``outputs/models/<name>_baseline.<ext>``; сжатые версии каждого
    # метода — в ``outputs/models_compression/<name>/<method>.<ext>``.
    cache = REPO / "outputs" / "models"
    cache.mkdir(parents=True, exist_ok=True)
    compressed_dir = REPO / "outputs" / "models_compression"
    compressed_dir.mkdir(parents=True, exist_ok=True)
    out_dir = REPO / "outputs" / "compression" / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Загрузка данных…")
    splits = prepare_seq_dataset()
    df = load_dataset(discover_experiments(), downsample_hz=2.0)
    trn, val, tst = split_by_experiment_3way(df)
    trn, val, tst = add_initial_temperature(trn, val, tst, reference=df)
    tab = prepare_tabular_dataset(trn, val, tst)

    print("[2/4] Инициализируем 7 хэндлеров…")
    handlers = [
        LinearRegressionHandler(cache, tab, compressed_dir=compressed_dir),
        XGBoostHandler(cache, tab, compressed_dir=compressed_dir),
        GRUHandler(cache, splits, compressed_dir=compressed_dir),
        CNNHandler(cache, splits, compressed_dir=compressed_dir),
        TransformerHandler(cache, splits, compressed_dir=compressed_dir),
        PINNHandler(cache, splits, compressed_dir=compressed_dir),
        NBEATSHandler(cache, splits, compressed_dir=compressed_dir),
    ]

    all_rows: list[dict] = []

    print("[3/4] Прогон baseline + 5 методов сжатия для каждой модели…")
    methods = [
        ("baseline", lambda h: h.baseline_metrics()),
        ("quantization", lambda h: h.compress_quantization()),
        ("pruning", lambda h: h.compress_pruning()),
        ("distillation", lambda h: h.compress_distillation()),
        ("weight_sharing", lambda h: h.compress_weight_sharing()),
        ("low_rank", lambda h: h.compress_low_rank()),
    ]
    if quick:
        methods = [("baseline", lambda h: h.baseline_metrics()),
                   ("low_rank", lambda h: h.compress_low_rank())]

    for h in handlers:
        print(f"\n=== {h.name} ({h.label}) ===")
        t0 = time.time()
        try:
            h.prepare()  # обучение базовой модели (с кэшем)
        except Exception as e:
            print(f"  !! prepare failed: {e}")
            continue
        for mname, mfn in methods:
            t_m = time.time()
            try:
                res = mfn(h)
                row = res.to_row()
                all_rows.append(row)
                print(f"  {mname:<14s}  test_RMSE={row['test_rmse']:.3f} "
                      f"(no_imm={row['test_rmse_no_imm']:.3f})  "
                      f"size={row['size_kb']:.1f}KB  "
                      f"x{row['compression_x']:.1f}  "
                      f"[{time.time()-t_m:.1f}s]")
            except Exception as e:
                print(f"  {mname:<14s}  !! {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
        print(f"  [{time.time()-t0:.0f}s total]")

    print(f"\n[4/4] Запись {out_dir / 'metrics.csv'}…")
    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(out_dir / "metrics.csv", index=False)
    print(f"  saved: {len(df_out)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Короткий прогон (только baseline + low_rank)")
    args = parser.parse_args()
    main(quick=args.quick)
