"""Smoke-test: загружает baseline-модели из ``outputs/models/`` и
прогоняет каждый из 5 методов сжатия для каждой из 7 моделей.

Цель — НЕ обучать, а убедиться, что `_save_compressed()` действительно
кладёт файлы в ``outputs/models_compression/<model>/<method>.<ext>``.

Использование::

    python scripts/smoke_compression_saves.py

После прогона проверяем дерево ``outputs/models_compression/``:
там должна быть 7 папок (по одной на модель) × 5 файлов (по методам).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from compression import build_all_handlers, prepare_seq_dataset  # noqa: E402
from compression.multi_model import prepare_tabular_dataset  # noqa: E402
from models.data_loader import (  # noqa: E402
    add_initial_temperature,
    discover_experiments,
    load_dataset,
    split_by_experiment_3way,
)


def main() -> None:
    cache = REPO / "outputs" / "models"
    compressed_dir = REPO / "outputs" / "models_compression"

    print(f"cache_dir       = {cache}")
    print(f"compressed_dir  = {compressed_dir}")

    print("\n[1/3] Подготовка данных…")
    splits = prepare_seq_dataset()
    df = load_dataset(discover_experiments(), downsample_hz=2.0)
    trn, val, tst = split_by_experiment_3way(df)
    trn, val, tst = add_initial_temperature(trn, val, tst, reference=df)
    tab = prepare_tabular_dataset(trn, val, tst)

    print("\n[2/3] Инициализируем 7 хэндлеров…")
    handlers = build_all_handlers(
        cache_dir=cache,
        seq_splits=splits,
        tab_splits=tab,
        compressed_dir=compressed_dir,
    )

    methods = [
        ("quantization", lambda h: h.compress_quantization()),
        ("pruning", lambda h: h.compress_pruning()),
        ("distillation", lambda h: h.compress_distillation()),
        ("weight_sharing", lambda h: h.compress_weight_sharing()),
        ("low_rank", lambda h: h.compress_low_rank()),
    ]

    print("\n[3/3] Прогон 7 моделей × 5 методов сжатия…")
    failed: list[tuple[str, str, str]] = []
    for h in handlers:
        print(f"\n--- {h.name} ({h.label}) ---")
        h.prepare()  # подгружает baseline из cache
        for name, fn in methods:
            t0 = time.time()
            try:
                fn(h)
            except Exception as exc:  # noqa: BLE001
                failed.append((h.name, name, repr(exc)))
                print(f"  [{name:<14s}] FAILED — {exc!r}")
                continue
            print(f"  [{name:<14s}] OK ({time.time() - t0:.1f}s)")

    print("\n=== Итоговое дерево outputs/models_compression/ ===")
    if compressed_dir.exists():
        for p in sorted(compressed_dir.rglob("*")):
            rel = str(p.relative_to(compressed_dir))
            if p.is_dir():
                print(f"  {rel}/")
            else:
                size_kb = p.stat().st_size / 1024
                print(f"  {rel:<40s} {size_kb:8.2f} KB")
    else:
        print("  (нет — _save_compressed ни разу не сработал)")

    if failed:
        print(f"\n!!! ОШИБОК: {len(failed)}")
        for name, method, err in failed:
            print(f"  - {name} / {method}: {err}")
        sys.exit(1)
    print("\nOK: все 7×5 сжатий сохранены.")


if __name__ == "__main__":
    main()
