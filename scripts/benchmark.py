"""Сравнение моделей: бэйзлайн vs улучшенные.

Запускается из корня репозитория:
    python scripts/benchmark.py [--quick]

Печатает таблицу метрик RMSE / MAE / R² на val и test для нескольких вариантов
линейной регрессии и XGBoost.  Бэйзлайн — это то, что было до улучшений
(poly2 + Ridge на 8 «v1»-признаках).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.data_loader import (  # noqa: E402
    add_initial_temperature,
    build_feature_matrix,
    build_feature_matrix_v2,
    build_feature_matrix_v3,
    discover_experiments,
    fit_t_inf_lookup,
    load_dataset,
    split_by_experiment_3way,
)
from models.plotting import regression_metrics, regression_metrics_extended  # noqa: E402

# Расширенная сетка α: у v2 матрица poly2 в разы шире, ей нужна более сильная регуляризация.
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def fmt(name: str, m: dict) -> str:
    return f"{name:<40} RMSE={m['rmse']:6.3f}  MAE={m['mae']:6.3f}  R²={m['r2']:7.3f}"


def evaluate(name, y_train, y_val, y_test, p_train, p_val, p_test):
    print(fmt(f"{name} | train", regression_metrics(y_train, p_train)))
    print(fmt(f"{name} | val  ", regression_metrics(y_val, p_val)))
    print(fmt(f"{name} | test ", regression_metrics(y_test, p_test)))


def per_exp_rmse(test_df: pd.DataFrame, y_pred: np.ndarray) -> list[tuple[str, float]]:
    df = test_df.copy()
    df["pred"] = y_pred
    rows = []
    for exp, g in df.groupby("experiment"):
        rows.append((exp, regression_metrics(g["temperature_C"], g["pred"])["rmse"]))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def per_exp_extended(
    test_df: pd.DataFrame, y_pred: np.ndarray
) -> list[tuple[str, dict]]:
    """Возвращает поэкспериментальный набор расширенных метрик
    (RMSE, MAE, NRMSE, флаг low_variance), отсортированный по убыванию RMSE."""
    df = test_df.copy()
    df["pred"] = y_pred
    rows: list[tuple[str, dict]] = []
    for exp, g in df.groupby("experiment"):
        m = regression_metrics_extended(g["temperature_C"], g["pred"])
        rows.append((exp, m))
    rows.sort(key=lambda r: r[1]["rmse"], reverse=True)
    return rows


def lin_search_alpha(make_pipeline, X_train, y_train, X_val, y_val):
    best_alpha, best_val_rmse, best_pipe = None, float("inf"), None
    for a in ALPHAS:
        pipe = make_pipeline(a)
        pipe.fit(X_train, y_train)
        val_rmse = regression_metrics(y_val, pipe.predict(X_val))["rmse"]
        if val_rmse < best_val_rmse:
            best_alpha, best_val_rmse, best_pipe = a, val_rmse, pipe
    return best_pipe, best_alpha, best_val_rmse


def run_lr_baseline_t(X_train, y_train, X_val, y_val, X_test, y_test):
    """Бэйзлайн: poly2 + Ridge, цель — T (как было до улучшений)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def make(a):
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=a)),
        ])

    best_pipe, a, vr = lin_search_alpha(make, X_train, y_train, X_val, y_val)
    print(f"  [LR baseline] best alpha={a} (val RMSE={vr:.3f})")
    return best_pipe.predict(X_train), best_pipe.predict(X_val), best_pipe.predict(X_test)


def run_lr_v2_poly_t(X_train, y_train, X_val, y_val, X_test, y_test):
    """v2-признаки + poly2 + Ridge, цель — T."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def make(a):
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=a)),
        ])

    best_pipe, a, vr = lin_search_alpha(make, X_train, y_train, X_val, y_val)
    print(f"  [LR v2 poly2 → T] best alpha={a} (val RMSE={vr:.3f})")
    return best_pipe.predict(X_train), best_pipe.predict(X_val), best_pipe.predict(X_test)


def run_lr_v2_poly_dt(X_train, dy_train, X_val, dy_val, X_test, dy_test, t0_train, t0_val, t0_test):
    """v2-признаки + poly2 + Ridge, цель — ΔT."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def make(a):
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=a)),
        ])

    # Подбираем α по val-RMSE *в исходных градусах*, чтобы метрика была сравнима.
    best_alpha, best_val_rmse, best_pipe = None, float("inf"), None
    for a in ALPHAS:
        pipe = make(a)
        pipe.fit(X_train, dy_train)
        y_val_pred = pipe.predict(X_val) + t0_val
        y_val_true = dy_val + t0_val
        val_rmse = regression_metrics(y_val_true, y_val_pred)["rmse"]
        if val_rmse < best_val_rmse:
            best_alpha, best_val_rmse, best_pipe = a, val_rmse, pipe
    print(f"  [LR v2 poly2 → ΔT] best alpha={best_alpha} (val RMSE={best_val_rmse:.3f})")
    return (
        best_pipe.predict(X_train) + t0_train,
        best_pipe.predict(X_val) + t0_val,
        best_pipe.predict(X_test) + t0_test,
    )


def run_xgb_baseline(Xb_train, y_train, Xb_val, y_val, Xb_test, y_test, quick=False):
    import xgboost as xgb

    n_est = 600 if quick else 3000
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=20.0,
        gamma=2.0,
        min_child_weight=50,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=80,
    )
    model.fit(Xb_train, y_train, eval_set=[(Xb_train, y_train), (Xb_val, y_val)], verbose=False)
    print(f"  [XGB baseline] best_iteration={model.best_iteration}")
    return model.predict(Xb_train), model.predict(Xb_val), model.predict(Xb_test)


def run_xgb_v2_t(X_train_df, y_train, X_val_df, y_val, X_test_df, y_test, quick=False):
    """XGBoost на v2-признаках, цель — T (как у бэйзлайна, но с phi_τ-фичами).
    Регуляризация чуть сильнее: depth=3, lambda=30."""
    import xgboost as xgb

    n_est = 600 if quick else 3000
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=30.0,
        gamma=2.0,
        min_child_weight=80,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=80,
    )
    model.fit(
        X_train_df.values, y_train,
        eval_set=[(X_train_df.values, y_train), (X_val_df.values, y_val)],
        verbose=False,
    )
    print(f"  [XGB v2 → T] best_iteration={model.best_iteration}")
    return (
        model.predict(X_train_df.values),
        model.predict(X_val_df.values),
        model.predict(X_test_df.values),
    )


def run_xgb_v2_dt(
    X_train_df, dy_train, X_val_df, dy_val, X_test_df, dy_test,
    t0_train, t0_val, t0_test, quick=False,
):
    """XGBoost на v2-признаках, цель — ΔT.  Депт 3, регуляризация чуть выше."""
    import xgboost as xgb

    n_est = 600 if quick else 3000
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=30.0,
        gamma=2.0,
        min_child_weight=80,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=80,
    )
    model.fit(
        X_train_df.values, dy_train,
        eval_set=[(X_train_df.values, dy_train), (X_val_df.values, dy_val)],
        verbose=False,
    )
    print(f"  [XGB v2 → ΔT] best_iteration={model.best_iteration}")
    return (
        model.predict(X_train_df.values) + t0_train,
        model.predict(X_val_df.values) + t0_val,
        model.predict(X_test_df.values) + t0_test,
    )


def run_lr_v3_poly_dt(
    X_train, dy_train, X_val, dy_val, X_test, dy_test,
    t0_train, t0_val, t0_test,
):
    """v3-признаки + poly2 + Ridge, цель — ΔT.

    v3 = v2 + симметричные direction-фичи: ``(T_inf_est − t0) · (1 − exp(−t/τ))``.
    Это даёт линейной модели один и тот же знак коэффициента и для нагрева, и
    для остывания.
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def make(a):
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=a)),
        ])

    best_alpha, best_val_rmse, best_pipe = None, float("inf"), None
    for a in ALPHAS:
        pipe = make(a)
        pipe.fit(X_train, dy_train)
        y_val_pred = pipe.predict(X_val) + t0_val
        y_val_true = dy_val + t0_val
        val_rmse = regression_metrics(y_val_true, y_val_pred)["rmse"]
        if val_rmse < best_val_rmse:
            best_alpha, best_val_rmse, best_pipe = a, val_rmse, pipe
    print(f"  [LR v3 poly2 → ΔT] best alpha={best_alpha} (val RMSE={best_val_rmse:.3f})")
    return (
        best_pipe.predict(X_train) + t0_train,
        best_pipe.predict(X_val) + t0_val,
        best_pipe.predict(X_test) + t0_test,
    )


def run_xgb_v3_dt(
    X_train_df, dy_train, X_val_df, dy_val, X_test_df, dy_test,
    t0_train, t0_val, t0_test, quick=False,
):
    """XGBoost на v3-признаках, цель — ΔT."""
    import xgboost as xgb

    n_est = 600 if quick else 3000
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=30.0,
        gamma=2.0,
        min_child_weight=80,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=80,
    )
    model.fit(
        X_train_df.values, dy_train,
        eval_set=[(X_train_df.values, dy_train), (X_val_df.values, dy_val)],
        verbose=False,
    )
    print(f"  [XGB v3 → ΔT] best_iteration={model.best_iteration}")
    return (
        model.predict(X_train_df.values) + t0_train,
        model.predict(X_val_df.values) + t0_val,
        model.predict(X_test_df.values) + t0_test,
    )


def run_xgb_v3_t(
    X_train_df, y_train, X_val_df, y_val, X_test_df, y_test, quick=False
):
    """XGBoost на v3-признаках, цель — T (для прямого сравнения с XGB v2 → T)."""
    import xgboost as xgb

    n_est = 600 if quick else 3000
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=30.0,
        gamma=2.0,
        min_child_weight=80,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=80,
    )
    model.fit(
        X_train_df.values, y_train,
        eval_set=[(X_train_df.values, y_train), (X_val_df.values, y_val)],
        verbose=False,
    )
    print(f"  [XGB v3 → T] best_iteration={model.best_iteration}")
    return (
        model.predict(X_train_df.values),
        model.predict(X_val_df.values),
        model.predict(X_test_df.values),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="меньше итераций XGB для быстрой проверки")
    args = ap.parse_args()

    print("=== Загрузка датасета ===")
    t0 = time.time()
    df = load_dataset(downsample_hz=None)
    print(f"  shape={df.shape}, experiments={df.experiment.nunique()} (за {time.time()-t0:.1f}s)")

    train_df, val_df, test_df = split_by_experiment_3way(df)
    train_df, val_df, test_df = add_initial_temperature(train_df, val_df, test_df, reference=df)

    y_train = train_df["temperature_C"].astype(float).values
    y_val = val_df["temperature_C"].astype(float).values
    y_test = test_df["temperature_C"].astype(float).values
    t0_train = train_df["t0_C"].astype(float).values
    t0_val = val_df["t0_C"].astype(float).values
    t0_test = test_df["t0_C"].astype(float).values
    dy_train = y_train - t0_train
    dy_val = y_val - t0_val
    dy_test = y_test - t0_test

    Xb_train = build_feature_matrix(train_df).values
    Xb_val = build_feature_matrix(val_df).values
    Xb_test = build_feature_matrix(test_df).values

    X2_train_df = build_feature_matrix_v2(train_df)
    X2_val_df = build_feature_matrix_v2(val_df)
    X2_test_df = build_feature_matrix_v2(test_df)

    # T_inf-регрессор обучаем строго на train; затем строим v3-фичи для всех трёх сплитов.
    t_inf_lookup = fit_t_inf_lookup(train_df)
    X3_train_df = build_feature_matrix_v3(train_df, t_inf_lookup)
    X3_val_df = build_feature_matrix_v3(val_df, t_inf_lookup)
    X3_test_df = build_feature_matrix_v3(test_df, t_inf_lookup)

    print(f"  baseline features ({Xb_train.shape[1]}): {list(build_feature_matrix(train_df).columns)}")
    print(f"  v2 features      ({X2_train_df.shape[1]}): {list(X2_train_df.columns)}")
    print(f"  v3 features      ({X3_train_df.shape[1]}): {list(X3_train_df.columns)}")

    all_results = {}

    print("\n=== Linear Regression — baseline (poly2 + Ridge → T) ===")
    p = run_lr_baseline_t(Xb_train, y_train, Xb_val, y_val, Xb_test, y_test)
    evaluate("LR baseline (poly2 → T)", y_train, y_val, y_test, *p)
    all_results["LR baseline"] = p

    print("\n=== Linear Regression — v2 features + poly2 → T ===")
    p = run_lr_v2_poly_t(
        X2_train_df.values, y_train, X2_val_df.values, y_val, X2_test_df.values, y_test
    )
    evaluate("LR v2 (poly2 → T)", y_train, y_val, y_test, *p)
    all_results["LR v2 poly2 T"] = p

    print("\n=== Linear Regression — v2 features + poly2 → ΔT ===")
    p = run_lr_v2_poly_dt(
        X2_train_df.values, dy_train, X2_val_df.values, dy_val, X2_test_df.values, dy_test,
        t0_train, t0_val, t0_test,
    )
    evaluate("LR v2 (poly2 → ΔT)", y_train, y_val, y_test, *p)
    all_results["LR v2 poly2 ΔT"] = p

    print("\n=== XGBoost — baseline ===")
    p = run_xgb_baseline(Xb_train, y_train, Xb_val, y_val, Xb_test, y_test, quick=args.quick)
    evaluate("XGB baseline", y_train, y_val, y_test, *p)
    all_results["XGB baseline"] = p

    print("\n=== XGBoost — v2 → T ===")
    p = run_xgb_v2_t(X2_train_df, y_train, X2_val_df, y_val, X2_test_df, y_test, quick=args.quick)
    evaluate("XGB v2 T", y_train, y_val, y_test, *p)
    all_results["XGB v2 T"] = p

    print("\n=== XGBoost — v2 → ΔT ===")
    p = run_xgb_v2_dt(
        X2_train_df, dy_train, X2_val_df, dy_val, X2_test_df, dy_test,
        t0_train, t0_val, t0_test, quick=args.quick,
    )
    evaluate("XGB v2 ΔT", y_train, y_val, y_test, *p)
    all_results["XGB v2 ΔT"] = p

    print("\n=== Linear Regression — v3 features + poly2 → ΔT ===")
    p = run_lr_v3_poly_dt(
        X3_train_df.values, dy_train, X3_val_df.values, dy_val, X3_test_df.values, dy_test,
        t0_train, t0_val, t0_test,
    )
    evaluate("LR v3 (poly2 → ΔT)", y_train, y_val, y_test, *p)
    all_results["LR v3 poly2 ΔT"] = p

    print("\n=== XGBoost — v3 → T ===")
    p = run_xgb_v3_t(
        X3_train_df, y_train, X3_val_df, y_val, X3_test_df, y_test,
        quick=args.quick,
    )
    evaluate("XGB v3 T", y_train, y_val, y_test, *p)
    all_results["XGB v3 T"] = p

    print("\n=== XGBoost — v3 → ΔT ===")
    p = run_xgb_v3_dt(
        X3_train_df, dy_train, X3_val_df, dy_val, X3_test_df, dy_test,
        t0_train, t0_val, t0_test, quick=args.quick,
    )
    evaluate("XGB v3 ΔT", y_train, y_val, y_test, *p)
    all_results["XGB v3 ΔT"] = p

    # ENSEMBLE v2: среднее лучшего LR v2 и XGB v2 (для сопоставимости с README).
    lr_best_v2 = all_results["LR v2 poly2 ΔT"]
    xgb_best_v2 = all_results["XGB v2 ΔT"]
    ens_v2 = (
        0.5 * (lr_best_v2[0] + xgb_best_v2[0]),
        0.5 * (lr_best_v2[1] + xgb_best_v2[1]),
        0.5 * (lr_best_v2[2] + xgb_best_v2[2]),
    )
    print("\n=== ENSEMBLE v2 — average(LR v2 ΔT, XGB v2 ΔT) ===")
    evaluate("ENSEMBLE v2", y_train, y_val, y_test, *ens_v2)
    all_results["ENSEMBLE v2"] = ens_v2

    # ENSEMBLE v3: среднее лучшего LR v3 и XGB v3 ΔT.
    lr_best_v3 = all_results["LR v3 poly2 ΔT"]
    xgb_best_v3 = all_results["XGB v3 ΔT"]
    ens_v3 = (
        0.5 * (lr_best_v3[0] + xgb_best_v3[0]),
        0.5 * (lr_best_v3[1] + xgb_best_v3[1]),
        0.5 * (lr_best_v3[2] + xgb_best_v3[2]),
    )
    print("\n=== ENSEMBLE v3 — average(LR v3 ΔT, XGB v3 ΔT) ===")
    evaluate("ENSEMBLE v3", y_train, y_val, y_test, *ens_v3)
    all_results["ENSEMBLE v3"] = ens_v3

    print("\n=== Per-experiment test RMSE / NRMSE (по убыванию RMSE) ===")
    for name, preds in all_results.items():
        rows = per_exp_extended(test_df, preds[2])
        print(f"  {name}:")
        for exp, m in rows:
            tag = " (low-var)" if m["low_variance"] else ""
            r2_str = f"R²={m['r2']:7.3f}" if not m["low_variance"] else "R²=  n/a "
            print(
                f"    {exp:<32} RMSE={m['rmse']:6.3f}  MAE={m['mae']:6.3f}  "
                f"NRMSE={m['nrmse']:5.3f}  ΔT={m['delta_t']:6.2f}  {r2_str}{tag}"
            )


if __name__ == "__main__":
    main()
