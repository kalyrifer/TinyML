"""Сгенерировать сводные графики и pivots из metrics.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

CMP = REPO / "outputs/compression/comparison"
df = pd.read_csv(CMP / "metrics.csv")

# Очевидное имя «model» для ось X
df["model"] = df["model"].astype(str)
df["method"] = df["method"].astype(str)

# ---------------- Pivots ----------------
piv_test = df.pivot_table(index="model", columns="method", values="test_rmse", aggfunc="min")
piv_test_no = df.pivot_table(index="model", columns="method", values="test_rmse_no_imm", aggfunc="min")
piv_size = df.pivot_table(index="model", columns="method", values="size_kb", aggfunc="min")
piv_x = df.pivot_table(index="model", columns="method", values="compression_x", aggfunc="max")
piv_inf = df.pivot_table(index="model", columns="method", values="inference_ms", aggfunc="median")
piv_par = df.pivot_table(index="model", columns="method", values="n_params", aggfunc="median")

piv_test.to_csv(CMP / "pivot_test_rmse.csv")
piv_test_no.to_csv(CMP / "pivot_test_rmse_no_imm.csv")
piv_size.to_csv(CMP / "pivot_size_kb.csv")
piv_x.to_csv(CMP / "pivot_compression.csv")
piv_inf.to_csv(CMP / "pivot_inference_ms.csv")
piv_par.to_csv(CMP / "pivot_params.csv")
print("Pivots saved.")

# ---------------- best_by_model ----------------
non_base = df[df.method != "baseline"].copy()
best_by_no = non_base.loc[non_base.groupby("model")["test_rmse_no_imm"].idxmin()]
best_by_no = best_by_no[["model", "method", "variant", "test_rmse", "test_rmse_no_imm",
                          "size_kb", "compression_x", "inference_ms"]]
best_by_no.to_csv(CMP / "best_by_model.csv", index=False)
print("best_by_model.csv saved")

# ---------------- Heatmap ----------------
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, mat, title in zip(
    axes,
    [piv_test, piv_test_no],
    ["test RMSE (все 5)", "test RMSE (без immersion_100W)"],
):
    im = ax.imshow(mat.values, aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=20)
    ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="black")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(CMP / "heatmaps.png", dpi=130, bbox_inches="tight")
plt.close()
print("heatmaps.png saved")

# ---------------- Bar chart: baseline test_rmse + test_rmse_no_imm ----------------
fig, ax = plt.subplots(figsize=(11, 5))
baseline = df[df.method == "baseline"].set_index("model")
models = baseline.index.tolist()
x = np.arange(len(models))
ax.bar(x - 0.2, baseline["test_rmse"].values, 0.4, label="test RMSE (все 5 эксп.)")
ax.bar(x + 0.2, baseline["test_rmse_no_imm"].values, 0.4, label="test RMSE (без immersion_100W)")
ax.set_xticks(x); ax.set_xticklabels(models, rotation=15)
ax.set_ylabel("RMSE, °C")
ax.set_title("Базовые модели — две метрики test RMSE")
ax.legend()
for i, (a, b) in enumerate(zip(baseline["test_rmse"].values, baseline["test_rmse_no_imm"].values)):
    ax.text(x[i] - 0.2, a + 0.2, f"{a:.1f}", ha="center", fontsize=8)
    ax.text(x[i] + 0.2, b + 0.2, f"{b:.1f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(CMP / "baseline_dual_metrics.png", dpi=140, bbox_inches="tight")
plt.close()
print("baseline_dual_metrics.png saved")

# ---------------- Compression bar chart ----------------
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
methods = [m for m in piv_test.columns if m != "baseline"]
for ax, mname in zip(axes.flat, methods):
    base_rmse = piv_test["baseline"]
    comp_rmse_no = piv_test_no.get(mname, pd.Series(dtype=float))
    base_rmse_no = piv_test_no["baseline"]
    if comp_rmse_no.empty:
        ax.axis("off"); continue
    common = base_rmse.index
    x = np.arange(len(common))
    ax.bar(x - 0.2, base_rmse_no.loc[common].values, 0.4, label="baseline no_imm", alpha=0.5)
    ax.bar(x + 0.2, comp_rmse_no.loc[common].fillna(0).values, 0.4, label=mname + " no_imm")
    ax.set_xticks(x); ax.set_xticklabels(common, rotation=15, fontsize=7)
    ax.set_title(mname)
    ax.legend(fontsize=7)
# Скрыть лишние оси
for ax in axes.flat[len(methods):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(CMP / "per_model_bars.png", dpi=140, bbox_inches="tight")
plt.close()
print("per_model_bars.png saved")

# ---------------- Pareto: size vs test_rmse_no_imm ----------------
fig, ax = plt.subplots(figsize=(10, 6))
for model, grp in df.groupby("model"):
    ax.scatter(grp["size_kb"], grp["test_rmse_no_imm"], label=model, s=40)
    for _, row in grp.iterrows():
        ax.text(row["size_kb"], row["test_rmse_no_imm"], row["method"][:3],
                fontsize=6, ha="left", va="bottom")
ax.set_xlabel("size, KB (log)")
ax.set_ylabel("test RMSE no_imm, °C")
ax.set_xscale("log")
ax.set_title("Pareto: размер vs ошибка (без immersion_100W)")
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CMP / "pareto.png", dpi=140, bbox_inches="tight")
plt.close()
print("pareto.png saved")

print("\nAll plots/pivots generated.")
