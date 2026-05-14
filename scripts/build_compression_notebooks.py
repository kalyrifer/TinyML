"""Генератор compression-ноутбуков `5_*.ipynb` для всех 5 моделей.

Создаёт пять файлов в ``notebooks/``:
  * ``5_1_quantization.ipynb``         — квантование (LR, XGB, GRU, CNN, Transformer).
  * ``5_2_pruning.ipynb``              — magnitude pruning (для каждой модели — свой аналог).
  * ``5_3_distillation.ipynb``         — knowledge distillation (teacher → student).
  * ``5_4_weight_sharing.ipynb``       — k-means weight sharing.
  * ``5_5_compression_comparison.ipynb`` — сводное сравнение 5 моделей × 4 методов.

Все ноутбуки построены по одной схеме:
  1. Импорты + загрузка данных (общая для всех моделей).
  2. Подготовка `seq_splits` и `tab_splits` (фичи для LR/XGB и
     последовательности для GRU/CNN/Transformer).
  3. Сборка списка хэндлеров `compression.build_all_handlers(...)`.
  4. Обучение / подгрузка baseline каждой модели.
  5. Применение нужного метода сжатия ко всем 5 моделям.
  6. Сохранение результатов в CSV и построение графиков.

Запуск:
    python scripts/build_compression_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


# =====================================================================
# Общие куски кода
# =====================================================================

CELL_IMPORTS = """
import sys, os
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import copy
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from models.data_loader import (
    discover_experiments, load_dataset,
    split_by_experiment_3way, add_initial_temperature,
)
from compression import (
    prepare_seq_dataset, prepare_tabular_dataset,
    build_all_handlers, CompressionResult,
    pick_device, describe_device,
)

torch.manual_seed(42)
np.random.seed(42)

OUT_DIR = REPO_ROOT / 'outputs' / 'compression'
OUT_DIR.mkdir(parents=True, exist_ok=True)
# Baseline-модели из раздела 4 лежат в outputs/models/ — раздел 5
# их подгружает, не переобучая.  Сжатые версии сохраняются в
# outputs/models_compression/<model>/<method>.<ext>.
CACHE_DIR = REPO_ROOT / 'outputs' / 'models'
CACHE_DIR.mkdir(parents=True, exist_ok=True)
COMPRESSED_DIR = REPO_ROOT / 'outputs' / 'models_compression'
COMPRESSED_DIR.mkdir(parents=True, exist_ok=True)

# Авто-выбор устройства: CUDA → MPS → CPU.
# Чтобы принудительно посчитать на CPU, выставьте device = torch.device('cpu') ниже.
device = pick_device()
print('REPO_ROOT =', REPO_ROOT)
print('OUT_DIR   =', OUT_DIR)
print('DEVICE    =', describe_device(device))
if device.type == 'cuda':
    print('           torch.cuda.is_available() =', torch.cuda.is_available(),
          '| device_count =', torch.cuda.device_count())
"""

CELL_PREPARE_DATA = """
# 1) Seq-сплиты — используются GRU / CNN / Transformer (тот же пайплайн, что в 4_2_*.ipynb).
seq_splits = prepare_seq_dataset()
print('seq:   n_features =', seq_splits.n_features)
print('       train shape', seq_splits.train_seq.x.shape,
      'real-steps:', int(seq_splits.train_seq.mask.sum()))

# 2) Tabular-сплиты — для LR / XGBoost.  Используем тот же 3-way сплит,
#    что и в 4_1_*.ipynb (downsample_hz=None — все ~50 Гц данные).
experiments = discover_experiments()
df = load_dataset(experiments, downsample_hz=None)
train_df, val_df, test_df = split_by_experiment_3way(df)
train_df, val_df, test_df = add_initial_temperature(train_df, val_df, test_df, reference=df)
tab_splits = prepare_tabular_dataset(train_df, val_df, test_df)
print('tab:   n_features =', len(tab_splits.feature_names),
      ' train =', tab_splits.X_train.shape,
      ' val =', tab_splits.X_val.shape,
      ' test =', tab_splits.X_test.shape)

# 3) Список из 5 хэндлеров (LR, XGB, GRU, CNN, Transformer).
# Seq-модели (GRU/CNN/Transformer) обучаются на `device`, XGBoost использует это
# же устройство (device=cuda в XGBRegressor) если выбран CUDA.
# Linear Regression — всегда CPU (sklearn не поддерживает GPU).
handlers = build_all_handlers(
    cache_dir=CACHE_DIR,
    seq_splits=seq_splits,
    tab_splits=tab_splits,
    device=device,
    compressed_dir=COMPRESSED_DIR,
)
print()
print('5 моделей для сжатия:')
for h in handlers:
    dev = getattr(h, 'device', None)
    dev_str = f' [{dev}]' if dev is not None else ''
    print(f'  • {h.name:<20s}  {h.label}{dev_str}')
"""

CELL_BASELINE_METRICS = """
# Обучаем (или подгружаем из кеша) каждую модель и считаем baseline-метрики.
baseline_rows = []
for h in handlers:
    print(f'==> {h.name:<20s} prepare baseline ...', end=' ', flush=True)
    t0 = time.perf_counter()
    res = h.baseline_metrics()
    print(f'{time.perf_counter()-t0:.1f}s — params={res.n_params:,d}, size={res.size_bytes/1024:.2f} KB, test_rmse={res.test_rmse:.2f} °C')
    baseline_rows.append(res.to_row())

baseline_df = pd.DataFrame(baseline_rows)
print()
print(baseline_df[['model', 'n_params', 'size_kb', 'val_rmse', 'test_rmse', 'test_r2', 'inference_ms']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
"""

CELL_VISUALIZE_METRIC = """
def _plot_grouped_bars(df, *, value_col, title, ylabel, ax, method_order, model_order, log=False):
    width = 0.16
    x = np.arange(len(model_order))
    for i, method in enumerate(method_order):
        ys = []
        for model in model_order:
            sub = df[(df['model'] == model) & (df['method'] == method)]
            ys.append(float(sub[value_col].iloc[0]) if not sub.empty else np.nan)
        ax.bar(x + i*width - (len(method_order)-1)*width/2, ys, width=width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(model_order, rotation=15, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')
"""


# =====================================================================
# Per-method cells
# =====================================================================

QUANT_INTRO_MD = """\
# 5.1 Сжатие моделей — **Квантование** (PTQ INT8, все 5 моделей)

**Что делает этот ноутбук:**
Применяет пост-тренировочное квантование (PTQ) ко всем 5 моделям из раздела 4:

| модель                  | реализация квантования                                                        |
|-------------------------|-------------------------------------------------------------------------------|
| Linear Regression       | INT8 для коэффициентов Ridge (per-tensor, симметрично)                        |
| XGBoost                 | INT8 для всех leaf-значений во всех деревьях                                  |
| GRU                     | `torch.ao.quantization.quantize_dynamic` (Linear + GRU)                       |
| CNN/TCN                 | симулированное static INT8 (Conv1d / Linear)                                  |
| Transformer             | `quantize_dynamic` (4× `nn.Linear` в каждом encoder-блоке) + static-sim       |

Для каждой модели считаем число параметров, размер на диске,
val/test RMSE/MAE/R², время инференса и сравниваем с baseline (FP32).
"""

QUANT_SECTION_MD = """\
## 3. Применяем квантование ко всем 5 моделям

Для каждой модели вызываем `handler.compress_quantization(...)`.  Внутри:
* для GRU/Transformer работает «настоящий» `quantize_dynamic`;
* для CNN/TCN — `apply_static_quantization_simulated` (Conv1d не поддерживается
  PyTorch quantize_dynamic);
* для LR — округление коэффициентов Ridge до 256-шаговой сетки;
* для XGBoost — округление leaf-значений до 256-шаговой сетки.
"""

QUANT_APPLY_CELL = """
quant_rows = []
for h in handlers:
    print(f'==> {h.name:<20s} quantization ...', end=' ', flush=True)
    t0 = time.perf_counter()
    res = h.compress_quantization()
    print(f'{time.perf_counter()-t0:.1f}s — size={res.size_bytes/1024:.2f} KB (×{res.compression_ratio:.2f}), test_rmse={res.test_rmse:.2f} °C')
    quant_rows.append(res.to_row())

quant_df = pd.DataFrame(quant_rows)
quant_df
"""

QUANT_PLOT_CELL = """
quant_dir = OUT_DIR / 'quantization'
quant_dir.mkdir(parents=True, exist_ok=True)
combined = pd.concat([baseline_df.assign(method='baseline'), quant_df.assign(method='quantization')], ignore_index=True)
combined.to_csv(quant_dir / 'metrics.csv', index=False)

# Графики: размер до/после, test RMSE до/после.
model_order = combined['model'].drop_duplicates().tolist()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 1) Размер модели (KB), log-scale
size_before = baseline_df.set_index('model')['size_kb'].reindex(model_order).values
size_after  = quant_df.set_index('model')['size_kb'].reindex(model_order).values
x = np.arange(len(model_order))
w = 0.36
axes[0].bar(x - w/2, size_before, w, label='baseline (fp32)', color='tab:blue')
axes[0].bar(x + w/2, size_after,  w, label='quantized (int8)', color='tab:orange')
axes[0].set_yscale('log')
axes[0].set_xticks(x); axes[0].set_xticklabels(model_order, rotation=15, ha='right')
axes[0].set_ylabel('Размер, KB (log)')
axes[0].set_title('Размер модели: baseline vs int8')
axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')
for xi, vb, va in zip(x, size_before, size_after):
    axes[0].text(xi - w/2, vb, f'{vb:.1f}', ha='center', va='bottom', fontsize=8)
    axes[0].text(xi + w/2, va, f'{va:.1f}', ha='center', va='bottom', fontsize=8)

# 2) Test RMSE до/после
rmse_before = baseline_df.set_index('model')['test_rmse'].reindex(model_order).values
rmse_after  = quant_df.set_index('model')['test_rmse'].reindex(model_order).values
axes[1].bar(x - w/2, rmse_before, w, label='baseline', color='tab:blue')
axes[1].bar(x + w/2, rmse_after,  w, label='quantized', color='tab:orange')
axes[1].set_xticks(x); axes[1].set_xticklabels(model_order, rotation=15, ha='right')
axes[1].set_ylabel('Test RMSE, °C')
axes[1].set_title('Test RMSE: baseline vs int8')
axes[1].legend(); axes[1].grid(True, alpha=0.3, axis='y')

# 3) Коэффициент сжатия
ratio = (size_before / np.where(size_after > 0, size_after, np.nan))
axes[2].bar(x, ratio, color='tab:green')
axes[2].set_xticks(x); axes[2].set_xticklabels(model_order, rotation=15, ha='right')
axes[2].set_ylabel('Compression ×')
axes[2].set_title('Сжатие baseline / quantized')
axes[2].grid(True, alpha=0.3, axis='y')
for xi, v in zip(x, ratio):
    if np.isfinite(v):
        axes[2].text(xi, v, f'×{v:.1f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(quant_dir / 'quantization.png', dpi=140, bbox_inches='tight')
plt.show()

print('Сохранено в', quant_dir)
"""


# --- pruning ----------------------------------------------------------

PRUNE_INTRO_MD = """\
# 5.2 Сжатие моделей — **Pruning** (magnitude, все 5 моделей)

**Что делает этот ноутбук:**
Применяет magnitude-style pruning ко всем 5 моделям:

| модель                  | реализация pruning                                                        |
|-------------------------|---------------------------------------------------------------------------|
| Linear Regression       | обнуление коэффициентов Ridge с наименьшим \\|w\\| (`amount=0.7`)        |
| XGBoost                 | обрезание длинного хвоста деревьев (`keep_ratio=0.3` — оставляем 30 %)    |
| GRU                     | global magnitude pruning + fine-tune (60 эпох, маска нулей)              |
| CNN/TCN                 | global magnitude pruning + fine-tune (60 эпох)                            |
| Transformer             | global magnitude pruning + fine-tune (60 эпох)                            |

Для seq-моделей делаем **fine-tune после pruning**, замораживая нули.  Без него > 30 %
sparsity ломает регрессию.  Размер моделей считаем по sparse-CSR-кодировке.
"""

PRUNE_APPLY_CELL = """
# Уровень pruning по умолчанию (можно изменить ниже): 70 % обнуления для нейросетей,
# 30 % деревьев оставляем для XGBoost.  LR — тот же 70 %.
DEFAULT_AMOUNT = 0.7   # для seq-моделей и LR
XGB_KEEP_RATIO = 0.3   # для XGBoost (доля сохранённых деревьев)

prune_rows = []
for h in handlers:
    print(f'==> {h.name:<20s} pruning ...', end=' ', flush=True)
    t0 = time.perf_counter()
    if h.name == 'xgboost':
        res = h.compress_pruning(keep_ratio=XGB_KEEP_RATIO)
    else:
        res = h.compress_pruning(amount=DEFAULT_AMOUNT)
    print(f'{time.perf_counter()-t0:.1f}s — size={res.size_bytes/1024:.2f} KB (×{res.compression_ratio:.2f}), test_rmse={res.test_rmse:.2f} °C')
    prune_rows.append(res.to_row())

prune_df = pd.DataFrame(prune_rows)
prune_df
"""

PRUNE_PLOT_CELL = """
prune_dir = OUT_DIR / 'pruning'
prune_dir.mkdir(parents=True, exist_ok=True)
combined = pd.concat([baseline_df.assign(method='baseline'), prune_df.assign(method='pruning')], ignore_index=True)
combined.to_csv(prune_dir / 'metrics.csv', index=False)

model_order = combined['model'].drop_duplicates().tolist()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
x = np.arange(len(model_order)); w = 0.36

size_before = baseline_df.set_index('model')['size_kb'].reindex(model_order).values
size_after  = prune_df.set_index('model')['size_kb'].reindex(model_order).values
axes[0].bar(x - w/2, size_before, w, label='baseline', color='tab:blue')
axes[0].bar(x + w/2, size_after,  w, label='pruned',   color='tab:orange')
axes[0].set_yscale('log')
axes[0].set_xticks(x); axes[0].set_xticklabels(model_order, rotation=15, ha='right')
axes[0].set_ylabel('Размер, KB (log)'); axes[0].set_title('Размер модели после pruning')
axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')

rmse_before = baseline_df.set_index('model')['test_rmse'].reindex(model_order).values
rmse_after  = prune_df.set_index('model')['test_rmse'].reindex(model_order).values
axes[1].bar(x - w/2, rmse_before, w, label='baseline', color='tab:blue')
axes[1].bar(x + w/2, rmse_after,  w, label='pruned',   color='tab:orange')
axes[1].set_xticks(x); axes[1].set_xticklabels(model_order, rotation=15, ha='right')
axes[1].set_ylabel('Test RMSE, °C'); axes[1].set_title('Test RMSE до/после pruning')
axes[1].legend(); axes[1].grid(True, alpha=0.3, axis='y')

# 3) Коэффициент сжатия
ratio = size_before / np.where(size_after > 0, size_after, np.nan)
axes[2].bar(x, ratio, color='tab:green')
axes[2].set_xticks(x); axes[2].set_xticklabels(model_order, rotation=15, ha='right')
axes[2].set_ylabel('Compression ×'); axes[2].set_title('Сжатие после pruning')
axes[2].grid(True, alpha=0.3, axis='y')
for xi, v in zip(x, ratio):
    if np.isfinite(v):
        axes[2].text(xi, v, f'×{v:.1f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(prune_dir / 'pruning.png', dpi=140, bbox_inches='tight')
plt.show()
print('Сохранено в', prune_dir)
"""


# --- distillation -----------------------------------------------------

DISTILL_INTRO_MD = """\
# 5.3 Сжатие моделей — **Knowledge Distillation** (все 5 моделей)

**Что делает этот ноутбук:**
Для каждой модели обучаем компактного «студента» с использованием
soft-targets учителя:

| модель                  | архитектура студента                                                              |
|-------------------------|-----------------------------------------------------------------------------------|
| Linear Regression       | Ridge **без** poly-расширения (degree=1), обучен на `teacher.predict(X_train)`    |
| XGBoost                 | XGBRegressor `depth=2, n_estimators=300`, обучен на soft-таргетах                 |
| GRU                     | `CompactGRU(hidden=12)` — ≈ 4× меньше; α=0.5                                       |
| CNN/TCN                 | `CompactTCN(channels=12, dilations=1·2·4)` — ≈ 8× меньше; α=0.5                    |
| Transformer             | `CompactTransformer(d_model=16, n_heads=2, n_layers=1)` — ≈ 4× меньше; α=0.5      |

Для seq-моделей лосс ``α·MSE(student, ground_truth) + (1−α)·MSE(student, teacher_pred)``
по маске реальных таймстепов (см. `compression.utils.masked_mse`).
"""

DISTILL_APPLY_CELL = """
distill_rows = []
for h in handlers:
    print(f'==> {h.name:<20s} distillation ...', end=' ', flush=True)
    t0 = time.perf_counter()
    res = h.compress_distillation()
    print(f'{time.perf_counter()-t0:.1f}s — params={res.n_params:,d}, size={res.size_bytes/1024:.2f} KB (×{res.compression_ratio:.2f}), test_rmse={res.test_rmse:.2f} °C')
    distill_rows.append(res.to_row())

distill_df = pd.DataFrame(distill_rows)
distill_df
"""

DISTILL_PLOT_CELL = """
dist_dir = OUT_DIR / 'distillation'
dist_dir.mkdir(parents=True, exist_ok=True)
combined = pd.concat([baseline_df.assign(method='baseline'), distill_df.assign(method='distillation')], ignore_index=True)
combined.to_csv(dist_dir / 'metrics.csv', index=False)

model_order = combined['model'].drop_duplicates().tolist()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
x = np.arange(len(model_order)); w = 0.36

# 1) Параметры (teacher vs student)
params_before = baseline_df.set_index('model')['n_params'].reindex(model_order).values
params_after  = distill_df.set_index('model')['n_params'].reindex(model_order).values
axes[0].bar(x - w/2, params_before, w, label='teacher', color='tab:blue')
axes[0].bar(x + w/2, params_after,  w, label='student', color='tab:orange')
axes[0].set_yscale('log')
axes[0].set_xticks(x); axes[0].set_xticklabels(model_order, rotation=15, ha='right')
axes[0].set_ylabel('Параметров (log)'); axes[0].set_title('Размер модели в параметрах')
axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')

# 2) Test RMSE
rmse_before = baseline_df.set_index('model')['test_rmse'].reindex(model_order).values
rmse_after  = distill_df.set_index('model')['test_rmse'].reindex(model_order).values
axes[1].bar(x - w/2, rmse_before, w, label='teacher', color='tab:blue')
axes[1].bar(x + w/2, rmse_after,  w, label='student', color='tab:orange')
axes[1].set_xticks(x); axes[1].set_xticklabels(model_order, rotation=15, ha='right')
axes[1].set_ylabel('Test RMSE, °C'); axes[1].set_title('Test RMSE: teacher vs student')
axes[1].legend(); axes[1].grid(True, alpha=0.3, axis='y')

# 3) Параметрическое сжатие
ratio = params_before / np.where(params_after > 0, params_after, np.nan)
axes[2].bar(x, ratio, color='tab:green')
axes[2].set_xticks(x); axes[2].set_xticklabels(model_order, rotation=15, ha='right')
axes[2].set_ylabel('Param ×'); axes[2].set_title('Студент: во сколько раз меньше')
axes[2].grid(True, alpha=0.3, axis='y')
for xi, v in zip(x, ratio):
    if np.isfinite(v):
        axes[2].text(xi, v, f'×{v:.1f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(dist_dir / 'distillation.png', dpi=140, bbox_inches='tight')
plt.show()
print('Сохранено в', dist_dir)
"""


# --- weight sharing --------------------------------------------------

WS_INTRO_MD = """\
# 5.4 Сжатие моделей — **Weight Sharing** (k-means, все 5 моделей)

**Что делает этот ноутбук:**
k-means кластеризация весов в N = 16 кластеров (4 бита на вес) для каждой
из 5 моделей:

| модель                  | что кластеризуем                                                                  |
|-------------------------|-----------------------------------------------------------------------------------|
| Linear Regression       | `ridge.coef_` (полиномиальные коэффициенты)                                        |
| XGBoost                 | все leaf-значения во всех деревьях                                                 |
| GRU / CNN / Transformer | веса всех `nn.Linear` / `nn.Conv1d`                                                |

Эффективный размер считаем как `n*log2(N)/8 + N*4` (индексы + таблица центроидов).
"""

WS_APPLY_CELL = """
# Можно поменять количество кластеров (степени двойки).
K = 16  # 4 бита на вес

ws_rows = []
for h in handlers:
    print(f'==> {h.name:<20s} weight-sharing (k={K}) ...', end=' ', flush=True)
    t0 = time.perf_counter()
    res = h.compress_weight_sharing(k=K)
    print(f'{time.perf_counter()-t0:.1f}s — size={res.size_bytes/1024:.2f} KB (×{res.compression_ratio:.2f}), test_rmse={res.test_rmse:.2f} °C')
    ws_rows.append(res.to_row())

ws_df = pd.DataFrame(ws_rows)
ws_df
"""

WS_PLOT_CELL = """
ws_dir = OUT_DIR / 'weight_sharing'
ws_dir.mkdir(parents=True, exist_ok=True)
combined = pd.concat([baseline_df.assign(method='baseline'), ws_df.assign(method='weight_sharing')], ignore_index=True)
combined.to_csv(ws_dir / 'metrics.csv', index=False)

model_order = combined['model'].drop_duplicates().tolist()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
x = np.arange(len(model_order)); w = 0.36

size_before = baseline_df.set_index('model')['size_kb'].reindex(model_order).values
size_after  = ws_df.set_index('model')['size_kb'].reindex(model_order).values
axes[0].bar(x - w/2, size_before, w, label='baseline (fp32)', color='tab:blue')
axes[0].bar(x + w/2, size_after,  w, label=f'weight-shared (k={K})', color='tab:orange')
axes[0].set_yscale('log')
axes[0].set_xticks(x); axes[0].set_xticklabels(model_order, rotation=15, ha='right')
axes[0].set_ylabel('Размер, KB (log)'); axes[0].set_title('Размер модели до/после weight sharing')
axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')

rmse_before = baseline_df.set_index('model')['test_rmse'].reindex(model_order).values
rmse_after  = ws_df.set_index('model')['test_rmse'].reindex(model_order).values
axes[1].bar(x - w/2, rmse_before, w, label='baseline', color='tab:blue')
axes[1].bar(x + w/2, rmse_after,  w, label='shared',   color='tab:orange')
axes[1].set_xticks(x); axes[1].set_xticklabels(model_order, rotation=15, ha='right')
axes[1].set_ylabel('Test RMSE, °C'); axes[1].set_title('Test RMSE до/после weight sharing')
axes[1].legend(); axes[1].grid(True, alpha=0.3, axis='y')

ratio = size_before / np.where(size_after > 0, size_after, np.nan)
axes[2].bar(x, ratio, color='tab:green')
axes[2].set_xticks(x); axes[2].set_xticklabels(model_order, rotation=15, ha='right')
axes[2].set_ylabel('Compression ×'); axes[2].set_title('Сжатие после weight sharing')
axes[2].grid(True, alpha=0.3, axis='y')
for xi, v in zip(x, ratio):
    if np.isfinite(v):
        axes[2].text(xi, v, f'×{v:.1f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(ws_dir / 'weight_sharing.png', dpi=140, bbox_inches='tight')
plt.show()
print('Сохранено в', ws_dir)
"""


# =====================================================================
# 5.5 — итоговое сравнение
# =====================================================================

CMP_INTRO_MD = """\
# 5.5 Сжатие моделей — **Сводное сравнение 5 моделей × 4 методов**

**Что делает этот ноутбук:**
Применяет четыре метода сжатия (квантование, pruning, distillation, weight sharing)
**ко всем пяти моделям** курсовой работы и сводит результаты в единые таблицы:

* `outputs/compression/comparison/metrics.csv` — полный «длинный» DataFrame
  (`model × method` строк).
* `outputs/compression/comparison/by_model.csv` — pivot по модели (одна строка на модель).
* `outputs/compression/comparison/by_method.csv` — pivot по методу.

Также строятся графики:
* Heatmap `Test RMSE` (5 моделей × 5 методов, включая baseline).
* Heatmap `Compression ×` (только методы сжатия).
* Bar charts «размер до/после» для каждой модели в одной фигуре.
* Pareto-frontier `(size, test_rmse)` со всеми 25 точками.
* Inference-time bar chart `до/после` для каждого метода.

Эталон сравнения — все методы применены **к одним и тем же 5 моделям**, при одних и
тех же данных, тестируются на тех же 5 экспериментах.
"""

CMP_APPLY_CELL = """
# Дефолтные настройки сжатия для каждого метода (можно поменять).
QUANT_KW   = {}                                # static-sim INT8 (для seq) / dynamic для GRU
PRUNE_KW_NN = {'amount': 0.7}                  # 70% sparsity для seq + LR
PRUNE_KW_XGB = {'keep_ratio': 0.3}             # 30% деревьев XGBoost
DISTILL_KW = {}                                # дефолтные настройки студента
WS_KW      = {'k': 16}                         # 16 кластеров (4 бита/вес)

# Применяем все 4 метода ко всем 5 моделям.
all_rows = []
all_rows.extend(baseline_df.assign(method='baseline').to_dict('records'))

for h in handlers:
    for method_name, method_call in [
        ('quantization',    lambda h=h: h.compress_quantization(**QUANT_KW)),
        ('pruning',         lambda h=h: h.compress_pruning(**(PRUNE_KW_XGB if h.name == 'xgboost' else PRUNE_KW_NN))),
        ('distillation',    lambda h=h: h.compress_distillation(**DISTILL_KW)),
        ('weight_sharing',  lambda h=h: h.compress_weight_sharing(**WS_KW)),
    ]:
        print(f'==> {h.name:<20s} {method_name:<16s} ...', end=' ', flush=True)
        t0 = time.perf_counter()
        try:
            res = method_call()
            row = res.to_row()
            print(f'{time.perf_counter()-t0:.1f}s — size={res.size_bytes/1024:.2f} KB ' \
                  f'(×{res.compression_ratio:.2f}), test_rmse={res.test_rmse:.2f} °C')
        except Exception as e:  # pragma: no cover
            print(f'{time.perf_counter()-t0:.1f}s — FAILED: {e!r}')
            row = {'model': h.name, 'method': method_name, 'variant': 'error',
                   'n_params': np.nan, 'size_kb': np.nan, 'compression_x': np.nan,
                   'val_rmse': np.nan, 'val_mae': np.nan, 'val_r2': np.nan,
                   'test_rmse': np.nan, 'test_mae': np.nan, 'test_r2': np.nan,
                   'inference_ms': np.nan, 'note': str(e)}
        all_rows.append(row)

results = pd.DataFrame(all_rows)
print()
print('Размер таблицы:', results.shape)
results.head(10)
"""

CMP_DETAILED_TABLES_CELL = """
cmp_dir = OUT_DIR / 'comparison'
cmp_dir.mkdir(parents=True, exist_ok=True)

# 1) Полный «длинный» DataFrame
results.to_csv(cmp_dir / 'metrics.csv', index=False)
print('Полная таблица сохранена в', cmp_dir / 'metrics.csv')

# 2) Сводный pivot: ширина — методы, строки — модели, метрика — test_rmse
pivot_rmse = results.pivot_table(index='model', columns='method', values='test_rmse', aggfunc='first')
pivot_size = results.pivot_table(index='model', columns='method', values='size_kb',   aggfunc='first')
pivot_compr = results.pivot_table(index='model', columns='method', values='compression_x', aggfunc='first')
pivot_params = results.pivot_table(index='model', columns='method', values='n_params', aggfunc='first')
pivot_infer = results.pivot_table(index='model', columns='method', values='inference_ms', aggfunc='first')

print('\\nTest RMSE (°C) — строки модели, столбцы методы:')
print(pivot_rmse.round(2).to_string())
print('\\nРазмер (KB):')
print(pivot_size.round(2).to_string())
print('\\nCompression ×:')
print(pivot_compr.round(2).to_string())

# 3) По модели — лучшая (по test RMSE) комбинация
# Берём только не-baseline строки с заполненным test_rmse и для каждой модели
# выбираем индекс с минимальным test_rmse. Если у модели нет ни одного метода
# сжатия (теоретический случай) — оставляем baseline. Работает без
# groupby.apply, чтобы не зависеть от того, как pandas трактует индекс/group_keys.
_sub = results.loc[(results['method'] != 'baseline')].dropna(subset=['test_rmse'])
_best_idx = _sub.groupby('model')['test_rmse'].idxmin()
best_by_model = results.loc[_best_idx].copy()
# Добавим baseline для моделей, у которых не оказалось ни одного метода сжатия.
_have = set(best_by_model['model'])
for _m in results['model'].unique():
    if _m not in _have:
        _row = results[(results['model'] == _m) & (results['method'] == 'baseline')]
        if not _row.empty:
            best_by_model = pd.concat([best_by_model, _row.iloc[[0]]], ignore_index=True)
# Восстановим порядок моделей как в `results`.
_order = list(dict.fromkeys(results['model'].tolist()))
best_by_model = (
    best_by_model
    .set_index('model')
    .reindex([m for m in _order if m in set(best_by_model['model'])])
    .reset_index()
)
best_by_model = best_by_model[['model', 'method', 'variant', 'n_params', 'size_kb',
                               'compression_x', 'test_rmse', 'test_r2', 'inference_ms', 'note']]
print('\\nЛучший по test RMSE метод сжатия для каждой модели:')
print(best_by_model.to_string(index=False))
best_by_model.to_csv(cmp_dir / 'best_by_model.csv', index=False)

pivot_rmse.to_csv(cmp_dir / 'pivot_test_rmse.csv')
pivot_size.to_csv(cmp_dir / 'pivot_size_kb.csv')
pivot_compr.to_csv(cmp_dir / 'pivot_compression.csv')
pivot_params.to_csv(cmp_dir / 'pivot_params.csv')
pivot_infer.to_csv(cmp_dir / 'pivot_inference_ms.csv')
print('Сводные таблицы сохранены в', cmp_dir)
"""

CMP_HEATMAPS_CELL = """
def _annotated_heatmap(mat, *, row_labels, col_labels, title, ax, fmt='{:.2f}',
                       cmap='viridis', invert=False):
    arr = np.asarray(mat, dtype=float)
    # log-scale для compression × — иначе экстремы давят
    if title.startswith('Compression'):
        with np.errstate(invalid='ignore'):
            disp = np.log10(np.where(arr > 0, arr, np.nan))
        im = ax.imshow(disp, cmap=cmap, aspect='auto')
    else:
        if invert:
            im = ax.imshow(-arr, cmap=cmap, aspect='auto')
        else:
            im = ax.imshow(arr, cmap=cmap, aspect='auto')
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha='right')
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            ax.text(j, i, '—' if not np.isfinite(v) else fmt.format(v),
                    ha='center', va='center', color='white', fontsize=8)
    ax.set_title(title)
    return im

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
_annotated_heatmap(pivot_rmse.values, row_labels=pivot_rmse.index.tolist(),
                   col_labels=pivot_rmse.columns.tolist(),
                   title='Test RMSE, °C (меньше — лучше)', ax=axes[0],
                   fmt='{:.2f}', cmap='RdYlGn_r')

_annotated_heatmap(pivot_compr.values, row_labels=pivot_compr.index.tolist(),
                   col_labels=pivot_compr.columns.tolist(),
                   title='Compression × (log-scale, больше — лучше)', ax=axes[1],
                   fmt='{:.1f}', cmap='YlGn')

_annotated_heatmap(pivot_size.values, row_labels=pivot_size.index.tolist(),
                   col_labels=pivot_size.columns.tolist(),
                   title='Размер, KB (меньше — лучше)', ax=axes[2],
                   fmt='{:.1f}', cmap='RdYlGn_r')

plt.tight_layout()
plt.savefig(cmp_dir / 'heatmaps.png', dpi=140, bbox_inches='tight')
plt.show()
"""

CMP_PER_MODEL_BARS_CELL = """
# Per-model: 4 метода + baseline, два бара (size, rmse).
methods_all = ['baseline', 'quantization', 'pruning', 'distillation', 'weight_sharing']
colors = {'baseline': 'tab:gray', 'quantization': 'tab:blue',
          'pruning': 'tab:orange', 'distillation': 'tab:green',
          'weight_sharing': 'tab:red'}

models = pivot_rmse.index.tolist()
n_models = len(models)
fig, axes = plt.subplots(n_models, 3, figsize=(15, 3.2 * n_models))
if n_models == 1:
    axes = axes.reshape(1, -1)

for i, model_name in enumerate(models):
    sub = results[results['model'] == model_name].set_index('method')
    sizes = [float(sub.loc[m, 'size_kb']) if m in sub.index else np.nan for m in methods_all]
    rmses = [float(sub.loc[m, 'test_rmse']) if m in sub.index else np.nan for m in methods_all]
    infers = [float(sub.loc[m, 'inference_ms']) if m in sub.index else np.nan for m in methods_all]

    # size (KB, log)
    axes[i, 0].bar(methods_all, sizes, color=[colors[m] for m in methods_all])
    axes[i, 0].set_yscale('log')
    axes[i, 0].set_ylabel('Размер, KB (log)')
    axes[i, 0].set_title(f'{model_name}: размер модели')
    for xi, v in enumerate(sizes):
        if np.isfinite(v):
            axes[i, 0].text(xi, v, f'{v:.1f}', ha='center', va='bottom', fontsize=8)

    # test RMSE
    axes[i, 1].bar(methods_all, rmses, color=[colors[m] for m in methods_all])
    axes[i, 1].set_ylabel('Test RMSE, °C')
    axes[i, 1].set_title(f'{model_name}: test RMSE')
    for xi, v in enumerate(rmses):
        if np.isfinite(v):
            axes[i, 1].text(xi, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    # inference time
    axes[i, 2].bar(methods_all, infers, color=[colors[m] for m in methods_all])
    axes[i, 2].set_ylabel('Inference, ms')
    axes[i, 2].set_title(f'{model_name}: время инференса')
    for xi, v in enumerate(infers):
        if np.isfinite(v):
            axes[i, 2].text(xi, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    for ax in axes[i]:
        ax.tick_params(axis='x', rotation=20)
        ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(cmp_dir / 'per_model_bars.png', dpi=140, bbox_inches='tight')
plt.show()
"""

CMP_PARETO_CELL = """
# Pareto-frontier: x = размер модели (log), y = test RMSE.  Цвет — метод, маркер — модель.
fig, ax = plt.subplots(figsize=(10, 6.5))

marker_for_model = {m: marker for m, marker in zip(models, ['o', 's', '^', 'D', 'v', 'P', 'X'])}
for _, row in results.dropna(subset=['size_kb', 'test_rmse']).iterrows():
    ax.scatter(row['size_kb'], row['test_rmse'],
               color=colors.get(row['method'], 'black'),
               marker=marker_for_model.get(row['model'], 'o'),
               s=130, edgecolor='black', linewidth=0.6,
               label=f"{row['model']} | {row['method']}")
    ax.annotate(f"{row['model'][:3]}-{row['method'][:4]}",
                (row['size_kb'], row['test_rmse']),
                fontsize=7, alpha=0.7, xytext=(4, 3), textcoords='offset points')
ax.set_xscale('log')
ax.set_xlabel('Размер модели, KB (log)')
ax.set_ylabel('Test RMSE, °C (меньше — лучше)')
ax.set_title('Pareto-frontier: размер vs test RMSE\\n(цвет — метод, маркер — модель)')
ax.grid(True, alpha=0.3)

# Лежащая на фронтире — оптимальная (минимум RMSE на каждом уровне размера)
pts = results.dropna(subset=['size_kb', 'test_rmse']).sort_values('size_kb')
front_x, front_y = [], []
best_so_far = float('inf')
for _, row in pts.iterrows():
    if row['test_rmse'] < best_so_far:
        front_x.append(row['size_kb']); front_y.append(row['test_rmse'])
        best_so_far = row['test_rmse']
ax.plot(front_x, front_y, '--', color='tab:gray', alpha=0.7, label='Pareto frontier')

# Легенды получаются слишком большими — рисуем краткую: только методы.
import matplotlib.patches as mpatches
method_handles = [mpatches.Patch(color=colors[m], label=m) for m in methods_all]
model_handles = [plt.Line2D([0], [0], marker=marker_for_model[m], color='w',
                            markerfacecolor='gray', markeredgecolor='k',
                            markersize=10, label=m) for m in models]
leg1 = ax.legend(handles=method_handles, title='Метод', loc='upper right', framealpha=0.9)
ax.add_artist(leg1)
ax.legend(handles=model_handles, title='Модель', loc='lower right', framealpha=0.9)

plt.tight_layout()
plt.savefig(cmp_dir / 'pareto.png', dpi=140, bbox_inches='tight')
plt.show()
"""

CMP_TIMING_CELL = """
# Сводная таблица «inference time, ms» (5 моделей × 5 методов).
print('Среднее время одного forward (ms) по test-выборке:')
print(pivot_infer.round(3).to_string())

# График: bar chart на каждый метод (по моделям)
fig, ax = plt.subplots(figsize=(11, 5.0))
x = np.arange(len(models))
width = 0.16
for i, m in enumerate(methods_all):
    if m not in pivot_infer.columns:
        continue
    ys = pivot_infer[m].reindex(models).values
    ax.bar(x + i*width - (len(methods_all)-1)*width/2, ys, width=width,
           label=m, color=colors[m])
ax.set_xticks(x); ax.set_xticklabels(models, rotation=15, ha='right')
ax.set_ylabel('Inference, ms (mean по batch)')
ax.set_yscale('log')
ax.set_title('Время одного forward: 5 моделей × 5 методов (log-scale)')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(cmp_dir / 'inference_time.png', dpi=140, bbox_inches='tight')
plt.show()
"""

CMP_SUMMARY_MD = """\
## 6. Резюме

* `metrics.csv` — все 25 строк (`5 моделей × 5 методов, включая baseline`).
* `pivot_*.csv` — сводные таблицы по test_rmse / size_kb / compression × / params / inference_ms.
* `best_by_model.csv` — лучший метод сжатия для каждой модели.
* `heatmaps.png`, `per_model_bars.png`, `pareto.png`, `inference_time.png` — графики.

**Как читать результаты:**

1. **Heatmap «Test RMSE»** — для каждой `(модель, метод)`-клетки видно, насколько метод
   ухудшает (или улучшает!) качество.  Колонка `baseline` — точка отсчёта.
2. **Heatmap «Compression ×»** — показывает, во сколько раз сжалась модель.  Log-scale,
   потому что значения сильно разные (квантование даёт ~ 4×, weight sharing — до ~ 8×).
3. **Per-model bars** — для каждой модели отдельная пара графиков (размер + test RMSE).
   Удобно сравнивать поведение методов внутри одной архитектуры.
4. **Pareto frontier** — точки на графике (size, test_rmse); пунктирная серая линия —
   фактическая Pareto-граница.  Точки, лежащие на ней, — оптимальные.
5. **Inference time** — реальное время forward на CPU.  Симулированный INT8 у PyTorch
   моделей **не** даёт ускорения (модель остаётся float32), а pruning ускоряет
   только при поддержке sparse-ядер в runtime.
"""


# =====================================================================
# Сборка ноутбуков
# =====================================================================

def _code(src: str):
    cell = new_code_cell(src.strip("\n"))
    cell.outputs = []
    cell.execution_count = None
    return cell


def _md(src: str):
    return new_markdown_cell(src.strip("\n"))


def make_method_notebook(intro_md: str, method_md: str, apply_cell: str,
                         plot_cell: str) -> nbformat.NotebookNode:
    """Шаблон для одного из ноутбуков 5_1..5_4."""

    nb = new_notebook()
    nb.cells = [
        _md(intro_md),
        _md("## 0. Импорты и инициализация"),
        _code(CELL_IMPORTS),
        _md("## 1. Подготовка данных и хэндлеров для всех 5 моделей"),
        _code(CELL_PREPARE_DATA),
        _md("## 2. Baseline-метрики (обучаем / загружаем из кеша)"),
        _code(CELL_BASELINE_METRICS),
        _md(method_md),
        _code(apply_cell),
        _md("## 4. Графики и сохранение"),
        _code(plot_cell),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def make_comparison_notebook() -> nbformat.NotebookNode:
    """5_5 — большая сводка `5 × 4` (плюс baseline = 5 × 5)."""

    nb = new_notebook()
    nb.cells = [
        _md(CMP_INTRO_MD),
        _md("## 0. Импорты и инициализация"),
        _code(CELL_IMPORTS),
        _md("## 1. Подготовка данных и хэндлеров для всех 5 моделей"),
        _code(CELL_PREPARE_DATA),
        _md("## 2. Baseline-метрики"),
        _code(CELL_BASELINE_METRICS),
        _md("## 3. Применяем все 4 метода ко всем 5 моделям"),
        _code(CMP_APPLY_CELL),
        _md("## 4. Сводные таблицы (CSV) и подробная статистика"),
        _code(CMP_DETAILED_TABLES_CELL),
        _md("## 5. Графики"),
        _md("### 5.1. Heatmaps: Test RMSE, Compression ×, Size"),
        _code(CMP_HEATMAPS_CELL),
        _md("### 5.2. По каждой модели: размер / RMSE / время инференса"),
        _code(CMP_PER_MODEL_BARS_CELL),
        _md("### 5.3. Pareto-frontier (size vs test RMSE)"),
        _code(CMP_PARETO_CELL),
        _md("### 5.4. Время инференса"),
        _code(CMP_TIMING_CELL),
        _md(CMP_SUMMARY_MD),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def main():
    NOTEBOOKS_DIR.mkdir(exist_ok=True)

    targets = [
        ("5_1_quantization.ipynb",       make_method_notebook(QUANT_INTRO_MD,   QUANT_SECTION_MD,     QUANT_APPLY_CELL,   QUANT_PLOT_CELL)),
        ("5_2_pruning.ipynb",            make_method_notebook(PRUNE_INTRO_MD,   "## 3. Применяем pruning ко всем 5 моделям", PRUNE_APPLY_CELL,   PRUNE_PLOT_CELL)),
        ("5_3_distillation.ipynb",       make_method_notebook(DISTILL_INTRO_MD, "## 3. Применяем distillation ко всем 5 моделям", DISTILL_APPLY_CELL, DISTILL_PLOT_CELL)),
        ("5_4_weight_sharing.ipynb",     make_method_notebook(WS_INTRO_MD,      "## 3. Применяем weight sharing ко всем 5 моделям", WS_APPLY_CELL,      WS_PLOT_CELL)),
        ("5_5_compression_comparison.ipynb", make_comparison_notebook()),
    ]
    for name, nb in targets:
        path = NOTEBOOKS_DIR / name
        nbformat.write(nb, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
