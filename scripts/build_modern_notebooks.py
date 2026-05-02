"""Генератор трёх ноутбуков с современными компактными моделями.

Создаёт три файла в ``notebooks/``:
  * ``4_2_gru.ipynb``        — компактный GRU,
  * ``4_2_cnn.ipynb``        — 1D causal/dilated CNN (TCN-style),
  * ``4_2_transformer.ipynb`` — мини-Transformer encoder.

Все три ноутбука собирают одинаковые данные (последовательности по экспериментам)
и обучают модели с одинаковой схемой обучения.  Различается только описание
архитектуры и сама ``Model``-секция.

Запуск:
    python scripts/build_modern_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


# -----------------------------------------------------------------------------
# Общие куски кода, которые одинаковы для всех трёх ноутбуков.
# -----------------------------------------------------------------------------

CELL_IMPORTS = """
import sys, os
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from models.data_loader import (
    discover_experiments, load_dataset,
    DEFAULT_TEST_EXPERIMENTS, DEFAULT_VAL_EXPERIMENTS,
    split_by_experiment_3way, add_initial_temperature,
)
from models.seq_data import build_sequences, FeatureScaler, flatten_predictions
from models.plotting import regression_metrics, plot_per_experiment, plot_overall_parity

torch.manual_seed(42)
np.random.seed(42)
print('torch', torch.__version__, '— CPU only')
"""

CELL_LOAD = """
experiments = discover_experiments()
print(f'Найдено экспериментов: {len(experiments)}')
# Даунсэмплим до 2 Гц на этапе чтения CSV (исходно ~50 Гц).
df = load_dataset(experiments, downsample_hz=2.0)
print('Размер датасета (после 2 Гц-даунсэмпла):', df.shape)
df.head()
"""

CELL_SPLIT = """
print('VAL экспериментов:', len(DEFAULT_VAL_EXPERIMENTS))
for n in DEFAULT_VAL_EXPERIMENTS: print('  -', n)
print('TEST экспериментов:', len(DEFAULT_TEST_EXPERIMENTS))
for n in DEFAULT_TEST_EXPERIMENTS: print('  -', n)

train_df, val_df, test_df = split_by_experiment_3way(df)
train_df, val_df, test_df = add_initial_temperature(train_df, val_df, test_df, reference=df)
print(f'TRAIN: {len(train_df):>7d} строк, {train_df["experiment"].nunique()} экспериментов')
print(f'VAL  : {len(val_df):>7d} строк, {val_df["experiment"].nunique()} экспериментов')
print(f'TEST : {len(test_df):>7d} строк, {test_df["experiment"].nunique()} экспериментов')
"""

CELL_SEQ = """
# Собираем «один эксперимент = одна последовательность» с шагом 1 с.
TARGET_HZ = 1.0
train_seq = build_sequences(train_df, target_hz=TARGET_HZ)
val_seq   = build_sequences(val_df,   target_hz=TARGET_HZ)
test_seq  = build_sequences(test_df,  target_hz=TARGET_HZ)

scaler = FeatureScaler.fit(train_seq)
train_n = scaler.transform(train_seq)
val_n   = scaler.transform(val_seq)
test_n  = scaler.transform(test_seq)

print('train  shape:', train_seq.x.shape, '— реальных таймстепов:', int(train_seq.mask.sum()))
print('val    shape:', val_seq.x.shape,   '— реальных таймстепов:', int(val_seq.mask.sum()))
print('test   shape:', test_seq.x.shape,  '— реальных таймстепов:', int(test_seq.mask.sum()))
print('признаков:', len(train_seq.feature_names))
print('μ_y =', round(scaler.y_mean, 3), '°C   σ_y =', round(scaler.y_std, 3), '°C')
"""

CELL_TRAIN = """
def to_tensors(batch):
    return (
        torch.tensor(batch.x),
        torch.tensor(batch.y),
        torch.tensor(batch.mask),
    )

X_tr, y_tr, m_tr = to_tensors(train_n)
X_va, y_va, m_va = to_tensors(val_n)
X_te, y_te, m_te = to_tensors(test_n)

n_features = X_tr.shape[-1]
model = build_model(n_features=n_features)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Параметров в модели: {n_params:,}')

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

def masked_mse(pred, target, mask):
    diff = (pred - target) ** 2
    diff = diff * mask
    n = mask.sum().clamp_min(1.0)
    return diff.sum() / n

def model_forward(X, mask):
    \"\"\"Унифицированный вызов: модели, принимающие mask, получают её, остальные нет.\"\"\"
    try:
        return model(X, mask=mask)
    except TypeError:
        return model(X)

def train_loss_pass():
    # Один батч = весь train (29 последовательностей).
    model.train()
    opt.zero_grad()
    pred = model_forward(X_tr, m_tr).squeeze(-1)
    loss = masked_mse(pred, y_tr, m_tr)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()
    return float(loss.item())

@torch.no_grad()
def eval_loss(X, y, m):
    model.eval()
    pred = model_forward(X, m).squeeze(-1)
    return float(masked_mse(pred, y, m).item())

train_hist, val_hist = [], []
best_val = float('inf')
best_state = None
patience, bad = 30, 0

t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    tr = train_loss_pass()
    va = eval_loss(X_va, y_va, m_va)
    sched.step()
    train_hist.append(tr); val_hist.append(va)
    improved = va < best_val - 1e-4
    if improved:
        best_val = va
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0
    else:
        bad += 1
    if epoch % 25 == 0 or epoch == 1 or epoch == EPOCHS:
        print(f'epoch {epoch:3d} | train {tr:.4f} | val {va:.4f} | best {best_val:.4f} | bad {bad}')
    if bad >= patience:
        print(f'early stop at epoch {epoch} (no val improvement for {patience} epochs)')
        break

if best_state is not None:
    model.load_state_dict(best_state)
print(f'Обучение заняло {time.time() - t0:.1f} с; лучший val MSE (нормализ.): {best_val:.4f}')
"""

CELL_LEARNING_CURVE = """
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(train_hist, label='train', color='tab:blue')
ax.plot(val_hist,   label='val',   color='tab:red')
ax.set_xlabel('Эпоха')
ax.set_ylabel('Masked MSE (нормализованная ΔT)')
ax.set_title(f'Кривая обучения — {MODEL_LABEL}')
ax.set_yscale('log')
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / 'learning_curve.png', dpi=130)
plt.show()
"""

CELL_INFER = """
@torch.no_grad()
def infer(batch_norm, batch_raw):
    model.eval()
    X = torch.tensor(batch_norm.x)
    M = torch.tensor(batch_norm.mask)
    pred_norm = model_forward(X, M).squeeze(-1).cpu().numpy()
    delta_t_pred = scaler.inverse_y(pred_norm)              # обратно в °C
    delta_t_pred = delta_t_pred * batch_raw.mask            # обнуляем паддинг
    return delta_t_pred

dt_pred_train = infer(train_n, train_seq)
dt_pred_val   = infer(val_n,   val_seq)
dt_pred_test  = infer(test_n,  test_seq)

y_train_C, p_train_C, _, _ = flatten_predictions(train_seq, dt_pred_train)
y_val_C,   p_val_C,   _, _ = flatten_predictions(val_seq,   dt_pred_val)
y_test_C,  p_test_C,  _, _ = flatten_predictions(test_seq,  dt_pred_test)

print(f'Train: {regression_metrics(y_train_C, p_train_C)}')
print(f'Val  : {regression_metrics(y_val_C,   p_val_C)}')
print(f'Test : {regression_metrics(y_test_C,  p_test_C)}')
"""

CELL_PER_EXP_METRICS = """
def per_exp_table(seq_batch, dt_pred):
    rows = []
    for i, exp in enumerate(seq_batch.experiments):
        L = int(seq_batch.mask[i].sum())
        if L < 2:
            continue
        t0 = float(seq_batch.t0[i])
        y_true = seq_batch.y[i, :L] + t0
        y_pred = dt_pred[i, :L] + t0
        rows.append({'experiment': exp, **regression_metrics(y_true, y_pred)})
    return pd.DataFrame(rows).sort_values('rmse', ascending=False).reset_index(drop=True)

print('VAL по экспериментам:')
print(per_exp_table(val_seq, dt_pred_val).to_string(index=False))
print()
print('TEST по экспериментам:')
print(per_exp_table(test_seq, dt_pred_test).to_string(index=False))
"""

CELL_PLOT_PER_EXP = """
def make_long(seq_batch, dt_pred):
    \"\"\"Длинный DataFrame в формате plotting.plot_per_experiment.\"\"\"
    rows = []
    for i, exp in enumerate(seq_batch.experiments):
        L = int(seq_batch.mask[i].sum())
        t0 = float(seq_batch.t0[i])
        for k in range(L):
            rows.append({
                'experiment': exp,
                'time_s':       float(seq_batch.time_s[i, k]),
                'temperature_C': float(seq_batch.y[i, k] + t0),
                'pred_C':        float(dt_pred[i, k] + t0),
            })
    return pd.DataFrame(rows)

val_long  = make_long(val_seq,  dt_pred_val)
test_long = make_long(test_seq, dt_pred_test)

# plot_per_experiment ожидает y_pred массивом; передаём колонку pred_C.
saved_val  = plot_per_experiment(val_long,  val_long['pred_C'].values,
                                  OUTPUT_DIR / 'val',  MODEL_LABEL)
saved_test = plot_per_experiment(test_long, test_long['pred_C'].values,
                                  OUTPUT_DIR / 'test', MODEL_LABEL)
print(f'VAL  графиков: {len(saved_val)}')
print(f'TEST графиков: {len(saved_test)}')
"""

CELL_SHOW_PLOTS = """
from PIL import Image
for p in saved_val + saved_test:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.imshow(Image.open(p)); ax.axis('off')
    ax.set_title(p.parent.name + '/' + p.name)
    plt.show()
"""

CELL_PARITY = """
parity_test = plot_overall_parity(
    y_true=y_test_C, y_pred=p_test_C,
    output_path=OUTPUT_DIR / 'parity_test.png',
    model_label=MODEL_LABEL + ' [TEST]',
)
parity_val = plot_overall_parity(
    y_true=y_val_C, y_pred=p_val_C,
    output_path=OUTPUT_DIR / 'parity_val.png',
    model_label=MODEL_LABEL + ' [VAL]',
)
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
for ax, p in zip(axes, [parity_val, parity_test]):
    ax.imshow(Image.open(p)); ax.axis('off'); ax.set_title(p.name)
plt.tight_layout(); plt.show()
"""


# -----------------------------------------------------------------------------
# Кастомные части по моделям.
# -----------------------------------------------------------------------------


GRU_INTRO_MD = """\
# 4.2 Современные компактные модели — **GRU**

**Что делает этот ноутбук:**
1. Собирает данные «один эксперимент = одна последовательность» (шаг 1 с
   после исходного даунсэмпла до 2 Гц).
2. Обучает компактный GRU предсказывать остаточную температуру `ΔT = T − T0`
   как функцию времени и условий эксперимента.
3. Печатает разные метрики (RMSE / MAE / R²) на train / val / test и по каждому
   эксперименту.
4. В конце строит **графики реальная vs предсказанная температура** для каждого
   val/test эксперимента и общий scatter (parity plot).

Архитектура: `GRU(hidden=32, num_layers=1) → Linear(32 → 1)`.

GRU хорошо подходит для тепловых переходных процессов: его внутреннее состояние
естественно накапливает «уже отдано тепло», а выход на полку (`ΔT_inf · (1 − e^{-t/τ})`)
— ровно то, что рекуррентные сети с насыщающейся нелинейностью моделируют легко.
"""

GRU_MODEL_CELL = """
HIDDEN = 32
NUM_LAYERS = 1
DROPOUT = 0.0
LR = 5e-3
WD = 1e-4
EPOCHS = 250

class CompactGRU(nn.Module):
    def __init__(self, n_features, hidden=HIDDEN, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.norm = nn.LayerNorm(n_features)
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B, T, F)
        x = self.norm(x)
        out, _ = self.gru(x)
        return self.head(out)

def build_model(n_features):
    return CompactGRU(n_features=n_features)

MODEL_LABEL = 'GRU (hidden=32, 1 layer, ΔT-target)'
OUTPUT_DIR = REPO_ROOT / 'outputs' / 'gru'
"""

CNN_INTRO_MD = """\
# 4.2 Современные компактные модели — **1D CNN (TCN-style)**

**Что делает этот ноутбук:**
1. Собирает данные «один эксперимент = одна последовательность» (шаг 1 с
   после исходного даунсэмпла до 2 Гц).
2. Обучает компактную 1D-CNN с **причинными свёртками и расширением (dilated)** —
   стек слоёв ловит все характерные временные масштабы (до ~256 с).
3. Печатает RMSE / MAE / R² на train / val / test и разбивку по экспериментам.
4. В конце — графики реальная vs предсказанная температура и общий parity plot.

Архитектура: 4 блока `Conv1D(kernel=3, dilation=1,2,4,8) → ReLU → Dropout(0.1)`,
канало 32, причинные свёртки (left-pad), затем `Linear → 1`.  Receptive field
≈ 1 + 2·(2·(1+2+4+8)) = 31 шаг в каждую сторону, что достаточно для
переходных процессов на наших масштабах после 1 Гц-даунсэмпла.
"""

CNN_MODEL_CELL = """
CHANNELS = 32
KERNEL = 3
DILATIONS = (1, 2, 4, 8)
DROPOUT = 0.1
LR = 3e-3
WD = 1e-4
EPOCHS = 300

class CausalConv1d(nn.Module):
    \"\"\"1D-свёртка с left-padding: выход в позиции t зависит только от t' <= t.\"\"\"
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, dilation=dilation)

    def forward(self, x):
        # x: (B, C, T) — после паддинга длина не меняется.
        x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)

class TCNBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel, dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h  # residual

class CompactTCN(nn.Module):
    def __init__(self, n_features, channels=CHANNELS, kernel=KERNEL,
                 dilations=DILATIONS, dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Conv1d(n_features, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            TCNBlock(channels, kernel, d, dropout) for d in dilations
        ])
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        # x: (B, T, F) -> (B, F, T)
        h = x.transpose(1, 2)
        h = self.input_proj(h)
        for blk in self.blocks:
            h = blk(h)
        out = self.head(h)              # (B, 1, T)
        return out.transpose(1, 2)      # (B, T, 1)

def build_model(n_features):
    return CompactTCN(n_features=n_features)

MODEL_LABEL = 'CNN/TCN (32ch, dilations 1·2·4·8, ΔT-target)'
OUTPUT_DIR = REPO_ROOT / 'outputs' / 'cnn'
"""

TRANSFORMER_INTRO_MD = """\
# 4.2 Современные компактные модели — **мини-Transformer**

**Что делает этот ноутбук:**
1. Собирает данные «один эксперимент = одна последовательность» (шаг 1 с
   после исходного даунсэмпла до 2 Гц).
2. Обучает компактный Transformer encoder (без авторегрессии) предсказывать
   остаточную температуру `ΔT(t)` для каждого таймстепа.
3. Печатает RMSE / MAE / R² на train / val / test и по экспериментам.
4. В конце — графики реальная vs предсказанная температура и parity plot.

Архитектура: `Linear(F→32) + sinusoidal positional encoding → 2× TransformerEncoderLayer
(d_model=32, n_heads=4, dim_ff=64) → Linear(32→1)`.  Self-attention позволяет
прогнозу в момент `t` явно ссылаться на признаки в моменты `t' ≠ t` — например,
текущая модель свободно «смотрит» на стартовые phi_τ малых τ и выясняет, успел
ли уже произойти быстрый переходный процесс.
"""

TRANSFORMER_MODEL_CELL = """
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
DIM_FF = 64
DROPOUT = 0.1
LR = 1e-3
WD = 1e-4
EPOCHS = 150  # self-attention O(T²) на ~900 таймстепов уже не быстрая на CPU

class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]

class CompactTransformer(nn.Module):
    def __init__(self, n_features,
                 d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dim_ff=DIM_FF, dropout=DROPOUT):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pe = SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False,  # post-LN на нашем маленьком датасете обучается стабильнее
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):
        h = self.proj(x)
        h = self.pe(h)
        # src_key_padding_mask=True означает «игнорируй этот токен».
        kpm = None
        if mask is not None:
            kpm = (mask == 0)
        h = self.encoder(h, src_key_padding_mask=kpm)
        return self.head(h)

def build_model(n_features):
    return CompactTransformer(n_features=n_features)

MODEL_LABEL = 'Transformer (d_model=32, 2 layers, 4 heads, ΔT-target)'
OUTPUT_DIR = REPO_ROOT / 'outputs' / 'transformer'
"""


# -----------------------------------------------------------------------------
# Сборка ноутбука.
# -----------------------------------------------------------------------------


def _code(src: str):
    cell = new_code_cell(src.strip("\n"))
    cell.outputs = []
    cell.execution_count = None
    return cell


def _md(src: str):
    return new_markdown_cell(src.strip("\n"))


def make_notebook(intro_md: str, model_cell: str) -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.cells = [
        _md(intro_md),
        _md("## 0. Импорты и инициализация"),
        _code(CELL_IMPORTS),
        _md("## 1. Загружаем данные"),
        _code(CELL_LOAD),
        _md("## 2. Делим на train / val / test и считаем `t0_C`"),
        _code(CELL_SPLIT),
        _md("## 3. Превращаем в последовательности (1 Гц)"),
        _code(CELL_SEQ),
        _md("## 4. Архитектура модели"),
        _code(model_cell),
        _md("## 5. Обучение (Adam + cosine LR + early stopping по val)"),
        _code(CELL_TRAIN),
        _md("## 6. Кривая обучения"),
        _code(CELL_LEARNING_CURVE),
        _md("## 7. Финальные предсказания и общие метрики"),
        _code(CELL_INFER),
        _md("## 8. Метрики по каждому val/test эксперименту"),
        _code(CELL_PER_EXP_METRICS),
        _md("## 9. Графики: реальная vs предсказанная температура для каждого эксперимента"),
        _code(CELL_PLOT_PER_EXP),
        _code(CELL_SHOW_PLOTS),
        _md("## 10. Сводный scatter (parity plot)"),
        _code(CELL_PARITY),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def main():
    NOTEBOOKS_DIR.mkdir(exist_ok=True)
    targets = [
        ("4_2_gru.ipynb",         GRU_INTRO_MD,         GRU_MODEL_CELL),
        ("4_2_cnn.ipynb",         CNN_INTRO_MD,         CNN_MODEL_CELL),
        ("4_2_transformer.ipynb", TRANSFORMER_INTRO_MD, TRANSFORMER_MODEL_CELL),
    ]
    for name, intro, model in targets:
        nb = make_notebook(intro, model)
        path = NOTEBOOKS_DIR / name
        nbformat.write(nb, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
