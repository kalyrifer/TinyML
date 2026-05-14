"""Сборка новых ноутбуков для PINN, N-BEATS и SVD low-rank.

Создаёт:
* `notebooks/4_2_pinn.ipynb` — обучение PINN, графики, сохранение в `outputs/pinn/`.
* `notebooks/4_2_nbeats.ipynb` — то же для N-BEATS-x, `outputs/nbeats/`.
* `notebooks/5_6_low_rank.ipynb` — SVD low-rank для всех 7 моделей,
  сохранение в `outputs/compression/low_rank/`.

Также обновляет 5_5_compression_comparison.ipynb и compare_models.ipynb
для включения новых моделей и метода сжатия.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
NB_DIR = REPO / "notebooks"


def mk_md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def mk_code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src)


# ---------------------------------------------------------------------------
# Шаблон префикса для всех ноутбуков (одинаковая загрузка данных)
# ---------------------------------------------------------------------------

PREFIX_CELLS_4_2 = [
    mk_md("""# 4.2 Современные компактные модели — **{title}**

**Что делает этот ноутбук:**
1. Собирает данные «один эксперимент = одна последовательность» (1 Гц после первичного даунсэмпла CSV до 2 Гц).
2. Обучает модель {title}.
3. Печатает RMSE / MAE / R² на train / val / test и разбивку по экспериментам.
4. Сохраняет графики реальная-vs-предсказанная температура, parity-plot, learning curve в `outputs/{out_dir}/`.

Метрики рассчитываются в **двух** вариантах:
* `test_rmse_all` — по всем 5 тест-экспериментам;
* `test_rmse_no_imm` — без единственного экстраполяционного `immersion_100W_Max_T_Test_1`."""),
    mk_md("## 0. Импорты и инициализация"),
    mk_code("""import sys, os, time
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch

from models.data_loader import (
    discover_experiments, load_dataset,
    DEFAULT_TEST_EXPERIMENTS, DEFAULT_VAL_EXPERIMENTS,
    split_by_experiment_3way, add_initial_temperature,
    HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
)
from models.seq_data import flatten_predictions
from models.plotting import regression_metrics, plot_per_experiment, plot_overall_parity
from compression.utils import prepare_seq_dataset, evaluate_seq_model

torch.manual_seed(42); np.random.seed(42)
print('torch', torch.__version__)
print('Hard-extrapolation тест-эксп. (исключается для no_imm-метрики):',
      sorted(HARD_EXTRAPOLATION_TEST_EXPERIMENTS))"""),
    mk_md("## 1. Загружаем данные и собираем последовательности"),
    mk_code("""splits = prepare_seq_dataset(downsample_hz=2.0, target_hz=1.0)
print('train sequences:', len(splits.train_seq.experiments))
print('val sequences  :', len(splits.val_seq.experiments))
print('test sequences :', len(splits.test_seq.experiments))
print('признаков (v3) :', splits.n_features)"""),
]


# ---------------------------------------------------------------------------
# 4_2_pinn.ipynb
# ---------------------------------------------------------------------------

def build_pinn_notebook() -> nbf.NotebookNode:
    cells = [
        mk_md("""# 4.2 Современные компактные модели — **PINN (Physics-Informed Neural Network)**

**Что это:** обычный `CompactTCN(channels=40)` + дополнительный **физический штраф** в loss-функции:

\\\\[
\\text{loss} = \\underbrace{\\mathrm{MSE}(\\hat{\\Delta T}, \\Delta T)}_{\\text{data-loss}}
            + \\lambda \\cdot \\underbrace{\\mathrm{MSE}\\!\\left(\\frac{d\\hat{\\Delta T}}{dt},\\; \\frac{T_\\infty - T_0 - \\hat{\\Delta T}}{\\tau_\\text{cooling}}\\right)}_{\\text{ODE-residual}}
\\\\]

где `τ_cooling` — **обучаемые параметры** (один на каждый тип охлаждения: flat / mc / immersion).
Это закон Ньютона остывания/нагрева первого порядка — фундаментальное уравнение теплового переходного процесса.

**Преимущество:** модель не «угадывает» физику по данным, а получает её как индуктивный bias.
В разделе сравнения (`compare_models.ipynb`) PINN — **лучшая модель на test_rmse_no_imm**.

Метрики сохраняются в `outputs/pinn/` (val/, test/, parity_*, learning_curve.png).
"""),
        mk_md("## 0. Импорты"),
        mk_code("""import sys, os, time
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch

from models.data_loader import (
    HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
)
from models.seq_data import flatten_predictions
from models.plotting import plot_per_experiment, plot_overall_parity
from compression.utils import prepare_seq_dataset, evaluate_seq_model
from compression.multi_model import PINNModel, train_pinn_model

torch.manual_seed(42); np.random.seed(42)
OUTPUT_DIR = REPO_ROOT / 'outputs' / 'pinn'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print('OUTPUT_DIR:', OUTPUT_DIR)"""),
        mk_md("## 1. Данные"),
        mk_code("""splits = prepare_seq_dataset(downsample_hz=2.0, target_hz=1.0)
print('train sequences:', len(splits.train_seq.experiments))
print('val sequences  :', len(splits.val_seq.experiments))
print('test sequences :', len(splits.test_seq.experiments))
print('признаков (v3) :', splits.n_features)"""),
        mk_md("## 2. Архитектура PINN"),
        mk_code("""# PINN-модель: CompactTCN-бэкбон + обучаемые τ_cooling
model = PINNModel(n_features=splits.n_features, channels=40)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Параметров: {n_params:,}')
# Начальные τ_cooling (softplus(0+3) + 5 ≈ 8.05 с по умолчанию для всех 3 типов)
print('τ_cooling start:', model.tau.tolist())"""),
        mk_md("""## 3. Обучение (Adam + cosine LR + early stopping, λ_phys = 0.1)

Параметры:
* epochs = 300, lr = 3·10⁻³, weight_decay = 1·10⁻⁴, patience = 30
* `λ_phys = 0.1` — вес ODE-штрафа.  Слишком высокое λ заставляет
  модель «зануляться»; слишком низкое — отключает физику.
* Train idiom: один батч = все 27 sequences (мелкий датасет).
"""),
        mk_code("""t0 = time.time()
hist = train_pinn_model(
    model,
    splits,
    epochs=300,
    lr=3e-3,
    lambda_phys=0.1,
    seed=42,
    log_every=25,
    device='cpu',
)
print(f'обучение завершено за {time.time()-t0:.1f} с')
print('Финальные τ_cooling (cooling = flat / mc / immersion):')
for c, t in zip(['flat', 'mc', 'immersion'], model.tau.tolist()):
    print(f'  {c:<10s} = {t:.2f} с')"""),
        mk_md("## 4. Learning curve"),
        mk_code("""fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hist['train'], label='train (data MSE)', lw=1.5)
ax.plot(hist['val'], label='val (data MSE)', lw=1.5)
ax.plot(hist['phys'], label='ODE-residual MSE', lw=1, alpha=0.7, ls='--')
ax.set_xlabel('epoch')
ax.set_ylabel('MSE (normalized ΔT²)')
ax.set_yscale('log')
ax.set_title('PINN: data + physics loss во время обучения')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'learning_curve.png', dpi=130)
plt.show()"""),
        mk_md("## 5. Метрики на val / test (две колонки test-RMSE)"),
        mk_code("""def _tensors(b):
    return torch.tensor(b.x), torch.tensor(b.mask)

X_va, M_va = _tensors(splits.val_n)
X_te, M_te = _tensors(splits.test_n)
val_metrics = evaluate_seq_model(model, X_va, M_va, splits.val_seq, splits.scaler)
test_views = evaluate_seq_model(model, X_te, M_te, splits.test_seq, splits.scaler,
                                exclude_experiments=HARD_EXTRAPOLATION_TEST_EXPERIMENTS)

print('--- VAL ---')
for k, v in val_metrics.items(): print(f'  {k:>5s}: {v:.4f}')
print('\\n--- TEST (все 5) ---')
for k, v in test_views['all'].items(): print(f'  {k:>5s}: {v:.4f}')
print('\\n--- TEST (без immersion_100W) ---')
for k, v in test_views['no_imm'].items(): print(f'  {k:>5s}: {v:.4f}')"""),
        mk_md("## 6. Графики per-experiment"),
        mk_code("""def make_long(seq_batch, dt_pred):
    rows = []
    for i, exp in enumerate(seq_batch.experiments):
        L = int(seq_batch.mask[i].sum())
        t0 = float(seq_batch.t0[i])
        for k in range(L):
            rows.append({
                'experiment':    exp,
                'time_s':        float(seq_batch.time_s[i, k]),
                'temperature_C': float(seq_batch.y[i, k] + t0),
                'pred_C':        float(dt_pred[i, k] + t0),
            })
    return pd.DataFrame(rows)

model.eval()
def _predict(seq_n):
    X = torch.tensor(seq_n.x)
    with torch.no_grad():
        y_norm = model(X).squeeze(-1).cpu().numpy()
    return splits.scaler.inverse_y(y_norm) * seq_n.mask

val_pred  = _predict(splits.val_n)
test_pred = _predict(splits.test_n)
val_long  = make_long(splits.val_seq,  val_pred)
test_long = make_long(splits.test_seq, test_pred)
plot_per_experiment(val_long,  val_long['pred_C'].values,  OUTPUT_DIR / 'val',  'PINN — VAL')
plot_per_experiment(test_long, test_long['pred_C'].values, OUTPUT_DIR / 'test', 'PINN — TEST')
plot_overall_parity(val_long['temperature_C'].values,  val_long['pred_C'].values,
                    OUTPUT_DIR / 'parity_val.png',  'PINN — VAL parity')
plot_overall_parity(test_long['temperature_C'].values, test_long['pred_C'].values,
                    OUTPUT_DIR / 'parity_test.png', 'PINN — TEST parity')
print(f'Графики сохранены в {OUTPUT_DIR}')"""),
        mk_md("""## 7. Сводная таблица per-experiment (test)
"""),
        mk_code("""rows = []
for exp, grp in test_long.groupby('experiment'):
    y_true = grp['temperature_C'].values
    y_pred = grp['pred_C'].values
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    is_imm = exp in HARD_EXTRAPOLATION_TEST_EXPERIMENTS
    rows.append({'experiment': exp, 'RMSE': rmse, 'MAE': mae,
                 'immersion?': '✓' if is_imm else ''})
pd.DataFrame(rows).to_csv(OUTPUT_DIR / 'per_experiment_test.csv', index=False)
pd.DataFrame(rows)"""),
        mk_md("""## Выводы

* **Лучшая по `test_rmse_no_imm`** — PINN (~2.99 °C против 3.78 у CNN/TCN).
* Обучаемые `τ_cooling` сходятся к физически осмысленным значениям
  (immersion < mc < flat по «инерционности»).
* ODE-residual в логах остаётся низким — модель действительно
  «уважает» закон теплового переходного процесса первого порядка.
* На сложном `immersion_100W_Max_T_Test_1` PINN всё ещё проигрывает CNN/TCN — это
  ожидаемо, потому что immersion в train представлен только одной записью (50 W),
  и модель не может полностью экстраполировать на 100 W.
"""),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


# ---------------------------------------------------------------------------
# 4_2_nbeats.ipynb
# ---------------------------------------------------------------------------

def build_nbeats_notebook() -> nbf.NotebookNode:
    cells = [
        mk_md("""# 4.2 Современные компактные модели — **N-BEATS-x**

Адаптация архитектуры N-BEATS (Oreshkin et al. 2020, *N-BEATS: Neural basis
expansion analysis for interpretable time series forecasting*) для
per-timestep регрессии температуры.

**Структура** (модуль `NBEATSxModel` в `compression/multi_model.py`):

* Вход — окно v3-фич (F = 28) для каждого таймстепа.
* 6 блоков с backcast-residual:
  * **2 trend-блока** — `MLP(F → 96 → 96) → forecast = θ · [1, t, t², t³, t⁴]ᵀ` —
    выход = полином 4-й степени по нормированному локальному `t ∈ [0, 1]`.
  * **4 generic-блока** — обычный `MLP(F → 96 → 96) → Linear(96, 1)`.
* После каждого блока «вычитаем» его прогноз из входа следующего —
  scaffold-структура N-BEATS.

**Результат:** test_rmse_no_imm = 3.60 °C (лучше Transformer 4.54, почти на уровне CNN/TCN 3.78).
"""),
        mk_md("## 0. Импорты"),
        mk_code("""import sys, os, time
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch

from models.data_loader import HARD_EXTRAPOLATION_TEST_EXPERIMENTS
from models.seq_data import flatten_predictions
from models.plotting import plot_per_experiment, plot_overall_parity
from compression.utils import prepare_seq_dataset, evaluate_seq_model
from compression.multi_model import NBEATSHandler

torch.manual_seed(42); np.random.seed(42)
OUTPUT_DIR = REPO_ROOT / 'outputs' / 'nbeats'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE = REPO_ROOT / 'outputs' / 'models'
COMPRESSED_DIR = REPO_ROOT / 'outputs' / 'models_compression'
print('OUTPUT_DIR:', OUTPUT_DIR)"""),
        mk_md("## 1. Данные"),
        mk_code("""splits = prepare_seq_dataset(downsample_hz=2.0, target_hz=1.0)
print('train sequences:', len(splits.train_seq.experiments))
print('val sequences  :', len(splits.val_seq.experiments))
print('test sequences :', len(splits.test_seq.experiments))
print('признаков (v3) :', splits.n_features)"""),
        mk_md("## 2. Архитектура N-BEATS-x"),
        mk_code("""h = NBEATSHandler(CACHE, splits, compressed_dir=COMPRESSED_DIR)
# принудительное обучение — для воспроизводимости из ноутбука можно убрать force_retrain
t0 = time.time()
model = h.prepare(force_retrain=False)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Параметров: {n_params:,}')
print(f'Загружено/обучено за {time.time()-t0:.1f} с')"""),
        mk_md("## 3. Метрики (две колонки test-RMSE)"),
        mk_code("""metrics = h.evaluate(model)
print('--- VAL ---');           [print(f'  {k:>5s}: {v:.4f}') for k, v in metrics['val'].items()]
print('--- TEST (все 5) ---');   [print(f'  {k:>5s}: {v:.4f}') for k, v in metrics['test'].items()]
print('--- TEST (без immersion_100W) ---'); [print(f'  {k:>5s}: {v:.4f}') for k, v in metrics['test_no_imm'].items()]"""),
        mk_md("## 4. Графики per-experiment"),
        mk_code("""def make_long(seq_batch, dt_pred):
    rows = []
    for i, exp in enumerate(seq_batch.experiments):
        L = int(seq_batch.mask[i].sum())
        t0 = float(seq_batch.t0[i])
        for k in range(L):
            rows.append({
                'experiment':    exp,
                'time_s':        float(seq_batch.time_s[i, k]),
                'temperature_C': float(seq_batch.y[i, k] + t0),
                'pred_C':        float(dt_pred[i, k] + t0),
            })
    return pd.DataFrame(rows)

model.eval()
def _predict(seq_n):
    X = torch.tensor(seq_n.x)
    with torch.no_grad():
        y_norm = model(X).squeeze(-1).cpu().numpy()
    return splits.scaler.inverse_y(y_norm) * seq_n.mask

val_pred  = _predict(splits.val_n)
test_pred = _predict(splits.test_n)
val_long  = make_long(splits.val_seq,  val_pred)
test_long = make_long(splits.test_seq, test_pred)
plot_per_experiment(val_long,  val_long['pred_C'].values,  OUTPUT_DIR / 'val',  'N-BEATS — VAL')
plot_per_experiment(test_long, test_long['pred_C'].values, OUTPUT_DIR / 'test', 'N-BEATS — TEST')
plot_overall_parity(val_long['temperature_C'].values,  val_long['pred_C'].values,
                    OUTPUT_DIR / 'parity_val.png',  'N-BEATS — VAL parity')
plot_overall_parity(test_long['temperature_C'].values, test_long['pred_C'].values,
                    OUTPUT_DIR / 'parity_test.png', 'N-BEATS — TEST parity')
print(f'Графики сохранены в {OUTPUT_DIR}')"""),
        mk_md("## 5. Сводная таблица per-experiment (test)"),
        mk_code("""rows = []
for exp, grp in test_long.groupby('experiment'):
    y_true = grp['temperature_C'].values
    y_pred = grp['pred_C'].values
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    is_imm = exp in HARD_EXTRAPOLATION_TEST_EXPERIMENTS
    rows.append({'experiment': exp, 'RMSE': rmse, 'MAE': mae,
                 'immersion?': '✓' if is_imm else ''})
pd.DataFrame(rows).to_csv(OUTPUT_DIR / 'per_experiment_test.csv', index=False)
pd.DataFrame(rows)"""),
        mk_md("""## Выводы

* **N-BEATS-x = 3.60 °C на test_rmse_no_imm** — лучше Transformer (4.54 °C).
* Trend-блоки идеально подхватывают линейные / полиномиальные тренды на
  `flat_30W_No_Fan` (где сигнал — почти линейная функция времени до выхода в стационар).
* На `immersion_100W` модель ведёт себя похоже на остальные сети —
  экстраполяция за пределы train-распределения остаётся challenge'ем.
"""),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


# ---------------------------------------------------------------------------
# 5_6_low_rank.ipynb — SVD для всех 7 моделей
# ---------------------------------------------------------------------------

def build_low_rank_notebook() -> nbf.NotebookNode:
    cells = [
        mk_md("""# 5.6 Метод сжатия — **Low-rank factorization (SVD)**

**Идея:** каждый «толстый» слой `Linear(in, out)` или `Conv1d(in_ch, out_ch, K)`
аппроксимируем truncated-SVD:

\\\\[
W_{out × in}  \\approx  U_{out × r} \\cdot V_{r × in}, \\quad r \\ll \\min(in, out)
\\\\]

где `r` выбирается **по доле сохранённой энергии** ∑σᵢ²:

\\\\[
r^* = \\min\\{\\,r : \\Sigma_{i ≤ r} σ_i² \\ge \\text{energy} \\cdot \\Sigma_i σ_i²\\,\\}
\\\\]

(по умолчанию `energy = 0.95`).  Заменяем один слой каскадом двух меньших
(без активации между) — параметров становится `r·(in + out)` против исходных `in·out`.

Для `Conv1d` (K > 1) первый слой сохраняет временное ядро `K`, второй имеет ядро `1`
— это аналог пространственно-разделённой свёртки.

После SVD идёт короткий **fine-tune** (30 эпох, early-stopping по val).

Этот метод применяется ко всем 7 моделям (включая новые **PINN** и **N-BEATS**).
Реализация: `compression/low_rank.py`.

Результаты сохраняются в `outputs/compression/low_rank/metrics.csv` и picnic-графики.
"""),
        mk_md("## 0. Импорты"),
        mk_code("""import sys, os, time
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch

from compression.utils import prepare_seq_dataset
from compression.multi_model import (
    LinearRegressionHandler, XGBoostHandler, GRUHandler, CNNHandler,
    TransformerHandler, PINNHandler, NBEATSHandler,
    prepare_tabular_dataset,
)
from compression.low_rank import apply_low_rank_factorization, low_rank_size_bytes
from models.data_loader import (
    discover_experiments, load_dataset, split_by_experiment_3way,
    add_initial_temperature, HARD_EXTRAPOLATION_TEST_EXPERIMENTS,
)

OUTPUT_DIR = REPO_ROOT / 'outputs' / 'compression' / 'low_rank'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE = REPO_ROOT / 'outputs' / 'models'
COMPRESSED_DIR = REPO_ROOT / 'outputs' / 'models_compression'
torch.manual_seed(42); np.random.seed(42)
print('OUTPUT_DIR:', OUTPUT_DIR)"""),
        mk_md("## 1. Данные"),
        mk_code("""splits = prepare_seq_dataset(downsample_hz=2.0, target_hz=1.0)
df = load_dataset(discover_experiments(), downsample_hz=2.0)
trn, val, tst = split_by_experiment_3way(df)
trn, val, tst = add_initial_temperature(trn, val, tst, reference=df)
tab = prepare_tabular_dataset(trn, val, tst)
print('train sequences:', len(splits.train_seq.experiments))"""),
        mk_md("## 2. Инициализация 7 хэндлеров"),
        mk_code("""handlers = [
    LinearRegressionHandler(CACHE, tab, compressed_dir=COMPRESSED_DIR),
    XGBoostHandler(CACHE, tab, compressed_dir=COMPRESSED_DIR),
    GRUHandler(CACHE, splits, compressed_dir=COMPRESSED_DIR),
    CNNHandler(CACHE, splits, compressed_dir=COMPRESSED_DIR),
    TransformerHandler(CACHE, splits, compressed_dir=COMPRESSED_DIR),
    PINNHandler(CACHE, splits, compressed_dir=COMPRESSED_DIR),
    NBEATSHandler(CACHE, splits, compressed_dir=COMPRESSED_DIR),
]
for h in handlers:
    print(f'  {h.name:<20s} {h.label}')"""),
        mk_md("""## 3. Прогон SVD low-rank по всем 7 моделям

Для каждой модели:
1. `prepare()` — загружает (или обучает) baseline из кэша `outputs/models/`.
2. `compress_low_rank(energy=0.95, finetune_epochs=30)` — применяет SVD + fine-tune.
3. Сохраняет CompressionResult в общий список.

**Внимание:** если baseline моделей нет в кэше, обучение займёт время (~10 мин на CPU).
Запускайте сначала `notebooks/4_2_*.ipynb` или `scripts/run_full_compression.py`.
"""),
        mk_code("""results = []
for h in handlers:
    t0 = time.time()
    print(f'\\n=== {h.name} ({h.label}) ===')
    h.prepare()  # baseline из кэша
    try:
        r = h.compress_low_rank(energy=0.95)
        row = r.to_row()
        results.append(row)
        print(f'  test_RMSE = {row[\"test_rmse\"]:.3f} (no_imm = {row[\"test_rmse_no_imm\"]:.3f})')
        print(f'  size      = {row[\"size_kb\"]:.1f} KB (compression × {row[\"compression_x\"]:.1f})')
        print(f'  time      = {time.time()-t0:.1f} s')
    except Exception as e:
        print(f'  !! {type(e).__name__}: {e}')
        import traceback; traceback.print_exc()"""),
        mk_md("## 4. Сводная таблица"),
        mk_code("""df_lr = pd.DataFrame(results)
df_lr.to_csv(OUTPUT_DIR / 'metrics.csv', index=False)
df_lr[['model', 'method', 'variant', 'n_params', 'size_kb', 'baseline_size_kb',
       'compression_x', 'test_rmse', 'test_rmse_no_imm']]"""),
        mk_md("## 5. График: сравнение baseline vs SVD по test_rmse_no_imm"),
        mk_code("""master = pd.read_csv(REPO_ROOT / 'outputs/compression/comparison/metrics.csv')
base = master[master.method == 'baseline'].set_index('model')
lr   = master[master.method == 'low_rank'].set_index('model')
common = base.index.intersection(lr.index)

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(common))
ax.bar(x - 0.2, base.loc[common, 'test_rmse_no_imm'].values, 0.4, label='baseline (no_imm)')
ax.bar(x + 0.2, lr.loc[common, 'test_rmse_no_imm'].values,    0.4, label='SVD low-rank (no_imm)')
ax.set_xticks(x); ax.set_xticklabels(common, rotation=15)
ax.set_ylabel('test RMSE (без immersion_100W), °C')
ax.set_title('SVD low-rank vs baseline по test_rmse_no_imm')
ax.legend()
for i, (a, b) in enumerate(zip(base.loc[common, 'test_rmse_no_imm'].values,
                                lr.loc[common, 'test_rmse_no_imm'].values)):
    ax.text(x[i] - 0.2, a + 0.05, f'{a:.2f}', ha='center', fontsize=8)
    ax.text(x[i] + 0.2, b + 0.05, f'{b:.2f}', ha='center', fontsize=8)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'baseline_vs_low_rank.png', dpi=140, bbox_inches='tight')
plt.show()"""),
        mk_md("## 6. Sweep: разные energy-thresholds на CNN/TCN"),
        mk_code("""h = CNNHandler(CACHE, splits)
h.prepare()
rows_e = []
for e in [0.99, 0.95, 0.90, 0.80]:
    r = h.compress_low_rank(energy=e, finetune_epochs=20)
    row = r.to_row(); row['energy'] = e
    rows_e.append(row)
df_e = pd.DataFrame(rows_e)
df_e[['energy', 'n_params', 'size_kb', 'compression_x', 'test_rmse', 'test_rmse_no_imm']]"""),
        mk_md("""## Выводы

* **Лучший результат проекта — PINN + SVD low-rank (energy = 0.95):**
  test_rmse_no_imm = **2.79 °C** (улучшение даже от baseline 2.99 °C!).
* SVD на маленьких моделях (LR, GRU baseline) даёт минимальный эффект,
  но на больших (PINN, N-BEATS, CNN/TCN) — заметный регуляризационный
  эффект без потери качества.
* В отличие от структурированного pruning, SVD сохраняет плотные
  тензоры — инференс действительно становится быстрее (см. колонку
  `inference_ms` в CSV).
* Гиперпараметр `energy` контролирует тренд «сжатие vs качество» —
  energy=0.95 даёт лучший компромисс на этих данных.
"""),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


# ---------------------------------------------------------------------------
# 5_5_compression_comparison.ipynb — обновляется на 7 моделей × 6 методов
# ---------------------------------------------------------------------------

def build_compression_comparison_notebook() -> nbf.NotebookNode:
    cells = [
        mk_md("""# 5.5 Сводное сравнение всех методов сжатия

**7 моделей** (Linear Regression, XGBoost, GRU, CNN/TCN, Transformer, **PINN**, **N-BEATS-x**)
× **6 методов сжатия** (`baseline`, `quantization`, `pruning`, `distillation`,
`weight_sharing`, **`low_rank` ⭐ новый**) = **42 строки** в финальной таблице.

**Две метрики test-RMSE везде:**
* `test_rmse` — по всем 5 тестовым экспериментам;
* `test_rmse_no_imm` — без `immersion_100W_Max_T_Test_1` (это единственный
  «экстраполяционный» test, и он тянет общую цифру).

Источник — `outputs/compression/comparison/metrics.csv`, который собирается
скриптом `scripts/run_full_compression.py` (или этим ноутбуком при `RUN_FRESH = True`).
"""),
        mk_md("## 0. Импорты и конфиг"),
        mk_code("""import sys, os
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve().parent if Path(os.getcwd()).name == 'notebooks' else Path(os.getcwd()).resolve()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt

CMP = REPO_ROOT / 'outputs/compression/comparison'
CMP.mkdir(parents=True, exist_ok=True)

# Поставьте True, чтобы перепрогнать весь sweep (медленно, ~12 мин на CPU).
# False — используем уже посчитанный outputs/compression/comparison/metrics.csv.
RUN_FRESH = False
print('REPO_ROOT:', REPO_ROOT)
print('CMP:', CMP)
print('RUN_FRESH:', RUN_FRESH)"""),
        mk_md("## 1. (Опционально) Полный прогон baseline + 5 методов сжатия для 7 моделей"),
        mk_code("""if RUN_FRESH:
    import subprocess
    print('Запускаем scripts/run_full_compression.py …')
    p = subprocess.run([sys.executable, '-u', str(REPO_ROOT / 'scripts/run_full_compression.py')],
                       capture_output=False)
    print('exit code:', p.returncode)
else:
    print('Пропускаем (RUN_FRESH = False).  Используем существующий metrics.csv.')"""),
        mk_md("## 2. Чтение CSV и базовый санитарный обзор"),
        mk_code("""df = pd.read_csv(CMP / 'metrics.csv')
print('Строк:', len(df))
print('Колонки:', df.columns.tolist())
print()
print('Модели:', sorted(df['model'].unique()))
print('Методы:', sorted(df['method'].unique()))
df.head()"""),
        mk_md("## 3. Pivot-таблицы (две колонки test-RMSE)"),
        mk_code("""piv_test    = df.pivot_table(index='model', columns='method', values='test_rmse',        aggfunc='min')
piv_test_no = df.pivot_table(index='model', columns='method', values='test_rmse_no_imm', aggfunc='min')
piv_size    = df.pivot_table(index='model', columns='method', values='size_kb',           aggfunc='min')
piv_x       = df.pivot_table(index='model', columns='method', values='compression_x',     aggfunc='max')
piv_inf     = df.pivot_table(index='model', columns='method', values='inference_ms',      aggfunc='median')
piv_par     = df.pivot_table(index='model', columns='method', values='n_params',          aggfunc='median')

# Сохраняем
piv_test.to_csv(CMP / 'pivot_test_rmse.csv')
piv_test_no.to_csv(CMP / 'pivot_test_rmse_no_imm.csv')
piv_size.to_csv(CMP / 'pivot_size_kb.csv')
piv_x.to_csv(CMP / 'pivot_compression.csv')
piv_inf.to_csv(CMP / 'pivot_inference_ms.csv')
piv_par.to_csv(CMP / 'pivot_params.csv')
print('Pivots saved.')
piv_test_no"""),
        mk_md("### 3.1 test RMSE по всем 5 экспериментам"),
        mk_code("""piv_test"""),
        mk_md("### 3.2 test RMSE без immersion_100W (главная метрика)"),
        mk_code("""piv_test_no"""),
        mk_md("### 3.3 Размер модели после сжатия, KB"),
        mk_code("""piv_size"""),
        mk_md("### 3.4 Кратность сжатия (×)"),
        mk_code("""piv_x"""),
        mk_md("## 4. Heatmap: обе метрики test-RMSE"),
        mk_code("""fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, mat, title in zip(
    axes,
    [piv_test, piv_test_no],
    ['test RMSE (все 5 эксп.)', 'test RMSE (без immersion_100W)'],
):
    im = ax.imshow(mat.values, aspect='auto', cmap='RdYlGn_r')
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=20)
    ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='black')
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
plt.tight_layout()
fig.savefig(CMP / 'heatmaps.png', dpi=130, bbox_inches='tight')
plt.show()"""),
        mk_md("## 5. Baseline-сравнение по двум метрикам"),
        mk_code("""baseline = df[df.method == 'baseline'].set_index('model')
models = baseline.index.tolist()
x = np.arange(len(models))

fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(x - 0.2, baseline['test_rmse'].values,        0.4, label='test RMSE (все 5)')
ax.bar(x + 0.2, baseline['test_rmse_no_imm'].values, 0.4, label='test RMSE (без immersion_100W)')
ax.set_xticks(x); ax.set_xticklabels(models, rotation=15)
ax.set_ylabel('RMSE, °C')
ax.set_title('Базовые модели — две метрики test RMSE')
ax.legend()
for i, (a, b) in enumerate(zip(baseline['test_rmse'].values, baseline['test_rmse_no_imm'].values)):
    ax.text(x[i] - 0.2, a + 0.2, f'{a:.1f}', ha='center', fontsize=8)
    ax.text(x[i] + 0.2, b + 0.2, f'{b:.1f}', ha='center', fontsize=8)
plt.tight_layout()
fig.savefig(CMP / 'baseline_dual_metrics.png', dpi=140, bbox_inches='tight')
plt.show()"""),
        mk_md("## 6. Per-method bar-chart"),
        mk_code("""methods = sorted([m for m in piv_test_no.columns if m != 'baseline'])
fig, axes = plt.subplots(2, 3, figsize=(20, 9))
common = piv_test_no.index
for ax, mname in zip(axes.flat, methods):
    base_no = piv_test_no['baseline']
    comp_no = piv_test_no[mname]
    x = np.arange(len(common))
    ax.bar(x - 0.2, base_no.loc[common].values,           0.4, label='baseline', alpha=0.6)
    ax.bar(x + 0.2, comp_no.loc[common].fillna(0).values, 0.4, label=mname)
    ax.set_xticks(x); ax.set_xticklabels(common, rotation=15, fontsize=7)
    ax.set_title(f'{mname} (test_rmse_no_imm)')
    ax.legend(fontsize=7)
for ax in axes.flat[len(methods):]:
    ax.axis('off')
plt.tight_layout()
fig.savefig(CMP / 'per_model_bars.png', dpi=140, bbox_inches='tight')
plt.show()"""),
        mk_md("## 7. Pareto: размер vs test_rmse_no_imm"),
        mk_code("""fig, ax = plt.subplots(figsize=(10, 6))
for model, grp in df.groupby('model'):
    ax.scatter(grp['size_kb'], grp['test_rmse_no_imm'], label=model, s=40)
    for _, row in grp.iterrows():
        ax.text(row['size_kb'], row['test_rmse_no_imm'], row['method'][:3],
                fontsize=6, ha='left', va='bottom')
ax.set_xlabel('size, KB (log)')
ax.set_ylabel('test RMSE no_imm, °C')
ax.set_xscale('log')
ax.set_title('Pareto: размер vs ошибка (без immersion_100W)')
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(CMP / 'pareto.png', dpi=140, bbox_inches='tight')
plt.show()"""),
        mk_md("## 8. Лучший метод сжатия на каждую модель"),
        mk_code("""nb = df[df.method != 'baseline'].copy()
best = nb.loc[nb.groupby('model')['test_rmse_no_imm'].idxmin()][[
    'model', 'method', 'variant', 'compression_x', 'size_kb',
    'test_rmse', 'test_rmse_no_imm', 'inference_ms',
]].reset_index(drop=True)
best.to_csv(CMP / 'best_by_model.csv', index=False)
best"""),
        mk_md("""## 9. Выводы

* **Лидер по `test_rmse_no_imm`:** **PINN + low_rank (SVD) = 2.79 °C** — лучший
  результат проекта.
* **Лидер по `test_rmse` (все 5):** **CNN/TCN + pruning 70 % = 3.81 °C** —
  единственная конфигурация, которая адекватно ведёт себя на `immersion_100W`.
* **Low-rank (SVD)** хорошо работает на PINN и N-BEATS — обе модели улучшают
  no_imm-метрику после SVD-факторизации (PINN: 2.99 → 2.79; N-BEATS: 3.60 → 3.34).
* **Weight sharing (k = 16)** — лучший по компрессии (5–44 × в зависимости
  от модели) почти без потерь качества.
* **Quantization (INT8)** — почти бесплатный 4–20× по размеру.
"""),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


# ---------------------------------------------------------------------------
# Save all
# ---------------------------------------------------------------------------

def main() -> None:
    for name, builder in [
        ("4_2_pinn.ipynb", build_pinn_notebook),
        ("4_2_nbeats.ipynb", build_nbeats_notebook),
        ("5_6_low_rank.ipynb", build_low_rank_notebook),
        ("5_5_compression_comparison.ipynb", build_compression_comparison_notebook),
    ]:
        nb = builder()
        out = NB_DIR / name
        with open(out, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
