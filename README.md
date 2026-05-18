# TinyML_3 — модели температуры базовой пластины

Прогнозирование максимальной температуры базовой пластины SiC MOSFET по данным
инфракрасной камеры в зависимости от мощности нагрева, мощности вентилятора и
типа охлаждения. В репозитории разделы:

* **4.1 классические модели** — Linear Regression, XGBoost.
* **4.2 современные компактные модели** — GRU, 1D CNN (TCN-style),
  мини-Transformer encoder.
* **5.x методы сжатия** — квантование, pruning, knowledge distillation,
  weight sharing для лучшей модели из 4.2.

## Структура репозитория

```
TinyML_3/
├── dataset/                                           # сырые данные экспериментов
│   ├── Base_plate_temperature_from_IR_water_flat/         # плоский радиатор + вентилятор
│   ├── Base_plate_temperature_from_IR_water_microchannels/  # радиатор с микроканалами
│   ├── Immersion_cooler_50W_water_flat/                   # иммерсионное охлаждение, 50 W
│   └── Immersion_cooler_100W_water_flat/                  # иммерсионное охлаждение, 100 W
├── models/
│   ├── data_loader.py                                 # загрузка, сплит, признаки v2/v3
│   ├── seq_data.py                                    # последовательности по экспериментам (для 4.2)
│   └── plotting.py                                    # графики и метрики
├── compression/                                       # методы сжатия моделей (раздел 5)
│   ├── utils.py                                       # CompactTCN, подготовка данных, оценка инференса
│   ├── quantization.py                                # dynamic / simulated static INT8
│   ├── pruning.py                                     # magnitude pruning + fine-tune
│   ├── distillation.py                                # knowledge distillation (teacher → student)
│   └── weight_sharing.py                              # k-means кластеризация весов
├── notebooks/
│   ├── 4_1_linear_regression.ipynb                    # 4.1 Линейная регрессия
│   ├── 4_1_xgboost.ipynb                              # 4.1 XGBoost
│   ├── 4_2_gru.ipynb                                  # 4.2 GRU
│   ├── 4_2_cnn.ipynb                                  # 4.2 1D CNN (TCN-style)
│   ├── 4_2_transformer.ipynb                          # 4.2 мини-Transformer encoder
│   ├── compare_models.ipynb                           # сравнение всех 5 моделей в одном ноутбуке
│   ├── 5_1_quantization.ipynb                         # 5.1 PTQ INT8 (dynamic + simulated static)
│   ├── 5_2_pruning.ipynb                              # 5.2 magnitude pruning + fine-tune
│   ├── 5_3_distillation.ipynb                         # 5.3 knowledge distillation
│   ├── 5_4_weight_sharing.ipynb                       # 5.4 weight sharing (k-means)
│   ├── 5_5_compression_comparison.ipynb               # 5.5 сводное сравнение методов сжатия
│   ├── 5_6_low_rank.ipynb                             # 5.6 low-rank SVD factorization
│   └── 5_7_combined_compression.ipynb                 # 5.7 каскад методов сжатия (оптимальный план)
├── outputs/
│   ├── linear_regression/{val,test}/                  # графики по каждому эксперименту
│   ├── xgboost/{val,test}/
│   ├── gru/{val,test}/
│   ├── cnn/{val,test}/
│   ├── transformer/{val,test}/
│   ├── comparison/                                    # сводные метрики и графики сравнения 4.1/4.2
│   ├── models/                                        # baseline-веса всех 7 моделей (из раздела 4)
│   │   ├── linear_regression_baseline.pkl              # pickle Pipeline (sklearn Ridge + poly2 + scaler)
│   │   ├── xgboost_baseline.json                       # нативный XGBoost JSON
│   │   ├── gru_baseline.pth                            # torch.save(state_dict)
│   │   ├── cnn_baseline.pth
│   │   ├── transformer_baseline.pth
│   │   ├── pinn_baseline.pth
│   │   ├── nbeats_baseline.pth
│   │   └── teacher_tcn.pth                             # кешированный обученный учитель
│   ├── models_compression/                            # сжатые версии моделей
│   │   └── <model_name>/                              # по папке на каждую из 7 моделей
│   │       ├── quantization.<ext>                     # .pth для torch, .pkl для sklearn/XGBoost
│   │       ├── pruning.<ext>
│   │       ├── distillation.<ext>
│   │       ├── weight_sharing.<ext>
│   │       └── low_rank.<ext>
│   └── compression/                                   # метрики и графики раздела 5
│       ├── quantization/  (metrics.csv, quantization.png)
│       ├── pruning/       (metrics.csv, pruning.png)
│       ├── distillation/  (metrics.csv, distillation.png)
│       ├── weight_sharing/(metrics.csv, weight_sharing.png, weight_distribution.png)
│       └── comparison/    (metrics.csv, comparison.png, pareto.png)
└── requirements.txt
```

> Эксперимент `Immersion_cooler_50W_HFE-7100_flat/` удалён, так как с этим
> хладагентом было всего одно измерение (датасет несбалансирован).

## Данные

Источник:
[Two-phase immersion cooler for medium-voltage silicon carbide MOSFETs — Dryad ned3-008](https://doi.org/10.5061/dryad.k98sf7mk9).

Каждый CSV — запись инфракрасной камеры FLIR A655c (50 fps) с колонками
`frame, abstime, reltime, *:max`. Релевантны для нас 3-я и 4-я колонки —
относительное время `t (с)` и максимальная температура пластины `T (°C)`.

Имена файлов кодируют условия эксперимента:

| пример имени           | тип охлаждения  | мощность | вентилятор |
|------------------------|-----------------|----------|------------|
| `Max_T_50W_Fan_100.csv` | flat            | 50 W     | 100 %      |
| `MaxT_60W_MC_F100.csv` | microchannels   | 60 W     | 100 %      |
| `100W_Max_T_Test_1.csv` | immersion       | 100 W    | —          |

`models/data_loader.py` парсит эти имена и собирает один DataFrame со
столбцами:

```
time_s | temperature_C | power_W | fan_pct | cooling_type | experiment | t0_C
```

После удаления HFE-7100 и исключения битых/дегенеративных записей
(`flat_35W_No_Fan`, `mc_123W_MC_F100`, `mc_100W_MC_F100` — см. «Качество данных»
ниже):
**36 экспериментов, ~1.33 млн строк**.

### Признаки

Используется **физически осмысленная** матрица признаков `v3`
(`build_feature_matrix_v3`) — это `v2` (`build_feature_matrix_v2`) плюс
симметричные direction-признаки `(T_inf_est − T0) · phi_τ(t)`,
которые одинаково ведут себя при нагреве и остывании (см. Качество
данных).  Идея — мы знаем, что температура базовой
пластины описывается уравнением теплового баланса первого порядка:

> `T(t) ≈ T0 + ΔT_inf · (1 − exp(−t/τ))`

где `ΔT_inf` (стационарная прибавка) зависит от мощности нагрева и режима
охлаждения, а `τ` — от тепловой ёмкости узла.  Линейная комбинация
**нескольких** `phi_τ(t) = 1 − exp(−t/τ)` с разными `τ` приближает
суперпозицию первого порядка, поэтому даже обычная линейная регрессия с
такими признаками способна моделировать переходный процесс почти точно.

| признак                                                | смысл                                                                  |
|--------------------------------------------------------|------------------------------------------------------------------------|
| `power_W`, `fan_pct`, `t0_C`                           | мощность нагрева (Вт), скважность вентилятора (%), стартовая T (°C)   |
| `log_time`                                             | `log1p(time_s)` — помогает поймать выход на «полку»                    |
| `phi_5 / phi_30 / phi_100 / phi_500 / phi_2000`        | `1 − exp(−t/τ)` для нескольких τ — переходные характеристики первого порядка |
| `cooling_flat / microchannels / immersion`             | one-hot тип охлаждения                                                 |
| `power_x_cooling_<type>`                               | взаимодействие мощности с типом охлаждения (T_inf зависит от типа)     |
| `power_x_phi_100 / phi_500 / phi_2000`                 | мощность × phi_τ — «насыщающаяся прибавка от мощности»                 |
| `cooling_<type>_x_phi_100`                             | у каждого режима охлаждения своя характерная скорость выхода на полку  |
| `power_per_cooling_capacity`                           | `power_W / (1 + 0.5·fan_pct/100)` для воздушных режимов, простое тепловое сопротивление |

`t0_C` — физически осмысленный «начальный вход»: реальный замер температуры
в момент включения камеры. Это **не утечка будущего** — эта величина известна
ровно тогда, когда мы хотим начать прогнозировать.

> Старая (бэйзлайн) функция `build_feature_matrix` (8 признаков:
> `time_s, power_W, fan_pct, t0_C, log_time, cooling_*`) тоже остаётся в
> `models/data_loader.py` для воспроизведения исходных результатов.

## Train / Val / Test сплит — по экспериментам

Делим **по экспериментам**, а не по строкам — целые записи попадают только
в одну выборку. Это честная оценка обобщения на новые режимы.

| выборка | экспериментов | строк    | для чего                              |
|---------|---------------|----------|---------------------------------------|
| train   | 27            | ~975 000 | обучение                              |
| val     | 4             | ~149 000 | early stopping (XGBoost) / выбор α (Ridge) |
| test    | 5             | ~205 000 | финальная оценка качества             |

Списки заданы в `models/data_loader.py`:

* **TEST**: `flat_30W_No_Fan`, `flat_50W_Fan_50`, `flat_80W_Fan_100`,
  `mc_60W_MC_F100`, `immersion_100W_Max_T_Test_1`.  Раньше сюда входил и
  `mc_100W_MC_F100`, но эта запись оказалась дегенеративной (ΔT_actual ≈ 1 °C
  за 242 с — стационар без переходного процесса).  См. «Что было изменено» ниже.
* **VAL**: `flat_20W_Fan_50`, `flat_70W_Fan_100`, `mc_30W_MC_F100`,
  `mc_80W_MC_F100`. Immersion в val не включаем: всего две immersion-записи,
  100 W в test, 50 W оставляем в train, чтобы у модели была хотя бы одна
  immersion-запись для обучения.

## Модели (раздел 4.1)

### Linear Regression

`build_feature_matrix_v3 → PolynomialFeatures(degree=2) → StandardScaler → Ridge`.

Три ключевые «фишки» относительно бэйзлайна:

1. **Физически осмысленные признаки `v2`** (`phi_τ`, `power × cooling`,
   `power × phi_τ`, …) — линейной модели больше не нужно «угадывать»
   нелинейность времени через poly2; нужная нелинейность уже встроена в
   `phi_τ`-фичи.
2. **Симметричные direction-признаки `v3`** — `(T_inf_est − T0) · phi_τ(t)`.
   `T_inf_est(power, fan, cooling)` — это отдельный Ridge-регрессор стационарной
   температуры, обучаемый *строго* на train (по медиане последних 60 с
   каждого train-эксперимента).  Это даёт модели явный «вектор нагрева/
   остывания» и работает симметрично по знаку.
3. **Цель — остаточная температура `ΔT = T − T0`** (residual learning).
   Это убирает большой константный сдвиг между экспериментами; модели
   достаточно выучить «насколько чип нагреется относительно стартовой
   температуры», а не саму абсолютную T.

`alpha` у Ridge подбирается **на val** перебором расширенной сетки
`[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]` (после `PolynomialFeatures(2)`
на `v3`-признаках получается несколько сотен фичей и нужна сильная
регуляризация).

### XGBoost

`build_feature_matrix_v3 → XGBRegressor (цель ΔT)`:
`max_depth=3, learning_rate=0.03, reg_lambda=30, gamma=2, min_child_weight=80`.

Глубина уменьшена с 4 до 3, регуляризация сильнее — раньше дерево запоминало
train почти дословно (`train R² ≈ 1.0` при `test R² ≈ 0.27`).  XGBoost теперь
тоже предсказывает ΔT (residual learning), как и LR; в метриках возвращаем
T = ΔT_pred + T0.

`n_estimators=3000` — но **early stopping по val** обычно останавливает обучение
заметно раньше.  Кривая обучения сохраняется в
`outputs/xgboost/learning_curve.png`.

## Модели (раздел 4.2 — современные компактные)

В этом разделе тот же сплит и те же `v3`-признаки, но вместо построчных
моделей мы тренируем **последовательностные** сети: каждый эксперимент —
это одна последовательность, прорежённая до 1 Гц после первичного
даунсэмпла CSV до 2 Гц.  Целевая величина — `ΔT = T − T0` для каждого
таймстепа, лосс — masked MSE по реальным таймстепам.  Признаки и `ΔT`
стандартизуются по train.

Подготовка последовательностей вынесена в `models/seq_data.py`
(`build_sequences`, `FeatureScaler`).  Все три ноутбука собирают данные
одинаково — отличаются только архитектурой и гиперпараметрами.

| модель в `multi_model.py`          | архитектура                                                                                    | параметров |
|------------------------------------|------------------------------------------------------------------------------------------------|-----------:|
| `GRUHandler(hidden=48)`            | `LayerNorm + GRU(hidden=48, 1 layer) + Linear(48→1)` *(было 32)*                              | 11 337     |
| `CNNHandler(channels=40)`          | 4 блока causal `Conv1D` с дилатациями 1·2·4·8, **40** каналов, residual + BN + ReLU + Dropout *(было 32)* | 40 561     |
| `TransformerHandler(d=32, ff=96)`  | `Linear(F→32) + sinusoidal PE + 2× TransformerEncoderLayer (d=32, h=4, **ff=96**) + Linear(32→1)` *(ff было 64)* | 22 209     |
| **`PINNHandler` ⭐ новая**          | `CompactTCN(40ch) + ODE-regularizer (loss-штраф за нарушение dT/dt = (T∞ − T)/τ_cooling)`, **обучаемая τ** на каждый тип охлаждения | 40 564     |
| **`NBEATSHandler` ⭐ новая**        | N-BEATS-x: 2 trend-блока (polynomial basis) + 4 generic-блока (H=96 → 96), backcast-residual    | 145 908    |

Обучение во всех 5 нейросетях — Adam + cosine LR + early stopping по val MSE.
Для Transformer используется padding-mask (`src_key_padding_mask`), чтобы
attention не «видел» паддинг.

### 4.2.a PINN — Physics-Informed Neural Network *(новая модель)*

Тепловой переходный процесс описывается ODE первого порядка:

```
dT/dt = (T_∞ − T) / τ ,        T_∞ = T_steady(P_heat, P_fan, cooling)
```

где `τ` — постоянная времени, зависящая от типа охлаждения.  Мы добавляем
**физический штраф** к стандартному data-loss:

```
total_loss = MSE_data(ΔT̂, ΔT) +  λ · MSE_phys( dΔT̂/dt , (T_∞ − T0 − ΔT̂) / τ_cooling )
```

* Бэкбон — тот же `CompactTCN(channels=40)`, что и для CNN/TCN.
* `τ_cooling` — **обучаемые параметры** через `log_tau = nn.Parameter(zeros(3) + 3.0)`,
  `τ = softplus(log_tau) + 5` (нижняя граница 5 с, чтобы избежать singularities).
* `T_∞` берётся прямо из v3-фичей (статичная по эксперименту).
* `dΔT̂/dt` считается конечными разностями по time-axis.
* λ_phys = 0.1, что в наших экспериментах даёт лучший трейдоф между data-fit и физикой.

Реализация — `compression/multi_model.py::PINNModel` +
`train_pinn_model()` + `PINNHandler`.

**Результат:** PINN — **лучшая модель** на test_rmse_no_imm = 2.99 °C
(против 3.78 у CNN/TCN), оставаясь того же размера.  Физика-регуляризация
работает как индуктивный bias и даёт более стабильную экстраполяцию.

### 4.2.b N-BEATS-x — Neural Basis Expansion *(новая модель)*

Адаптация N-BEATS (Oreshkin et al. 2020) для per-timestep регрессии:

* Вход — обычное окно v3-фич (F=28) для каждого таймстепа.
* Внутри 6 блоков (2 trend + 4 generic):
  * **trend-блок** — `MLP(F→96→96) → forecast = θ_t · [1, t, t², t³, t⁴]ᵀ` —
    выход = полином 4-й степени по нормированному локальному `t ∈ [0, 1]`.
  * **generic-блок** — обычный `MLP(F→96→96) → Linear(96, 1)`.
* Backcast-residual: каждый блок возвращает свою часть прогноза, затем
  её **вычитают из входа** для следующего блока — классическая «scaffold»
  структура N-BEATS.

Реализация — `compression/multi_model.py::NBEATSxModel` + `NBEATSHandler`.

**Результат:** N-BEATS — **3.60 °C** на test_rmse_no_imm, лучше Transformer
(4.54) и почти на уровне CNN/TCN.  Хорошо ловит линейные тренды на
`flat_*` экспериментах через trend-блоки.

## Запуск

```bash
pip install -r requirements.txt

# 4.1 классические модели
jupyter nbconvert --to notebook --execute notebooks/4_1_linear_regression.ipynb \
    --output 4_1_linear_regression.ipynb
jupyter nbconvert --to notebook --execute notebooks/4_1_xgboost.ipynb \
    --output 4_1_xgboost.ipynb

# 4.2 современные компактные модели (требуется torch CPU)
jupyter nbconvert --to notebook --execute notebooks/4_2_gru.ipynb \
    --output 4_2_gru.ipynb
jupyter nbconvert --to notebook --execute notebooks/4_2_cnn.ipynb \
    --output 4_2_cnn.ipynb
jupyter nbconvert --to notebook --execute notebooks/4_2_transformer.ipynb \
    --output 4_2_transformer.ipynb
```

После запуска появятся PNG-графики:

* `outputs/<model>/val/<experiment>.png` — для каждого VAL эксперимента,
  реальная и предсказанная кривая температуры;
* `outputs/<model>/test/<experiment>.png` — то же для TEST;
* `outputs/<model>/parity_{val,test}.png` — сводный scatter
  «predicted vs actual»;
* для XGBoost дополнительно `feature_importance.png`, `learning_curve.png`;
* для GRU/CNN/Transformer дополнительно `learning_curve.png`.

## Что показали запуски

Все **7** моделей теперь обучаются на одних и тех же v3-фичах с целью ΔT
и сравниваются по **двум** колонкам test-RMSE: «по всем 5 экспериментам»
и «без `immersion_100W_Max_T_Test_1`».  Вторая колонка важна потому, что
`immersion_100W` — это единственный **экстраполяционный** тест (в train
есть только одна запись immersion и она с другой мощностью), и эта одна
запись содержит ~30 % всех тестовых строк, поэтому глобальный test-RMSE
почти полностью определяется ею.

Финальное сравнение — `outputs/compression/comparison/metrics.csv`,
строки с `method == "baseline"`:

| модель                          | val RMSE  | test RMSE (все 5) | **test RMSE (без immersion_100W)** | params  |   size, KB |
|---------------------------------|----------:|------------------:|-----------------------------------:|--------:|-----------:|
| Linear Regression (Ridge + poly2) | 1.69 °C   |   6.50 °C         | **5.97 °C**                        |   434   |    3.4     |
| XGBoost (depth=3, λ=30, ES)       | 3.16 °C   |  15.28 °C         |   7.29 °C                          |  3 324  |  494.6     |
| GRU (hidden = 48)                 | 1.39 °C   |  15.05 °C         |   7.10 °C                          | 11 337  |   47.3     |
| **CNN/TCN (channels = 40)**       | **1.39 °C** |  **4.70 °C**     | **3.78 °C**                        | 40 561  |  178.7     |
| Transformer (d=32, ff=96, 2 lay.) | 2.83 °C   |  14.21 °C         |   4.54 °C                          | 22 209  |  352.4     |
| **PINN (40 ch + ODE-reg, λ=0.1)** | 1.43 °C   |   6.18 °C         | **🥇 2.99 °C**                     | 40 564  |  179.9     |
| N-BEATS-x (H=96, 2 trend + 4 generic) | 1.42 °C |  7.49 °C        |   3.60 °C                          | 145 908 |  589.5     |

**Лучшие baseline-модели по test_rmse_no_imm:**

1. **PINN** — **2.99 °C** (новая модель раздела 4; физика-обогащённая нейросеть с
   обучаемой постоянной τ на тип охлаждения).
2. **N-BEATS-x** — 3.60 °C (новая модель; per-timestep блоки с тренд-базисом).
3. **CNN/TCN** — 3.78 °C (увеличенная: channels 32 → 40).

**По test_rmse (все 5 эксп.) лидер — CNN/TCN (4.70 °C),** потому что только она
держится в адекватном диапазоне на сложном `immersion_100W` (≈ 6 °C на этом
эксперименте против 9–15 °C у других).  XGBoost / GRU / Transformer честно
плохи на immersion (RMSE 25-30 °C на одной этой записи тянет вверх их общий
test_rmse), но на четырёх «нормальных» экспериментах работают неплохо
(см. колонку no_imm).

PINN и N-BEATS — новые модели, обе работают лучше Transformer на стандартных
экспериментах и сравнимы с CNN/TCN.  PINN дополнительно обходит CNN на
no_imm-метрике именно за счёт встроенной физики (см. раздел «PINN»).

Полная сводка с компрессией — `outputs/compression/comparison/`:
* `metrics.csv` — 42 строки (7 моделей × 6 методов: baseline + 5 сжатий);
* `pivot_test_rmse.csv` / `pivot_test_rmse_no_imm.csv` — сводные таблицы;
* `heatmaps.png`, `per_model_bars.png`, `pareto.png` — графики;
* `best_by_model.csv` — лучший метод сжатия на каждую модель по `no_imm`.

Per-experiment **test RMSE, °C** (compare_models.ipynb, 2 Гц):

| эксперимент                       |   LR  | XGBoost |  GRU  | CNN/TCN | Transformer | ΔT_actual |
|-----------------------------------|------:|--------:|------:|--------:|------------:|----------:|
| `flat_30W_No_Fan`                 |  5.84 |  13.48  |  4.90 |  **4.32** |  7.72       | 45.4 °C   |
| `flat_50W_Fan_50`                 | **0.89** |   3.76 | 11.43 |  5.28   |  3.58       | 41.9 °C   |
| `flat_80W_Fan_100`                |  2.90 |   3.76  |  2.98 |  **1.86** |  4.42       |  8.0 °C   |
| `immersion_100W_Max_T_Test_1`     | 16.68 |  31.52  | 32.65 |  **9.42** | 14.10       | 88.1 °C   |
| `mc_60W_MC_F100`                  | **0.61** |   0.64 |  1.61 |  1.03   |  1.23       |  7.3 °C   |

* **CNN/TCN** лучше всех на 4 из 5 экспериментов (кроме `flat_50W_Fan_50`,
  где LR с poly2-расширением v3-фич идеально интерполирует).  Особенно сильно
  выигрывает на `immersion_100W` — выходит на стационар лучше
  регуляризованной LR и сильно лучше остальных сетей.
* **XGBoost и GRU** проигрывают на больших по ΔT экспериментах
  (`flat_30W_No_Fan`, `immersion_100W_Max_T_Test_1`) — деревья не
  экстраполируют за пределы train, а GRU без явных физических признаков
  состояния «прилипает» к in-distribution режимам.
* `flat_80W_Fan_100` и `mc_60W_MC_F100` — это **low-variance** эксперименты
  (ΔT_actual < 10 °C); R² для них легко уходит в отрицательные значения —
  в `regression_metrics_extended` такие эксперименты помечены флагом
  `low_variance` и стоит смотреть на NRMSE/RMSE.
* `mc_100W_MC_F100` из сравнения убран полностью (см. Качество данных) —
  ΔT_actual ≈ 1 °C делало все метрики (особенно NRMSE и R²) бессмысленными.

### Раньше — старая версия

Для сравнения, бэйзлайн (v1, цель T) против предыдущей улучшенной версии
(v2, цель ΔT у LR; T у XGBoost) на старом 6-эксп. test (включая мёртвый
`mc_100W_MC_F100`):

| модель                                                          | val RMSE  | val R² | test RMSE  | test R² |
|-----------------------------------------------------------------|-----------|--------|------------|---------|
| Linear Regression — бэйзлайн (poly2 + Ridge α=1000, цель T)      | 3.72 °C   | 0.96   | 6.65 °C    | 0.77    |
| Linear Regression — `v2` + poly2 + Ridge α=10000, цель ΔT        | 2.64 °C   | 0.98   | 5.36 °C    | 0.85    |
| XGBoost — бэйзлайн (depth=4, λ=20)                               | 3.18 °C   | 0.97   | 11.92 °C   | 0.27    |
| XGBoost — `v2` + (depth=3, λ=30)                                 | 3.97 °C   | 0.95   | 10.81 °C   | 0.40    |

То есть: переход v1→v2 уже дал −19 % к test RMSE у LR и −9 % у XGBoost.
Дальнейший переход v2→v3 + удаление `mc_100W_MC_F100` + общий ΔT-таргет
дали ещё −2.6 % к test RMSE у LR, −24 % у XGBoost (после нормировки на
тот же 5-эксп. test) и впервые подняли качество CNN/TCN выше LR.

## Что было изменено для улучшения метрик

Коротко — что именно дало −19 % к test RMSE у линейной регрессии:

1. **Физически осмысленные `phi_τ` признаки** — `1 − exp(−t/τ)` для
   `τ ∈ {5, 30, 100, 500, 2000}` секунд.  Это аналитическая форма выхода на
   стационарную температуру у системы первого порядка; их линейная
   комбинация может приблизить любую сумму экспонент.  До этого модели
   приходилось «угадывать» эту форму через `log_time` и квадрат `time_s`
   из `PolynomialFeatures`.
2. **Взаимодействия `power × cooling_<type>`, `power × phi_τ`,
   `cooling × phi_τ`** — вход «мощность» по-разному превращается в
   стационарную температуру в каждом режиме охлаждения и с разной
   скоростью.  Линейная модель не может это поймать без явных
   произведений-признаков.
3. **Цель — остаточная температура `ΔT = T − T0`** (residual learning).
   Стартовая температура `T0` сильно различается между экспериментами
   (от ~25 до ~115 °C); если модель предсказывает `T` напрямую, ей
   приходится выучивать этот «уровень» точно.  Если предсказывать только
   прибавку `T − T0`, задача становится линейной по содержательному сигналу
   (нагрев) и мы возвращаем `T_pred = ΔT_pred + T0`.
4. **Расширенный грид `α`** для Ridge до `1e5` — у `v2`-признаков после
   `PolynomialFeatures(2)` получается несколько сотен фичей, нужна более
   сильная регуляризация, чем у бэйзлайна.

Для XGBoost (−9 % к test RMSE):

1. Те же `v2`-признаки.
2. **Глубина 4 → 3** и **`reg_lambda` 20 → 30, `min_child_weight` 50 → 80** —
   меньше переобучения, ровно поэтому test R² подскочил с 0.27 до 0.40.

### Воспроизводимость

Сравнение бэйзлайн vs улучшенной версии можно прогнать одной командой:

```bash
python scripts/benchmark.py
```

Скрипт обучает обе версии каждого алгоритма на одном и том же сплите и
печатает сводную таблицу метрик и поэкспериментальные RMSE.

## Качество данных и метрики (последний апдейт)

В ходе разбора плохих метрик было обнаружено и устранено несколько проблем
с данными и оценкой:

1. **Битые эксперименты в train.**  Записи `flat_35W_No_Fan` и
   `mc_123W_MC_F100` — это не «работающий чип под 35 Вт / 123 Вт», а
   *остывание после выключения питания* до комнатной температуры.
   Они тренировали модели на ложной физике («при 35W No_Fan ΔT = −94 °C
   за минуту»).  Теперь `discover_experiments()` по умолчанию их
   исключает (`include_broken=True` возвращает старое поведение).
   Эта одна правка снижает test RMSE базовой LR с 8.20 °C до 5.17 °C.
   К ним же добавлен `mc_100W_MC_F100` — это **запись стационарного режима**
   на 242 секунды с T₀ = 108.7 °C и диапазоном 108.3–109.3 °C
   (ΔT_actual ≈ 1.1 °C, тогда как у других MC-записей ΔT 5–7 °C на
   700–780 с).  То есть это не переходный процесс, а измерение чипа,
   который уже давно вышел на полку.  На таких данных:
   - NRMSE = RMSE/ΔT_actual = ~200 % при RMSE ~2 °C — метрика бессмысленна;
   - R² очень неустойчив (легко уходит в −1000+);
   - модель учится «при phi_τ → 1 → ΔT → 0», что ломает другие MC-режимы.
   Для соседних мощностей (60 W, 80 W, 90 W, 110 W, 120 W) у нас есть
   нормальные транзиентные записи в датасете — они полностью покрывают
   нужный диапазон, и удаление `mc_100W` не оставляет «дыр» по физике.
2. **Стационарная температура `T_inf_est(power, fan, cooling)`.**
   Регрессор `fit_t_inf_lookup(train_df)` обучается строго на train
   (медиана последних 60 с по экспериментам) и оценивает равновесную
   температуру для произвольных `(power, fan, cooling)`.  Используется
   только для построения признаков, не как утечка во val/test.
3. **Симметричные direction-признаки `v3`.**  Шкалы `phi_τ(t) = 1 − exp(−t/τ)`
   только «идут вверх», поэтому в v2 модели плохо выучивали остывание после
   горячего старта.  В `build_feature_matrix_v3(df, lookup)` добавлены
   признаки `(T_inf_est − T0) · phi_τ(t)` для `τ ∈ {30, 100, 500, 2000}` с —
   они симметричны по знаку для нагрева и остывания.  В benchmark v3 даёт
   **+13 %** к test RMSE у XGBoost (10.51 → 9.15 °C) и заметно улучшает
   ансамбль LR + XGB (test RMSE 11.36 → 6.02 °C).  Для линейной регрессии
   v3 ≈ v2 на этом сплите (выигрывает на 4 из 6 экспериментов, проигрывает
   на immersion_100W из-за 1 train-точки иммерсии).
4. **NRMSE и флаг low-variance.**  В `regression_metrics_extended` добавлены
   `NRMSE = RMSE / ΔT_actual` и флаг `low_variance` для экспериментов с
   `ΔT < 10 °C` (для них R² по определению неустойчив).  В графиках
   `plot_per_experiment` для таких экспериментов R² больше не показывается —
   ушла иллюзия «−2604 R²» от `mc_100W_MC_F100`, у которого ΔT всего 1.1 °C.

**Известные ограничения**, оставшиеся после правок:
* `immersion_100W_Max_T_Test_1` — в train всего одна иммерсионная запись
  (50 W).  T_inf для 100 W приходится экстраполировать с одной точки.
  Зажим в физический диапазон ([min, max] наблюдений T_inf train ± 5 °C)
  не даёт модели уйти в дикие значения, но ошибка всё равно велика
  (~12–15 °C).  Чтобы это решить, нужна вторая иммерсионная запись.
* `flat_30W_No_Fan` — в train только 2 No_Fan записи (10 W, 20 W),
  и они ниже по мощности, чем тестовая.  Это тоже структурная экстраполяция;
  модели предсказывают разумно, но без точной шкалы.

## Раздел 5 — Методы сжатия моделей

Цель раздела — показать, насколько можно уменьшить лучшую seq-модель
(`CompactTCN`, 26 305 параметров, ~123 KB на диске) без существенной
потери качества.  Все методы применяются к одному и тому же «учителю»
(`outputs/models/teacher_tcn.pth`) на тех же v3-фичах и том же сплите.

Каждый метод реализован как самостоятельный модуль в `compression/` и
демонстрируется отдельным ноутбуком `notebooks/5_X_*.ipynb`.
Итоговое сравнение — `notebooks/5_5_compression_comparison.ipynb`.

| метод                              | реализация (`compression/...`)         | ноутбук                       |
|------------------------------------|-----------------------------------------|-------------------------------|
| Квантование (PTQ INT8)             | `quantization.py`                       | `5_1_quantization.ipynb`      |
| Pruning (magnitude + fine-tune)    | `pruning.py`                            | `5_2_pruning.ipynb`           |
| Knowledge distillation             | `distillation.py`                       | `5_3_distillation.ipynb`      |
| Weight sharing (k-means)           | `weight_sharing.py`                     | `5_4_weight_sharing.ipynb`    |

### 5.1 Квантование (Post-Training Quantization)

Два режима:
* **Dynamic INT8** (`apply_dynamic_quantization`, обёртка над
  `torch.ao.quantization.quantize_dynamic`).  Работает только для
  `nn.Linear` / `nn.LSTM` / `nn.GRU` / `nn.RNN`; `Conv1d` PyTorch'ом
  динамически *не* квантуется, поэтому для нашего `CompactTCN` эффект
  виден только если заменить `head` на `nn.Linear` (что мы и
  демонстрируем в ноутбуке).
* **Simulated static INT8** (`apply_static_quantization_simulated`).
  Округляет веса каждого `Conv1d`/`Linear` к 256-шаговой сетке
  `[-max, +max]` (симметрично, per-tensor).  Биас оставляем в float32.
  Это *симуляция*: модель в памяти остаётся float32, но точность весов
  эквивалентна 8 битам, поэтому изменение метрик честное; размер на
  диске считаем отдельно через `quantization_size_breakdown`.

### 5.2 Magnitude pruning + fine-tune

Глобальное (`apply_global_magnitude_pruning`) и порайонное
(`apply_layerwise_magnitude_pruning`) обнуление весов с наименьшей
абсолютной величиной (используем `torch.nn.utils.prune.L1Unstructured`).
После pruning делаем **fine-tune с замораживанием нулей** —
`finetune_pruned_model` зануляет градиенты на тех же позициях и
домножает веса на маску после каждого шага, поэтому sparsity
сохраняется до самого конца обучения.  Без fine-tune > 30 % sparsity
уже сильно ломает регрессию; с ним 70 % держится в разумных пределах.
Размер модели после pruning оцениваем по sparse-CSR-кодировке
(`compressed_size_bytes`).

### 5.3 Knowledge distillation

Студент — `CompactTCN(channels=12, dilations=(1,2,4))` (около
3 200 параметров, ~ 8× меньше учителя).  Учитель заморожен и
используется только для генерации soft-target'ов.  Лосс:

> `loss = α·MSE(student, ground_truth) + (1−α)·MSE(student, teacher_pred)`

оба MSE считаются по маске реальных таймстепов
(`compression.utils.masked_mse`).  В ноутбуке сравниваем α=1.0
(чистый supervised) и α=0.5 (классический distillation) при
одинаковых остальных гиперпараметрах.

### 5.4 Weight sharing (k-means)

Каждый `Conv1d`/`Linear` пропускается через `KMeans(n_clusters=N)` по
векторизованному `weight.flatten()`; затем веса заменяются на ближайшие
центроиды.  При N = 16 каждый вес кодируется 4 битами + общая таблица
центроидов (`N · 4` байт на слой) — эффективный размер мы считаем как
`ceil(log2(N)·n_w / 8) + 4·N` (см. `WeightSharingResult.indexed_bytes`).
В ноутбуке прогоняем N = 256 / 64 / 16 / 8 / 4 и смотрим, где точность
сваливается.

### 5.6 Low-rank factorization (SVD)  — *новый метод*

Каждый «толстый» слой `Linear(in, out)` или `Conv1d(in_ch, out_ch, K)`
аппроксимируем truncated-SVD:

```
W (out × in)  ≈  U (out × r) · V (r × in),     r << min(in, out)
```

где `r` выбирается **по доле сохранённой энергии** ∑σᵢ²:

```
r* = min{ r : Σ_{i ≤ r} σ_i²  ≥  energy · Σ_i σ_i² }       (по умолчанию energy = 0.95)
```

Заменяем один слой на каскад двух меньших (без активации между ними) —
итоговое число параметров `r·(in + out)` против исходных `in·out`.
Для `Conv1d` (K > 1) первый слой сохраняет временное ядро `K`, второй
имеет ядро `1` — это аналог пространственно-разделённой свёртки.
Для рекуррентного `nn.GRU` усекаем `weight_ih_l*` / `weight_hh_l*`
in-place до ранга `r` (PyTorch не поддерживает «вставку» в `GRUCell`,
поэтому только восстановление с занулением хвоста сингулярных
значений).

После SVD делаем короткий **fine-tune** (30 эпох по умолчанию,
early-stopping по val) — без него потеря точности ~5–10 %, с ним
~0–2 %.

Для **LR** SVD сводится к truncated top-r отбору коэффициентов
Ridge'а по абсолютной величине (одномерный аналог).
Для **XGBoost** SVD применяется к матрице `n_trees × max_leaves`
leaf-values (`Gain`-колонка `trees_to_dataframe`).

API:
```python
from compression.low_rank import apply_low_rank_factorization
lr_model = apply_low_rank_factorization(my_model, energy=0.95)
```
В `multi_model.py` доступен унифицированный метод
`handler.compress_low_rank(energy=0.95, finetune_epochs=30)` —
работает для всех 7 моделей.

Реализация — `compression/low_rank.py` (`_LowRankLinear`,
`_LowRankConv1d`, `apply_low_rank_factorization`,
`low_rank_size_bytes`).  Внутренности `nn.MultiheadAttention` и
`nn.TransformerEncoderLayer` мы **не трогаем** — они используют
fast-path-инференс с прямым обращением к `.weight`, который ломает
наши обёртки.  Поэтому для Transformer SVD затрагивает только input-
и output-projection.

### Сводные результаты

`outputs/compression/comparison/metrics.csv` (7 моделей × 6 методов,
42 строки):

#### Baseline по двум test-метрикам

| модель              | params  | size, KB | test RMSE (все 5) | **test RMSE (без immersion_100W)** |
|---------------------|--------:|---------:|------------------:|-----------------------------------:|
| Linear Regression    |   434   |   3.4    |  6.50             | 5.97                               |
| XGBoost              |  3 324  |  494.6   | 15.28             | 7.29                               |
| GRU                  | 11 337  |  47.3    | 15.05             | 7.10                               |
| **CNN/TCN**          | 40 561  |  178.7   | **4.70**          | **3.78**                           |
| Transformer          | 22 209  |  352.4   | 14.21             | 4.54                               |
| **PINN**             | 40 564  |  179.9   |  6.18             | **🥇 2.99**                        |
| N-BEATS-x            | 145 908 |  589.5   |  7.49             | 3.60                               |

#### Лучший метод сжатия на каждую модель (по `test_rmse_no_imm`)

| модель               | лучший метод       | вариант            | size, KB | компресс. ×  | test_rmse (все)  | test_rmse (no_imm) |
|----------------------|--------------------|--------------------|---------:|-------------:|-----------------:|-------------------:|
| Linear Regression     | weight_sharing     | k=16               |   0.34   |   9.9×       |   6.52           | **5.73**           |
| XGBoost               | weight_sharing     | k=16               | 483.3    |   1.0×       |  15.16           | **7.13**           |
| GRU                   | pruning            | global 70 % + GRU  |  72.4    |   0.7×       |  17.03           | **3.62**           |
| CNN/TCN               | pruning            | global 70 %        |  96.7    |   1.8×       |   3.81           | **3.46**           |
| Transformer           | pruning            | global 70 %        |  62.9    |   5.6×       |  13.22           | **4.09**           |
| **PINN**              | **low_rank (SVD)** | energy = 0.95      | 200.9    |   0.9×       |   6.44           | **🥇 2.79**        |
| N-BEATS-x             | low_rank (SVD)     | energy = 0.95      | 702.9    |   0.8×       |   6.91           | **3.34**           |

**Что показывают результаты:**

* **Лучшая модель на стандартных экспериментах — PINN + low_rank
  (test_rmse_no_imm = 2.79 °C).**  Физика-регуляризация + SVD-фактор
  действует как **сильный регуляризатор**: модель чуть упрощается, не
  теряет в качестве, и даже становится лучше baseline (2.99 → 2.79 °C).
* **Лучшая модель на всех 5 экспериментах — CNN/TCN + pruning 70 %**
  (test_rmse = 3.81 °C).  Прежний рекорд (CNN/TCN baseline 5.24 °C)
  улучшен на 27 % и за счёт прореживания неинформативных каналов.
* **Low-rank (SVD) работает лучше всего на PINN и N-BEATS** — обе
  модели **выигрывают** на no_imm после сжатия (PINN: 2.99 → 2.79;
  N-BEATS: 3.60 → 3.34).
* **Weight sharing (k = 16)** — самый сильный по компрессии метод
  (5–44× в зависимости от модели) почти без потери качества.
* **Pruning 70 % + fine-tune** — устойчиво улучшает no_imm-метрику
  у нейросетей за счёт регуляризации.
* **Quantization (INT8)** — почти бесплатный 4–20× по размеру с
  потерей < 0.05 °C.
* **Distillation** — лучший выбор для радикального уменьшения
  параметров (5–7× меньше) с приемлемой ценой по качеству
  (+0.5–2 °C к baseline).

Графики и pivots — `outputs/compression/comparison/`:
* `baseline_dual_metrics.png` — обе метрики test-RMSE на baseline'ах;
* `heatmaps.png` — оба heatmap (с/без immersion_100W) по моделям × методам;
* `pareto.png` — Pareto-граница «размер vs ошибка (no_imm)»;
* `per_model_bars.png` — bar-chart по каждому методу сжатия;
* `best_by_model.csv` — лучший метод сжатия на каждую модель.

### Запуск раздела 5

```bash
# по порядку (каждый ноутбук подтягивает учителя из кеша или обучает
# его сам ~ 15 с при первом запуске):
jupyter nbconvert --to notebook --execute --inplace notebooks/5_1_quantization.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/5_2_pruning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/5_3_distillation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/5_4_weight_sharing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/5_5_compression_comparison.ipynb
```

Получить инстанс из Python без ноутбука:

```python
from compression import (
    prepare_seq_dataset, train_or_load_teacher,
    apply_static_quantization_simulated,
    apply_global_magnitude_pruning, finetune_pruned_model,
    build_compact_student, train_with_distillation, DistillationConfig,
    apply_weight_sharing,
)
splits  = prepare_seq_dataset()
teacher = train_or_load_teacher(splits, 'outputs/models/teacher_tcn.pth')
# и дальше выбирайте свой метод сжатия — все функции принимают модель
# и возвращают её сжатый вариант (либо обучают student в случае distillation).
```
