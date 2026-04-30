# TinyML_3 — модели температуры базовой пластины

Прогнозирование максимальной температуры базовой пластины SiC MOSFET по данным
инфракрасной камеры в зависимости от мощности нагрева, мощности вентилятора и
типа охлаждения. Раздел курсовой — **4.1 классические модели** (Linear
Regression, XGBoost).

## Структура репозитория

```
TinyML_3/
├── dataset/                                           # сырые данные экспериментов
│   ├── Base_plate_temperature_from_IR_water_flat/         # плоский радиатор + вентилятор
│   ├── Base_plate_temperature_from_IR_water_microchannels/  # радиатор с микроканалами
│   ├── Immersion_cooler_50W_water_flat/                   # иммерсионное охлаждение, 50 W
│   └── Immersion_cooler_100W_water_flat/                  # иммерсионное охлаждение, 100 W
├── models/
│   ├── data_loader.py                                 # загрузка, сплит, признаки
│   └── plotting.py                                    # графики и метрики
├── notebooks/
│   ├── 4_1_linear_regression.ipynb                    # 4.1 Линейная регрессия
│   └── 4_1_xgboost.ipynb                              # 4.1 XGBoost
├── outputs/
│   ├── linear_regression/{val,test}/                  # графики по каждому эксперименту
│   └── xgboost/{val,test}/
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

После удаления HFE-7100: **39 экспериментов, ~1.34 млн строк**.

### Признаки (`build_feature_matrix`)

| признак              | смысл                                                           |
|----------------------|-----------------------------------------------------------------|
| `time_s`             | Время с начала записи, секунды                                  |
| `power_W`            | Мощность нагрева, Ватт                                          |
| `fan_pct`            | Скважность вентилятора, %                                       |
| `t0_C`               | Начальная температура (среднее за первые 0.5 с записи), °C      |
| `log_time`           | `log1p(time_s)` — помогает поймать выход на «полку»             |
| `cooling_flat / microchannels / immersion` | One-hot тип охлаждения                                          |

`t0_C` — физически осмысленный «начальный вход»: реальный замер температуры
в момент включения камеры. Это **не утечка будущего** — эта величина известна
ровно тогда, когда мы хотим начать прогнозировать.

## Train / Val / Test сплит — по экспериментам

Делим **по экспериментам**, а не по строкам — целые записи попадают только
в одну выборку. Это честная оценка обобщения на новые режимы.

| выборка | экспериментов | строк    | для чего                              |
|---------|---------------|----------|---------------------------------------|
| train   | 29            | ~982 000 | обучение                              |
| val     | 4             | ~149 000 | early stopping (XGBoost) / выбор α (Ridge) |
| test    | 6             | ~206 000 | финальная оценка качества             |

Списки заданы в `models/data_loader.py`:

* **TEST**: `flat_30W_No_Fan`, `flat_50W_Fan_50`, `flat_80W_Fan_100`,
  `mc_60W_MC_F100`, `mc_100W_MC_F100`, `immersion_100W_Max_T_Test_1`.
* **VAL**: `flat_20W_Fan_50`, `flat_70W_Fan_100`, `mc_30W_MC_F100`,
  `mc_80W_MC_F100`. Immersion в val не включаем: всего две immersion-записи,
  100 W в test, 50 W оставляем в train, чтобы у модели была хотя бы одна
  immersion-запись для обучения.

## Модели (раздел 4.1)

### Linear Regression

`PolynomialFeatures(degree=2) → StandardScaler → Ridge`.

`alpha` у Ridge подбирается **на val** перебором сетки
`[0.01, 0.1, 1, 10, 100, 1000]`. Эмпирически для нашего набора фичей лучше
всего работает `alpha=1000` (val RMSE ≈ 3.7 °C, test RMSE ≈ 6.6 °C).

### XGBoost

`XGBRegressor` с регуляризацией:
`max_depth=4, learning_rate=0.03, reg_lambda=20, gamma=2, min_child_weight=50`.

`n_estimators=3000` — но **early stopping по val** обычно останавливает обучение
заметно раньше. Кривая обучения сохраняется в
`outputs/xgboost/learning_curve.png`.

## Запуск

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/4_1_linear_regression.ipynb \
    --output 4_1_linear_regression.ipynb
jupyter nbconvert --to notebook --execute notebooks/4_1_xgboost.ipynb \
    --output 4_1_xgboost.ipynb
```

После запуска появятся PNG-графики:

* `outputs/linear_regression/val/<experiment>.png` — для каждого VAL
  эксперимента, реальная и предсказанная кривые,
* `outputs/linear_regression/test/<experiment>.png` — то же для TEST,
* `outputs/linear_regression/parity_{val,test}.png` — сводный
  «predicted vs actual».
* То же для `outputs/xgboost/`, плюс `feature_importance.png` и
  `learning_curve.png`.

## Что показали запуски

| модель | val RMSE | val R² | test RMSE | test R² |
|---|---|---|---|---|
| Linear Regression (poly2 + Ridge α=1000) | 3.72 °C | 0.96 | **6.65 °C** | **0.77** |
| XGBoost (depth=4, lr=0.03, λ=20, γ=2)    | 3.18 °C | 0.97 | 11.92 °C   | 0.27    |

XGBoost ловит train почти идеально (R² ≈ 1.0) и побеждает на val, но **на
полностью невиданных test-режимах линейная регрессия с инженерными признаками
обобщает заметно лучше**. Это типичный результат для физических процессов
с малым количеством экспериментов: «правильно подобранные признаки» работают
лучше «гибкой модели», у которой слишком мало точек поддержки.
