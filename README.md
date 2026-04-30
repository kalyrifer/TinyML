# TinyML_3 — модели температуры базовой пластины

Прогнозирование температуры базовой пластины процессорного чипа по данным
инфракрасной камеры в зависимости от мощности нагрева, мощности вентилятора и
типа охлаждения (раздел **4.1 — классические модели**).

## Структура репозитория

```
TinyML_3/
├── dataset/                                       # сырые данные экспериментов
│   ├── Base_plate_temperature_from_IR_water_flat/        # плоский радиатор + вентилятор
│   ├── Base_plate_temperature_from_IR_water_microchannels/  # радиатор с микроканалами
│   ├── Immersion_cooler_50W_water_flat/                 # иммерсионное охлаждение, 50W
│   └── Immersion_cooler_100W_water_flat/                # иммерсионное охлаждение, 100W
├── models/
│   ├── data_loader.py                             # загрузка и сборка датасета
│   └── plotting.py                                # графики и метрики
├── notebooks/
│   ├── 4_1_linear_regression.ipynb                # 4.1 Линейная регрессия
│   └── 4_1_xgboost.ipynb                          # 4.1 XGBoost
├── outputs/                                       # графики (генерируются ноутбуками)
└── requirements.txt
```

> Эксперимент `Immersion_cooler_50W_HFE-7100_flat/` удалён, так как с этим
> хладагентом было всего одно измерение.

## Данные

Каждый CSV — запись инфракрасной камеры с колонками:

| колонка   | смысл                                       |
|-----------|---------------------------------------------|
| `frame`   | номер кадра                                 |
| `abstime` | абсолютное время записи                     |
| `reltime` | время от начала записи, секунды             |
| `*:max`   | **максимальная температура пластины, °C**   |

Имя файла кодирует условия эксперимента:

* `Max_T_50W_Fan_100.csv` → `flat`, мощность 50 Вт, вентилятор 100 %.
* `MaxT_60W_MC_F100.csv` → `microchannels`, 60 Вт, вентилятор 100 %.
* `100W_Max_T_Test_1.csv` → `immersion`, 100 Вт, без вентилятора.

`models/data_loader.py` парсит эти имена и собирает один DataFrame со
столбцами:

```
time_s | temperature_C | power_W | fan_pct | cooling_type | experiment
```

Признаки модели: `time_s, power_W, fan_pct` + one-hot для `cooling_type`.
Целевая переменная — `temperature_C`.

Для ускорения обучения временной ряд даунсэмплится с ~50 Гц до **1 Гц**.

## Train / Test сплит

Делим **по экспериментам**, а не по строкам — целые записи попадают либо в
train, либо в test. Список тестовых экспериментов задан в
`models.data_loader.DEFAULT_TEST_EXPERIMENTS`:

* `flat_30W_No_Fan`, `flat_50W_Fan_50`, `flat_80W_Fan_100`
* `mc_60W_MC_F100`, `mc_100W_MC_F100`
* `immersion_100W_Max_T_Test_1`

## Запуск

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/4_1_linear_regression.ipynb \
    --output 4_1_linear_regression.ipynb
jupyter nbconvert --to notebook --execute notebooks/4_1_xgboost.ipynb \
    --output 4_1_xgboost.ipynb
```

После запуска появятся PNG-графики:

* `outputs/linear_regression/<experiment>.png` — реальная и предсказанная
  температура для каждого тестового эксперимента,
  плюс `parity_overall.png`.
* `outputs/xgboost/<experiment>.png` — то же для XGBoost,
  плюс `parity_overall.png` и `feature_importance.png`.
