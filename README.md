# TinyML_3 — прогноз температуры базовой плиты

Курсовая работа по применению ML и TinyML к данным IR-измерений температуры базовой плиты при иммерсионном охлаждении.

В этом коммите реализованы пункты **3.1 (Импорт, нормализация и разделение на наборы)** и **3.2 (Визуализация температурных временных рядов)** из плана работы.

## Структура

```
TinyML_3/
├── dataset/                 # сырые CSV (40 файлов, 5 экспериментальных групп) — не трогаем
├── data/
│   ├── processed/           # генерируется: parquet + summary + scaler.json (в .gitignore)
│   └── splits/              # генерируется: series/within-series split + example_windows
├── src/data/                # модули импорта, препроцессинга, разбиения, окон, стилей
├── scripts/
│   ├── 01_build_dataset.py  # запуск всего пайплайна 3.1
│   └── 02_visualize.py      # генерация всех рисунков 3.2 в reports/figures/
├── reports/figures/         # сохранённые PNG для курсовой
├── PLAN_3_1_3_2.md          # подробный план реализации этих двух пунктов
└── requirements.txt
```

## Установка и запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3.1 — собрать processed parquet, фит-параметры скейлера, сплиты
python scripts/01_build_dataset.py

# 3.2 — отрисовать все графики в reports/figures/
python scripts/02_visualize.py
```

## Что делает 3.1

1. Рекурсивно читает все CSV из `dataset/**/`, парсит метаданные из имён файлов (мощность, вентилятор, поверхность, хладагент).
2. Объединяет в длинный DataFrame, сохраняет сводку по сериям в `data/processed/series_summary.csv`.
3. Дедуплицирует и опционально ресемплирует на единую сетку 50 мс (20 Гц) через линейную интерполяцию.
4. Делит **серии целиком** на train/val/test (стратифицировано по `experiment_group × fan`, `seed=42`, доли 70/15/15). Дополнительно считает **within-series** разбиение по `reltime` для one-step предсказания.
5. Фитит **z-score** и **min-max** скейлеры **только на train** (предотвращение data leakage). Параметры сохраняются в `data/processed/scaler.json`.
6. Сохраняет нормализованный parquet (`temperature_norm`, `temperature_minmax` колонки добавлены).
7. Записывает пример скользящих окон (`input_len=128, horizon=1`) — задел на главу 4.

## Что делает 3.2

Пишет в `reports/figures/` 17 PNG-графиков:

| # | Файл | Описание |
|---|---|---|
| 01 | `01_overview_all_series.png` | Сетка 8×5: каждая серия отдельным subplot'ом |
| 02 | `02_overlay_<group>.png` (×5) | Все серии группы на одних осях, цвет по мощности |
| 03 | `03_steady_state_vs_power.png` | Стационарная T vs мощность, разделение по поверхности/вентилятору |
| 04 | `04_temperature_hist.png` | Гистограмма температуры по всем точкам |
| 05 | `05_temperature_box_by_group.png` | Boxplot температуры по экспериментальным группам |
| 06 | `06_representative_smoothing.png` | Сглаживание скользящими средними (1 с, 10 с) |
| 07 | `07_representative_diff.png` | Сырой ряд + первая разность |
| 08 | `08_representative_acf_pacf.png` | ACF и PACF до 200 лагов |
| 09 | `09_representative_psd.png` | Welch PSD, оценка частотного содержания |
| 10 | `10_coolant_comparison_50W.png` | Иммерсионное 50 Вт: вода vs HFE-7100 |
| 11 | `11_split_distribution.png` | Сколько серий каждой группы попало в train/val/test |
| 12 | `12_within_series_split_example.png` | Подсветка train/val/test внутри одной серии |
| 13 | `13_heatmap_power_fan.png` | Heatmap «мощность × вентилятор» → стационарная T |

Репрезентативная серия для шагов 06–09 и 12 — `Base_plate_temperature_from_IR_water_flat__Max_T_60W_Fan_100`.

## Что НЕ делается на этом этапе

- Никаких моделей (это глава 4).
- Квантования / TFLite (это глава 5).
- Сырые CSV в `dataset/` не модифицируются.

## Зависимости

```
numpy, pandas, pyarrow, matplotlib, scipy, statsmodels, scikit-learn
```
