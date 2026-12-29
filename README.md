# Kaggle Playground S6E12 — Predicting Employee Attrition

 Задача: по табличным данным о сотрудниках предсказать вероятность увольнения работника (`attrition`).

- **Данные:** `train.csv` — 699 689 строк, `test.csv` — 299 867 строк, 27 признаков (20 числовых, 1 булевый, 6 категориальных), пропусков нет.
- **Баланс классов:** `82.2% No` / `17.8% Yes`.
- **Метрика:** `ROC-AUC`.
- **Валидация:** единый `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` для всех моделей, без утечек данных (препроцессинг и `TargetEncoder` обучаются строго внутри фолдов). Внешние данные и публичные OOF не использовались.

## Итог

- **Baseline (`LogisticRegression`):** `0.83105` CV / `0.83267` Public LB
- **Финальный стекинг (11 моделей, 5 семейств):** `0.83673` CV / **`0.83804` Public LB** (`+0.00568` CV / `+0.00537` LB)

## Все эксперименты

| Модель / скрипт | Описание | OOF ROC-AUC | Public LB |
|---|---|---:|---:|
| `baseline.py` | LogisticRegression + `StandardScaler` + `OneHotEncoder` в `Pipeline` | `0.83105` | `0.83267` |
| `train_lgbm_fe.py` | LightGBM (`num_leaves=31`) + 5 арифметических фич | `0.83502` | `0.83643` |
| `lightgbm_train.py` | LightGBM (`num_leaves=15`, `min_child_samples=100`, `reg_lambda=5`, `lr=0.02`) | `0.83562` | — |
| `catboost_train.py` | CatBoost (`depth=6`, `eval_metric=AUC`) | — | `0.83693` |
| `blend.py` | Простой бленд `CatBoost + LightGBM` | — | `0.83705` |
| `train_catboost_d4.py` | CatBoost (`depth=4`, `l2_leaf_reg=10`, `Logloss`) | `0.83595` | — |
| `train_xgb.py` | XGBoost (`max_depth=4`, `min_child_weight=50`, `reg_lambda=5`) | `0.83607` | — |
| `train_xgb_d3.py` | XGBoost (`max_depth=3`, `min_child_weight=100`, `reg_lambda=10`) | `0.83620` | — |
| `train_xgb_d2.py` | XGBoost (`max_depth=2`, `min_child_weight=100`, `reg_lambda=10`) | `0.83620` | — |
| `train_mlp.py` | PyTorch MLP (`256-128-64-1`, `BatchNorm1d`, `Dropout(0.2)`, `AdamW`) + TE | `0.83401` | — |
| `train_lr_stair.py` | LogisticRegression + `OneHot` по `floor(x)` + `is_int` + `TargetEncoder` | `0.83582` | — |
| `train_lgbm_te.py` | LightGBM (`num_leaves=15`) + `TargetEncoder` + дробная часть/`is_int` | `0.83600` | — |
| `train_lgbm_l3.py` | LightGBM (`num_leaves=3`) + `TargetEncoder` + `floor`/дробная часть/`is_int` | `0.83617` | — |
| `train_xgv_de.py` | XGBoost (`max_depth=3`) + `TargetEncoder` на всех 27 признаках | `0.83638` | — |
| `submission_catboost_te.py` | CatBoost (`depth=4`) + `TargetEncoder` + дробная часть/`is_int` | `0.83641` | — |
| `train_xgb_te_v2.py` | XGBoost (`max_depth=2`) + `TargetEncoder` + `floor`/дробная часть + freq | **`0.83647`** | — |
| `ensemble.py` | Взвешенный бленд XGB + CatBoost | `0.83658` | `0.83781` |
| `ensemble.py` (+ MLP) | Взвешенный бленд XGB + CatBoost + 8% PyTorch MLP | `0.83660` | `0.83783` |
| `stacking.py` | Logit-стекинг (`LogisticRegression`, 8 моделей) | `0.83669` | `0.83802` |
| **`stacking_v2.py`** | **Logit-стекинг (`LogisticRegression(C=0.05)`, 11 моделей)** | **`0.83673`** | **`0.83804`** |

*(Отдельный ранний запуск LightGBM с дефолтными `num_leaves=31` на сырых признаках дал `0.83661` Public LB).*

## Веса финального стекинга (`stacking_v2.py`)

```text
cb_te     : +0.266   (CatBoost: суммарно +0.358)
xgb_te_v2 : +0.177   (XGBoost:  суммарно +0.360)
xgb_te    : +0.115
lgbm_l3   : +0.104   (LightGBM: суммарно +0.111)
lr_stair  : +0.094   (LogisticRegression)
cb_d4     : +0.092
mlp       : +0.082   (PyTorch MLP)
xgb_d3    : +0.040
xgb_d4    : +0.021
xgb_d2    : +0.007
lgbm_te   : +0.007
```

Все 5 семейств моделей получили заметные положительные веса.

## Что реально сработало, а что нет

- **Простые деревья и регуляризация.** Сигнал в датасете оказался гладким и почти аддитивным: переход с `num_leaves=31` на `15` и `3` в LightGBM, а также `max_depth=2..3` в XGBoost и `depth=4` в CatBoost стабильно улучшал CV.
- **Out-of-fold `TargetEncoder` на всех признаках.** Помог всем моделям сразу: `XGBoost d3` вырос с `0.83620` до `0.83638`, `CatBoost d4` — с `0.83595` до `0.83641`, `LightGBM` — с `0.83562` до `0.83600`.
- **«Ступенчатые» признаки (`floor`, дробная часть, `is_int`).** В синтетике есть резкие скачки таргета на целых числах. Добавление `floor` как категории и `TargetEncoder` подняло обычную `LogisticRegression` с `0.83105` до `0.83582` (`+0.00477`).
- **Разнообразие моделей в стекинге.** `PyTorch MLP` соло (`0.83401`) сильно уступал бустингам, но в logit-стекинге получил `+0.082` веса и поднял и CV, и LB.
- **Что не сработало:** простые арифметические фичи (`burnout * overtime`, `burnout - support`, `promo_gap_ratio` и т.п.) на 700k строках только ускоряли переобучение (`0.83661 → 0.83643` LB) и были отброшены.

## Стек

Python 3.11, `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `torch` (CPU).

## Как запустить

1. Скачать `train.csv`, `test.csv`, `sample_submission.csv` со страницы соревнования [Predicting Employee Attrition (S6E12)](https://www.kaggle.com/competitions/playground-series-s6e12) в корень репозитория (файлы `*.csv` и `*.npy` добавлены в `.gitignore`).
2. Обучить нужные модели (`train_*.py`, `submission_catboost_te.py`) — каждая сохранит `oof_*.npy` и `test_*.npy`.
3. Собрать финальный сабмит: `python stacking_v2.py`.
