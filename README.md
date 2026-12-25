# ЛР1. Воспроизводимый проект: данные и пайплайн

Вариант 3 — Adult / Census Income (UCI): бинарная классификация, доход выше 50K (`income`).
Версия данных v1 — половина строк набора (16280 строк), версия v2 — весь набор `adult.data` (32561 строк).

## Структура

`src/` — пакет с кодом этапов, `tests/` — тесты, `notebooks/` — рабочий ноутбук `lr1_data_and_pipeline.ipynb`,
`data/` — данные под DVC, `models/` — модель, `reports/` — метрики и данные для графиков.
Параметры — в `params.yaml`, пайплайн — в `dvc.yaml`, окружение — в `pyproject.toml` и `uv.lock`.

## Развернуть окружение

```
pip install -q uv
uv export --frozen --no-hashes --no-emit-project -o requirements.lock.txt
pip install -q -r requirements.lock.txt
```

Локально вместо этого достаточно `uv sync --frozen`.

## Забрать данные

Хранилище DVC — локальный каталог `/content/dvc-storage/mlops-labs1` на машине Colab, путь записан в `.dvc/config`;
пока сеанс жив, работают `dvc push` и `dvc pull`. После закрытия сеанса каталог исчезает, поэтому в новом сеансе
данные восстанавливаются из исходного файла (выгрузка детерминирована, хеш файла совпадёт с записанным в `adult.csv.dvc`):

```
python -m src.ingest --fraction 1.0
dvc repro
```

Для версии `data-v1` вместо этого используйте `--fraction 0.5` после `git checkout data-v1`.

## Воспроизвести пайплайн

```
dvc repro
```

Повторный запуск ничего не пересчитывает. Граф пайплайна:

```
 +------------------------+
 | data/raw/adult.csv.dvc |
 +------------------------+
              *
              *
              *
         +---------+
         | prepare |
         +---------+
              *
              *
              *
        +-----------+
        | featurize |
        +-----------+
         **        **
       **            *
      *               **
+-------+               *
| train |             **
+-------+            *
         **        **
           **    **
             *  *
        +----------+
        | evaluate |
        +----------+

```

## Где смотреть метрики

Файл `reports/metrics.json` или команда `dvc metrics show`; точки ROC-кривой — `reports/plots/roc.csv`.

| Версия данных, модель, разбиение | Accuracy | F1 | ROC-AUC | Тест, строк |
|---|---|---|---|---|
| v1, GradientBoosting 300/3, случайное | 0.8682 | 0.6989 | 0.9255 | 3256 |
| v1, GradientBoosting 300/3, по возрасту | 0.8191 | 0.6975 | 0.8844 | 3256 |
| v1, RandomForest 300/14, случайное | 0.8606 | 0.6667 | 0.9154 | 3256 |
| v2, GradientBoosting 300/3, случайное | 0.8792 | 0.7261 | 0.9324 | 6508 |

Метрики v1 и v2 нельзя сравнивать напрямую: у них разные обучающие выборки и разные тестовые выборки.

## Смена версии данных

Версии отмечены тегами `data-v1` (половина набора) и `data-v2` (весь набор). Переход между ними:

```
git checkout data-v1 && dvc checkout
git checkout main && dvc checkout
```

После возврата к `data-v1` восстанавливаются прежние данные (16280 строк) и прежние метрики
(ROC-AUC = 0.9255), `dvc repro` ничего не пересчитывает.

## Дополнительные задания

Способ разбиения настраивается параметром `data.split` (`random` — случайное стратифицированное, `by_age` — в тест уходят
самые старшие 20% людей). На версии v1 ROC-AUC при случайном разбиении равен 0.9255, при разбиении
по возрасту — 0.8844 (разница -0.0411). При случайном разбиении обучение и тест имеют одно и то же
распределение, поэтому оценка соответствует работе на «обычных» данных. При разбиении по возрасту тест состоит из людей
старше тех, на ком училась модель: распределение признаков и доля класса >50K в нём другие, и метрика показывает,
как модель переносит сдвиг распределения — то, что произойдёт с потоком новых данных со смещённым возрастом.

Вторая модель включается параметром `train.model: random_forest` без правки кода; на v1 её ROC-AUC равен 0.9154
против 0.9255 у базовой `gradient_boosting`.

Воспроизводимость: два принудительных пересчёта всего пайплайна дали одинаковые метрики с допуском 1e-9.

## Проверки качества

Ruff и pre-commit (`ruff-check`, `ruff-format`, `check-added-large-files`, `check-yaml`, `detect-private-key`):
`pre-commit run --all-files`. Тесты: `pytest -q`.

## ЛР3. Тесты, валидация данных и непрерывная интеграция

Набор данных: Adult / Census Income (UCI), бинарная классификация дохода выше 50K (`income`).
Вместо внешнего хранилища DagsHub используется GitHub Actions с прямой воспроизводимой загрузкой исходного файла по URL из `params.yaml` и локальным MLflow (`sqlite:///mlflow.db`).

### Что проверяется и зачем

- **Валидация входных данных (`src/schema.py`)**: схема Pandera (`RAW_SCHEMA`, `lazy=True`) проверяет типы, диапазоны (`age`, `education_num`, `hours_per_week`, неотрицательные `fnlwgt`, `capital_gain`, `capital_loss`), допустимые категории и отсутствие пропусков в начале этапа `prepare` до обучения модели.
- **Пакетное предсказание (`src/predict.py`)**: загрузка модели из `models/model.joblib` или реестра MLflow (`@champion`) и построение признаков функцией `build` из `src/data.py`, совпадающей с пайплайном обучения.
- **HTTP-интерфейс (`src/api.py`)**: сервис на FastAPI с эндпоинтами `GET /health` и `POST /predict`, валидацией входных записей через Pydantic и тестированием через `TestClient` без запуска сервера.
- **Непрерывная интеграция (`.github/workflows/ci.yml`)**: окружение разворачивается строго из `uv.lock` (`uv sync --locked`), выполняются `ruff check`, `ruff format --check`, `pytest`, затем в задании `pipeline` — загрузка данных, `dvc repro`, `dvc status`, вывод метрик в Step Summary и комментарий к pull request.

### Состав тестов (20 тестов в 4 группах)

- `tests/test_api.py::test_health`
- `tests/test_api.py::test_predict_returns_class_and_probability`
- `tests/test_api.py::test_invalid_age_is_rejected`
- `tests/test_api.py::test_invalid_sex_is_rejected`
- `tests/test_data.py::test_dropped_columns_are_removed_and_target_is_last`
- `tests/test_data.py::test_question_marks_are_replaced_with_unknown`
- `tests/test_data.py::test_numeric_features_are_cast_to_float`
- `tests/test_data.py::test_stratified_split_preserves_balance_and_reproducibility`
- `tests/test_pipeline.py::test_clean_binarizes_target_and_fills_unknown`
- `tests/test_pipeline.py::test_random_split_is_stratified_and_reproducible`
- `tests/test_pipeline.py::test_age_split_puts_older_people_in_test`
- `tests/test_pipeline.py::test_encode_aligns_columns_and_keeps_target_last`
- `tests/test_predict.py::test_columns_match_model_order`
- `tests/test_predict.py::test_missing_feature_becomes_empty_column`
- `tests/test_predict.py::test_question_mark_in_batch_is_cleaned`
- `tests/test_schema.py::test_valid_frame_passes`
- `tests/test_schema.py::test_age_out_of_range_is_rejected`
- `tests/test_schema.py::test_hours_out_of_range_is_rejected`
- `tests/test_schema.py::test_invalid_target_is_rejected`
- `tests/test_schema.py::test_lazy_validation_collects_all_errors`

### Метрики воспроизведённого пайплайна

```json
{
  "roc_auc": 0.9297,
  "accuracy": 0.8741,
  "precision": 0.7762,
  "recall": 0.6703,
  "f1": 0.7194,
  "n_test": 6513
}
```

### Опыт с намеренно сломанным тестом

В ветке `feature/ci` проверка в `tests/test_schema.py::test_valid_frame_passes` была намеренно сломана (ожидалось 999 строк вместо 2). Локальный `pytest` и задание `Линтер и тесты` в GitHub Actions завершились с ошибкой, заблокировав выполнение задания `Пайплайн и метрики` и слияние pull request. После возврата корректной проверки оба задания CI завершились успешно.

### Ссылки и артефакты CI

- Запуски GitHub Actions: https://github.com/Arseny-Terekhin/mlops-labs1/actions
- Pull Request ветки `feature/ci`: https://github.com/Arseny-Terekhin/mlops-labs1/pulls
- Снимок экрана PR с зелёным CI и комментарием о метриках: добавьте файл `reports/pr_ci_metrics.png` после открытия PR в браузере.

### Дополнительные задания

1. **Защита ветки `main`**: подготовлена конфигурация Rulesets (`.github/ruleset-main.json`) для импорта в `Settings -> Branches -> Rulesets` (запрет прямого push, обязательный PR и зелёные статусы `Линтер и тесты` и `Пайплайн и метрики`).
2. **Очистка ноутбуков (`nbstripout`)**: хук `nbstripout` добавлен в `.pre-commit-config.yaml` вместе с проверками Ruff и YAML; проверено автоматическое удаление выводов ячеек.
3. **Кеширование окружения в CI**: в `astral-sh/setup-uv@v5` включён параметр `enable-cache: true` с ключом по `uv.lock`. Время выполнения задания `checks` при первом (холодном) запуске и повторном запуске с кешем сравнивается на вкладке Actions после двух коммитов в PR.
