# Fraud Risk Engine

Учебный end-to-end проект по антифрод-скорингу банковских заявок на синтетическом Feedzai BAF Base.
Модель ранжирует заявки по риску мошенничества, а двухпороговая политика выделяет их для ручной проверки.
Основной акцент — классическое ML, корректная временная оценка и воспроизводимый путь от данных до API.

## Результат

На 96 843 заявках месяца 7 зафиксированная **catboost** получила **AP 0.1823** и
**ROC-AUC 0.8869**. Recall при пороге, выбранном для FPR 1% на validation, —
**21.15%**; фактический test FPR — **0.87%**.
Подробные метрики: [final_metrics_full.json](reports/final_metrics_full.json).
Это результат исследовательского проекта, без коммерческого внедрения.

Baseline-сравнение на одной **selection-части месяца 6**, полный train 0–5:

| model | AP | ROC-AUC | Oracle Recall@1% FPR | Обучение, с |
| --- | --- | --- | --- | --- |
| xgboost | 0.1375 | 0.8845 | 0.2190 | 6.3849 |
| catboost | 0.1354 | 0.8772 | 0.2034 | 78.6311 |
| lightgbm | 0.1332 | 0.8823 | 0.1897 | 7.4978 |
| logistic | 0.1298 | 0.8723 | 0.2034 | 2.7230 |
| pytorch | 0.1276 | 0.8715 | 0.1931 | 43.9732 |
| dummy | 0.0134 | 0.5000 | 0.0000 | 0.1196 |

Здесь Recall@FPR — исследовательский максимум на selection, а не результат фиксированного
эксплуатационного порога. Test-порог не пересчитывался. Время — единичный локальный замер;
оно зависит от модели, early stopping и нагрузки CPU.

![Сравнение baseline](reports/figures/model_comparison.png)

[Все эксперименты](reports/model_comparison_full.csv) включают балансировку, ablation и тюнинг.
[Исходный EDA](notebooks/first_hand_analysis.ipynb) сохранён и доработан;
[результаты моделирования](notebooks/model_comparison.ipynb) читаются без переобучения.

## Данные и протокол

[Feedzai BAF Base](https://github.com/feedzai/bank-account-fraud) — синтетический набор
из 1 000 000 заявок и 32 столбцов, 11 029 меток fraud (1,1029%).
CSV хранится локально в `data/raw/Base.csv` и не включён в Git.
[Паспорт файла](reports/dataset_manifest.json) содержит SHA-256; [отчёт качества](reports/data_quality_report.md)
фиксирует дубликаты, пропуски и константные поля.

- Train — месяцы 0–5, 794 989 заявок.
- Validation — месяц 6: 40% selection, 20% calibration-fit, 20% calibration-select, 20% policy.
- Test — месяц 7. После фиксации модели, калибратора и политики он используется для итоговой оценки.
- Дополнительные walk-forward окна: 0–2 → 3, 0–3 → 4, 0–4 → 5.

Внутри месяца нет точных дат, поэтому части validation получены стратифицированно с seed 42.
Исходный EDA уже включал последний месяц: test **не полностью слепой**. Доработанный EDA строит гипотезы по 0–5.

В conservative-набор не входят `days_since_request`, `session_length_in_minutes`,
`keep_alive_session`, `credit_risk_score`, `proposed_credit_limit`, `intended_balcon_amount`:
их доступность для первичного решения требует отдельного подтверждения.
`device_fraud_count` исключён как константа; `month` нужен для разбиения, а не обучения.
Исторические агрегаты допустимы только при расчёте по событиям, известным до заявки.
[Аудит каждого признака](reports/feature_audit.csv) отделяет риск утечки от неопределённости.

`-1` заменяется на NaN только по документированным правилам; отрицательный `credit_risk_score`
сохраняется. У `intended_balcon_amount` все отрицательные значения означают пропуск.
Скорости `velocity` уже имеют единицы заявок в час. Доход задан децилями, поэтому взаимодействие
с лимитом не называется debt-to-income.

## Модели и исследования

Dummy даёт постоянную вероятность train-класса. Logistic Regression использует median imputation,
StandardScaler и OneHotEncoder с обработкой неизвестных категорий. CatBoost работает с категориями
нативно; XGBoost и LightGBM используют общий train-only preprocessing.

PyTorch MLP соединяет числовые признаки с embeddings категорий, затем использует слои 128 → 64 → 1,
BatchNorm, ReLU и Dropout. Вручную реализованы Dataset/DataLoader, AdamW, scheduler,
early stopping и сохранение лучшего checkpoint. Сравнены BCE, weighted BCE и Focal Loss.
Sigmoid применяется после logits при инференсе; BCEWithLogitsLoss получает logits.

Взвешивание не дало универсального выигрыша: у LightGBM selection AP упала с 0,1332 до 0,0659.
У CatBoost undersampling повысил AP с 0,1354 до 0,1413; после него Platt-калибровка
снизила Log Loss на calibration-select с 0,1101 до 0,0548.
Weighted BCE улучшила MLP до AP 0,1359 против 0,1276 у обычной BCE.
Эти сравнения относятся к validation; результаты test приведены отдельно выше.

- [Feature engineering и ablation](reports/feature_engineering.md).
- [Калибровка: исходные вероятности, Platt и isotonic](reports/calibration_report.md).
- [SHAP, важности и анализ ошибок](reports/shap_report.md).
- [Walk-forward, drift и возрастные группы](reports/stability_report.md).
- [Политики, ёмкость проверки и sensitivity analysis](reports/business_evaluation.md).
- [Карточка модели](reports/model_card.md).

Все исследовательские материалы собраны в [каталоге отчётов](reports/README.md).

Optuna ограничен восемью trials и 600 секундами на семейство модели; фактическое число trials
видно в CSV. Гиперпараметры и признаки подбираются по selection AP. Неудачные эксперименты сохранены.
Небольшие дельты метрик не выдаются за доказанное статистическое улучшение.

## Архитектура

```mermaid
flowchart TD
    CSV[BAF Base CSV] -->|COPY и стабильные ID| DB[(PostgreSQL fraud_data)]
    DB --> Check[Проверка схемы и temporal split]
    Check --> Train[Train 0–5: feature engineering и fit preprocessing]
    Train --> Models[Baseline / Optuna / PyTorch]
    Models --> Select[Selection: выбор conservative-модели]
    Select --> Cal[Calibration-fit и calibration-select]
    Cal --> Policy[Policy: фиксируем пороги]
    Policy --> Test[Однократная итоговая оценка month 7]
    Test --> Registry[MLflow Registry: champion]
    Models --> Tracking[MLflow Tracking + PostgreSQL mlflow]
    Registry --> API[FastAPI: сохранённый inference pipeline]
    Input[Новая заявка без fraud_bool] --> API
    API --> Decisions[ALLOW / MANUAL_REVIEW / HIGH_RISK]
    Decisions --> Pred[(PostgreSQL predictions)]
```

Один PostgreSQL обслуживает отдельные базы `fraud_data` и `mlflow`.
Метки вынесены в `fraud_labels`: новая заявка может быть не размечена.
Импорт одной версии повторяем без дубликатов; ID зависит от SHA-256 файла и номера строки.
[SQL-аналитика](sql/analytics) использует JOIN, CTE, окна, условные агрегации и views.
[Три реальных плана запросов](reports/sql_query_plans.md) сохранены без выдуманных ускорений.

MLflow — источник истории; CSV в `reports` являются экспортами. Autolog отключён:
один ручной run на эксперимент, nested runs для trials. Только финальный полный пайплайн
регистрируется как `fraud-risk-engine@champion`. Он содержит модель, порядок признаков,
preprocessing, калибратор и decision policy. Quick имеет отдельные experiment, файлы и Registry-имя.

## Установка и запуск

Нужны Python 3.11, uv и локальный `Base.csv` из официального набора.

```bash
uv sync --locked
cp -n .env.example .env
# Укажите свой POSTGRES_PASSWORD и тот же пароль в DATABASE_URL.
docker compose up -d postgres mlflow
uv run python -m fraud_risk.cli ingest
uv run python scripts/reproduce.py --mode quick
```

Полный воспроизводимый сценарий с исследованиями:

```bash
uv run python scripts/reproduce.py --mode full --research --device cpu
```

Для уже готового локального артефакта:

```bash
uv run uvicorn fraud_risk.api.main:app --env-file .env --host 127.0.0.1 --port 8000
```

Либо после регистрации полной модели: `docker compose up -d api`.
Swagger: `http://127.0.0.1:8000/docs`; MLflow: `http://127.0.0.1:5000`.
Docker не запускает обучение автоматически. Volumes сохраняют БД и MLflow artifacts.
По умолчанию порты доступны только на localhost.

Отдельные команды:

```bash
uv run python -m fraud_risk.cli train --model catboost --mode full
uv run python -m fraud_risk.cli train --model pytorch --mode full --loss weighted_bce
uv run python -m fraud_risk.cli tune --model lightgbm --mode full --trials 8 --timeout 600
uv run python -m fraud_risk.research features --mode full
uv run python -m fraud_risk.research calibration --mode full
uv run python -m fraud_risk.cli finalize --mode full
uv run python -m fraud_risk.cli explain --mode full
uv run python -m fraud_risk.cli monitor --mode full
uv run python -m fraud_risk.cli eda --mode full
uv run python -m fraud_risk.cli report --mode full
uv run python -m fraud_risk.cli predict --input examples/applications.json --output artifacts/predictions.csv
```

`--source csv` разрешён для исследовательских команд, PostgreSQL — основной источник по умолчанию.
Команда `finalize` защищена от повторной настройки существующей итоговой модели; `evaluate` показывает
сохранённую оценку. Чтобы сохранить историю повторного исследования, используйте отдельную копию каталога
артефактов и зафиксируйте новый эксперимент, не подбирая параметры по уже просмотренному test.

`train --model all` обучает модели последовательно в отдельных процессах: на macOS это также
устраняет конфликт OpenMP между бустингами и PyTorch. Linux/Docker по умолчанию получает CPU wheel
PyTorch; CUDA поддерживается при установке GPU-сборки. Доступен также `--device mps`
для Apple Silicon, а `auto` выбирает доступный CUDA/MPS с CPU fallback. Опубликованное
сравнение функций потерь выполнено на CPU; MPS-эксперимент сохранён отдельно.

## API

`GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch`, `POST /explain`.
Модель загружается один раз. Batch ограничен 500 заявками; `fraud_bool` запрещён во входе.
Если модель или обязательное хранилище недоступны, сервис возвращает 503.
Прогноз содержит ID, риск, решение, версию и timestamp. SHAP объясняет raw margin до калибровки.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' --data-binary @examples/application.json
```

При `PERSIST_PREDICTIONS=true` прогнозы записываются в PostgreSQL. Одинаковый ID нельзя незаметно
связать с другими признаками. HIGH_RISK — категория демонстрационного риска, не юридическое основание отказа.
Стоимость ошибок и эффективность ручной проверки — настраиваемые условные сценарии.

## Проверки и ограничения

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -m 'not integration'
# Отдельная тестовая БД, которую можно использовать для интеграционных fixtures:
TEST_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:55432/fraud_test \
TEST_MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run pytest -m integration
```

Настроен GitHub Actions; успешность удалённого CI ещё не заявляется.
Локально пройдены 32 unit-теста и 2 интеграционные проверки PostgreSQL/MLflow.
Docker Compose config проверен, образы и Compose-связка не запускались: Docker daemon был недоступен.
PostgreSQL, MLflow, Registry и API проверены локально на реальных сервисах.

Данные синтетические; причинные эффекты и реальная банковская экономия не измерялись.
Последний месяц ранее исследовался, as-of корректность исходных агрегатов не восстановить из CSV,
а fairness нельзя установить одной сегментной таблицей. Это локальная демонстрация без публичного
развёртывания, реальных клиентов и промышленной защиты данных.
