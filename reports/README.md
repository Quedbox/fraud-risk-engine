# Результаты исследования

Здесь собраны результаты анализа BAF Base, обучения моделей и проверки итогового скоринга.
Постановка задачи, стек и инструкции по запуску находятся в [основном README](../README.md).

| Что посмотреть | Материал |
| --- | --- |
| Итоговая модель, метрики и ограничения | [Карточка модели](model_card.md) |
| Качество исходных данных и обработка пропусков | [Аудит данных](data_quality_report.md), [паспорт датасета](dataset_manifest.json) |
| Новые признаки и ablation-эксперименты | [Feature engineering](feature_engineering.md), [аудит признаков](feature_audit.csv) |
| Сравнение моделей, включая PyTorch MLP | [Таблица экспериментов](model_comparison_full.csv), [история обучения MLP](torch_history_full.csv) |
| Проверка вероятностей после калибровки | [Калибровка](calibration_report.md) |
| Объяснение прогнозов и разбор ошибок | [SHAP-анализ](shap_report.md), [ошибки по сегментам](error_segments_full.csv) |
| Устойчивость во времени и различия между возрастными группами | [Walk-forward, drift и fairness](stability_report.md) |
| Пороги решений, нагрузка на проверку и сценарные издержки | [Бизнес-оценка](business_evaluation.md) |
| Аналитические запросы PostgreSQL | [Планы выполнения](sql_query_plans.md), [помесячная статистика](sql_monthly.csv), [сегменты](sql_segments.csv), [пропуски](sql_missing.csv) |

CSV и JSON с суффиксом `full` относятся к полному эксперименту. Его конфигурация сохранена
в [frozen_configuration_full.json](frozen_configuration_full.json), итоговые метрики —
в [final_metrics_full.json](final_metrics_full.json). История запусков, ablation и Optuna
сохранена рядом, графики — в [figures](figures/).

Пошаговый анализ с выполненным кодом и графиками доступен в ноутбуках:
[EDA](../notebooks/first_hand_analysis.ipynb) и
[сравнение моделей](../notebooks/model_comparison.ipynb).
