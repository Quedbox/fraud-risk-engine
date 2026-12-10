"""Небольшие отчёты из сохранённых экспериментов, без повторного подбора по test."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from fraud_risk.calibration import ProbabilityCalibrator
from fraud_risk.config import PROJECT_DIR, TARGET
from fraud_risk.inference import load_bundle, score_frame
from fraud_risk.split import split_data, split_validation

REPORTS = PROJECT_DIR / "reports"
FIGURES = REPORTS / "figures"


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None, digits: int = 4) -> str:
    frame = frame[columns] if columns else frame

    def render(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.{digits}f}"
        return str(value).replace("|", "/").replace("\n", " ")

    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(render(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def setup_figures():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.figsize": (9, 4),
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    )


def save_figure(name: str):
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.close()


def make_data_figures(data):
    setup_figures()
    train = data.loc[data["month"].lt(6)]
    monthly = train.groupby("month")[TARGET].agg(["size", "mean"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    monthly["size"].plot.bar(ax=axes[0], color="#456B8A", rot=0)
    axes[0].set(xlabel="Месяц train", ylabel="Количество заявок", title="Объём данных по месяцам")
    monthly["mean"].mul(100).plot(ax=axes[1], marker="o", color="#C6654A")
    axes[1].set(xlabel="Месяц train", ylabel="Fraud rate, %", title="Доля fraud в train 0–5")
    save_figure("eda_monthly_target")


def make_figures(data, mode="full"):
    global FIGURES
    FIGURES = REPORTS / "figures" if mode == "full" else REPORTS / "figures" / "quick"
    setup_figures()
    table = pd.read_csv(REPORTS / f"model_comparison_{mode}.csv")
    baseline = table.loc[table.category.eq("baseline")].drop_duplicates("model")
    _, validation, test = split_data(data)
    parts = split_validation(validation)
    selection = parts["selection"]
    final_path = PROJECT_DIR / "artifacts" / mode / "final_bundle.joblib"
    final = load_bundle(final_path) if final_path.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ordered = baseline.sort_values("ap")
    axes[0].barh(ordered.model, ordered.ap, color="#456B8A")
    axes[0].set(xlabel="Average Precision", title="Baseline: selection месяца 6")
    axes[1].barh(ordered.model, ordered.oracle_recall_fpr_01, color="#C6654A")
    axes[1].set(
        xlabel="Recall при FPR ≤ 1% (oracle)", title="Исследовательское сравнение ранжирования"
    )
    save_figure("model_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for row in baseline.itertuples():
        directory = PROJECT_DIR / "artifacts" / mode / row.run_id
        predictions = pd.read_csv(directory / "selection_predictions.csv")
        if len(predictions) != len(selection):
            raise ValueError("Сохранённые selection-прогнозы не соответствуют выборке")
        labels, scores = predictions["fraud_bool"], predictions["risk_score"]
        PrecisionRecallDisplay.from_predictions(labels, scores, name=row.model, ax=axes[0])
        RocCurveDisplay.from_predictions(labels, scores, name=row.model, ax=axes[1])
    axes[0].set(title="PR-кривые: selection месяца 6", xlabel="Recall", ylabel="Precision")
    axes[1].set(title="ROC-кривые: selection месяца 6", xlabel="FPR", ylabel="TPR")
    save_figure("ranking_curves")
    torch_records = []
    for row in table.loc[
        table.model.eq("pytorch") & table.category.isin(["baseline", "torch_loss"])
    ].itertuples():
        directory = PROJECT_DIR / "artifacts" / mode / row.run_id
        history = pd.read_csv(directory / "training_history.csv")
        configuration = json.loads((directory / "configuration.json").read_text())
        loss = configuration["params"].get("loss", "bce")
        history["loss_name"] = loss
        torch_records.append(history)
    if torch_records:
        histories = pd.concat(torch_records)
        histories.to_csv(REPORTS / f"torch_history_{mode}.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        normal = histories.loc[histories.loss_name.eq("bce")]
        axes[0].plot(normal.epoch, normal.train_loss, label="train")
        axes[0].plot(normal.epoch, normal.validation_loss, label="selection")
        axes[0].set(title="BCE: loss по эпохам", xlabel="Эпоха", ylabel="BCE loss")
        for loss, history in histories.groupby("loss_name"):
            axes[1].plot(history.epoch, history.ap, label=loss)
        axes[1].set(
            title="AP: сравнение функций потерь", xlabel="Эпоха", ylabel="Average Precision"
        )
        axes[2].plot(normal.epoch, normal.roc_auc, label="ROC-AUC")
        axes[2].set(title="BCE: ROC-AUC и learning rate", xlabel="Эпоха", ylabel="ROC-AUC")
        right = axes[2].twinx()
        right.plot(normal.epoch, normal.learning_rate, color="#C6654A", linestyle="--", label="LR")
        right.set_ylabel("Learning rate")
        for axis in axes:
            axis.legend(fontsize=8)
        save_figure("torch_learning")
    if final is None:
        return
    scores = score_frame(final, test.drop(columns=TARGET))
    threshold = final["operating_thresholds"]["01"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay(
        confusion_matrix(test[TARGET], scores >= threshold), display_labels=["Legitimate", "Fraud"]
    ).plot(ax=axes[0], colorbar=False)
    axes[0].set(title="Test: фиксированный validation-порог")
    for label, color in [(0, "#456B8A"), (1, "#C6654A")]:
        axes[1].hist(
            scores[test[TARGET].eq(label)],
            bins=45,
            density=True,
            histtype="step",
            linewidth=1.5,
            label=str(label),
            color=color,
        )
    axes[1].set(
        xlabel="Калиброванный риск",
        ylabel="Плотность",
        yscale="log",
        title="Test: распределение риска по классам",
    )
    axes[1].legend(title="fraud_bool")
    save_figure("test_errors")
    calibration_data = parts["calibration_select"]
    raw_bundle = {**final, "calibrator": ProbabilityCalibrator("none")}
    raw = score_frame(raw_bundle, calibration_data.drop(columns=TARGET))
    calibrated = final["calibrator"].predict(raw)
    for label, probabilities in [("Исходная модель", raw), ("Выбранная калибровка", calibrated)]:
        fraction, predicted = calibration_curve(
            calibration_data[TARGET], probabilities, n_bins=10, strategy="quantile"
        )
        plt.plot(predicted, fraction, marker="o", label=label)
    limits = max(float(raw.max()), float(calibrated.max()), 0.1)
    plt.plot([0, limits], [0, limits], "--", color="gray", label="Идеальная калибровка")
    plt.xlabel("Средняя предсказанная вероятность в группе")
    plt.ylabel("Фактическая доля fraud в группе")
    plt.title("Calibration-select месяца 6: группы равной численности")
    plt.legend()
    save_figure("calibration")
    shap_path = REPORTS / f"shap_importance_{mode}.csv"
    if shap_path.exists():
        importance = pd.read_csv(shap_path)
        pivot = importance.pivot(index="feature", columns="split", values="mean_abs_shap")
        pivot = pivot.sort_values("selection").tail(15)
        pivot.plot.barh(figsize=(10, 6), color=["#456B8A", "#C6654A"])
        plt.xlabel("Средний абсолютный SHAP-вклад, raw model margin")
        plt.title("Важность признаков: по 500 заявок selection и test")
        save_figure("shap_importance")
    records = []
    order = np.argsort(-scores, kind="stable")
    for fraction in [0.001, 0.005, 0.01, 0.02, 0.05]:
        count = int(np.ceil(len(scores) * fraction))
        positives = test[TARGET].to_numpy()[order[:count]].sum()
        records.append(
            {
                "k_fraction": fraction,
                "k_count": count,
                "precision": positives / count,
                "recall": positives / test[TARGET].sum(),
            }
        )
    topk = pd.DataFrame(records)
    topk.to_csv(REPORTS / f"top_k_{mode}.csv", index=False)
    plt.plot(topk.k_fraction * 100, topk.precision, marker="o", label="Precision@K")
    plt.plot(topk.k_fraction * 100, topk.recall, marker="s", label="Recall@K")
    plt.xlabel("Доля заявок с наибольшим риском, %")
    plt.ylabel("Доля от 0 до 1")
    plt.title("Test месяца 7: качество верхней части ранжирования")
    plt.legend()
    save_figure("top_k")


def write_reports(data, mode="full"):
    table = pd.read_csv(REPORTS / f"model_comparison_{mode}.csv")
    result = json.loads((REPORTS / f"final_metrics_{mode}.json").read_text())
    quality = json.loads((REPORTS / "data_quality.json").read_text())
    test = result["test_metrics"]
    baseline = table.loc[table.category.eq("baseline")].sort_values("ap", ascending=False)
    feature = table.loc[table.category.str.startswith("features_")].copy()
    if not feature.empty:
        feature.to_csv(REPORTS / f"feature_experiments_{mode}.csv", index=False)
    calibration = pd.DataFrame(result["calibration_comparison"])
    business = pd.read_csv(REPORTS / f"business_scenarios_{mode}.csv")
    monthly = pd.read_csv(REPORTS / "monthly_fraud.csv")
    feature_table = markdown_table(
        feature,
        [
            "category",
            "feature_set",
            "ap",
            "oracle_recall_fpr_01",
            "brier",
            "training_time",
        ],
    )
    scenarios = [
        "allow_all",
        "single_0.5",
        "fixed_validation_fpr_1pct",
        "review_capacity",
        "cost_sensitive",
    ]
    business_table = markdown_table(
        business.loc[business.split.eq("test_month7") & business.scenario.isin(scenarios)],
        [
            "scenario",
            "review_rate",
            "high_risk_rate",
            "expected_fraud_detection",
            "cost_per_application",
            "review_capacity_exceeded",
        ],
    )
    feature_observations = "В quick-сценарии ablation не выполнялся."
    if not feature.empty:
        feature_ap = feature.set_index("category")["ap"]
        feature_observations = (
            f"Замена sentinel на NaN без индикаторов изменила AP "
            f"с {feature_ap['features_raw']:.4f} до {feature_ap['features_sentinel_nan']:.4f}. "
            f"С индикаторами AP составила {feature_ap['features_missing']:.4f}; "
            f"с velocity-группой — {feature_ap['features_velocity']:.4f}. "
            f"Полный conservative-набор дал {feature_ap['features_combined']:.4f}, "
            "поэтому полезность всех групп одновременно не подтвердилась. "
            "Финальный undersampled-кандидат с combined-признаками проверен отдельно; "
            "его выбор не означает, что каждая добавленная группа сама по себе полезна."
        )
    content = {
        "data_quality_report.md": f"""# Качество данных

Проверен локальный BAF Base: {quality["rows"]:,} заявок, {quality["columns"]} столбца,
{quality["fraud_count"]:,} положительных меток ({quality["fraud_rate"]:.4%}).
Полных дубликатов: {quality["duplicate_rows"]}.
Обычных пропусков NaN: {sum(quality["missing"].values())}.
Константные поля: {", ".join(quality["constant_features"])}.
Контрольная сумма и происхождение файла сохранены в [паспорте](dataset_manifest.json).

{markdown_table(monthly)}

Нулевое число NaN не означает полную заполненность. Правила: `-1` в истории адресов,
банковского счёта, длительности сессии и числа email с устройства; любые отрицательные значения
`intended_balcon_amount` — пропуски. `credit_risk_score` имеет {quality["negative_credit_scores"]:,}
отрицательных значений, из них {quality["minus_one_credit_scores"]} равны `-1`; их сохраняем.
Это соответствует
[datasheet Feedzai](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf).

Первоначальный EDA содержал месяцы 6–7. В доработанном ноутбуке гипотезы исследуются только
на 0–5; последнее наблюдение нельзя считать полностью слепым holdout. Точные статистики по
столбцам: [column_quality.csv](column_quality.csv).
Аудит доступности: [feature_audit.csv](feature_audit.csv).
Синтетические отрицательные скорости допустимы по описанию набора и не удаляются как ошибки.
""",
        "model_card.md": f"""# Карточка модели

Назначение — исследовательское ранжирование банковских заявок по риску fraud.
Это pet-проект на синтетических данных, без реального внедрения.

Модель: **{result["model"]}**, версия пайплайна `{result["model_version"]}`,
MLflow Registry version `{result.get("registry_version", "не зарегистрирована")}`, alias `champion`.
Исходный эксперимент `{result["source_run_id"]}`, финальный run `{result["final_run_id"]}`.

Train: месяцы 0–5; исходный обучающий период — 794 989 заявок.
После стратегии `{result.get("imbalance_strategy", "см. конфигурацию")}`
фактически использовано {result["selection_metrics"].get("effective_train_rows", 794989):,} заявок.
Месяц 6: 40% selection, 20% calibration-fit,
20% calibration-select, 20% policy. Разбиение стратифицированное с seed 42,
потому что точных дат внутри месяца нет. Финальная оценка: {result["test_rows"]:,} заявок месяца 7.
Выбор модели — по AP на selection среди conservative-наборов. Extended остаётся исследовательским.

Test AP **{test["ap"]:.4f}**, ROC-AUC **{test["roc_auc"]:.4f}**,
Brier **{test["brier"]:.6f}**, Log Loss **{test["log_loss"]:.5f}**.
Recall при заранее выбранном пороге для validation FPR 1%: **{test["fixed_recall_fpr_01"]:.2%}**;
фактический test FPR: **{test["actual_fpr_at_01"]:.2%}**. Это не oracle Recall@FPR на test.

Калибровка: `{result["calibration"]}`. Порог ручной проверки
`{result["policy"]["review_threshold"]:.6f}`, высокого риска
`{result["policy"]["high_risk_threshold"]:.6f}`. HIGH_RISK — демонстрационная категория риска;
проект не обосновывает автоматический отказ реальному человеку.

Ограничения: synthetic-to-real gap, предварительно исследованный test, нет точных времён
внутри месяца и связей между людьми. Для исторических агрегатов не восстановить as-of срез
из CSV; перед применением нужно подтвердить их доступность до решения. Возраст входит в
модель; различия ошибок по возрастным группам проверены отдельно, но это не сертификат fairness.
Оценки условной стоимости зависят от заданных допущений о потерях и ручной проверке.

Перед реальным применением нужны проверка источников и задержек меток, внешняя временная
валидация, оценка ошибок на реальных группах, контроль доступа, защита данных и мониторинг.
API предназначен для локальной демонстрации.
Артефакты joblib загружаются только из доверенного источника.
""",
        "feature_engineering.md": f"""# Проверка гипотез о признаках

Все эксперименты ниже выполнены на полном train 0–5 и одной selection-части месяца 6.
Настройки CatBoost одинаковы; меняются только группы признаков и обработка пропусков.
Отбор не использует месяц 7. У extended дополнительно проверены сессионное и финансовое
взаимодействия; отношение лимита к income не называется debt-to-income.

{feature_table}

{feature_observations}

Индикаторы проверяют информативность отсутствующей истории, адресная группа — суммарную
известную историю проживания, velocity — относительную краткосрочную активность, contact —
сочетания проверок телефонов и email. Дельты AP оцениваются на одной выборке; статистическая
значимость маленьких различий здесь не доказана. Улучшение в extended не отменяет требования
доступности признака до решения. Итоговая модель выбирается только среди conservative.
""",
        "calibration_report.md": f"""# Калибровка вероятностей

Калибраторы обучены на calibration-fit, способ выбран по минимальному Log Loss на отдельной
calibration-select. Пороги подбирались позже, на policy-части. Test не использовался для выбора.

{markdown_table(calibration)}

Для итоговой модели выбран `{result["calibration"]}`.
В [сравнении других моделей](calibration_candidates_{mode}.csv)
сохранены Logistic Regression, CatBoost и PyTorch. Class weights изменяют вероятностный масштаб,
поэтому рост recall или AP сам по себе не означает хорошую калибровку.
Isotonic может создавать одинаковые вероятности и чрезмерную уверенность на небольшом числе fraud.
Кривая ниже использует группы равной численности; редкие высокие риски внутри группы усредняются.

![Калибровка](figures/calibration.png)
""",
        "business_evaluation.md": f"""# Двухпороговая политика

Все политики и сценарии зафиксированы по policy-части месяца 6 до расчёта test-метрик.
Основной сценарий: пропущенный fraud стоит 100 условных единиц, ошибочная высокая оценка
легитимной заявки — 5, ручная проверка — 0.25, эффективность проверки — 80%, ёмкость — 5%.
Это допущения учебной симуляции, а не реальные деньги или измеренный эффект внедрения.

{business_table}

Трёхстороннее решение отделяет ALLOW, MANUAL_REVIEW и HIGH_RISK. Ожидаемое число пропусков
на ручной проверке учитывает её неполную эффективность. Ёмкость ограничивается на validation;
при сдвиге score на test она может нарушиться — столбец `review_capacity_exceeded` показывает это.
Простое правило «проверить верхние 5%» также чувствительно к совпадающим score.

[Полная sensitivity analysis](business_scenarios_{mode}.csv) меняет цену пропуска, доступную долю
проверок и эффективность аналитиков. Издержки между сценариями с разными ценами нельзя прямо
трактовать как выигрыш одной модели.
Сравниваются альтернативные допущения, а не фактическая экономия.
""",
    }
    shap_path = REPORTS / f"shap_importance_{mode}.csv"
    if shap_path.exists():
        shap = pd.read_csv(shap_path)
        top = shap.loc[shap.split.eq("selection")].nlargest(10, "mean_abs_shap")
        pivot = shap.pivot(index="feature", columns="split", values="mean_abs_shap")
        correlation = pivot.corr(method="spearman").loc["selection", "test"]
        content["shap_report.md"] = f"""# Интерпретация модели

Глобальный анализ рассчитан на фиксированной случайной выборке 500 заявок selection и 500 test.
После этой диагностики признаки по test не менялись. SHAP относится к raw margin исходной модели;
последующая калибровка может менять вероятность. Вклад не является причинным эффектом.

{markdown_table(top, ["feature", "mean_abs_shap"])}

[Локальные случаи TP/TN/FP/FN, около review-порога и с высоким риском](shap_local_cases_{mode}.csv)
содержат метку, калиброванный score, решение и основные raw-вклады. TP/TN/FP/FN определены
по фиксированному порогу validation FPR 1%; трёхсторонняя политика использует свои два порога.
В waterfall исходная ожидаемая величина и вклады складываются в raw margin, не в калиброванный риск.

![Beeswarm](figures/shap_beeswarm.png)

Цвет числовых полей в beeswarm отражает значение признака. Категории без естественного порядка
показаны нейтрально; их направление разобрано отдельно по среднему SHAP-вкладу.
[Таблица направлений](shap_direction_{mode}.csv) содержит размер каждой группы.

![Зависимости](figures/shap_dependence.png)

Waterfall: [TP](figures/shap_waterfall_TP.png), [TN](figures/shap_waterfall_TN.png),
[FP](figures/shap_waterfall_FP.png), [FN](figures/shap_waterfall_FN.png),
[около review](figures/shap_waterfall_near_review.png),
[высокий риск](figures/shap_waterfall_high_risk.png).
[Ошибки по ОС и месяцам](error_segments_{mode}.csv) позволяют сопоставить FP/FN с размером сегмента.
Месяц 6 содержит разные validation-роли,
поэтому такое сравнение является описательным.

На выборке selection наибольшие абсолютные вклады у
{", ".join(top.head(3).feature)}. Это описание работы модели на этих 500 заявках.

Spearman-корреляция рангов важностей selection/test: {correlation:.3f}.
Это проверка согласованности на двух небольших выборках, а не гарантия устойчивости.
Агрегаты FP/FN/TP/TN сохранены в [error_analysis_{mode}.csv](error_analysis_{mode}.csv).
Один высокий SHAP-вклад не делает заявку доказанно мошеннической.

![SHAP](figures/shap_importance.png)
"""
    drift_path = REPORTS / f"drift_{mode}.csv"
    if drift_path.exists():
        drift = pd.read_csv(drift_path)
        top = drift.loc[drift.month.eq(7) & drift.kind.eq("numeric")].nlargest(8, "psi")
        walk = pd.read_csv(REPORTS / f"walk_forward_{mode}.csv")
        fairness = pd.read_csv(REPORTS / f"fairness_age_{mode}.csv")
        walk_table = markdown_table(
            walk,
            [
                "train_months",
                "validation_month",
                "ap",
                "roc_auc",
                "oracle_recall_fpr_01",
            ],
        )
        fairness_table = markdown_table(
            fairness,
            [
                "segment",
                "rows",
                "positives",
                "fraud_rate",
                "precision",
                "recall",
                "fpr",
                "review_rate",
            ],
        )
        content["stability_report.md"] = f"""# Временная устойчивость и возрастные группы

Walk-forward проверка остаётся внутри месяцев 0–5. Модель и preprocessing заново обучаются
в каждом окне; часть будущего месяца используется для early stopping, поэтому это
оценка процесса подбора на временных окнах, не дополнительный слепой test.

{walk_table}

В [drift-таблице](drift_{mode}.csv) отдельно сохранены доли пропусков, новые категории
и их доля. [Распределение risk score](score_drift_{mode}.json) сравнивает месяц 6 и месяц 7.
[Помесячная оценка](monthly_performance_{mode}.csv) содержит fraud rate, FPR/recall
и нагрузку на ручную проверку. Эти показатели описывают разные стороны изменения данных;
сам по себе сдвиг признаков не доказывает concept drift.

Для числовых признаков PSI использует границы квантилей из прошлого периода и отдельную
группу пропусков; KS показывает максимальную разницу ECDF. Для категорий используется
Jensen–Shannon divergence. Нет универсального порога,
который доказывает потерю качества.

{markdown_table(top, ["feature", "psi", "ks_statistic"])}

Ошибки по возрасту на test при одном фиксированном validation-пороге:

{fairness_table}

В группе 50+ FPR равен {fairness.loc[fairness.segment.eq("50+"), "fpr"].iloc[0]:.2%},
в группе <50 — {fairness.loc[fairness.segment.eq("<50"), "fpr"].iloc[0]:.2%}.
Разница существенна для разбора ошибок, но по этой таблице нельзя установить её причину.
Группы отличаются распространённостью fraud и количеством заявок. Различие FPR/recall
требует проверки; проект не объявляется справедливым по одной таблице. Возраст округлён
до десятилетия; более детальный анализ из этих данных невозможен.
"""
    destination = REPORTS if mode == "full" else REPORTS / "quick"
    if mode == "quick":
        content = {
            "README.md": f"""# Проверка quick-сценария

Обучение на стратифицированной подвыборке 80 000 заявок из месяцев 0–5.
Это отдельный эксперимент MLflow и Registry-модель `fraud-risk-engine-quick`.
Результаты quick не входят в выбор итоговой full-модели.

Выбрана модель `{result["model"]}`, test AP {test["ap"]:.4f}.
Калибровка: `{result["calibration"]}`. Основное назначение запуска — проверка всего сценария.
Сравнение: [model_comparison_quick.csv](../model_comparison_quick.csv).
Метрики: [final_metrics_quick.json](../final_metrics_quick.json).

![Сравнение](../figures/quick/model_comparison.png)
"""
        }
    destination.mkdir(parents=True, exist_ok=True)
    for filename, text in content.items():
        (destination / filename).write_text(text.strip() + "\n", encoding="utf-8")
    return baseline, result
