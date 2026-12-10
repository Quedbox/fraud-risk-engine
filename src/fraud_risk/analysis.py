"""Исследовательские отчёты и один финальный test-run после фиксации конфигурации."""

import json
import logging
import os

import mlflow
import numpy as np
import pandas as pd

from fraud_risk.calibration import select_calibrator
from fraud_risk.config import PROJECT_DIR, RAW_FEATURES, TARGET, read_config
from fraud_risk.data import data_quality
from fraud_risk.decisioning import business_policy_candidates, policy_metrics
from fraud_risk.evaluate import evaluate_model, fixed_threshold_metrics, recall_by_thresholds
from fraud_risk.experiment import (
    configure_tracking,
    export_tracking,
    register_bundle,
    save_model,
    save_params,
)
from fraud_risk.features import add_features
from fraud_risk.inference import load_bundle, score_frame
from fraud_risk.split import split_data, split_validation, walk_forward_splits
from fraud_risk.train import export_model_comparison, fit_model, predict_scores, run_training

LOGGER = logging.getLogger(__name__)
REPORTS = PROJECT_DIR / "reports"


def prepare_reports(data: pd.DataFrame) -> dict:
    quality = data_quality(data)
    save_params(quality, REPORTS / "data_quality.json")
    data.groupby("month")[TARGET].agg(["size", "sum", "mean"]).rename(
        columns={"size": "applications", "sum": "fraud_count", "mean": "fraud_rate"}
    ).to_csv(REPORTS / "monthly_fraud.csv")
    audit = pd.DataFrame(
        {
            "dtype": data[list(RAW_FEATURES)].dtypes.astype(str),
            "missing": data[list(RAW_FEATURES)].isna().sum(),
            "unique": data[list(RAW_FEATURES)].nunique(),
            "minus_one": data[list(RAW_FEATURES)].eq(-1).sum(),
        }
    )
    audit.to_csv(REPORTS / "column_quality.csv", index_label="feature")
    return quality


def feature_experiments(data: pd.DataFrame, mode: str = "full", dataset_id: str = "BAF_Base"):
    # Одинаковые настройки и выборки: меняется только сформулированная гипотеза.
    configurations = [
        ("raw", (), "raw", "conservative"),
        ("sentinel_nan", (), "nan", "conservative"),
        ("missing", ("missing",), "nan", "conservative"),
        ("address", ("missing", "address"), "nan", "conservative"),
        ("velocity", ("missing", "velocity"), "nan", "conservative"),
        ("contact", ("missing", "contact"), "nan", "conservative"),
        ("combined", ("missing", "address", "velocity", "contact"), "nan", "conservative"),
        ("extended", ("missing", "address", "velocity", "contact"), "nan", "extended"),
        ("session", ("missing", "address", "velocity", "contact", "session"), "nan", "extended"),
        (
            "financial",
            ("missing", "address", "velocity", "contact", "financial"),
            "nan",
            "extended",
        ),
    ]
    for label, groups, sentinel, feature_set in configurations:
        run_training(
            data,
            ["catboost"],
            mode=mode,
            groups=groups,
            sentinel_strategy=sentinel,
            feature_set=feature_set,
            category=f"features_{label}",
            dataset_id=dataset_id,
        )


def calibrate_candidates(data, mode="full") -> pd.DataFrame:
    table = pd.read_csv(REPORTS / f"model_comparison_{mode}.csv")
    _, validation, _ = split_data(data)
    parts = split_validation(validation)
    records = []
    candidates = table.loc[
        (table.category.eq("baseline")) & table.model.isin(["logistic", "catboost", "pytorch"])
    ]
    for row in candidates.itertuples():
        bundle = load_bundle(PROJECT_DIR / "artifacts" / mode / row.run_id / "bundle.joblib")
        fit_scores = score_frame(bundle, parts["calibration_fit"].drop(columns=TARGET))
        select_scores = score_frame(bundle, parts["calibration_select"].drop(columns=TARGET))
        _, results = select_calibrator(
            fit_scores,
            parts["calibration_fit"][TARGET],
            select_scores,
            parts["calibration_select"][TARGET],
        )
        records.extend(
            {
                "model": row.model,
                "run_id": row.run_id,
                "mode": mode,
                "split": "calibration_select_month6",
                **record,
            }
            for record in results
        )
    result = pd.DataFrame(records)
    result.to_csv(REPORTS / f"calibration_candidates_{mode}.csv", index=False)
    return result


def finalize_model(data, mode="full", run_id=None, register=True):
    destination = PROJECT_DIR / "artifacts" / mode / "final_bundle.joblib"
    if destination.exists():
        results_path = REPORTS / f"final_metrics_{mode}.json"
        if results_path.exists():
            saved_results = json.loads(results_path.read_text(encoding="utf-8"))
            if register and "registry_version" not in saved_results:
                # Восстанавливаем только регистрацию, не пересчитывая итоговый test.
                configure_tracking(mode=mode)
                saved_bundle = load_bundle(destination)
                with mlflow.start_run(run_id=saved_results["final_run_id"]):
                    registry_name = read_config()["registered_model"]
                    if mode == "quick":
                        registry_name += "-quick"
                    saved_results["registry_version"] = register_bundle(destination, registry_name)
                    if os.getenv("DATABASE_URL"):
                        from fraud_risk.database import make_engine, record_model_version

                        record_model_version(
                            make_engine(),
                            saved_bundle["model_version"],
                            saved_bundle["model_name"],
                            saved_results["final_run_id"],
                        )
                    save_params(saved_results, results_path)
                    mlflow.log_artifact(str(results_path))
                return saved_bundle, saved_results
        raise ValueError(
            "Финальная модель уже зафиксирована; повторная настройка по test запрещена"
        )
    configure_tracking(mode=mode)
    table = export_model_comparison(mode)
    eligible = table.loc[table.feature_set.eq("conservative") & table.model.ne("dummy")]
    if run_id is None:
        selected = eligible.iloc[0]
        run_id = selected.run_id
    elif run_id not in set(eligible.run_id):
        raise ValueError("Финальный run должен быть из conservative-экспериментов того же режима")
    bundle = load_bundle(PROJECT_DIR / "artifacts" / mode / run_id / "bundle.joblib")
    train, validation, test = split_data(data)
    effective_rows = bundle["configuration"]["train_rows"]
    if bundle["configuration"]["imbalance"] == "undersample":
        positives = int(train[TARGET].sum())
        effective_rows = positives + min(positives * 10, len(train) - positives)
    bundle["configuration"]["effective_train_rows"] = effective_rows
    bundle["metrics"]["effective_train_rows"] = effective_rows
    parts = split_validation(validation)
    fit_part, select_part, policy_part = (
        parts[key] for key in ["calibration_fit", "calibration_select", "policy"]
    )
    calibrator, comparison = select_calibrator(
        score_frame(bundle, fit_part.drop(columns=TARGET)),
        fit_part[TARGET],
        score_frame(bundle, select_part.drop(columns=TARGET)),
        select_part[TARGET],
    )
    bundle["calibrator"] = calibrator
    policy_scores = score_frame(bundle, policy_part.drop(columns=TARGET))
    business_policies = business_policy_candidates(
        policy_part[TARGET], policy_scores, read_config("decision_policy")
    )
    policy = business_policies["cost_sensitive"]
    operating_points = {
        key: recall_by_thresholds(policy_part[TARGET], policy_scores, fpr)["threshold"]
        for key, fpr in [("001", 0.001), ("01", 0.01), ("05", 0.05)]
    }
    bundle["policy"] = policy
    bundle["operating_thresholds"] = operating_points
    bundle["shap_background"] = add_features(
        train.sample(min(200, len(train)), random_state=42),
        tuple(bundle["groups"]),
        bundle["feature_set"],
        bundle["sentinel_strategy"],
    )[bundle["feature_columns"]]
    with mlflow.start_run(
        run_name="final/frozen-pipeline",
        tags={"category": "final", "mode": mode, "source_run_id": run_id},
    ) as run:
        bundle["model_version"] = f"{mode}-{run.info.run_id[:12]}"
        bundle["final_run_id"] = run.info.run_id
        save_params(
            {
                "source_run_id": run_id,
                "final_run_id": run.info.run_id,
                "calibration": calibrator.method,
                "policy": policy.to_dict(),
                "operating_thresholds": operating_points,
                "configuration": bundle["configuration"],
                "business_policies": {
                    key: value.to_dict() for key, value in business_policies.items()
                },
                "note": "Зафиксировано до вычисления итоговых test-метрик",
            },
            REPORTS / f"frozen_configuration_{mode}.json",
        )
        # После этой точки не выбираем признаки, модель, калибратор или пороги по test.
        test_scores = score_frame(bundle, test.drop(columns=TARGET))
        test_metrics = evaluate_model(
            test[TARGET], test_scores, operating_points["01"], include_oracle=False
        )
        for key, threshold in operating_points.items():
            point = fixed_threshold_metrics(test[TARGET], test_scores, threshold)
            test_metrics[f"fixed_recall_fpr_{key}"] = point["recall"]
            test_metrics[f"actual_fpr_at_{key}"] = point["fpr"]
        business_records = []
        for scenario, candidate in business_policies.items():
            for split, labels, scores in [
                ("policy_month6_in_sample", policy_part[TARGET], policy_scores),
                ("test_month7", test[TARGET], test_scores),
            ]:
                business_records.append(
                    {
                        "scenario": scenario,
                        "split": split,
                        **candidate.to_dict(),
                        **policy_metrics(labels, scores, candidate),
                    }
                )
        pd.DataFrame(business_records).to_csv(
            REPORTS / f"business_scenarios_{mode}.csv", index=False
        )
        results = {
            "model": bundle["model_name"],
            "model_version": bundle["model_version"],
            "source_run_id": run_id,
            "final_run_id": run.info.run_id,
            "mode": mode,
            "dataset_id": bundle["dataset_id"],
            "feature_set": bundle["feature_set"],
            "imbalance_strategy": bundle["configuration"]["imbalance"],
            "calibration": calibrator.method,
            "calibration_comparison": comparison,
            "test_month": 7,
            "test_rows": len(test),
            "test_metrics": test_metrics,
            "test_policy_metrics": policy_metrics(test[TARGET], test_scores, policy),
            "selection_metrics": bundle["metrics"],
            "validation_policy_metrics_in_sample": policy_metrics(
                policy_part[TARGET], policy_scores, policy
            ),
            "policy": policy.to_dict(),
            "operating_thresholds": operating_points,
            "test_caveat": (
                "Месяц 7 уже затрагивался в исходном EDA; это не полностью слепой holdout."
            ),
        }
        bundle["metrics"] = test_metrics
        save_model(bundle, destination)
        save_params(results, REPORTS / f"final_metrics_{mode}.json")
        mlflow.log_params(
            {
                "source_run_id": run_id,
                "model": bundle["model_name"],
                "calibration": calibrator.method,
                "dataset_id": bundle["dataset_id"],
            }
        )
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.log_dict(policy.to_dict(), "decision_policy.json")
        mlflow.log_artifact(str(REPORTS / f"frozen_configuration_{mode}.json"))
        if register:
            registry_version = register_bundle(
                destination,
                read_config()["registered_model"] + ("-quick" if mode == "quick" else ""),
            )
            results["registry_version"] = registry_version
            if os.getenv("DATABASE_URL"):
                from fraud_risk.database import make_engine, record_model_version

                record_model_version(
                    make_engine(), bundle["model_version"], bundle["model_name"], run.info.run_id
                )
            save_params(results, REPORTS / f"final_metrics_{mode}.json")
        mlflow.log_artifact(str(REPORTS / f"final_metrics_{mode}.json"))
    export_tracking(REPORTS / f"experiment_history_{mode}.csv", mode)
    return bundle, results


def stability_analysis(data, bundle, mode="full", walk_forward=True):
    from fraud_risk.monitoring import (
        drift_table,
        population_stability_index,
        segment_metrics,
    )

    train, _, test = split_data(data)
    drift = []
    for month in [3, 4, 5, 6, 7]:
        LOGGER.info("Drift: сравнение распределений месяца %d", month)
        current = data.loc[data.month.eq(month)]
        reference = data.loc[data.month.lt(month)] if month < 6 else train
        reference_features = add_features(
            reference, tuple(bundle["groups"]), bundle["feature_set"], bundle["sentinel_strategy"]
        )
        current_features = add_features(
            current, tuple(bundle["groups"]), bundle["feature_set"], bundle["sentinel_strategy"]
        )
        table = drift_table(reference_features, current_features)
        table["month"] = month
        drift.append(table)
    pd.concat(drift).to_csv(REPORTS / f"drift_{mode}.csv", index=False)
    test_scores = score_frame(bundle, test.drop(columns=TARGET))
    threshold = bundle["operating_thresholds"]["01"]
    age_groups = np.where(test.customer_age >= 50, "50+", "<50")
    segment_metrics(test[TARGET], test_scores, age_groups, threshold, bundle["policy"]).to_csv(
        REPORTS / f"fairness_age_{mode}.csv", index=False
    )
    monthly = []
    period_scores = {}
    for month in [6, 7]:
        part = data.loc[data.month.eq(month)]
        scores = score_frame(bundle, part.drop(columns=TARGET))
        period_scores[month] = scores
        monthly.append(
            {
                "month": month,
                "split": "mixed_validation_roles" if month == 6 else "test",
                "fraud_rate": float(part[TARGET].mean()),
                **policy_metrics(part[TARGET], scores, bundle["policy"]),
                **evaluate_model(part[TARGET], scores, threshold, include_oracle=False),
            }
        )
    pd.DataFrame(monthly).to_csv(REPORTS / f"monthly_performance_{mode}.csv", index=False)
    save_params(
        {
            "reference_month": 6,
            "current_month": 7,
            "score_psi": population_stability_index(period_scores[6], period_scores[7]),
            "reference_mean": float(np.mean(period_scores[6])),
            "current_mean": float(np.mean(period_scores[7])),
            "note": "Месяц 6 содержит разные validation-роли; это диагностика распределения score",
        },
        REPORTS / f"score_drift_{mode}.json",
    )
    if walk_forward:
        records = []
        for fold_train, fold_val in walk_forward_splits(train):
            LOGGER.info("Walk-forward: validation month=%d", int(fold_val.month.iloc[0]))
            from fraud_risk.split import sample_train

            fold_train = sample_train(fold_train, read_config()[mode]["train_rows"])
            X_fold_train = add_features(
                fold_train,
                tuple(bundle["groups"]),
                bundle["feature_set"],
                bundle["sentinel_strategy"],
            )
            X_fold_val = add_features(
                fold_val,
                tuple(bundle["groups"]),
                bundle["feature_set"],
                bundle["sentinel_strategy"],
            )
            model, _ = fit_model(
                bundle["model_name"],
                X_fold_train,
                fold_train[TARGET],
                X_fold_val,
                fold_val[TARGET],
                iterations=bundle["configuration"]["iterations"],
                epochs=bundle["configuration"]["epochs"],
                imbalance=bundle["configuration"]["imbalance"],
                params=bundle["configuration"]["params"],
            )
            records.append(
                {
                    "train_months": str(sorted(fold_train.month.unique().tolist())),
                    "validation_month": int(fold_val.month.iloc[0]),
                    **evaluate_model(fold_val[TARGET], predict_scores(model, X_fold_val)),
                }
            )
        pd.DataFrame(records).to_csv(REPORTS / f"walk_forward_{mode}.csv", index=False)


def shap_analysis(data, bundle, mode="full"):
    from fraud_risk.explainability import shap_values

    _, validation, test = split_data(data)
    selection = split_validation(validation)["selection"]
    records = []
    for label, part in [("selection", selection), ("test", test)]:
        sample_size = 100 if bundle["model_name"] == "pytorch" else 500
        sample = part.sample(min(sample_size, len(part)), random_state=42)
        values, bases, names = shap_values(bundle, sample)
        importance = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        importance["split"] = label
        records.append(importance)
        np.savez_compressed(
            PROJECT_DIR / "artifacts" / mode / f"shap_{label}.npz",
            values=values,
            base_values=bases,
            feature_names=np.asarray(names),
        )
    pd.concat(records).to_csv(REPORTS / f"shap_importance_{mode}.csv", index=False)
    scores = score_frame(bundle, test.drop(columns=TARGET))
    threshold = bundle["operating_thresholds"]["01"]
    predicted = scores >= threshold
    error_frame = test.copy()
    error_frame["risk_score"] = scores
    error_frame["error_type"] = np.select(
        [
            predicted & test[TARGET].eq(0),
            ~predicted & test[TARGET].eq(1),
            predicted & test[TARGET].eq(1),
        ],
        ["FP", "FN", "TP"],
        default="TN",
    )
    summaries = error_frame.groupby("error_type").agg(
        applications=(TARGET, "size"),
        median_score=("risk_score", "median"),
        median_age=("customer_age", "median"),
        mean_similarity=("name_email_similarity", "mean"),
    )
    summaries.to_csv(REPORTS / f"error_analysis_{mode}.csv")
    examples = pd.concat([group.head(1) for _, group in error_frame.groupby("error_type")])
    examples.to_csv(PROJECT_DIR / "artifacts" / mode / "error_examples.csv", index=False)
    from fraud_risk.explainability import create_shap_diagnostics

    create_shap_diagnostics(bundle, selection, test, REPORTS, mode)
    monthly_errors = []
    for month, part in [(6, validation), (7, test)]:
        probabilities = score_frame(bundle, part.drop(columns=TARGET))
        predicted = probabilities >= threshold
        detail = pd.DataFrame(
            {
                "device_os": part["device_os"].to_numpy(),
                "fraud_bool": part[TARGET].to_numpy(),
                "fp": predicted & part[TARGET].eq(0).to_numpy(),
                "fn": ~predicted & part[TARGET].eq(1).to_numpy(),
                "risk_score": probabilities,
            }
        )
        segments = detail.groupby("device_os").agg(
            rows=("fraud_bool", "size"),
            positives=("fraud_bool", "sum"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
            mean_risk=("risk_score", "mean"),
        )
        segments["fpr"] = segments.fp / (segments.rows - segments.positives)
        segments["miss_rate"] = segments.fn / segments.positives.replace(0, np.nan)
        segments["month"] = month
        monthly_errors.append(segments.reset_index())
    pd.concat(monthly_errors).to_csv(REPORTS / f"error_segments_{mode}.csv", index=False)


def run_analysis_command(args, data):
    if args.command in {"prepare", "eda"}:
        LOGGER.info("Проверка данных: %s", prepare_reports(data))
        if args.command == "eda":
            from fraud_risk.reporting import make_data_figures, make_figures

            make_data_figures(data)
            if (REPORTS / f"model_comparison_{args.mode}.csv").exists():
                make_figures(data, args.mode)
        return
    if args.command == "report":
        from fraud_risk.reporting import write_reports

        write_reports(data, args.mode)
        return
    if args.command == "finalize":
        finalize_model(data, args.mode, args.run_id)
        return
    path = args.model_path or PROJECT_DIR / "artifacts" / args.mode / "final_bundle.joblib"
    bundle = load_bundle(path)
    if args.command == "explain":
        shap_analysis(data, bundle, args.mode)
    elif args.command == "monitor":
        stability_analysis(data, bundle, args.mode)
    elif args.command == "evaluate":
        path = REPORTS / f"final_metrics_{args.mode}.json"
        LOGGER.info("Зафиксированные результаты: %s", json.loads(path.read_text(encoding="utf-8")))
