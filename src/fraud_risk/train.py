"""Обучение моделей и сохранение реальных экспериментов в MLflow."""

import ast
import logging
import time

import mlflow
import pandas as pd
from catboost import CatBoostClassifier

from fraud_risk.calibration import ProbabilityCalibrator
from fraud_risk.config import PROJECT_DIR, RANDOM_STATE, TARGET, read_config
from fraud_risk.decisioning import DecisionPolicy
from fraud_risk.evaluate import evaluate_model
from fraud_risk.experiment import (
    configure_tracking,
    export_tracking,
    get_model_params,
    git_metadata,
    save_model,
    save_params,
)
from fraud_risk.features import add_features
from fraud_risk.models.classical import make_model, prepare_catboost
from fraud_risk.split import sample_train, split_data, split_validation

LOGGER = logging.getLogger(__name__)


def predict_scores(model, X):
    if isinstance(model, CatBoostClassifier):
        X = prepare_catboost(X)
    return model.predict_proba(X)[:, 1]


def fit_model(
    name,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    iterations=600,
    epochs=30,
    imbalance="none",
    params=None,
    checkpoint=None,
):
    if imbalance == "undersample":
        labels = pd.Series(y_train, index=X_train.index)
        positive = labels[labels.eq(1)].index
        negative = (
            labels[labels.eq(0)]
            .sample(
                n=min(int(len(positive) * 10), int(labels.eq(0).sum())), random_state=RANDOM_STATE
            )
            .index
        )
        selected = positive.append(negative)
        X_train, y_train = X_train.loc[selected], labels.loc[selected]
    if name == "pytorch":
        from fraud_risk.models.torch_training import train_torch

        return train_torch(
            X_train, y_train, X_val, y_val, epochs=epochs, params=params, checkpoint=checkpoint
        )
    model = make_model(
        name,
        X_train,
        iterations,
        imbalance,
        positive_weight=float((y_train == 0).sum() / y_train.sum()),
        params=params,
        threads=read_config()["threads"],
    )
    if name == "catboost":
        model.fit(
            prepare_catboost(X_train),
            y_train,
            eval_set=(prepare_catboost(X_val), y_val),
            early_stopping_rounds=read_config("models")["catboost"]["early_stopping_rounds"],
            use_best_model=True,
        )
    elif name in {"xgboost", "lightgbm"}:
        preprocessor = model.named_steps["preprocessing"]
        training = preprocessor.fit_transform(X_train)
        validation = preprocessor.transform(X_val)
        kwargs = {"eval_set": [(validation, y_val)]}
        if name == "lightgbm":
            from lightgbm import early_stopping, log_evaluation

            kwargs.update(
                {
                    "eval_metric": "average_precision",
                    "callbacks": [early_stopping(60, verbose=False), log_evaluation(0)],
                }
            )
        else:
            kwargs["verbose"] = False
        model.named_steps["classifier"].fit(training, y_train, **kwargs)
    else:
        model.fit(X_train, y_train)
    return model, pd.DataFrame()


def train_and_eval_model(model, X_train, y_train, X_val, y_val, fit_kwargs=None):
    model.fit(X_train, y_train, **(fit_kwargs or {}))
    return model, evaluate_model(y_val, predict_scores(model, X_val))


def run_training(
    data: pd.DataFrame,
    model_names: list[str],
    *,
    mode: str = "full",
    feature_set: str = "conservative",
    groups: tuple[str, ...] = ("missing", "address", "velocity", "contact"),
    sentinel_strategy: str = "nan",
    imbalance: str = "none",
    category: str = "baseline",
    params: dict | None = None,
    epochs: int | None = None,
    iterations: int | None = None,
    dataset_id: str = "BAF_Base",
    tracking_uri: str | None = None,
) -> list[dict]:
    config = read_config()
    configure_tracking(tracking_uri, mode)
    train, validation, _ = split_data(data)
    train = sample_train(train, config[mode]["train_rows"])
    selection = split_validation(validation)["selection"]
    X_train = add_features(train, groups, feature_set, sentinel_strategy)
    X_val = add_features(selection, groups, feature_set, sentinel_strategy)
    output = PROJECT_DIR / "artifacts" / mode
    records = []
    for name in model_names:
        run_name = f"{category}/{name}/{feature_set}/{imbalance}"
        LOGGER.info("Начало %s, train=%d, selection=%d", run_name, len(train), len(selection))
        with mlflow.start_run(
            run_name=run_name,
            tags={
                "category": category,
                "mode": mode,
                "feature_set": feature_set,
                "imbalance_strategy": imbalance,
                "dataset_id": dataset_id,
                "seed": str(RANDOM_STATE),
                **{k: str(v) for k, v in git_metadata().items()},
            },
        ) as run:
            directory = output / run.info.run_id
            directory.mkdir(parents=True, exist_ok=True)
            effective_train_rows = len(train)
            if imbalance == "undersample":
                positives = int(train[TARGET].sum())
                effective_train_rows = positives + min(positives * 10, len(train) - positives)
            run_config = {
                "model": name,
                "feature_set": feature_set,
                "groups": list(groups),
                "sentinel_strategy": sentinel_strategy,
                "imbalance": imbalance,
                "mode": mode,
                "train_rows": len(train),
                "effective_train_rows": effective_train_rows,
                "selection_rows": len(selection),
                "seed": RANDOM_STATE,
                "dataset_id": dataset_id,
                "iterations": iterations or config[mode]["iterations"],
                "epochs": epochs or config[mode]["epochs"],
                "params": params or {},
                "split": (
                    "train:0-5; selection:40% month6; calibration_fit:20%; "
                    "calibration_select:20%; policy:20%"
                ),
            }
            mlflow.log_params({key: str(value) for key, value in run_config.items()})
            started = time.perf_counter()
            model, history = fit_model(
                name,
                X_train,
                train[TARGET],
                X_val,
                selection[TARGET],
                iterations=run_config["iterations"],
                epochs=run_config["epochs"],
                imbalance=imbalance,
                params=params,
                checkpoint=directory / "best_checkpoint.pt",
            )
            training_time = time.perf_counter() - started
            run_config["training_device"] = getattr(model, "training_device", "cpu")
            mlflow.log_param("training_device", run_config["training_device"])
            if name == "pytorch":
                mlflow.log_params(
                    {f"torch.{key}": str(value) for key, value in get_model_params(model).items()}
                )
            started = time.perf_counter()
            scores = predict_scores(model, X_val)
            inference_time = time.perf_counter() - started
            pd.DataFrame(
                {
                    "row_id": selection.index.astype(str),
                    "fraud_bool": selection[TARGET].to_numpy(),
                    "risk_score": scores,
                }
            ).to_csv(directory / "selection_predictions.csv", index=False)
            metrics = evaluate_model(selection[TARGET], scores)
            metrics.update(
                {
                    "training_time": training_time,
                    "inference_time": inference_time,
                    "train_rows": len(train),
                    "effective_train_rows": effective_train_rows,
                    "evaluation_rows": len(selection),
                }
            )
            bundle = {
                "model": model,
                "model_name": name,
                "model_version": f"local-{run.info.run_id[:12]}",
                "run_id": run.info.run_id,
                "dataset_id": dataset_id,
                "mode": mode,
                "feature_set": feature_set,
                "groups": groups,
                "sentinel_strategy": sentinel_strategy,
                "feature_columns": list(X_train.columns),
                "calibrator": ProbabilityCalibrator("none"),
                "policy": DecisionPolicy(),
                "metrics": metrics,
                "configuration": run_config,
            }
            model_path = directory / "bundle.joblib"
            save_model(bundle, model_path)
            metrics["model_size_bytes"] = model_path.stat().st_size
            mlflow.log_metrics(metrics)
            save_params(run_config, directory / "configuration.json")
            save_params(get_model_params(model), directory / "hyperparameters.json")
            save_params(metrics, directory / "metrics.json")
            if not history.empty:
                history.to_csv(directory / "training_history.csv", index=False)
                for row in history.to_dict("records"):
                    step = int(row.pop("epoch"))
                    mlflow.log_metrics(
                        {f"epoch_{key}": value for key, value in row.items()}, step=step
                    )
            mlflow.log_artifacts(str(directory), artifact_path="training")
            record = {
                "run_id": run.info.run_id,
                "model": name,
                "category": category,
                "mode": mode,
                "feature_set": feature_set,
                "imbalance_strategy": imbalance,
                "dataset_id": dataset_id,
                "split": "selection_month6",
                **metrics,
            }
            records.append(record)
            LOGGER.info(
                "Завершён %s: AP=%.5f ROC-AUC=%.5f, обучение %.1f с",
                name,
                metrics["ap"],
                metrics["roc_auc"],
                training_time,
            )
    export_tracking(PROJECT_DIR / "reports" / f"experiment_history_{mode}.csv", mode)
    export_model_comparison(mode)
    return records


def export_model_comparison(mode: str = "full") -> pd.DataFrame:
    experiment = mlflow.get_experiment_by_name(f"Fraud Risk / {mode}")
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    records = []
    for _, run in runs.iterrows():
        if run.get("status") != "FINISHED" or pd.isna(run.get("metrics.ap")):
            continue
        if run.get("tags.category") == "final":
            continue
        record = {
            "run_id": run["run_id"],
            "model": run.get("params.model"),
            "category": run.get("tags.category"),
            "mode": mode,
            "feature_set": run.get("tags.feature_set"),
            "imbalance_strategy": run.get("tags.imbalance_strategy"),
            "dataset_id": run.get("tags.dataset_id"),
            "training_device": run.get("params.training_device", "cpu"),
            "groups": run.get("params.groups"),
            "sentinel_strategy": run.get("params.sentinel_strategy"),
            "hyperparameters": run.get("params.params"),
            "iterations_limit": run.get("params.iterations"),
            "epochs_limit": run.get("params.epochs"),
            "split": "selection_month6",
        }
        parameters = ast.literal_eval(str(run.get("params.params", "{}")))
        record["loss"] = (
            parameters.get("loss", "bce") if record["model"] == "pytorch" else "not_applicable"
        )
        record.update(
            {
                col.removeprefix("metrics."): value
                for col, value in run.items()
                if col.startswith("metrics.") and not col.startswith("metrics.epoch_")
            }
        )
        records.append(record)
    table = pd.DataFrame(records)
    if not table.empty:
        table = table.sort_values("ap", ascending=False)
    table.to_csv(PROJECT_DIR / "reports" / f"model_comparison_{mode}.csv", index=False)
    return table
