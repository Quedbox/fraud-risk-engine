"""Небольшой воспроизводимый поиск Optuna с ограничением времени."""

import logging

import mlflow
import optuna
from sklearn.metrics import average_precision_score

from fraud_risk.config import PROJECT_DIR, TARGET, read_config
from fraud_risk.experiment import configure_tracking, git_metadata, save_params
from fraud_risk.features import add_features
from fraud_risk.split import sample_train, split_data, split_validation
from fraud_risk.train import fit_model, predict_scores, run_training

LOGGER = logging.getLogger(__name__)


def tune_model(
    data,
    name: str,
    mode: str = "full",
    trials: int | None = None,
    timeout: int = 600,
    dataset_id: str = "BAF_Base",
):
    if name not in {"catboost", "xgboost", "lightgbm"}:
        raise ValueError("Optuna поддерживает catboost, xgboost и lightgbm")
    config = read_config()
    configure_tracking(mode=mode)
    train, validation, _ = split_data(data)
    train = sample_train(train, config[mode]["train_rows"])
    selection = split_validation(validation)["selection"]
    X_train, X_val = add_features(train), add_features(selection)
    tags = {
        "mode": mode,
        "dataset_id": dataset_id,
        "feature_set": "conservative",
        "seed": "42",
        **{key: str(value) for key, value in git_metadata().items()},
    }
    tracking_params = {
        "model": name,
        "seed": 42,
        "dataset_id": dataset_id,
        "train_rows": len(train),
        "selection_rows": len(selection),
        "iterations_limit": config[mode]["iterations"],
    }
    with mlflow.start_run(run_name=f"tuning/{name}", tags={**tags, "category": "tuning"}) as parent:
        mlflow.log_params(tracking_params)

        def objective(trial):
            params = {"learning_rate": trial.suggest_float("learning_rate", 0.035, 0.12, log=True)}
            if name == "catboost":
                params.update(
                    {
                        "depth": trial.suggest_int("depth", 4, 7),
                        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
                    }
                )
            elif name == "xgboost":
                params.update(
                    {
                        "max_depth": trial.suggest_int("max_depth", 3, 6),
                        "min_child_weight": trial.suggest_int("min_child_weight", 5, 50),
                    }
                )
            else:
                params.update(
                    {
                        "num_leaves": trial.suggest_int("num_leaves", 15, 47),
                        "min_child_samples": trial.suggest_int("min_child_samples", 50, 200),
                    }
                )
            with mlflow.start_run(
                run_name=f"trial-{trial.number}",
                nested=True,
                tags={**tags, "category": "optuna_trial"},
            ):
                mlflow.log_params({**tracking_params, **params})
                model, _ = fit_model(
                    name,
                    X_train,
                    train[TARGET],
                    X_val,
                    selection[TARGET],
                    iterations=config[mode]["iterations"],
                    params=params,
                )
                ap = float(average_precision_score(selection[TARGET], predict_scores(model, X_val)))
                mlflow.log_metric("selection_ap", ap)
                trial.set_user_attr("mlflow_run_id", mlflow.active_run().info.run_id)
                return ap

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(objective, n_trials=trials or config[mode]["trials"], timeout=timeout)
        directory = PROJECT_DIR / "reports"
        study.trials_dataframe().to_csv(directory / f"optuna_{name}_{mode}.csv", index=False)
        save_params(
            {
                "params": study.best_params,
                "ap": study.best_value,
                "parent_run_id": parent.info.run_id,
                "timeout_seconds": timeout,
                "completed_trials": len(study.trials),
            },
            directory / f"optuna_best_{name}_{mode}.json",
        )
        mlflow.log_artifact(str(directory / f"optuna_{name}_{mode}.csv"))
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_selection_ap", study.best_value)
    return run_training(
        data, [name], mode=mode, category="tuned", params=study.best_params, dataset_id=dataset_id
    )
