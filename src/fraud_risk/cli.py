"""Воспроизводимые команды: импорт, обучение, исследования и инференс."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from fraud_risk.config import PROJECT_DIR, read_config

LOGGER = logging.getLogger(__name__)


def load_source(args):
    from fraud_risk.data import load_data
    from fraud_risk.database import load_database, make_engine

    if args.source == "csv":
        return load_data(args.data)
    return load_database(make_engine())


def dataset_id(data, path):
    from fraud_risk.data import file_sha256

    if "application_id" in data and str(data.application_id.iloc[0]).count(":") == 1:
        return f"BAF_Base_{str(data.application_id.iloc[0]).split(':')[0]}"
    return f"BAF_Base_{file_sha256(path)}"


def build_parser() -> argparse.ArgumentParser:
    config = read_config()
    parser = argparse.ArgumentParser(description="Fraud Risk Engine — локальные ML-эксперименты")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in [
        "ingest",
        "prepare",
        "eda",
        "train",
        "tune",
        "finalize",
        "evaluate",
        "explain",
        "monitor",
        "report",
    ]:
        sub = commands.add_parser(name)
        sub.add_argument("--source", choices=["postgres", "csv"], default=config["source"])
        sub.add_argument("--data", type=Path, default=PROJECT_DIR / config["csv_path"])
        sub.add_argument("--mode", choices=["quick", "full"], default="full")
        if name in {"train", "tune"}:
            sub.add_argument(
                "--model",
                choices=["all", "dummy", "logistic", "catboost", "xgboost", "lightgbm", "pytorch"],
                default="all",
            )
            sub.add_argument(
                "--feature-set", choices=["conservative", "extended"], default=config["feature_set"]
            )
            sub.add_argument(
                "--imbalance", choices=["none", "weighted", "undersample"], default="none"
            )
            sub.add_argument("--epochs", type=int)
            sub.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
            sub.add_argument("--iterations", type=int)
            sub.add_argument("--trials", type=int)
            sub.add_argument("--timeout", type=int, default=600)
            sub.add_argument("--loss", choices=["bce", "weighted_bce", "focal"], default="bce")
        if name in {"finalize", "evaluate", "explain", "monitor"}:
            sub.add_argument("--model-path", type=Path)
        if name == "finalize":
            sub.add_argument("--run-id")
    predict = commands.add_parser("predict")
    predict.add_argument("--input", required=True, type=Path)
    predict.add_argument("--output", required=True, type=Path)
    predict.add_argument(
        "--model-path", type=Path, default=PROJECT_DIR / "artifacts/full/final_bundle.joblib"
    )
    commands.add_parser("export")
    return parser


def main(argv: list[str] | None = None) -> None:
    load_dotenv(PROJECT_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "ingest":
            from fraud_risk.database import ingest_csv, make_engine
            from fraud_risk.experiment import save_params

            result = ingest_csv(args.data, make_engine())
            save_params(result, PROJECT_DIR / "reports/dataset_manifest.json")
            LOGGER.info("Импорт: %s", result)
        elif args.command == "train":
            from fraud_risk.models.classical import MODEL_NAMES
            from fraud_risk.train import run_training

            if args.model == "all":
                # У бустингов и PyTorch на macOS могут конфликтовать версии OpenMP.
                # Отдельный процесс на модель также освобождает память после эксперимента.
                for name in MODEL_NAMES:
                    command = [
                        sys.executable,
                        "-m",
                        "fraud_risk.cli",
                        "train",
                        "--model",
                        name,
                        "--source",
                        args.source,
                        "--data",
                        str(args.data),
                        "--mode",
                        args.mode,
                        "--feature-set",
                        args.feature_set,
                        "--imbalance",
                        args.imbalance,
                    ]
                    if args.epochs is not None:
                        command.extend(["--epochs", str(args.epochs)])
                    if args.iterations is not None:
                        command.extend(["--iterations", str(args.iterations)])
                    if name == "pytorch":
                        command.extend(["--loss", args.loss, "--device", args.device])
                    subprocess.run(command, check=True)
                return
            data = load_source(args)
            models = [args.model]
            params = {"loss": args.loss, "device": args.device} if args.model == "pytorch" else None
            category = "baseline"
            if args.imbalance != "none":
                category = "imbalance"
            if args.model == "pytorch" and args.loss != "bce":
                category = "torch_loss"
            run_training(
                data,
                models,
                category=category,
                groups=tuple(read_config()["groups"]),
                mode=args.mode,
                feature_set=args.feature_set,
                imbalance=args.imbalance,
                params=params,
                epochs=args.epochs,
                iterations=args.iterations,
                dataset_id=dataset_id(data, args.data),
            )
        elif args.command == "tune":
            from fraud_risk.tuning import tune_model

            data = load_source(args)
            names = ["catboost", "xgboost", "lightgbm"] if args.model == "all" else [args.model]
            for name in names:
                tune_model(
                    data, name, args.mode, args.trials, args.timeout, dataset_id(data, args.data)
                )
        elif args.command == "predict":
            from fraud_risk.inference import load_bundle, predict_frame

            inputs = (
                pd.read_json(args.input)
                if args.input.suffix == ".json"
                else pd.read_csv(args.input)
            )
            result = predict_frame(load_bundle(args.model_path), inputs)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(args.output, index=False)
            LOGGER.info("Сохранены прогнозы для %d заявок", len(result))
        elif args.command == "export":
            from fraud_risk.experiment import configure_tracking, export_tracking
            from fraud_risk.train import export_model_comparison

            configure_tracking(mode="full")
            export_tracking(PROJECT_DIR / "reports/experiment_history_full.csv")
            export_model_comparison()
        else:
            from fraud_risk.analysis import run_analysis_command

            run_analysis_command(args, load_source(args))
    except (ValueError, FileNotFoundError, OSError, subprocess.CalledProcessError) as error:
        LOGGER.error("%s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
