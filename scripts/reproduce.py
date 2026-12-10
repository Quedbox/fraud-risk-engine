"""Последовательный запуск экспериментов без смешивания OpenMP runtimes."""

import argparse
import os
import subprocess
import sys


def run(*arguments):
    subprocess.run([sys.executable, "-m", "fraud_risk.cli", *arguments], check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Полный воспроизводимый сценарий Fraud Risk Engine"
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--source", choices=["postgres", "csv"], default="postgres")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument(
        "--research", action="store_true", help="Добавить Optuna, ablation и дисбаланс"
    )
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    common = ["--mode", args.mode, "--source", args.source]
    run("prepare", *common)
    run("train", "--device", args.device, *common)
    if args.research:
        for model in ["logistic", "catboost", "xgboost", "lightgbm"]:
            run("train", "--model", model, "--imbalance", "weighted", *common)
        run("train", "--model", "catboost", "--imbalance", "undersample", *common)
        for loss in ["weighted_bce", "focal"]:
            run("train", "--model", "pytorch", "--loss", loss, "--device", args.device, *common)
        run("tune", "--model", "all", *common)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "fraud_risk.research",
                "features",
                "--mode",
                args.mode,
                "--source",
                args.source,
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "fraud_risk.research",
            "calibration",
            "--mode",
            args.mode,
            "--source",
            args.source,
        ],
        check=True,
    )
    run("finalize", *common)
    run("explain", *common)
    run("monitor", *common)
    run("eda", *common)
    run("report", *common)


if __name__ == "__main__":
    main()
