"""Две отдельные серии исследований без разрастания основного CLI."""

import argparse
import logging

from dotenv import load_dotenv

from fraud_risk.analysis import calibrate_candidates, feature_experiments
from fraud_risk.cli import dataset_id, load_source
from fraud_risk.config import PROJECT_DIR


def main():
    load_dotenv(PROJECT_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=["features", "calibration"])
    parser.add_argument("--source", choices=["postgres", "csv"], default="postgres")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--data", default=PROJECT_DIR / "data/raw/Base.csv")
    args = parser.parse_args()
    data = load_source(args)
    if args.series == "features":
        feature_experiments(data, args.mode, dataset_id(data, args.data))
    else:
        calibrate_candidates(data, args.mode)


if __name__ == "__main__":
    main()
