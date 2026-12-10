import json

import mlflow
import numpy as np

from fraud_risk.experiment import configure_tracking, save_params


def test_parameter_serialization_has_no_invalid_json(tmp_path):
    path = tmp_path / "parameters.json"
    save_params({"missing": np.nan, "depth": np.int64(5), "features": np.array([1, 2])}, path)
    assert json.loads(path.read_text()) == {"missing": None, "depth": 5, "features": [1, 2]}


def test_one_manual_run_does_not_create_autolog_duplicates(tmp_path):
    configure_tracking(f"sqlite:///{tmp_path / 'tracking.db'}", mode="unit")
    experiment = mlflow.get_experiment_by_name("Fraud Risk / unit")
    before = mlflow.search_runs([experiment.experiment_id])
    with mlflow.start_run(run_name="single-experiment"):
        mlflow.log_param("seed", 42)
        mlflow.log_metric("ap", 0.25)
        mlflow.log_dict({"feature_set": "synthetic"}, "configuration.json")
    after = mlflow.search_runs([experiment.experiment_id])
    assert len(after) == len(before) + 1
    assert after.iloc[0]["status"] == "FINISHED"


def test_final_model_cannot_be_retuned_on_test(tmp_path, monkeypatch):
    import pytest

    from fraud_risk import analysis

    model_dir = tmp_path / "artifacts" / "full"
    model_dir.mkdir(parents=True)
    (model_dir / "final_bundle.joblib").touch()
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "final_metrics_full.json").write_text('{"registry_version": "1"}')
    monkeypatch.setattr(analysis, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(analysis, "REPORTS", reports)
    with pytest.raises(ValueError, match="Повторная|повторная"):
        # Проверка должна остановить работу ещё до обращения к данным.
        analysis.finalize_model(None)
