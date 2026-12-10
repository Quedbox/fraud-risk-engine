import numpy as np
import pytest

from fraud_risk.data import data_quality, load_data, validate_data
from fraud_risk.features import add_features, minus_one_del
from fraud_risk.split import split_data, split_validation, walk_forward_splits


def test_load_and_quality(applications, tmp_path):
    path = tmp_path / "applications.csv"
    applications.to_csv(path, index=False)
    loaded = load_data(path)
    assert len(loaded) == len(applications)
    assert data_quality(loaded)["duplicate_rows"] == 0


@pytest.mark.parametrize(
    "change", ["missing_column", "bad_target", "bad_type", "bad_month", "infinity"]
)
def test_schema_rejects_bad_data(applications, change):
    frame = applications.copy()
    if change == "missing_column":
        frame = frame.drop(columns="income")
    elif change == "bad_target":
        frame.loc[0, "fraud_bool"] = 2
    elif change == "bad_type":
        frame["income"] = "0.5"
    elif change == "bad_month":
        frame.loc[0, "month"] = 8
    else:
        frame.loc[0, "income"] = np.inf
    with pytest.raises(ValueError):
        validate_data(frame)


def test_sentinels_preserve_negative_credit_scores(applications):
    converted = minus_one_del(applications)
    assert converted.loc[0, "credit_risk_score"] == -1
    assert np.isnan(converted.loc[0, "prev_address_months_count"])
    assert converted.credit_risk_score.equals(applications.credit_risk_score)


def test_features_exclude_unavailable_fields_and_handle_zero(applications):
    applications["velocity_24h"] = 0
    features = add_features(applications)
    assert not {"fraud_bool", "month", "credit_risk_score", "keep_alive_session"} & set(features)
    assert features.velocity_6h_to_24h.isna().all()
    assert not np.isinf(features.select_dtypes("number")).any().any()
    assert features.loc[0, "prev_address_months_count_missing"] == 1


def test_temporal_and_validation_parts_are_disjoint(applications):
    train, val, test = split_data(applications)
    assert train.month.max() == 5 and val.month.unique().tolist() == [6]
    assert test.month.unique().tolist() == [7]
    parts = split_validation(val)
    union = set()
    for part in parts.values():
        assert not union.intersection(part.index)
        union.update(part.index)
    assert union == set(val.index)
    assert all(part.index.equals(split_validation(val)[name].index) for name, part in parts.items())
    for fold_train, fold_val in walk_forward_splits(train):
        assert fold_train.month.max() < fold_val.month.min()


def test_missing_period_is_not_silently_accepted(applications):
    with pytest.raises(ValueError):
        split_data(applications.loc[applications.month.ne(7)])
