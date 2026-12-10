import numpy as np
import pandas as pd
import pytest

from fraud_risk.monitoring import drift_table, population_stability_index


def test_psi_detects_binary_shift_and_preserves_identical_distribution():
    reference = np.r_[np.zeros(90), np.ones(10)]
    current = np.r_[np.zeros(10), np.ones(90)]
    assert population_stability_index(reference, reference) == pytest.approx(0)
    assert population_stability_index(reference, current) > 1


def test_constant_drift_and_new_category_are_visible():
    assert population_stability_index(np.zeros(100), np.ones(100)) > 1
    table = drift_table(
        pd.DataFrame({"category": ["A", "A"]}), pd.DataFrame({"category": ["B", "B"]})
    )
    assert table.js_divergence.iloc[0] == pytest.approx(1)
    assert table.new_categories.iloc[0] == "B"
    assert table.new_category_rate.iloc[0] == pytest.approx(1)
