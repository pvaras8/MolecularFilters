import joblib
import numpy as np
import pytest

pytest.importorskip("xgboost", reason="model-backed tests require the pinned environment")
pytest.importorskip("sklearn", reason="model-backed tests require the pinned environment")

from filters.chemist import expert_features, predict_chemist


def test_expert_feature_order_matches_artifact():
    artifact = joblib.load("models/chemist_filter_v2.joblib")
    calculated = expert_features("CC(=O)Oc1ccccc1C(=O)O")
    assert list(calculated) == list(artifact["expert_feature_names"])
    assert artifact["morgan_radius"] == 2
    assert artifact["morgan_n_bits"] == 2048


def test_bundled_chemist_model_predicts():
    probabilities = predict_chemist(["CC(=O)Oc1ccccc1C(=O)O"],
                                    __import__("pathlib").Path("models/chemist_filter_v2.joblib"))
    assert probabilities.shape == (1,)
    assert np.all((0 <= probabilities) & (probabilities <= 1))
