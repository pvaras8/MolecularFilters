import numpy as np
import pandas as pd

from filters.toxicity import TARGETS, attach_predictions


def test_toxicity_threshold_is_strict_and_columns_ordered():
    frame = pd.DataFrame({"Canonical_SMILES": ["CCO", "CCN"]})
    predictions = np.array([[0.49] * 12, [0.50] + [0.1] * 11])
    out = attach_predictions(frame, predictions, 0.5)
    assert out["NonToxic_12_Tox21"].tolist() == [True, False]
    assert [c.removeprefix("ToxProb_") for c in out if c.startswith("ToxProb_")] == TARGETS
