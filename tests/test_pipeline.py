from copy import deepcopy

import numpy as np
import pandas as pd

from filters.pipeline import run_pipeline, write_results


def permissive(config):
    cfg = deepcopy(config)
    for key in ("logp", "qed", "sas", "mw", "hbd", "hba", "rotatable_bonds", "tpsa"):
        cfg["filters"][key] = False
    return cfg


def test_invalid_duplicates_ids_and_metadata(config_no_models):
    frame = pd.DataFrame({
        "SMILES": ["CCO", "OCC", "bad"],
        "molecule_id": ["original", "duplicate", "invalid"],
        "project": ["a", "b", "c"],
    })
    result = run_pipeline(frame, permissive(config_no_models))
    assert result.accepted["molecule_id"].tolist() == ["original"]
    assert result.accepted["project"].tolist() == ["a"]
    assert set(result.rejected["rejection_reasons"]) == {"invalid_smiles", "duplicate_structure"}


def test_stable_generated_identifier_and_missing_optional_columns(config_no_models):
    cfg = permissive(config_no_models)
    first = run_pipeline(pd.DataFrame({"SMILES": ["CCO"], "note": [7]}), cfg).accepted
    second = run_pipeline(pd.DataFrame({"SMILES": ["CCO"], "note": [8]}), cfg).accepted
    assert first.loc[0, "molecule_id"] == second.loc[0, "molecule_id"]
    assert first.loc[0, "note"] == 7
    assert np.isnan(first.loc[0, "Docking"])


def test_threshold_is_inclusive(config_no_models):
    cfg = permissive(config_no_models)
    cfg["filters"]["mw"] = True
    cfg["thresholds"]["mw"]["maximum"] = 46.069
    result = run_pipeline(pd.DataFrame({"SMILES": ["CCO"]}), cfg)
    assert len(result.accepted) == 1
    cfg["thresholds"]["mw"]["maximum"] = 46.0
    result = run_pipeline(pd.DataFrame({"SMILES": ["CCO"]}), cfg)
    assert len(result.accepted) == 0


def test_empty_input_and_empty_output(config_no_models):
    cfg = permissive(config_no_models)
    empty = run_pipeline(pd.DataFrame({"SMILES": pd.Series(dtype=str)}), cfg)
    assert empty.accepted.empty and empty.rejected.empty
    rejected = run_pipeline(pd.DataFrame({"SMILES": ["bad"]}), cfg)
    assert rejected.accepted.empty and len(rejected.rejected) == 1


def test_csv_to_csv(tmp_path, config_no_models):
    cfg = permissive(config_no_models)
    result = run_pipeline(pd.DataFrame({"SMILES": ["CCO"], "tag": ["kept"]}), cfg)
    paths = write_results(result, tmp_path / "accepted.csv")
    assert all(path.is_file() for path in paths)
    assert pd.read_csv(paths[0]).loc[0, "tag"] == "kept"


def test_injected_model_predictions_and_strict_toxicity(config_no_models):
    cfg = permissive(config_no_models)
    cfg["filters"]["toxicity"] = True
    cfg["filters"]["chemist"] = True
    toxicity = lambda smiles: np.array([[0.49] * 12, [0.50] + [0.1] * 11])
    chemist = lambda smiles: np.array([0.50] * len(smiles))
    frame = pd.DataFrame({"SMILES": ["CCO", "CCN"]})
    result = run_pipeline(frame, cfg, toxicity_predictor=toxicity, chemist_predictor=chemist)
    assert result.accepted["Canonical_SMILES"].tolist() == ["CCO"]
    assert result.rejected.loc[0, "rejection_stage"] == "toxicity"
