"""Sequential CSV-to-CSV molecular filtering workflow."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .chemist import predict_chemist
from .properties import add_properties
from .toxicity import TARGETS, attach_predictions, predict_toxicity


@dataclass
class FilterRun:
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    summary: pd.DataFrame


def _stable_id(smiles: object) -> str:
    normalized = str(smiles).strip() if not pd.isna(smiles) else ""
    return "MF-" + sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _summary_row(stage: str, before: int, after: int, enabled: bool = True) -> dict:
    return {"stage": stage, "enabled": enabled, "input_count": before,
            "accepted_count": after, "removed_count": before - after}


def _apply(current: pd.DataFrame, rejected_parts: list[pd.DataFrame], rows: list[dict],
           name: str, mask, reason: str) -> pd.DataFrame:
    mask = pd.Series(mask, index=current.index).fillna(False).astype(bool)
    failed = current.loc[~mask].copy()
    failed["rejection_stage"] = name
    failed["rejection_reasons"] = reason
    rejected_parts.append(failed)
    kept = current.loc[mask].copy().reset_index(drop=True)
    rows.append(_summary_row(name, len(current), len(kept)))
    return kept


def run_pipeline(frame: pd.DataFrame, config: dict, *,
                 toxicity_predictor: Callable | None = None,
                 chemist_predictor: Callable | None = None) -> FilterRun:
    if "SMILES" not in frame.columns:
        raise ValueError("Input CSV must contain a 'SMILES' column")
    if frame.columns.duplicated().any():
        raise ValueError("Input CSV contains duplicate column names")
    enabled, limits = config["filters"], config["thresholds"]
    # Fail before computation rather than silently skipping an enabled model.
    if enabled["toxicity"] and toxicity_predictor is None and not config["models"]["toxicity"].is_file():
        raise FileNotFoundError(f"Chemprop checkpoint not found: {config['models']['toxicity']}")
    if enabled["chemist"] and chemist_predictor is None and not config["models"]["chemist"].is_file():
        raise FileNotFoundError(f"Chemist model not found: {config['models']['chemist']}")

    original_count = len(frame)
    base = frame.copy().reset_index(drop=True)
    base["_input_order"] = np.arange(len(base))
    if "molecule_id" not in base:
        base.insert(0, "molecule_id", base["SMILES"].map(_stable_id))
    elif base["molecule_id"].isna().any():
        missing = base["molecule_id"].isna()
        base.loc[missing, "molecule_id"] = base.loc[missing, "SMILES"].map(_stable_id)
    if "Docking" not in base:
        base["Docking"] = np.nan
    base["Docking"] = pd.to_numeric(base["Docking"], errors="coerce")
    pool = add_properties(base)
    current, rejected_parts, rows = pool.copy(), [], []

    if enabled["validation"]:
        current = _apply(current, rejected_parts, rows, "validation", current["ValidMol"], "invalid_smiles")
    else:
        rows.append(_summary_row("validation", len(current), len(current), False))

    if enabled["docking"]:
        sentinel = limits["docking"]["bad_value"]
        good_sentinel = current["Docking"].isna() | ~np.isclose(current["Docking"], sentinel)
        current = _apply(current, rejected_parts, rows, "docking_bad_value", good_sentinel,
                         f"bad_docking_{sentinel:g}")

    if enabled["duplicates"]:
        before = len(current)
        ranked = current.sort_values(["Docking", "_input_order"], ascending=[True, True], na_position="last")
        duplicate = ranked.duplicated("Canonical_SMILES", keep="first")
        failed = ranked.loc[duplicate].copy()
        failed["rejection_stage"] = "duplicates"
        failed["rejection_reasons"] = "duplicate_structure"
        rejected_parts.append(failed)
        current = ranked.loc[~duplicate].copy().reset_index(drop=True)
        rows.append(_summary_row("duplicates", before, len(current)))
    else:
        rows.append(_summary_row("duplicates", len(current), len(current), False))

    specs = [
        ("docking", "Docking", lambda s: s.isna() | (s <= limits["docking"]["maximum"]),
         f"docking_>{limits['docking']['maximum']:g}"),
        ("logp", "LogP", lambda s: s.between(limits["logp"]["minimum"], limits["logp"]["maximum"], inclusive="both"), "logp_out_of_range"),
        ("qed", "QED", lambda s: s >= limits["qed"]["minimum"], "qed_low"),
        ("sas", "SAS", lambda s: s <= limits["sas"]["maximum"], "sas_high"),
        ("mw", "MW", lambda s: s <= limits["mw"]["maximum"], "mw_high"),
        ("hbd", "HBD", lambda s: s <= limits["hbd"]["maximum"], "hbd_high"),
        ("hba", "HBA", lambda s: s <= limits["hba"]["maximum"], "hba_high"),
        ("rotatable_bonds", "RotatableBonds", lambda s: s <= limits["rotatable_bonds"]["maximum"], "too_many_rotatable_bonds"),
        ("tpsa", "TPSA", lambda s: s <= limits["tpsa"]["maximum"], "tpsa_high"),
    ]
    for name, column, predicate, reason in specs:
        if enabled[name]:
            current = _apply(current, rejected_parts, rows, name, predicate(current[column]), reason)
        else:
            rows.append(_summary_row(name, len(current), len(current), False))

    if enabled["toxicity"]:
        predictor = toxicity_predictor or (lambda smis: predict_toxicity(
            smis, config["models"]["toxicity"], batch_size=config["inference"]["batch_size"],
            num_workers=config["inference"]["num_workers"], chunk_size=config["inference"]["chunk_size"],
            device=config["device"]))
        predictions = predictor(current["Canonical_SMILES"].astype(str).tolist())
        current = attach_predictions(current, np.asarray(predictions), limits["toxicity"]["maximum"])
        current = _apply(current, rejected_parts, rows, "toxicity", current["NonToxic_12_Tox21"],
                         "toxicity_predicted_in_at_least_one_Tox21_class")
    else:
        rows.append(_summary_row("toxicity", len(current), len(current), False))

    if enabled["chemist"]:
        predictor = chemist_predictor or (lambda smis: predict_chemist(smis, config["models"]["chemist"]))
        current["Chemist_prob_good"] = predictor(current["Canonical_SMILES"].astype(str).tolist())
        current["Chemist_pred_good"] = current["Chemist_prob_good"] >= limits["chemist"]["minimum"]
        current = _apply(current, rejected_parts, rows, "chemist", current["Chemist_pred_good"],
                         "chemist_filter_predicted_bad")
        current = current.sort_values(["Chemist_prob_good", "Docking"], ascending=[False, True], na_position="last")
    else:
        rows.append(_summary_row("chemist", len(current), len(current), False))

    rejected = pd.concat(rejected_parts, ignore_index=True) if rejected_parts else pool.iloc[0:0].copy()
    for output in (current, rejected):
        output.drop(columns=["_input_order"], inplace=True, errors="ignore")
    summary = pd.DataFrame([{"stage": "input", "enabled": True, "input_count": original_count,
                             "accepted_count": original_count, "removed_count": 0}, *rows])
    return FilterRun(current.reset_index(drop=True), rejected.reset_index(drop=True), summary)


def write_results(result: FilterRun, output_csv: Path) -> tuple[Path, Path, Path]:
    rejected = output_csv.with_name(f"{output_csv.stem}_rejected{output_csv.suffix}")
    summary = output_csv.with_name(f"{output_csv.stem}_summary{output_csv.suffix}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.accepted.to_csv(output_csv, index=False)
    result.rejected.to_csv(rejected, index=False)
    result.summary.to_csv(summary, index=False)
    return output_csv, rejected, summary
