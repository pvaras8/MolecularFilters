"""Molecule validation, canonicalization, and RDKit properties."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors

try:
    from rdkit.Contrib.SA_Score import sascorer
except ImportError:  # Conda packages Contrib under $PREFIX/share/RDKit.
    import sys
    from pathlib import Path
    from rdkit import RDConfig

    sa_dir = Path(RDConfig.RDContribDir) / "SA_Score"
    if not (sa_dir / "sascorer.py").is_file():  # pragma: no cover - broken installation
        raise ImportError("RDKit's Contrib/SA_Score is required; install environment.yml")
    sys.path.insert(0, str(sa_dir))
    import sascorer


PROPERTY_COLUMNS = [
    "ValidMol", "Canonical_SMILES", "MW", "LogP_calc", "QED", "SAS",
    "HBD", "HBA", "RotatableBonds", "TPSA", "RingCount", "HeavyAtomCount",
]


def mol_from_smiles(value: Any):
    if pd.isna(value) or not str(value).strip():
        return None
    try:
        return Chem.MolFromSmiles(str(value).strip())
    except Exception:
        return None


def calculate_properties(smiles: Any) -> dict[str, Any]:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return {
            "ValidMol": False, "Canonical_SMILES": None, "MW": np.nan,
            "LogP_calc": np.nan, "QED": np.nan, "SAS": np.nan, "HBD": np.nan,
            "HBA": np.nan, "RotatableBonds": np.nan, "TPSA": np.nan,
            "RingCount": np.nan, "HeavyAtomCount": np.nan,
        }
    return {
        "ValidMol": True,
        "Canonical_SMILES": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        "MW": Descriptors.MolWt(mol),
        "LogP_calc": Crippen.MolLogP(mol),
        "QED": QED.qed(mol),
        "SAS": sascorer.calculateScore(mol),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "RotatableBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "RingCount": rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtomCount": mol.GetNumHeavyAtoms(),
    }


def add_properties(frame: pd.DataFrame) -> pd.DataFrame:
    base = frame.copy().reset_index(drop=True)
    if "LogP" in base:
        base["LogP_original"] = pd.to_numeric(base["LogP"], errors="coerce")
    base = base.drop(columns=[c for c in PROPERTY_COLUMNS if c in base], errors="ignore")
    if base.columns.duplicated().any():
        base = base.loc[:, ~base.columns.duplicated()].copy()
    if base.empty:
        props = pd.DataFrame(columns=PROPERTY_COLUMNS, index=base.index)
    else:
        props = base["SMILES"].apply(calculate_properties).apply(pd.Series)
    result = pd.concat([base, props], axis=1)
    result["LogP"] = pd.to_numeric(result["LogP_calc"], errors="coerce")
    return result
