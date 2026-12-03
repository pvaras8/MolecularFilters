"""Exact expert V2 features and ECFP4 inputs used by the chemist model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED, rdMolDescriptors


SMARTS_IMINE = Chem.MolFromSmarts("[CX3;!$(C=O);!$(C=S)]=[NX2]")
SMARTS_ALDEHYDE = Chem.MolFromSmarts("[CX3H1](=O)[#6]")
SMARTS_KETONE = Chem.MolFromSmarts("[#6][CX3](=O)[#6]")
SMARTS_NN = Chem.MolFromSmarts("[#7]-[#7]")
SMARTS_C_EQ_N = Chem.MolFromSmarts("[#6]=[#7]")
SMARTS_PROTONATED_AMIDE = Chem.MolFromSmarts("[CX3](=O)[N+]")
SMARTS_INDENE = Chem.MolFromSmarts("c1ccc2c(c1)C=CC2")


def _count(mol, pattern) -> int:
    return len(mol.GetSubstructMatches(pattern, uniquify=True))


def _ring_data(mol) -> dict[str, float]:
    rings = list(mol.GetRingInfo().AtomRings())
    sizes = [len(r) for r in rings]
    sets = [set(r) for r in rings]
    fused_pairs = sum(len(sets[i] & sets[j]) >= 2 for i in range(len(sets)) for j in range(i + 1, len(sets)))
    return {"max_ring_size": max(sizes, default=0), "rings_ge_8": sum(s >= 8 for s in sizes),
            "rings_8": sizes.count(8), "rings_9": sizes.count(9),
            "rings_ge_10": sum(s >= 10 for s in sizes), "ring_count": len(sizes),
            "fused_ring_pairs": fused_pairs}


def _topology(mol) -> dict[str, float]:
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    fused = set()
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(rings[i] & rings[j]) >= 2:
                fused.update((i, j))
    ring_atoms = set().union(*rings) if rings else set()
    return {"n_fused_rings": len(fused),
            "ring_atom_fraction": len(ring_atoms) / max(mol.GetNumHeavyAtoms(), 1),
            "bridgehead_atoms": rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
            "spiro_atoms": rdMolDescriptors.CalcNumSpiroAtoms(mol)}


def _nn_context(mol) -> dict[str, int]:
    matches = mol.GetSubstructMatches(SMARTS_NN, uniquify=True)
    in_ring = adjacent = 0
    for a_idx, b_idx in matches:
        atoms = [mol.GetAtomWithIdx(a_idx), mol.GetAtomWithIdx(b_idx)]
        in_ring += int(any(a.IsInRing() for a in atoms))
        for atom in atoms:
            for carbon in (n for n in atom.GetNeighbors() if n.GetAtomicNum() == 6):
                for bond in carbon.GetBonds():
                    other = bond.GetOtherAtom(carbon)
                    if other.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
                        adjacent += 1
                        break
    return {"nn_count": len(matches), "multiple_nn": int(len(matches) >= 2),
            "nn_in_ring": in_ring, "nn_adjacent_carbonyl": adjacent}


def expert_features(smiles: str) -> dict[str, float] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    f = _ring_data(mol)
    f["large_ring_alert"] = int(f["max_ring_size"] >= 8)
    f.update(_topology(mol))
    f.update(_nn_context(mol))
    total_cn, imines = _count(mol, SMARTS_C_EQ_N), _count(mol, SMARTS_IMINE)
    f.update({"c_eq_n_total": total_cn, "imine_count": imines,
              "non_imine_c_eq_n": max(total_cn - imines, 0)})
    for name, pattern in (("aldehyde", SMARTS_ALDEHYDE), ("ketone", SMARTS_KETONE),
                          ("indene", SMARTS_INDENE)):
        f[f"{name}_count"] = _count(mol, pattern)
        f[f"{name}_alert"] = int(f[f"{name}_count"] > 0)
    charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
    protonated = _count(mol, SMARTS_PROTONATED_AMIDE)
    f.update({"net_formal_charge": sum(charges),
              "positive_nitrogens": sum(a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 for a in mol.GetAtoms()),
              "negative_atoms": sum(c < 0 for c in charges),
              "protonated_amide_count": protonated, "protonated_amide_alert": int(protonated > 0)})
    radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    f.update({"radical_electrons": radicals, "radical_alert": int(radicals > 0),
              "MW": Descriptors.MolWt(mol), "LogP": Crippen.MolLogP(mol),
              "TPSA": rdMolDescriptors.CalcTPSA(mol), "HBD": Lipinski.NumHDonors(mol),
              "HBA": Lipinski.NumHAcceptors(mol), "RotatableBonds": Lipinski.NumRotatableBonds(mol),
              "HeavyAtomCount": mol.GetNumHeavyAtoms(), "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
              "QED": QED.qed(mol), "aromatic_ring_count": rdMolDescriptors.CalcNumAromaticRings(mol)})
    return f


def predict_chemist(smiles: list[str], model_path: Path) -> np.ndarray:
    if not model_path.is_file():
        raise FileNotFoundError(f"Chemist model not found: {model_path}")
    artifact = joblib.load(model_path)  # Only load the trusted bundled artifact.
    model, scaler = artifact["model"], artifact["scaler"]
    feature_names = artifact["expert_feature_names"]
    radius, n_bits = artifact["morgan_radius"], artifact["morgan_n_bits"]
    if radius != 2 or n_bits != 2048:
        raise ValueError("Bundled model must use ECFP4/2048 fingerprints")
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise ValueError("Chemist prediction received invalid SMILES")
    generator = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
    vectors = []
    for mol in mols:
        arr = np.zeros(n_bits, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), arr)
        vectors.append(arr)
    morgan = np.vstack(vectors) if vectors else np.empty((0, n_bits), dtype=np.int8)
    experts = pd.DataFrame([expert_features(s) for s in smiles]).reindex(columns=feature_names)
    if len(experts) and experts.isna().any().any():
        raise ValueError("Expert feature mismatch with trained chemist model")
    if not len(smiles):
        return np.empty(0)
    matrix = np.hstack([morgan, scaler.transform(experts.to_numpy(dtype=float))])
    if matrix.shape[1] != model.n_features_in_:
        raise ValueError(f"Model expects {model.n_features_in_} features, got {matrix.shape[1]}")
    return model.predict_proba(matrix)[:, 1]
