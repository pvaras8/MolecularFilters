"""Chemprop v2 inference for the supplied 12-task Tox21 checkpoint."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd


TARGETS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def predict_toxicity(smiles: list[str], checkpoint: Path, *, batch_size: int,
                     num_workers: int, chunk_size: int, device: str) -> np.ndarray:
    try:
        import torch
        from chemprop import data, featurizers, models
        from lightning import pytorch as pl
    except ImportError as exc:
        raise RuntimeError(
            "Toxicity filtering requires chemprop, lightning, and torch; install environment.yml."
        ) from exc
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Chemprop checkpoint not found: {checkpoint}")
    map_location = "cuda" if device == "gpu" else "cpu"
    try:
        from chemprop.utils import load_checkpoint
        model = load_checkpoint(str(checkpoint), map_location=map_location)
    except (ImportError, AttributeError):
        model = models.MPNN.load_from_checkpoint(str(checkpoint), map_location=map_location)
    accelerator = "gpu" if device == "gpu" else device
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator=accelerator, devices=1)
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    rows = []
    for start in range(0, len(smiles), chunk_size):
        chunk = smiles[start:start + chunk_size]
        points = [data.MoleculeDatapoint.from_smi(s, [float("nan")] * len(TARGETS)) for s in chunk]
        dataset = data.MoleculeDataset(points, featurizer)
        loader = data.build_dataloader(dataset, batch_size=batch_size,
                                       num_workers=num_workers, shuffle=False)
        batches = trainer.predict(model, loader, return_predictions=True)
        tensors = [b if isinstance(b, torch.Tensor) else b[0] if isinstance(b, (list, tuple)) else torch.as_tensor(b)
                   for b in batches]
        rows.append(torch.cat([t.detach().cpu() for t in tensors]).numpy())
        del dataset, loader, batches, tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return np.vstack(rows) if rows else np.empty((0, len(TARGETS)))


def attach_predictions(frame: pd.DataFrame, predictions: np.ndarray, threshold: float) -> pd.DataFrame:
    if predictions.shape != (len(frame), len(TARGETS)):
        raise ValueError(f"Expected toxicity predictions {(len(frame), len(TARGETS))}, got {predictions.shape}")
    out = frame.copy()
    columns = [f"ToxProb_{name}" for name in TARGETS]
    out[columns] = predictions
    out["Toxicity_max"] = out[columns].max(axis=1)
    out["Toxicity_mean"] = out[columns].mean(axis=1)
    out["NonToxic_12_Tox21"] = (out[columns] < threshold).all(axis=1)
    return out
