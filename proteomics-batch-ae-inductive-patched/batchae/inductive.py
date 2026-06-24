"""Inductive training/inference utilities for proteomics batch-aware AE.

The original experiment runners are mostly transductive: they preprocess and
correct a fixed matrix. This module makes the same AE deployable inductively:
fit preprocessing + model on training samples/projects, save a reusable bundle,
then apply that bundle to future samples without refitting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from batchae.data import PreprocessState
from batchae.model import ProteomicsBatchAE
from batchae.training import EncodedDataset


@dataclass
class InductiveAEBundle:
    """Serializable metadata needed to reconstruct an inductive AE."""

    preprocessor: PreprocessState
    batch_classes: list[str]
    biology_classes: list[str]
    batch_col: str
    biology_col: str
    model_config: dict[str, Any]
    hparams: dict[str, float]
    train_summary: dict[str, Any]


def encode_fixed_labels(values, classes: list[str]) -> np.ndarray:
    """Encode labels using fixed train classes; unseen classes get -1."""
    mapping = {str(c): i for i, c in enumerate(classes)}
    return np.array([mapping.get(str(v), -1) for v in values], dtype=np.int64)


def onehot_fixed(values, classes: list[str]) -> np.ndarray:
    """One-hot encode with fixed train classes; unseen values are all zeros."""
    values = np.asarray(values).astype(str)
    if not classes:
        return np.zeros((len(values), 0), dtype=np.float32)
    return np.column_stack([(values == str(c)).astype(np.float32) for c in classes]).astype(np.float32)


def covariates_from_meta(
    meta: pd.DataFrame,
    batch_classes: list[str],
    biology_classes: list[str],
    batch_col: str = "batch",
    biology_col: str | None = "biology",
) -> tuple[np.ndarray, int]:
    """Build model covariates for arbitrary rows using train-time class order.

    Unknown/new batch classes are encoded as all-zero batch covariates. This is
    acceptable for correction because ``model.correct`` zeros batch covariates
    anyway. If biology labels are unavailable or unseen, biology covariates are
    all-zero and the model must rely on its inferred biology latent slice.
    """
    n = len(meta)
    if batch_col in meta.columns:
        batch_oh = onehot_fixed(meta[batch_col].astype(str).to_numpy(), batch_classes)
    else:
        batch_oh = np.zeros((n, len(batch_classes)), dtype=np.float32)

    if biology_col and biology_col in meta.columns and biology_classes:
        bio_oh = onehot_fixed(meta[biology_col].astype(str).to_numpy(), biology_classes)
    else:
        bio_oh = np.zeros((n, len(biology_classes)), dtype=np.float32)

    return np.concatenate([batch_oh, bio_oh], axis=1).astype(np.float32), len(batch_classes)


def build_fixed_encoded_dataset(
    X: np.ndarray,
    M: np.ndarray,
    meta: pd.DataFrame,
    batch_classes: list[str],
    biology_classes: list[str],
    batch_col: str = "batch",
    biology_col: str = "biology",
) -> EncodedDataset:
    """Build a torch dataset using fixed train-time label/covariate classes."""
    from torch.utils.data import TensorDataset

    batch_labels = encode_fixed_labels(meta[batch_col].astype(str).to_numpy(), batch_classes)
    if np.any(batch_labels < 0):
        unseen = sorted(set(meta[batch_col].astype(str).to_numpy()[batch_labels < 0]))
        raise ValueError(f"Training data contains batch labels not in fixed class list: {unseen}")

    if biology_col in meta.columns and biology_classes:
        bio_labels = encode_fixed_labels(meta[biology_col].astype(str).to_numpy(), biology_classes)
        if np.any(bio_labels < 0):
            unseen = sorted(set(meta[biology_col].astype(str).to_numpy()[bio_labels < 0]))
            raise ValueError(f"Training data contains biology labels not in fixed class list: {unseen}")
    else:
        bio_labels = np.zeros(len(meta), dtype=np.int64)
        biology_classes = ["unknown"]

    cov, batch_cov_dim = covariates_from_meta(meta, batch_classes, biology_classes, batch_col, biology_col)
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(M, dtype=torch.float32),
        torch.tensor(cov, dtype=torch.float32),
        torch.tensor(batch_labels, dtype=torch.long),
        torch.tensor(bio_labels, dtype=torch.long),
    )
    return EncodedDataset(
        dataset=dataset,
        batch_classes=list(batch_classes),
        biology_classes=list(biology_classes),
        covariate_dim=cov.shape[1],
        batch_cov_dim=batch_cov_dim,
    )


def make_model_from_config(model_config: dict[str, Any]) -> ProteomicsBatchAE:
    return ProteomicsBatchAE(
        n_features=int(model_config["n_features"]),
        n_covariates=int(model_config["n_covariates"]),
        n_batches=int(model_config["n_batches"]),
        n_biology_classes=int(model_config["n_biology_classes"]),
        latent_dim=int(model_config["latent_dim"]),
        batch_dim=int(model_config["batch_dim"]),
        biology_dim=int(model_config["biology_dim"]),
        hidden_classifier_dim=int(model_config.get("hidden_classifier_dim", 32)),
        variational=bool(model_config.get("variational", False)),
    )


@torch.no_grad()
def correct_inductive(
    model: ProteomicsBatchAE,
    X: np.ndarray,
    M: np.ndarray,
    meta: pd.DataFrame,
    batch_classes: list[str],
    biology_classes: list[str],
    batch_col: str = "batch",
    biology_col: str = "biology",
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Correct arbitrary preprocessed rows with a trained inductive AE."""
    model = model.to(device)
    model.eval()
    cov, batch_cov_dim = covariates_from_meta(meta, batch_classes, biology_classes, batch_col, biology_col)
    X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32, device=device)
    M_t = torch.tensor(np.asarray(M, dtype=np.float32), dtype=torch.float32, device=device)
    cov_t = torch.tensor(cov, dtype=torch.float32, device=device)
    X_corr, z = model.correct(X_t, M_t, cov_t, batch_cov_dim=batch_cov_dim)
    return X_corr.detach().cpu().numpy(), z.detach().cpu().numpy()


def save_inductive_bundle(
    path: str | Path,
    model: ProteomicsBatchAE,
    bundle: InductiveAEBundle,
) -> None:
    """Save a trained model plus preprocessing/model metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bundle": bundle,
        "model_state_dict": model.cpu().state_dict(),
    }
    torch.save(payload, path)


def load_inductive_bundle(path: str | Path, map_location: str = "cpu") -> tuple[ProteomicsBatchAE, InductiveAEBundle]:
    """Load a trained inductive AE bundle."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    bundle: InductiveAEBundle = payload["bundle"]
    model = make_model_from_config(bundle.model_config)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, bundle


def bundle_to_jsonable(bundle: InductiveAEBundle) -> dict[str, Any]:
    """Small helper for writing human-readable metadata next to bundle.pt."""
    d = asdict(bundle)
    # Avoid writing massive dicts in summaries when not needed.
    d["preprocessor"]["n_proteins"] = len(bundle.preprocessor.protein_ids)
    return d
