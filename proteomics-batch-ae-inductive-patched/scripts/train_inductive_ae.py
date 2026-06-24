#!/usr/bin/env python3
"""Train and save an inductive proteomics batch-aware AE bundle.

This runner fits preprocessing on the training data, trains one AE, and saves a
bundle that can later be applied to new samples/projects without refitting. It is
intended for the deployment setting Ian described: train on a large slice of PPA,
then use the frozen model for inference/correction on future samples.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from batchae.data import (
    assert_experiment_ready,
    fit_preprocess_state,
    load_matrix_with_metadata,
    load_protein_tsv_directory,
)
from batchae.inductive import InductiveAEBundle, bundle_to_jsonable, correct_inductive, save_inductive_bundle
from batchae.metrics import evaluate_correction, print_compact_results
from batchae.model import ProteomicsBatchAE
from batchae.threading import configure_threads
from batchae.training import build_torch_dataset, train_model


DEFAULT_PARAMS = {
    "lambda_missing": 0.1,
    "eta_batch": 10.0,
    "eta_biology": 1.0,
    "eta_adv": 0.1,
    "gamma_indep": 0.1,
    "batch_dim": 8,
    "biology_dim": 4,
    "extra_dim": 16,
    "hidden_classifier_dim": 32,
}


def parse_args():
    p = argparse.ArgumentParser(description="Train an inductive AE bundle for future inference")
    p.add_argument("--data-root", default="/iplant/home/shared/NCEMS/PPA/TestDatasets")
    p.add_argument("--pattern", default="**/search_results/*/protein.tsv")
    p.add_argument("--matrix", default=None)
    p.add_argument("--metadata", default=None)
    p.add_argument("--orientation", choices=["samples_rows", "proteins_rows"], default="samples_rows")
    p.add_argument("--sample-col", default="sample_id")
    p.add_argument("--batch-col", default="batch")
    p.add_argument("--biology-col", default="biology")
    p.add_argument("--protein-id-col", default=None)
    p.add_argument("--abundance-col", default=None)
    p.add_argument("--drop-unknown-biology", action="store_true")

    p.add_argument("--min-present-frac", type=float, default=0.2)
    p.add_argument("--max-missing-frac", type=float, default=None)
    p.add_argument("--no-log2", action="store_true")
    p.add_argument("--impute", choices=["median", "mean", "zero"], default="median")
    p.add_argument("--no-standardize", action="store_true")
    p.add_argument("--zero-as-missing", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--params-json", default=None,
                   help="JSON containing either a raw params dict or {'params': {...}} from selected_trial.json")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--interop-threads", type=int, default=1)
    p.add_argument("--dataloader-workers", type=int, default=0)
    p.add_argument("--sklearn-jobs", type=int, default=1)

    p.add_argument("--outdir", default="results/inductive_train")
    p.add_argument("--bundle-name", default="inductive_ae_bundle.pt")
    p.add_argument("--save-corrected", action="store_true")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return requested


def load_abundance_from_args(args):
    if args.matrix:
        if not args.metadata:
            raise ValueError("--metadata is required with --matrix")
        return load_matrix_with_metadata(
            args.matrix,
            args.metadata,
            sample_col=args.sample_col,
            batch_col=args.batch_col,
            biology_col=args.biology_col,
            orientation=args.orientation,
            zero_as_missing=args.zero_as_missing,
        )
    return load_protein_tsv_directory(
        args.data_root,
        pattern=args.pattern,
        abundance_col=args.abundance_col,
        protein_id_col=args.protein_id_col,
        zero_as_missing=args.zero_as_missing,
        metadata_path=args.metadata,
    )


def load_params(path: str | None) -> dict:
    params = dict(DEFAULT_PARAMS)
    if path:
        obj = json.loads(Path(path).read_text())
        obj_params = obj.get("params", obj)
        params.update(obj_params)
    return params


def hparams_from_params(params: dict) -> dict:
    return {k: float(params[k]) for k in ["lambda_missing", "eta_batch", "eta_biology", "eta_adv", "gamma_indep"]}


def main():
    args = parse_args()
    configure_threads(args.torch_threads, args.interop_threads)
    set_seed(args.seed)
    device = choose_device(args.device)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("\n=== Configuration ===")
    print(json.dumps(vars(args), indent=2))
    print(f"Device: {device}")

    print("\n=== Loading raw abundance data ===")
    abundance, meta = load_abundance_from_args(args)

    print("\n=== Fitting train preprocessing state ===")
    prep_state, ds = fit_preprocess_state(
        abundance,
        meta,
        min_present_frac=args.min_present_frac,
        max_missing_frac=args.max_missing_frac,
        log2_transform=not args.no_log2,
        impute_strategy=args.impute,
        standardize=not args.no_standardize,
        drop_unknown_biology=args.drop_unknown_biology,
        biology_col=args.biology_col,
    )
    assert_experiment_ready(ds.meta, args.batch_col, args.biology_col)
    encoded = build_torch_dataset(ds.X, ds.M, ds.meta, args.batch_col, args.biology_col)

    params = load_params(args.params_json)
    hparams = hparams_from_params(params)
    batch_dim = int(params["batch_dim"])
    biology_dim = int(params["biology_dim"])
    extra_dim = int(params["extra_dim"])
    latent_dim = batch_dim + biology_dim + extra_dim

    model_config = {
        "n_features": ds.X.shape[1],
        "n_covariates": encoded.covariate_dim,
        "n_batches": len(encoded.batch_classes),
        "n_biology_classes": len(encoded.biology_classes),
        "latent_dim": latent_dim,
        "batch_dim": batch_dim,
        "biology_dim": biology_dim,
        "hidden_classifier_dim": int(params["hidden_classifier_dim"]),
        "variational": False,
    }
    model = ProteomicsBatchAE(**model_config)
    model.init_weights_svd(ds.X - ds.X.mean(axis=0, keepdims=True))

    print("\n=== Training inductive AE ===")
    history = train_model(
        model,
        encoded,
        hparams,
        n_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
        dataloader_workers=args.dataloader_workers,
        verbose=True,
    )

    print("\n=== Correcting training matrix with frozen inductive model ===")
    X_corr, z = correct_inductive(
        model,
        ds.X,
        ds.M,
        ds.meta,
        encoded.batch_classes,
        encoded.biology_classes,
        batch_col=args.batch_col,
        biology_col=args.biology_col,
        device=device,
    )
    metrics = evaluate_correction(
        "inductive_ae_train_correction",
        ds.X,
        X_corr,
        ds.M,
        ds.meta,
        batch_col=args.batch_col,
        biology_col=args.biology_col,
        n_jobs=args.sklearn_jobs,
        random_state=args.seed,
    )
    pd.DataFrame([metrics]).to_csv(outdir / "train_metrics.csv", index=False)
    print_compact_results([metrics])

    train_summary = {
        "n_samples": int(ds.X.shape[0]),
        "n_proteins": int(ds.X.shape[1]),
        "missing_rate": float(1.0 - ds.M.mean()),
        "batch_classes": encoded.batch_classes,
        "biology_classes": encoded.biology_classes,
        "final_loss": {k: float(v[-1]) for k, v in history.items() if v},
    }
    bundle = InductiveAEBundle(
        preprocessor=prep_state,
        batch_classes=encoded.batch_classes,
        biology_classes=encoded.biology_classes,
        batch_col=args.batch_col,
        biology_col=args.biology_col,
        model_config=model_config,
        hparams=hparams,
        train_summary=train_summary,
    )
    bundle_path = outdir / args.bundle_name
    save_inductive_bundle(bundle_path, model, bundle)
    (outdir / "bundle_metadata.json").write_text(json.dumps(bundle_to_jsonable(bundle), indent=2))
    pd.DataFrame(history).to_csv(outdir / "training_history.csv", index=False)
    np.save(outdir / "train_latent.npy", z)
    ds.meta.to_csv(outdir / "train_metadata.csv", index=False)

    if args.save_corrected:
        pd.DataFrame(X_corr, index=ds.meta["sample_id"].astype(str).values, columns=ds.protein_ids).to_csv(outdir / "train_corrected_matrix.csv")

    print(f"\nSaved inductive AE bundle to: {bundle_path}")
    print(f"Saved outputs to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
