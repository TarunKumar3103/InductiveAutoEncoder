#!/usr/bin/env python3
"""Train once on a train split, apply inductively to held-out samples, evaluate.

This is the cleanest quick test for Ian's requested inductive setting. Unlike
transductive correction, preprocessing and the AE are fit on train rows only. The
frozen model then corrects held-out rows exactly like future inference.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from batchae.data import (
    assert_experiment_ready,
    fit_preprocess_state,
    load_matrix_with_metadata,
    load_protein_tsv_directory,
    transform_with_preprocess_state,
)
from batchae.inductive import InductiveAEBundle, bundle_to_jsonable, correct_inductive, save_inductive_bundle
from batchae.metrics import constrained_batch_floor, reconstruction_distortion
from batchae.model import ProteomicsBatchAE
from batchae.threading import configure_threads
from batchae.training import build_torch_dataset, train_model
from scripts.train_inductive_ae import DEFAULT_PARAMS, hparams_from_params, load_params


def parse_args():
    p = argparse.ArgumentParser(description="Inductive train/test split AE experiment")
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
    p.add_argument("--zero-as-missing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--drop-unknown-biology", action="store_true")

    p.add_argument("--min-present-frac", type=float, default=0.2)
    p.add_argument("--max-missing-frac", type=float, default=None)
    p.add_argument("--no-log2", action="store_true")
    p.add_argument("--impute", choices=["median", "mean", "zero"], default="median")
    p.add_argument("--no-standardize", action="store_true")

    p.add_argument("--params-json", default=None)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--interop-threads", type=int, default=1)
    p.add_argument("--dataloader-workers", type=int, default=0)
    p.add_argument("--outdir", default="results/inductive_split")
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


def probe_train_test(X_train, y_train, X_test, y_test, random_state=42):
    le = LabelEncoder()
    y_train_enc = le.fit_transform(np.asarray(y_train).astype(str))
    y_test = np.asarray(y_test).astype(str)
    # If test contains labels unseen in train, supervised held-out accuracy is not meaningful.
    known = np.isin(y_test, le.classes_)
    if known.sum() == 0 or len(le.classes_) < 2:
        return {"acc": np.nan, "bacc": np.nan, "known_test_fraction": float(known.mean())}
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=10000, solver="lbfgs", random_state=random_state)
    clf.fit(scaler.transform(X_train), y_train_enc)
    pred = le.inverse_transform(clf.predict(scaler.transform(X_test[known])))
    return {
        "acc": float(accuracy_score(y_test[known], pred)),
        "bacc": float(balanced_accuracy_score(y_test[known], pred)),
        "known_test_fraction": float(known.mean()),
    }


def main():
    args = parse_args()
    configure_threads(args.torch_threads, args.interop_threads)
    set_seed(args.seed)
    device = choose_device(args.device)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("\n=== Configuration ===")
    print(json.dumps(vars(args), indent=2))

    print("\n=== Loading raw abundance data ===")
    abundance, meta = load_abundance_from_args(args)
    assert_experiment_ready(meta, args.batch_col, args.biology_col)

    y_batch = meta[args.batch_col].astype(str).to_numpy()
    idx = np.arange(len(meta))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y_batch,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    meta_train = meta.iloc[train_idx].reset_index(drop=True)
    meta_test = meta.iloc[test_idx].reset_index(drop=True)
    abundance_train = abundance.iloc[train_idx].copy()
    abundance_test = abundance.iloc[test_idx].copy()

    print(f"Train rows: {len(train_idx)} | Test rows: {len(test_idx)}")

    print("\n=== Fitting preprocessing on train only ===")
    prep_state, ds_train = fit_preprocess_state(
        abundance_train,
        meta_train,
        min_present_frac=args.min_present_frac,
        max_missing_frac=args.max_missing_frac,
        log2_transform=not args.no_log2,
        impute_strategy=args.impute,
        standardize=not args.no_standardize,
        drop_unknown_biology=args.drop_unknown_biology,
        biology_col=args.biology_col,
    )
    ds_test = transform_with_preprocess_state(
        abundance_test,
        meta_test,
        prep_state,
        drop_unknown_biology=args.drop_unknown_biology,
        biology_col=args.biology_col,
    )
    encoded = build_torch_dataset(ds_train.X, ds_train.M, ds_train.meta, args.batch_col, args.biology_col)

    params = load_params(args.params_json)
    hparams = hparams_from_params(params)
    latent_dim = int(params["batch_dim"]) + int(params["biology_dim"]) + int(params["extra_dim"])
    model_config = {
        "n_features": ds_train.X.shape[1],
        "n_covariates": encoded.covariate_dim,
        "n_batches": len(encoded.batch_classes),
        "n_biology_classes": len(encoded.biology_classes),
        "latent_dim": latent_dim,
        "batch_dim": int(params["batch_dim"]),
        "biology_dim": int(params["biology_dim"]),
        "hidden_classifier_dim": int(params["hidden_classifier_dim"]),
        "variational": False,
    }
    model = ProteomicsBatchAE(**model_config)
    model.init_weights_svd(ds_train.X - ds_train.X.mean(axis=0, keepdims=True))

    print("\n=== Training inductive AE on train split ===")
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

    print("\n=== Correcting train and held-out test with frozen model ===")
    X_train_corr, z_train = correct_inductive(
        model, ds_train.X, ds_train.M, ds_train.meta, encoded.batch_classes, encoded.biology_classes,
        batch_col=args.batch_col, biology_col=args.biology_col, device=device,
    )
    X_test_corr, z_test = correct_inductive(
        model, ds_test.X, ds_test.M, ds_test.meta, encoded.batch_classes, encoded.biology_classes,
        batch_col=args.batch_col, biology_col=args.biology_col, device=device,
    )

    batch_scores = probe_train_test(
        X_train_corr,
        ds_train.meta[args.batch_col].values,
        X_test_corr,
        ds_test.meta[args.batch_col].values,
        random_state=args.seed,
    )
    bio_scores = {"acc": np.nan, "bacc": np.nan, "known_test_fraction": np.nan}
    if args.biology_col in ds_train.meta.columns and ds_train.meta[args.biology_col].nunique() >= 2:
        bio_scores = probe_train_test(
            X_train_corr,
            ds_train.meta[args.biology_col].values,
            X_test_corr,
            ds_test.meta[args.biology_col].values,
            random_state=args.seed + 1000,
        )

    distort = reconstruction_distortion(ds_test.X, X_test_corr, ds_test.M)
    floor = constrained_batch_floor(ds_test.meta[args.batch_col].values, ds_test.meta[args.biology_col].values)
    result = {
        "method": "inductive_ae_train_once_test_split",
        "evaluation_protocol": "train_once_apply_to_heldout_test",
        "train_n": len(train_idx),
        "test_n": len(test_idx),
        "batch_bacc": batch_scores["bacc"],
        "batch_acc": batch_scores["acc"],
        "batch_known_test_fraction": batch_scores["known_test_fraction"],
        "bio_bacc": bio_scores["bacc"],
        "bio_acc": bio_scores["acc"],
        "bio_known_test_fraction": bio_scores["known_test_fraction"],
        "constrained_batch_floor": floor,
        **distort,
    }
    raw_batch = probe_train_test(ds_train.X, ds_train.meta[args.batch_col].values, ds_test.X, ds_test.meta[args.batch_col].values, random_state=args.seed)
    raw_bio = probe_train_test(ds_train.X, ds_train.meta[args.biology_col].values, ds_test.X, ds_test.meta[args.biology_col].values, random_state=args.seed + 1000)
    result.update({
        "raw_batch_bacc": raw_batch["bacc"],
        "raw_batch_acc": raw_batch["acc"],
        "raw_bio_bacc": raw_bio["bacc"],
        "raw_bio_acc": raw_bio["acc"],
    })
    pd.DataFrame([result]).to_csv(outdir / "inductive_split_metrics.csv", index=False)
    print(pd.DataFrame([result]).to_string(index=False))

    bundle = InductiveAEBundle(
        preprocessor=prep_state,
        batch_classes=encoded.batch_classes,
        biology_classes=encoded.biology_classes,
        batch_col=args.batch_col,
        biology_col=args.biology_col,
        model_config=model_config,
        hparams=hparams,
        train_summary={
            "n_samples": int(ds_train.X.shape[0]),
            "n_proteins": int(ds_train.X.shape[1]),
            "missing_rate": float(1.0 - ds_train.M.mean()),
            "final_loss": {k: float(v[-1]) for k, v in history.items() if v},
        },
    )
    save_inductive_bundle(outdir / "inductive_ae_bundle.pt", model, bundle)
    (outdir / "bundle_metadata.json").write_text(json.dumps(bundle_to_jsonable(bundle), indent=2))
    pd.DataFrame(history).to_csv(outdir / "training_history.csv", index=False)
    ds_train.meta.to_csv(outdir / "train_metadata.csv", index=False)
    ds_test.meta.to_csv(outdir / "test_metadata.csv", index=False)
    np.save(outdir / "train_latent.npy", z_train)
    np.save(outdir / "test_latent.npy", z_test)

    if args.save_corrected:
        pd.DataFrame(X_train_corr, index=ds_train.meta["sample_id"].astype(str).values, columns=ds_train.protein_ids).to_csv(outdir / "train_corrected_matrix.csv")
        pd.DataFrame(X_test_corr, index=ds_test.meta["sample_id"].astype(str).values, columns=ds_test.protein_ids).to_csv(outdir / "test_corrected_matrix.csv")

    print(f"\nSaved outputs to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
