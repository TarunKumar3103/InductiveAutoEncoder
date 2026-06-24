#!/usr/bin/env python3
"""Apply a frozen inductive AE bundle to new proteomics samples/projects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from batchae.data import load_matrix_with_metadata, load_protein_tsv_directory, transform_with_preprocess_state
from batchae.inductive import bundle_to_jsonable, correct_inductive, load_inductive_bundle
from batchae.metrics import evaluate_correction, print_compact_results
from batchae.threading import configure_threads


def parse_args():
    p = argparse.ArgumentParser(description="Apply a trained inductive AE bundle to new samples")
    p.add_argument("--bundle", required=True, help="Path to inductive_ae_bundle.pt")
    p.add_argument("--data-root", default="/iplant/home/shared/NCEMS/PPA/TestDatasets")
    p.add_argument("--pattern", default="**/search_results/*/protein.tsv")
    p.add_argument("--matrix", default=None)
    p.add_argument("--metadata", default=None)
    p.add_argument("--orientation", choices=["samples_rows", "proteins_rows"], default="samples_rows")
    p.add_argument("--sample-col", default="sample_id")
    p.add_argument("--batch-col", default=None, help="Override bundle batch column if needed")
    p.add_argument("--biology-col", default=None, help="Override bundle biology column if needed")
    p.add_argument("--protein-id-col", default=None)
    p.add_argument("--abundance-col", default=None)
    p.add_argument("--zero-as-missing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--drop-unknown-biology", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--interop-threads", type=int, default=1)
    p.add_argument("--sklearn-jobs", type=int, default=1)
    p.add_argument("--evaluate", action="store_true", help="Run transductive probes on the corrected new matrix if labels exist")
    p.add_argument("--outdir", default="results/inductive_apply")
    return p.parse_args()


def load_abundance_from_args(args, batch_col: str, biology_col: str):
    if args.matrix:
        if not args.metadata:
            raise ValueError("--metadata is required with --matrix")
        return load_matrix_with_metadata(
            args.matrix,
            args.metadata,
            sample_col=args.sample_col,
            batch_col=batch_col,
            biology_col=biology_col,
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


def main():
    args = parse_args()
    configure_threads(args.torch_threads, args.interop_threads)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model, bundle = load_inductive_bundle(args.bundle, map_location=args.device)
    batch_col = args.batch_col or bundle.batch_col
    biology_col = args.biology_col or bundle.biology_col

    print("\n=== Loaded inductive bundle ===")
    print(json.dumps(bundle_to_jsonable(bundle), indent=2)[:4000])

    print("\n=== Loading new abundance data ===")
    abundance, meta = load_abundance_from_args(args, batch_col=batch_col, biology_col=biology_col)
    ds = transform_with_preprocess_state(
        abundance,
        meta,
        bundle.preprocessor,
        drop_unknown_biology=args.drop_unknown_biology,
        biology_col=biology_col,
    )
    print(f"New X shape after train-state alignment: {ds.X.shape}")
    print(f"New missing rate after alignment: {1.0 - ds.M.mean():.1%}")

    print("\n=== Correcting new data with frozen inductive AE ===")
    X_corr, z = correct_inductive(
        model,
        ds.X,
        ds.M,
        ds.meta,
        bundle.batch_classes,
        bundle.biology_classes,
        batch_col=batch_col,
        biology_col=biology_col,
        device=args.device,
    )

    pd.DataFrame(X_corr, index=ds.meta["sample_id"].astype(str).values, columns=ds.protein_ids).to_csv(outdir / "corrected_matrix.csv")
    np.save(outdir / "latent.npy", z)
    ds.meta.to_csv(outdir / "metadata.csv", index=False)
    (outdir / "bundle_metadata.json").write_text(json.dumps(bundle_to_jsonable(bundle), indent=2))

    if args.evaluate and batch_col in ds.meta.columns:
        print("\n=== Optional transductive probe evaluation on corrected new data ===")
        metrics = evaluate_correction(
            "inductive_ae_apply",
            ds.X,
            X_corr,
            ds.M,
            ds.meta,
            batch_col=batch_col,
            biology_col=biology_col,
            n_jobs=args.sklearn_jobs,
        )
        pd.DataFrame([metrics]).to_csv(outdir / "apply_metrics.csv", index=False)
        print_compact_results([metrics])

    print(f"\nSaved corrected outputs to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
