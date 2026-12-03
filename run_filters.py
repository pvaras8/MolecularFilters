#!/usr/bin/env python3
"""Command-line entry point for MolecularFilters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter a CSV of molecules")
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import pandas as pd
        from filters.config import load_config
        from filters.pipeline import run_pipeline, write_results
        if args.input_csv.resolve() == args.output_csv.resolve():
            raise ValueError("Output CSV must differ from input CSV")
        if not args.input_csv.is_file():
            raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")
        frame = pd.read_csv(args.input_csv)
        result = run_pipeline(frame, load_config(args.config))
        accepted, rejected, summary = write_results(result, args.output_csv)
        print(f"Input: {len(frame)} | Accepted: {len(result.accepted)} | Rejected: {len(result.rejected)}")
        print(f"Accepted: {accepted}\nRejected: {rejected}\nSummary: {summary}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
