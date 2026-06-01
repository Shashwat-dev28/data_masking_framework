#!/usr/bin/env python3
"""
Data Masking Impact Evaluation Framework
=========================================
Main entry-point.  Run:

    python main.py                    # full experiment
    python main.py --quick            # fast demo (2 datasets, 3 maskers)
    python main.py --dataset iris     # single dataset
    python main.py --masker none noise_low generalization
"""

import argparse
import sys
import os
import json
import logging

# Make sub-packages importable when running from the project root
sys.path.insert(0, os.path.dirname(__file__))

from experiments.runner import ExperimentRunner, ExperimentConfig
from utils.datasets import (
    load_iris_dataset, load_breast_cancer_dataset,
    load_wine_dataset, load_synthetic_dataset, get_all_datasets,
)
from reports.visualizer import generate_full_report, generate_summary_table

log = logging.getLogger(__name__)

DATASET_MAP = {
    "iris":          load_iris_dataset,
    "breast_cancer": load_breast_cancer_dataset,
    "wine":          load_wine_dataset,
    "synthetic":     load_synthetic_dataset,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Data Masking Impact Evaluation Framework")
    p.add_argument("--quick", action="store_true",
                   help="Quick demo run (2 datasets, 3 maskers, 1 run)")
    p.add_argument("--dataset", nargs="+",
                   choices=list(DATASET_MAP.keys()),
                   help="Specific dataset(s) to use")
    p.add_argument("--masker", nargs="+",
                   help="Specific masker names to test")
    p.add_argument("--runs", type=int, default=3,
                   help="Number of repeated runs per combo (default: 3)")
    p.add_argument("--output", default="reports",
                   help="Output directory for plots and tables")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Build config ──────────────────────────────────────────────────────────
    if args.quick:
        datasets     = [load_iris_dataset(), load_breast_cancer_dataset()]
        masker_names = ["none", "noise_low", "generalization"]
        n_runs       = 1
        log.info("⚡ Quick mode: 2 datasets × 3 maskers × 1 run")
    else:
        datasets     = ([DATASET_MAP[d]() for d in args.dataset]
                        if args.dataset else get_all_datasets())
        masker_names = args.masker if args.masker else None   # None → all
        n_runs       = args.runs

    cfg = ExperimentConfig(
        datasets=datasets,
        masker_names=masker_names or list(__import__(
            "core.masking", fromlist=["MASKERS"]).MASKERS.keys()),
        n_runs=n_runs,
    )

    # ── Run experiment ────────────────────────────────────────────────────────
    runner = ExperimentRunner(cfg)
    result = runner.run()

    eval_df    = result.eval_df()
    utility_df = result.utility_df()

    # ── Print summary ─────────────────────────────────────────────────────────
    summary = generate_summary_table(eval_df, utility_df)
    print("\n" + "=" * 80)
    print("SUMMARY TABLE (averaged across datasets & runs)")
    print("=" * 80)
    print(summary.to_string(index=False))

    # ── Generate plots & CSV ──────────────────────────────────────────────────
    output_dir = args.output
    paths = generate_full_report(eval_df, utility_df, output_dir)

    print("\n" + "=" * 80)
    print(f"Outputs saved to: {os.path.abspath(output_dir)}/")
    for p in paths:
        print(f"  • {os.path.basename(p)}")
    print("=" * 80)

    # ── Persist raw results as JSON ───────────────────────────────────────────
    json_path = os.path.join(output_dir, "raw_results.json")
    with open(json_path, "w") as f:
        json.dump({
            "eval_results":    result.eval_results,
            "utility_reports": result.utility_reports,
            "run_time_sec":    result.run_time_sec,
        }, f, indent=2)
    print(f"  • raw_results.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
