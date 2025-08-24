#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from src.data_loading import load_dataset, summarize_dataframe
from src.config import DATASET_CONFIG
from src.preprocessing import engineer_features
from src.visualization import plot_histogram, plot_scatter, plot_box_by_category


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run EDA and save plots.")
    parser.add_argument("--csv_path", required=True, help="Absolute path to dataset CSV")
    parser.add_argument("--out_dir", required=True, help="Directory to save outputs")
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    df = load_dataset(args.csv_path, cfg=DATASET_CONFIG)
    df = engineer_features(df, cfg=DATASET_CONFIG)

    summary = summarize_dataframe(df)
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        for k, v in summary.items():
            f.write(f"{k}:\n{v}\n\n")

    # Plots
    if DATASET_CONFIG.yield_col in df.columns:
        plot_histogram(df, DATASET_CONFIG.yield_col, out_path=os.path.join(args.out_dir, "yield_dist.png"))

    if DATASET_CONFIG.rainfall_col in df.columns and DATASET_CONFIG.yield_col in df.columns:
        plot_scatter(
            df, DATASET_CONFIG.rainfall_col, DATASET_CONFIG.yield_col, out_path=os.path.join(args.out_dir, "yield_vs_rainfall.png")
        )

    if DATASET_CONFIG.fertilizer_col in df.columns and DATASET_CONFIG.yield_col in df.columns:
        plot_scatter(
            df, DATASET_CONFIG.fertilizer_col, DATASET_CONFIG.yield_col, out_path=os.path.join(args.out_dir, "yield_vs_fertilizer.png")
        )

    if DATASET_CONFIG.crop_col in df.columns and DATASET_CONFIG.yield_col in df.columns:
        plot_box_by_category(
            df, DATASET_CONFIG.yield_col, DATASET_CONFIG.crop_col, out_path=os.path.join(args.out_dir, "yield_by_crop.png")
        )

    if DATASET_CONFIG.season_col in df.columns and DATASET_CONFIG.yield_col in df.columns:
        plot_box_by_category(
            df, DATASET_CONFIG.yield_col, DATASET_CONFIG.season_col, out_path=os.path.join(args.out_dir, "yield_by_season.png")
        )

    if DATASET_CONFIG.state_col in df.columns and DATASET_CONFIG.yield_col in df.columns:
        plot_box_by_category(
            df, DATASET_CONFIG.yield_col, DATASET_CONFIG.state_col, out_path=os.path.join(args.out_dir, "yield_by_state.png")
        )


if __name__ == "__main__":
    main()