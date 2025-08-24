#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import DATASET_CONFIG, MODEL_CONFIG
from src.data_loading import load_dataset
from src.preprocessing import engineer_features
from src.modeling import train_regression
from src.evaluation import plot_predicted_vs_actual, plot_feature_importances


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Train regression model for yield prediction.")
    parser.add_argument("--csv_path", required=True, help="Absolute path to dataset CSV")
    parser.add_argument("--model", default="rf", choices=["dt", "rf"], help="Model type")
    parser.add_argument("--test_size", type=float, default=MODEL_CONFIG.test_size)
    parser.add_argument("--cv", type=int, default=MODEL_CONFIG.cv_folds)
    parser.add_argument("--out_dir", required=True, help="Directory to save outputs")
    parser.add_argument("--save_path", default="models/regressor.joblib", help="Where to save trained model")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(os.path.dirname(args.save_path))

    # Override global config with CLI where relevant
    from src.config import MODEL_CONFIG as GLOBAL_MODEL_CONFIG
    GLOBAL_MODEL_CONFIG.test_size = args.test_size
    GLOBAL_MODEL_CONFIG.cv_folds = args.cv

    df = load_dataset(args.csv_path, cfg=DATASET_CONFIG)
    df = engineer_features(df, cfg=DATASET_CONFIG)

    pipe, metrics, cv_scores, y_test, y_pred = train_regression(
        df, target_col=DATASET_CONFIG.yield_col, model_name=args.model
    )

    # Evaluate and save outputs
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump({"metrics": metrics, "cv_r2_scores": list(map(float, cv_scores))}, f, indent=2)

    # Predicted vs actual plot from returned split
    plot_predicted_vs_actual(y_test, y_pred, out_path=os.path.join(args.out_dir, "pred_vs_actual.png"))
    plot_feature_importances(pipe, top_k=25, out_path=os.path.join(args.out_dir, "feature_importances.png"))

    # Save the trained model
    joblib.dump(pipe, args.save_path)


if __name__ == "__main__":
    main()