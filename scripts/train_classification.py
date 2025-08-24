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
from src.preprocessing import engineer_features, create_resilience_labels
from src.modeling import train_classification
from src.evaluation import plot_confusion_matrix, plot_feature_importances


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Train classification model for resilience categories.")
    parser.add_argument("--csv_path", required=True, help="Absolute path to dataset CSV")
    parser.add_argument("--model", default="rf", choices=["dt", "rf"], help="Model type")
    parser.add_argument("--test_size", type=float, default=MODEL_CONFIG.test_size)
    parser.add_argument("--cv", type=int, default=MODEL_CONFIG.cv_folds)
    parser.add_argument("--quantiles", nargs=2, type=float, default=[0.33, 0.66], help="Low and high quantiles for labels")
    parser.add_argument("--out_dir", required=True, help="Directory to save outputs")
    parser.add_argument("--save_path", default="models/classifier.joblib", help="Where to save trained model")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(os.path.dirname(args.save_path))

    # Override global config
    from src.config import MODEL_CONFIG as GLOBAL_MODEL_CONFIG
    GLOBAL_MODEL_CONFIG.test_size = args.test_size
    GLOBAL_MODEL_CONFIG.cv_folds = args.cv

    df = load_dataset(args.csv_path, cfg=DATASET_CONFIG)
    df = engineer_features(df, cfg=DATASET_CONFIG)
    df = create_resilience_labels(df, cfg=DATASET_CONFIG, low_quantile=args.quantiles[0], high_quantile=args.quantiles[1])

    pipe, metrics, cv_scores, y_test, y_pred = train_classification(
        df, label_col="Resilience", model_name=args.model
    )

    # Save metrics and plots
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump({"metrics": metrics, "cv_f1_macro_scores": list(map(float, cv_scores))}, f, indent=2)

    plot_confusion_matrix(y_test, y_pred, out_path=os.path.join(args.out_dir, "confusion_matrix.png"))
    plot_feature_importances(pipe, top_k=25, out_path=os.path.join(args.out_dir, "feature_importances.png"))

    # Save model
    joblib.dump(pipe, args.save_path)


if __name__ == "__main__":
    main()