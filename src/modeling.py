from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, r2_score, mean_squared_error, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .config import DATASET_CONFIG, MODEL_CONFIG, DatasetConfig, ModelingConfig
from .preprocessing import build_preprocessor


def build_regressor(model_name: str, random_state: int) -> object:
    if model_name == "dt":
        return DecisionTreeRegressor(random_state=random_state)
    if model_name == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)
    raise ValueError("Unknown regressor. Use 'dt' or 'rf'.")


def build_classifier(model_name: str, random_state: int) -> object:
    if model_name == "dt":
        return DecisionTreeClassifier(random_state=random_state)
    if model_name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1)
    raise ValueError("Unknown classifier. Use 'dt' or 'rf'.")


def train_regression(
    df: pd.DataFrame,
    target_col: str,
    model_name: str = "rf",
    cfg: DatasetConfig = DATASET_CONFIG,
    mcfg: ModelingConfig = MODEL_CONFIG,
) -> Tuple[Pipeline, Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Train a regression pipeline with preprocessing and model.
    Returns (pipeline, metrics, cv_scores, y_test, y_pred).
    """
    df = df.copy()
    df = df.dropna(subset=[target_col])

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(float)

    preprocessor, _, _ = build_preprocessor(df, target=target_col, cfg=cfg)
    model = build_regressor(model_name, random_state=mcfg.random_state)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=mcfg.test_size, random_state=mcfg.random_state
    )

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=mcfg.cv_folds, scoring="r2", n_jobs=-1)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    metrics = {"rmse": rmse, "r2": r2}
    return pipe, metrics, cv_scores, y_test.to_numpy(), preds


def train_classification(
    df: pd.DataFrame,
    label_col: str,
    model_name: str = "rf",
    cfg: DatasetConfig = DATASET_CONFIG,
    mcfg: ModelingConfig = MODEL_CONFIG,
) -> Tuple[Pipeline, Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Train a classification pipeline with preprocessing and model.
    Returns (pipeline, metrics, cv_scores, y_test, y_pred).
    """
    df = df.copy()
    df = df.dropna(subset=[label_col])

    X = df.drop(columns=[label_col])
    y = df[label_col].astype(str)

    preprocessor, _, _ = build_preprocessor(df, target=label_col, cfg=cfg)
    model = build_classifier(model_name, random_state=mcfg.random_state)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=mcfg.test_size, random_state=mcfg.random_state, stratify=y
    )

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=mcfg.cv_folds, scoring="f1_macro", n_jobs=-1)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))

    metrics = {"accuracy": acc, "f1_macro": f1}
    return pipe, metrics, cv_scores, y_test.to_numpy(), preds