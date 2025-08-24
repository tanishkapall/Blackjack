from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DATASET_CONFIG, DatasetConfig


def engineer_features(df: pd.DataFrame, cfg: DatasetConfig = DATASET_CONFIG) -> pd.DataFrame:
    """
    Create lightweight engineered features when inputs are present.
    - fertilizer_per_ha = Fertilizer / Area
    - rainfall_to_fertilizer_ratio = Rainfall / (Fertilizer + 1e-6)
    """
    area_col = cfg.area_col
    fert_col = cfg.fertilizer_col
    rain_col = cfg.rainfall_col

    df = df.copy()
    if fert_col in df.columns and area_col in df.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            df["fertilizer_per_ha"] = np.where(df[area_col] > 0, df[fert_col] / df[area_col], np.nan)
    if rain_col in df.columns and fert_col in df.columns:
        df["rainfall_to_fertilizer_ratio"] = df[rain_col] / (df[fert_col].replace(0, np.nan) + 1e-6)
    return df


def build_preprocessor(
    df: pd.DataFrame,
    target: Optional[str] = None,
    cfg: DatasetConfig = DATASET_CONFIG,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Build a ColumnTransformer that imputes and scales numeric features and one-hot encodes categoricals.
    Returns (preprocessor, categorical_cols, numeric_cols).
    """
    from .data_loading import select_feature_groups

    categorical_cols, numeric_cols = select_feature_groups(df, cfg)

    if target and target in numeric_cols:
        numeric_cols = [c for c in numeric_cols if c != target]
    if target and target in categorical_cols:
        categorical_cols = [c for c in categorical_cols if c != target]

    numeric_processor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_processor = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_processor, numeric_cols),
            ("cat", categorical_processor, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor, categorical_cols, numeric_cols


def create_resilience_labels(
    df: pd.DataFrame,
    cfg: DatasetConfig = DATASET_CONFIG,
    low_quantile: float = 0.33,
    high_quantile: float = 0.66,
    label_col: str = "Resilience",
) -> pd.DataFrame:
    """
    Create categorical labels based on yield quantiles: Low, Medium, High.
    """
    if cfg.yield_col not in df.columns:
        raise ValueError("Yield column not found for label creation.")

    df = df.copy()
    y = df[cfg.yield_col].astype(float)
    q_low = np.nanquantile(y, low_quantile)
    q_high = np.nanquantile(y, high_quantile)

    def bucketize(v: float) -> str:
        if np.isnan(v):
            return np.nan  # Will be imputed/filtered later
        if v <= q_low:
            return "Low"
        if v >= q_high:
            return "High"
        return "Medium"

    df[label_col] = y.apply(bucketize)
    return df


# Local import to avoid circular import in type checking
from sklearn.pipeline import Pipeline  # noqa: E402