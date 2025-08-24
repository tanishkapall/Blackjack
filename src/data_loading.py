from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DATASET_CONFIG, DatasetConfig


def _normalize_column(col: str) -> str:
    return col.strip().lower().replace(" ", "_")


def standardize_columns(df: pd.DataFrame, cfg: DatasetConfig = DATASET_CONFIG) -> pd.DataFrame:
    """
    Map various dataset column name variants to standardized names defined in cfg.
    Does not drop unknown columns; just renames known synonyms.
    """
    mapping: Dict[str, str] = {}
    for col in df.columns:
        norm = _normalize_column(col)
        if norm in cfg.synonyms:
            mapping[col] = cfg.synonyms[norm]
    if mapping:
        df = df.rename(columns=mapping)
    return df


def compute_yield_if_missing(df: pd.DataFrame, cfg: DatasetConfig = DATASET_CONFIG) -> pd.DataFrame:
    """
    If yield is missing but area and production are present, compute Yield = Production / Area.
    """
    yield_col, area_col, prod_col = cfg.yield_col, cfg.area_col, cfg.production_col
    if yield_col not in df.columns and {area_col, prod_col}.issubset(df.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            df[yield_col] = np.where(df[area_col] > 0, df[prod_col] / df[area_col], np.nan)
    return df


def load_dataset(csv_path: str, cfg: DatasetConfig = DATASET_CONFIG) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    df = standardize_columns(df, cfg)
    df = compute_yield_if_missing(df, cfg)
    return df


def summarize_dataframe(df: pd.DataFrame) -> Dict[str, object]:
    """Return a dictionary with head, dtypes, and basic stats for lightweight reporting."""
    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_percents": (df.isna().mean() * 100).round(2).to_dict(),
        "describe_numeric": df.select_dtypes(include=[np.number]).describe().to_dict(),
    }
    return summary


def select_feature_groups(
    df: pd.DataFrame,
    cfg: DatasetConfig = DATASET_CONFIG,
) -> Tuple[List[str], List[str]]:
    """
    Identify categorical and numeric columns for modeling. Uses standard names when present; otherwise
    auto-detects reasonable candidates.
    Returns (categorical_cols, numeric_cols)
    """
    categorical_candidates = []
    for col in [cfg.state_col, cfg.season_col, cfg.crop_col]:
        if col in df.columns:
            categorical_candidates.append(col)

    # Auto-detect additional categorical columns (object or category)
    for col, dtype in df.dtypes.items():
        if dtype == "object" or str(dtype).startswith("category"):
            if col not in categorical_candidates:
                categorical_candidates.append(col)

    # Numeric columns
    numeric_candidates = list(df.select_dtypes(include=[np.number]).columns)

    # Exclude target from features if present
    if cfg.yield_col in numeric_candidates:
        numeric_candidates.remove(cfg.yield_col)

    return categorical_candidates, numeric_candidates