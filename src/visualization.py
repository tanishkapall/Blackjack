from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from .config import DATASET_CONFIG, DatasetConfig


def plot_histogram(df: pd.DataFrame, column: str, out_path: Optional[str] = None):
    plt.figure(figsize=(6, 4))
    sns.histplot(df[column].dropna(), kde=True)
    plt.title(f"Distribution of {column}")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_scatter(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None, out_path: Optional[str] = None):
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, alpha=0.7, s=20)
    plt.title(f"{y} vs {x}")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_box_by_category(df: pd.DataFrame, value_col: str, category_col: str, out_path: Optional[str] = None):
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x=category_col, y=value_col)
    plt.xticks(rotation=45, ha="right")
    plt.title(f"{value_col} by {category_col}")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()