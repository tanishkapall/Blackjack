from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import Pipeline


def plot_predicted_vs_actual(y_true, y_pred, out_path: Optional[str] = None):
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true, y=y_pred, s=20, alpha=0.7)
    line_min = float(np.nanmin([np.nanmin(y_true), np.nanmin(y_pred)]))
    line_max = float(np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)]))
    plt.plot([line_min, line_max], [line_min, line_max], color="red", linestyle="--", linewidth=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Predicted vs Actual")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(y_true, y_pred, labels: Optional[Sequence[str]] = None, out_path: Optional[str] = None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def get_feature_names_from_preprocessor(pipeline: Pipeline) -> List[str]:
    prep = pipeline.named_steps.get("prep")
    if prep is None:
        return []
    try:
        names = list(prep.get_feature_names_out())
        return names
    except Exception:
        return []


def get_feature_importances(pipeline: Pipeline) -> Tuple[List[str], np.ndarray]:
    names = get_feature_names_from_preprocessor(pipeline)
    model = pipeline.named_steps.get("model")
    if model is None:
        return names, np.array([])
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return names, np.array([])
    return names, np.asarray(importances)


def plot_feature_importances(pipeline: Pipeline, top_k: int = 20, out_path: Optional[str] = None):
    names, importances = get_feature_importances(pipeline)
    if importances.size == 0 or not names:
        return
    idx = np.argsort(importances)[::-1][:top_k]
    names_top = [names[i] for i in idx]
    imps_top = importances[idx]
    plt.figure(figsize=(8, max(4, int(len(names_top) * 0.3))))
    sns.barplot(x=imps_top, y=names_top, orient="h")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()