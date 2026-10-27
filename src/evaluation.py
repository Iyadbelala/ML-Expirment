"""One evaluate() for every model, plus the experiment log."""

import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn import metrics

from src.config import EXPERIMENTS_LOG, TASK


def evaluate(y_true, y_pred, y_proba=None, task: str = TASK) -> dict:
    """Compute the agreed metrics. Never accuracy alone on imbalanced data."""
    if task == "classification":
        scores = {
            "f1_macro": metrics.f1_score(y_true, y_pred, average="macro"),
            "precision_macro": metrics.precision_score(y_true, y_pred, average="macro"),
            "recall_macro": metrics.recall_score(y_true, y_pred, average="macro"),
            "accuracy": metrics.accuracy_score(y_true, y_pred),
        }
        if y_proba is not None:
            proba = y_proba[:, 1] if y_proba.ndim == 2 and y_proba.shape[1] == 2 else y_proba
            scores["roc_auc"] = metrics.roc_auc_score(
                y_true, proba, multi_class="ovr", average="macro"
            )
        return scores
    if task == "regression":
        return {
            "mae": metrics.mean_absolute_error(y_true, y_pred),
            "rmse": float(np.sqrt(metrics.mean_squared_error(y_true, y_pred))),
            "r2": metrics.r2_score(y_true, y_pred),
        }
    raise ValueError(f"Unknown task: {task!r}")


def log_experiment(
    pipeline: str,
    model: str,
    scores: dict,
    runtime_s: float,
    author: str,
    params: dict | None = None,
    split: str = "val",
) -> None:
    """Append one row to results/experiments.csv."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "pipeline": pipeline,
        "model": model,
        "split": split,
        **scores,
        "runtime_s": round(runtime_s, 2),
        "params": params or {},
        "author": author,
        "commit": commit,
    }
    EXPERIMENTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    log = pd.read_csv(EXPERIMENTS_LOG) if EXPERIMENTS_LOG.exists() else pd.DataFrame()
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(EXPERIMENTS_LOG, index=False)
