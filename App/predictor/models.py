"""Model registry and numpy inference for the trained classifiers.

The models were trained on Kaggle (SGD with scikit-learn 1.6.1, MLP with PyTorch).
Instead of unpickling those objects at runtime, which ties the app to exact library
versions, `App/scripts/` exports their weights once to `.npz` files and the forward
passes below reproduce the original `predict_proba` with numpy alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from predictor import ARTIFACTS_DIR

MODELS_DIR = ARTIFACTS_DIR / "models"
N_CLASSES = 99


def code_for_index(index: int) -> int:
    """label_mapping.joblib maps violation code c to class index c - 1."""
    return int(index) + 1


class SGDLogisticRegression:
    """`SGDClassifier(loss="log_loss")`: 99 one-vs-rest logistic models.

    `predict_proba` reproduces scikit-learn's `_predict_proba_lr`: a sigmoid per class,
    then normalised so the 99 scores sum to 1.
    """

    def __init__(self, coef: np.ndarray, intercept: np.ndarray):
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = np.asarray(intercept, dtype=np.float64)

    @classmethod
    def load(cls, path: Path) -> SGDLogisticRegression:
        with np.load(path) as z:
            return cls(z["coef"], z["intercept"])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(np.asarray(X, dtype=np.float64) @ self.coef.T + self.intercept, -500, 500)
        p = 1.0 / (1.0 + np.exp(-z))
        return p / p.sum(axis=1, keepdims=True)


class MLPClassifier:
    """The 229 -> 1024 -> 512 -> 99 network from 05-06-MLP-Final-Neutral.ipynb.

    Eval-mode forward pass: standardise with the stored mu/sd buffers, then
    Linear -> BatchNorm (running stats) -> ReLU twice (dropout is off at inference),
    a final Linear, and softmax over the 99 logits.
    """

    BN_EPS = 1e-5  # PyTorch BatchNorm1d default

    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}

    @classmethod
    def load(cls, path: Path) -> MLPClassifier:
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    def _batchnorm(self, h: np.ndarray, prefix: str) -> np.ndarray:
        w = self.w
        scale = w[f"{prefix}.weight"] / np.sqrt(w[f"{prefix}.running_var"] + self.BN_EPS)
        return (h - w[f"{prefix}.running_mean"]) * scale + w[f"{prefix}.bias"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        w = self.w
        h = (np.asarray(X, dtype=np.float64) - w["mu"]) / w["sd"]
        h = np.maximum(self._batchnorm(h @ w["net.0.weight"].T + w["net.0.bias"], "net.1"), 0)
        h = np.maximum(self._batchnorm(h @ w["net.4.weight"].T + w["net.4.bias"], "net.5"), 0)
        logits = h @ w["net.8.weight"].T + w["net.8.bias"]
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    short: str
    pipelines: tuple[str, ...]
    loader: type
    file_pattern: str
    how_to_enable: str

    def path(self, pipeline: str) -> Path:
        return MODELS_DIR / self.file_pattern.format(p=pipeline)

    def is_available(self, pipeline: str) -> bool:
        return self.path(pipeline).is_file()

    def any_available(self) -> bool:
        return any(self.is_available(p) for p in self.pipelines)


MODELS: dict[str, ModelSpec] = {
    "sgd": ModelSpec(
        key="sgd",
        name="SGD Logistic Regression",
        short="SGD",
        pipelines=("A", "B", "C"),
        loader=SGDLogisticRegression,
        file_pattern="sgd_{p}.npz",
        how_to_enable="python App/scripts/export_artifacts.py",
    ),
    "mlp": ModelSpec(
        key="mlp",
        name="Multilayer Perceptron",
        short="MLP",
        pipelines=("A", "B"),
        loader=MLPClassifier,
        file_pattern="mlp_{p}.npz",
        how_to_enable="python App/scripts/export_mlp.py path/to/mlp_final_results.zip",
    ),
}


@cache
def load_model(key: str, pipeline: str):
    spec = MODELS[key]
    return spec.loader.load(spec.path(pipeline))


@dataclass(frozen=True)
class Candidate:
    code: int
    score: float


def predict(key: str, pipeline: str, x: np.ndarray, top_k: int = 5) -> list[Candidate]:
    """Top-k violation codes for one encoded ticket, highest score first."""
    proba = load_model(key, pipeline).predict_proba(x)[0]
    order = np.argsort(proba)[::-1][:top_k]
    return [Candidate(code_for_index(i), float(proba[i])) for i in order]
