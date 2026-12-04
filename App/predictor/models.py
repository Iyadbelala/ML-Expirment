"""Model registry and numpy inference for the trained classifiers.

The models were trained on Kaggle (SGD and random forest with scikit-learn 1.6.1, MLP
with PyTorch). Instead of unpickling those objects at runtime, which ties the app to
exact library versions, `App/scripts/` exports their weights (or trees) once to `.npz`
files and the classes below reproduce the original `predict_proba` with numpy alone.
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


class RandomForest:
    """`RandomForestClassifier` with 100 trees, from the Stage 5-6 random-forest run.

    `scripts/export_rf.py` flattens the fitted trees into arrays. An internal node holds
    a feature, a threshold and two child references: a reference r >= 0 is internal node
    r, and r < 0 is leaf ~r. `roots` holds each tree's first reference. Each leaf keeps
    the class shares of its training samples, stored sparsely (CSR: leaf_ptr, leaf_class,
    leaf_proba).

    `predict_proba` follows scikit-learn: X is cast to float32, a sample goes left when
    X[feature] <= threshold, and the forest's score for a class is the mean of that
    class's share in the leaf each tree reaches.
    """

    CHUNK = 4096  # rows per batch, which bounds memory on large inputs

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.roots = np.asarray(arrays["roots"], dtype=np.int64)
        self.feature = np.asarray(arrays["feature"], dtype=np.intp)
        self.threshold = np.asarray(arrays["threshold"], dtype=np.float64)
        self.left = np.asarray(arrays["left"], dtype=np.int64)
        self.right = np.asarray(arrays["right"], dtype=np.int64)
        self.leaf_ptr = np.asarray(arrays["leaf_ptr"], dtype=np.int64)
        self.leaf_class = np.asarray(arrays["leaf_class"], dtype=np.intp)
        self.leaf_proba = np.asarray(arrays["leaf_proba"], dtype=np.float64)

    @classmethod
    def load(cls, path: Path) -> RandomForest:
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    @property
    def n_trees(self) -> int:
        return len(self.roots)

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Leaf reached in every tree, shape (n_samples, n_trees)."""
        X = np.asarray(X, dtype=np.float32).astype(np.float64)
        if np.isnan(X).any():
            raise ValueError("RandomForest expects inputs without NaN.")
        node = np.tile(self.roots, (len(X), 1))
        rows = np.broadcast_to(np.arange(len(X))[:, None], node.shape)
        active = node >= 0
        while active.any():
            n = node[active]
            go_left = X[rows[active], self.feature[n]] <= self.threshold[n]
            node[active] = np.where(go_left, self.left[n], self.right[n])
            active = node >= 0
        return ~node

    def _proba(self, X: np.ndarray) -> np.ndarray:
        leaves = self.apply(X).ravel()
        start = self.leaf_ptr[leaves]
        length = self.leaf_ptr[leaves + 1] - start
        # Positions of every stored (class, share) pair of every reached leaf.
        offsets = np.repeat(start - np.cumsum(length) + length, length) + np.arange(length.sum())
        sample = np.repeat(np.arange(len(leaves)) // self.n_trees, length)
        flat = sample * N_CLASSES + self.leaf_class[offsets]
        total = np.bincount(flat, weights=self.leaf_proba[offsets], minlength=len(X) * N_CLASSES)
        return total.reshape(len(X), N_CLASSES) / self.n_trees

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.vstack([self._proba(X[i:i + self.CHUNK]) for i in range(0, len(X), self.CHUNK)])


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
    "rf": ModelSpec(
        key="rf",
        name="Random Forest",
        short="RF",
        pipelines=("A", "B"),
        loader=RandomForest,
        file_pattern="rf_{p}.npz",
        how_to_enable="python App/scripts/export_rf.py "
                      "results/figures/Random_forest_delivrebles.zip",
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
