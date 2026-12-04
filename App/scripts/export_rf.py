"""Convert the random-forest models from the Stage 5-6 run into numpy arrays for the app.

The run saves random_forest_{A,B}_model.joblib (scikit-learn 1.6.1) next to
random_forest_{A,B}_results.csv and _per_class.csv in one deliverables zip. A copy sits
in results/figures/; to re-export, or after retraining, run:

    python App/scripts/export_rf.py results/figures/Random_forest_delivrebles.zip
    # or point at an unzipped folder that holds the same files

joblib and scikit-learn are needed for this one-off conversion only; the app walks the
trees in numpy. The script checks that the numpy forest matches scikit-learn's
predict_proba before writing anything. The results CSVs are copied unchanged, renamed
to the app's rf_{p}_*.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from export_mlp import Source  # noqa: E402

from predictor.features import CATEGORICAL_COLUMNS, NUMERICAL_COLUMNS  # noqa: E402
from predictor.models import MODELS, N_CLASSES, RandomForest  # noqa: E402

ARTIFACTS = APP_DIR / "artifacts"
N_FEATURES = 229
LEAF_DTYPE = np.float32  # class shares; scikit-learn keeps float64


def flatten(forest) -> dict[str, np.ndarray]:
    """The fitted trees as the arrays RandomForest reads (see its docstring)."""
    roots, feature, threshold, left, right = [], [], [], [], []
    leaf_counts, leaf_class, leaf_proba = [], [], []
    n_internal = n_leaves = 0
    for est in forest.estimators_:
        t = est.tree_
        is_leaf = t.children_left == -1
        internal, leaves = np.flatnonzero(~is_leaf), np.flatnonzero(is_leaf)
        ref = np.empty(t.node_count, dtype=np.int64)
        ref[internal] = n_internal + np.arange(len(internal))
        ref[leaves] = ~(n_leaves + np.arange(len(leaves)))

        roots.append(ref[0])
        feature.append(t.feature[internal])
        threshold.append(t.threshold[internal])
        left.append(ref[t.children_left[internal]])
        right.append(ref[t.children_right[internal]])

        shares = t.value[leaves, 0, :]
        sums = shares.sum(axis=1, keepdims=True)
        shares = shares / np.where(sums == 0, 1.0, sums)
        rows, cols = np.nonzero(shares)
        leaf_counts.append(np.bincount(rows, minlength=len(leaves)))
        leaf_class.append(cols)
        leaf_proba.append(shares[rows, cols])

        n_internal += len(internal)
        n_leaves += len(leaves)

    counts = np.concatenate(leaf_counts)
    return {
        "roots": np.array(roots, dtype=np.int32),
        "feature": np.concatenate(feature).astype(np.uint8),
        "threshold": np.concatenate(threshold).astype(np.float64),
        "left": np.concatenate(left).astype(np.int32),
        "right": np.concatenate(right).astype(np.int32),
        "leaf_ptr": np.concatenate([[0], np.cumsum(counts)]).astype(np.int32),
        "leaf_class": np.concatenate(leaf_class).astype(np.uint8),
        "leaf_proba": np.concatenate(leaf_proba).astype(LEAF_DTYPE),
    }


def check_inputs(rng: np.random.Generator) -> np.ndarray:
    """Rows shaped like the app's: one column per categorical group, a cyclic hour or
    the missing-hour flag. Plus random sparse rows to reach unusual branches."""
    names = json.loads((ARTIFACTS / "feature_names.json").read_text())
    groups = [[i for i, n in enumerate(names) if n.startswith(f"{c}_")] for c in CATEGORICAL_COLUMNS]
    sin, cos, missing = (names.index(c) for c in NUMERICAL_COLUMNS)

    n = 4000
    X = np.zeros((n, len(names)), dtype=np.float32)
    for cols in groups:
        X[np.arange(n), rng.choice(cols, n)] = 1
    angle = 2 * np.pi * rng.integers(0, 24 * 60, n) / (24 * 60)
    X[:, sin], X[:, cos] = np.sin(angle), np.cos(angle)
    no_hour = rng.random(n) < 0.02
    X[no_hour, sin] = X[no_hour, cos] = 0
    X[no_hour, missing] = 1

    noise = (rng.random((1000, len(names))) < 0.04).astype(np.float32)
    noise[:, [sin, cos]] = rng.uniform(-1, 1, (1000, 2))
    return np.vstack([X, noise])


def main() -> int:
    parser = argparse.ArgumentParser(description="Export random-forest trees for the Streamlit app.")
    parser.add_argument("source", type=Path, help="the deliverables zip or its unzipped folder")
    args = parser.parse_args()

    try:
        import joblib
        import sklearn
    except ImportError:
        print("This conversion needs scikit-learn and joblib (the app itself does not).")
        return 1
    if not args.source.exists():
        print(f"{args.source} not found.")
        return 1

    source = Source(args.source)
    (ARTIFACTS / "models").mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    manifest: dict[str, dict] = {}
    exported = 0

    for p in MODELS["rf"].pipelines:
        model_name = f"random_forest_{p}_model.joblib"
        raw = source.read(model_name)
        if raw is None:
            print(f"Pipeline {p}: no {model_name} in {args.source}, skipped.")
            continue
        with warnings.catch_warnings():
            # Trained with scikit-learn 1.6.1; the check below is what vouches for the trees.
            warnings.simplefilter("ignore", category=UserWarning)
            forest = joblib.load(io.BytesIO(raw))

        if type(forest).__name__ != "RandomForestClassifier":
            print(f"Pipeline {p}: {model_name} holds a {type(forest).__name__}, not a random forest.")
            return 1
        if forest.n_features_in_ != N_FEATURES or not np.array_equal(forest.classes_, np.arange(N_CLASSES)):
            print(f"Pipeline {p}: expected {N_FEATURES} features and classes 0-{N_CLASSES - 1}.")
            return 1

        arrays = flatten(forest)
        X = check_inputs(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            reference = forest.predict_proba(X)
        ours = RandomForest(arrays).predict_proba(X)
        gap = float(np.abs(reference - ours).max())
        top5 = np.array_equal(np.argsort(-reference, 1, kind="stable")[:, :5],
                              np.argsort(-ours, 1, kind="stable")[:, :5])
        if gap > 1e-5 or not np.array_equal(reference.argmax(1), ours.argmax(1)):
            print(f"Pipeline {p}: numpy forest differs from scikit-learn (max gap {gap:.2e}).")
            return 1

        out = ARTIFACTS / "models" / f"rf_{p}.npz"
        np.savez_compressed(out, **arrays)
        params = forest.get_params()
        manifest[f"models/rf_{p}.npz"] = {
            "source": source.label(model_name),
            "sha256_source": hashlib.sha256(raw).hexdigest(),
            "estimator": (
                f"RandomForestClassifier(n_estimators={params['n_estimators']}, "
                f"max_features={params['max_features']!r}, max_samples={params['max_samples']}, "
                f"min_samples_leaf={params['min_samples_leaf']}), "
                f"{len(arrays['feature']) + len(arrays['leaf_ptr']) - 1:,} nodes "
                f"(numpy forest matches scikit-learn {sklearn.__version__}, max gap {gap:.1e}"
                f"{', same top 5' if top5 else ''})"
            ),
        }
        for suffix in ("results.csv", "per_class.csv"):
            data = source.read(f"random_forest_{p}_{suffix}")
            if data is not None:
                (ARTIFACTS / "results" / f"rf_{p}_{suffix}").write_bytes(data)
                manifest[f"results/rf_{p}_{suffix}"] = {
                    "source": source.label(f"random_forest_{p}_{suffix}"),
                    "sha256_source": hashlib.sha256(data).hexdigest(),
                }
        size = out.stat().st_size / 2**20
        print(f"Pipeline {p}: exported models/rf_{p}.npz ({size:.0f} MiB; matches scikit-learn, "
              f"max gap {gap:.1e}{', same top 5' if top5 else ''})")
        exported += 1

    if exported:
        manifest_path = ARTIFACTS / "manifest.json"
        existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        manifest_path.write_text(json.dumps({**existing, **manifest}, indent=2) + "\n")
        print("Restart the Streamlit app to load the random forest.")
    return 0 if exported else 1


if __name__ == "__main__":
    sys.exit(main())
