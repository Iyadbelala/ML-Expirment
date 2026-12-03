"""Export the trained SGD models and shared preprocessing artifacts into App/artifacts.

Sources (committed by the SGD notebooks under results/figures/):
    SGD_AB_Complete_Final_Backup.zip   pipelines A and B + preprocessing_artifacts/
    SGD_Pipeline_C_COMPLETE.zip        pipeline C

The models were pickled with scikit-learn 1.6.1 on Kaggle. Later scikit-learn releases
cannot unpickle them (a private Cython loss class moved), so this script loads them with
a tolerant unpickler that only stubs that one class, checks every assumption the app
relies on, and keeps only what inference needs: coef_ and intercept_. The app then runs
on numpy alone, with any scikit-learn version or none.

Usage, from the repository root:
    python App/scripts/export_artifacts.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
from joblib import numpy_pickle

APP_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = APP_DIR.parent
ARTIFACTS = APP_DIR / "artifacts"
FIGURES = REPO_DIR / "results" / "figures"

AB_ZIP = FIGURES / "SGD_AB_Complete_Final_Backup.zip"
C_ZIP = FIGURES / "SGD_Pipeline_C_COMPLETE.zip"

SOURCES = {
    "A": (AB_ZIP, "final_pipeline_A/", "sgd_A"),
    "B": (AB_ZIP, "final_pipeline_B/", "sgd_B"),
    "C": (C_ZIP, "", "sgd_C"),
}

# Only these unresolvable pickle references may be stubbed. Anything else fails loudly.
STUBBABLE_MODULES = {"_loss"}


class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def _stub_factory(*args, **kwargs):
    return _Stub()


@contextlib.contextmanager
def tolerant_unpickling():
    original = numpy_pickle.NumpyUnpickler.find_class

    def find_class(self, module, name):
        try:
            return original(self, module, name)
        except (ModuleNotFoundError, AttributeError):
            if module.split(".")[0] not in STUBBABLE_MODULES:
                raise
            return _stub_factory if name.startswith("__pyx_unpickle") else _Stub

    numpy_pickle.NumpyUnpickler.find_class = find_class
    try:
        yield
    finally:
        numpy_pickle.NumpyUnpickler.find_class = original


def _read(archive: zipfile.ZipFile, member: str) -> bytes:
    return archive.read(member)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    for path in (AB_ZIP, C_ZIP):
        if not path.is_file():
            print(f"Missing {path.relative_to(REPO_DIR)}. Pull the latest main first.")
            return 1

    (ARTIFACTS / "models").mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results").mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    # Shared preprocessing artifacts.
    with zipfile.ZipFile(AB_ZIP) as z:
        names_raw = _read(z, "preprocessing_artifacts/feature_names.joblib")
        labels_raw = _read(z, "preprocessing_artifacts/label_mapping.joblib")
    feature_names = joblib.load(io.BytesIO(names_raw))
    label_mapping = joblib.load(io.BytesIO(labels_raw))

    assert isinstance(feature_names, list) and len(feature_names) == 229, "expected 229 features"
    assert label_mapping["label_mapping"] == {c: c - 1 for c in range(1, 100)}, (
        "label mapping is no longer code -> code - 1; update predictor.models.code_for_index"
    )
    (ARTIFACTS / "feature_names.json").write_text(json.dumps(feature_names, indent=1) + "\n")
    manifest["feature_names.json"] = {
        "source": f"{AB_ZIP.name}:preprocessing_artifacts/feature_names.joblib",
        "sha256_source": _sha256(names_raw),
    }
    print(f"feature_names.json      {len(feature_names)} encoded columns")

    # Models, per-class metrics and overall test results.
    for pipeline, (zip_path, folder, stem) in SOURCES.items():
        with zipfile.ZipFile(zip_path) as z:
            model_raw = _read(z, f"{folder}{stem}_model.joblib")
            for suffix in ("results.csv", "per_class.csv"):
                data = _read(z, f"{folder}{stem}_{suffix}")
                (ARTIFACTS / "results" / f"{stem}_{suffix}").write_bytes(data)
                manifest[f"results/{stem}_{suffix}"] = {
                    "source": f"{zip_path.name}:{folder}{stem}_{suffix}",
                    "sha256_source": _sha256(data),
                }

        # The version warning is the expected 1.6.1 -> current mismatch; only the
        # weight arrays are kept, and the asserts below check them.
        with tolerant_unpickling(), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            model = joblib.load(io.BytesIO(model_raw))

        assert type(model).__name__ == "SGDClassifier", type(model)
        assert model.loss == "log_loss", model.loss
        assert model.coef_.shape == (99, 229), model.coef_.shape
        assert model.intercept_.shape == (99,), model.intercept_.shape
        assert np.array_equal(model.classes_, np.arange(99)), "classes_ must be indices 0..98"

        out = ARTIFACTS / "models" / f"sgd_{pipeline}.npz"
        np.savez_compressed(out, coef=model.coef_, intercept=model.intercept_)
        manifest[f"models/sgd_{pipeline}.npz"] = {
            "source": f"{zip_path.name}:{folder}{stem}_model.joblib",
            "sha256_source": _sha256(model_raw),
            "estimator": "SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-6)",
        }
        print(f"models/sgd_{pipeline}.npz        coef {model.coef_.shape}, intercept (99,)")

    # Keep entries other scripts recorded (export_mlp.py adds the MLP files).
    manifest_path = ARTIFACTS / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    manifest_path.write_text(json.dumps({**existing, **manifest}, indent=2) + "\n")
    print(f"\nWrote {len(manifest)} artifacts to {ARTIFACTS.relative_to(REPO_DIR)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
