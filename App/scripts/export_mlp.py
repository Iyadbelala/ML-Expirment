"""Convert the MLP checkpoints from the Kaggle run into numpy weights for the app.

05-06-MLP-Final-Neutral.ipynb saves its outputs to /kaggle/working/mlp_final_results.zip
(mlp_{A,B}_model.pt, mlp_{A,B}_results.csv, mlp_{A,B}_per_class.csv, ...). A copy sits in
results/figures/; to re-export, or after retraining, run:

    python App/scripts/export_mlp.py results/figures/mlp_final_results.zip
    # or point at an unzipped folder that holds the same files

PyTorch is needed for this one-off conversion only; the app runs the network in numpy.
The script checks that the numpy forward pass matches PyTorch before writing anything.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from predictor.models import MODELS, MLPClassifier  # noqa: E402

ARTIFACTS = APP_DIR / "artifacts"
EXPECTED_SHAPES = {
    "mu": (229,), "sd": (229,),
    "net.0.weight": (1024, 229), "net.0.bias": (1024,),
    "net.1.weight": (1024,), "net.1.bias": (1024,),
    "net.1.running_mean": (1024,), "net.1.running_var": (1024,),
    "net.4.weight": (512, 1024), "net.4.bias": (512,),
    "net.5.weight": (512,), "net.5.bias": (512,),
    "net.5.running_mean": (512,), "net.5.running_var": (512,),
    "net.8.weight": (99, 512), "net.8.bias": (99,),
}


class Source:
    """Reads files from a zip archive or a folder, wherever the names sit inside it."""

    def __init__(self, path: Path):
        self.path = path
        if path.is_dir():
            self._files = {p.name: p for p in path.rglob("*") if p.is_file()}
        else:
            self._zip = zipfile.ZipFile(path)
            self._files = {Path(n).name: n for n in self._zip.namelist() if not n.endswith("/")}

    def label(self, name: str) -> str:
        return f"{self.path.name}:{self._files[name]}" if not self.path.is_dir() else name

    def read(self, name: str) -> bytes | None:
        entry = self._files.get(name)
        if entry is None:
            return None
        return entry.read_bytes() if self.path.is_dir() else self._zip.read(entry)


def torch_reference(torch, state: dict) -> object:
    """The notebook's MLP class, rebuilt to check the numpy forward pass."""
    nn = torch.nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.zeros(229))
            self.register_buffer("sd", torch.ones(229))
            self.net = nn.Sequential(
                nn.Linear(229, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(512, 99),
            )

        def forward(self, x):
            return self.net((x - self.mu) / self.sd)

    model = MLP()
    model.load_state_dict(state)
    return model.eval()


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MLP weights for the Streamlit app.")
    parser.add_argument("source", type=Path, help="mlp_final_results.zip or its unzipped folder")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        print("This conversion needs PyTorch: pip install torch (the app itself does not).")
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

    for p in MODELS["mlp"].pipelines:
        weights_name = next(
            (n for n in (f"mlp_{p}_model.pt", f"mlp_{p}_best_checkpoint.pt")
             if source.read(n) is not None),
            None,
        )
        if weights_name is None:
            print(f"Pipeline {p}: no mlp_{p}_model.pt in {args.source}, skipped.")
            continue
        raw = source.read(weights_name)

        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        weights = {k: v.float().numpy() for k, v in state.items() if k in EXPECTED_SHAPES}
        for key, shape in EXPECTED_SHAPES.items():
            if key not in weights or weights[key].shape != shape:
                print(f"Pipeline {p}: {key} missing or not {shape}; is this the notebook's MLP?")
                return 1

        # One-hot-like inputs plus the two continuous hour columns, as the app produces.
        X = (rng.random((256, 229)) < 0.04).astype(np.float32)
        X[:, -3:-1] = rng.uniform(-1, 1, (256, 2))
        with torch.no_grad():
            reference = torch.softmax(torch_reference(torch, state)(torch.from_numpy(X)), 1).numpy()
        ours = MLPClassifier(weights).predict_proba(X)
        gap = float(np.abs(reference - ours).max())
        if gap > 1e-4 or not np.array_equal(reference.argmax(1), ours.argmax(1)):
            print(f"Pipeline {p}: numpy forward pass differs from PyTorch (max gap {gap:.2e}).")
            return 1

        np.savez_compressed(ARTIFACTS / "models" / f"mlp_{p}.npz", **weights)
        manifest[f"models/mlp_{p}.npz"] = {
            "source": source.label(weights_name),
            "sha256_source": hashlib.sha256(raw).hexdigest(),
            "estimator": "MLP 229-1024-512-99, BatchNorm, ReLU (numpy forward pass "
                         f"matches PyTorch, max gap {gap:.1e})",
        }
        for suffix in ("results.csv", "per_class.csv"):
            name = f"mlp_{p}_{suffix}"
            data = source.read(name)
            if data is not None:
                (ARTIFACTS / "results" / name).write_bytes(data)
                manifest[f"results/{name}"] = {
                    "source": source.label(name),
                    "sha256_source": hashlib.sha256(data).hexdigest(),
                }
        print(f"Pipeline {p}: exported models/mlp_{p}.npz (matches PyTorch, max gap {gap:.1e})")
        exported += 1

    if exported:
        manifest_path = ARTIFACTS / "manifest.json"
        existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        manifest_path.write_text(json.dumps({**existing, **manifest}, indent=2) + "\n")
        print("Restart the Streamlit app to load the MLP.")
    return 0 if exported else 1


if __name__ == "__main__":
    sys.exit(main())
