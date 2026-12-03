"""Test-set results reported by the modelling notebooks.

Every number shown in the app comes from a file in `artifacts/results/`:
    sgd_{A,B,C}_results.csv / _per_class.csv   copied from the SGD notebooks' zips
    mlp_{A,B}_results.csv / _per_class.csv     copied by scripts/export_mlp.py, when run
    mlp_results_from_notebook.json             MLP test metrics transcribed from the saved
                                               outputs of 05-06-MLP-Final-Neutral.ipynb,
                                               used until the real CSVs are exported
"""

from __future__ import annotations

import json
from functools import cache, lru_cache

import pandas as pd

from predictor import ARTIFACTS_DIR
from predictor.models import MODELS

RESULTS_DIR = ARTIFACTS_DIR / "results"
MLP_FALLBACK = RESULTS_DIR / "mlp_results_from_notebook.json"

# key -> (label, one-line definition)
METRICS: dict[str, tuple[str, str]] = {
    "macro_f1": ("Macro-F1", "Mean F1 over all 99 violation codes. The project's primary metric."),
    "macro_recall": ("Macro-recall", "Mean share of each code's tickets the model finds."),
    "macro_precision": ("Macro-precision", "Mean share of each code's predictions that are right."),
    "weighted_f1": ("Weighted-F1", "F1 averaged by ticket volume, dominated by common codes."),
    "accuracy": ("Accuracy", "Share of test tickets whose code is predicted exactly."),
    "macro_f1_treated": (
        "Macro-F1 · treated",
        "Macro-F1 over the 40 minority codes that pipelines B and C oversample.",
    ),
    "macro_recall_treated": (
        "Macro-recall · treated",
        "Macro-recall over the same 40 minority codes.",
    ),
}

COST_COLUMNS = ("train_rows", "train_time_s", "predict_time_s", "peak_ram_gb")


@cache
def per_class(model: str, pipeline: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / f"{model}_{pipeline}_per_class.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path).set_index("violation_code")


@lru_cache(maxsize=1)
def test_results() -> pd.DataFrame:
    """One row per (model, pipeline) with the shared metrics and compute costs."""
    fallback = json.loads(MLP_FALLBACK.read_text()) if MLP_FALLBACK.is_file() else {}
    rows = []
    for spec in MODELS.values():
        for p in spec.pipelines:
            csv = RESULTS_DIR / f"{spec.key}_{p}_results.csv"
            if csv.is_file():
                record = pd.read_csv(csv).iloc[0].to_dict()
                source = f"artifacts/results/{csv.name}"
            elif p in fallback.get("runs", {}):
                record = dict(fallback["runs"][p])
                source = fallback["source"]
            else:
                continue

            pc = per_class(spec.key, p)
            if pc is not None:
                record.setdefault("macro_precision", float(pc["precision"].mean()))
                record["zero_f1_classes"] = int((pc["f1"] == 0).sum())

            row = {"model": spec.key, "model_name": spec.name, "short": spec.short, "pipeline": p}
            for key in (*METRICS, *COST_COLUMNS, "zero_f1_classes"):
                value = record.get(key)
                row[key] = float(value) if value is not None and pd.notna(value) else None
            row["source"] = source
            rows.append(row)
    return pd.DataFrame(rows)
