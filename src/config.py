"""Single source of truth for paths and experiment constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EXPERIMENTS_LOG = RESULTS_DIR / "experiments.csv"

RANDOM_STATE = 42

# Set once the dataset is chosen (Stage 0, Oct 31).
DATASET_FILE: str | None = None  # file name inside data/raw/
TARGET: str | None = None
TASK: str = "classification"  # or "regression"

# Fixed split proportions: train / validation / test.
TEST_SIZE = 0.15
VAL_SIZE = 0.15
