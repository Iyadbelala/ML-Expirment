"""Data loading and the one fixed train/validation/test split used by every model."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

SPLITS_FILE = config.INTERIM_DIR / "split_indices.csv"


def load_raw(filename: str | None = None, **read_kwargs) -> pd.DataFrame:
    """Read the raw dataset from data/raw/. Raw files are never modified."""
    filename = filename or config.DATASET_FILE
    if filename is None:
        raise ValueError("Set DATASET_FILE in src/config.py or pass a filename.")
    path = config.RAW_DIR / filename
    if path.suffix == ".parquet":
        return pd.read_parquet(path, **read_kwargs)
    return pd.read_csv(path, **read_kwargs)


def make_splits(df: pd.DataFrame, target: str | None = None, overwrite: bool = False) -> pd.Series:
    """Create the train/val/test assignment once and save it to disk.

    Returns a Series mapping each row index to "train", "val" or "test".
    Refuses to overwrite an existing split unless explicitly asked, so the
    test set stays the same for the whole project.
    """
    if SPLITS_FILE.exists() and not overwrite:
        raise FileExistsError(f"{SPLITS_FILE} already exists. Use load_splits() instead.")

    target = target or config.TARGET
    stratify = df[target] if target and config.TASK == "classification" else None

    train_val_idx, test_idx = train_test_split(
        df.index, test_size=config.TEST_SIZE, stratify=stratify, random_state=config.RANDOM_STATE
    )
    val_fraction = config.VAL_SIZE / (1 - config.TEST_SIZE)
    stratify_tv = stratify.loc[train_val_idx] if stratify is not None else None
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction,
        stratify=stratify_tv,
        random_state=config.RANDOM_STATE,
    )

    split = pd.Series("train", index=df.index, name="split")
    split.loc[val_idx] = "val"
    split.loc[test_idx] = "test"

    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    split.rename_axis("row").to_csv(SPLITS_FILE)
    return split


def load_splits() -> pd.Series:
    """Load the saved split assignment."""
    return pd.read_csv(SPLITS_FILE, index_col="row")["split"]


def get_xy(df: pd.DataFrame, split: pd.Series, part: str, target: str | None = None):
    """Return (X, y) for one part of the split: "train", "val" or "test"."""
    target = target or config.TARGET
    rows = df.loc[split[split == part].index]
    return rows.drop(columns=[target]), rows[target]
