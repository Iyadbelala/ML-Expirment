"""Preprocessing pipelines: the conventional baseline and the AI-assisted alternative.

Everything learned from data (imputers, scalers, encoders, AI-assisted
transformers) lives inside a scikit-learn pipeline, so it is fit on training
data only.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_baseline(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Conventional baseline: median/mode imputation, scaling, one-hot encoding."""
    numeric_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_steps, numeric),
            ("cat", categorical_steps, categorical),
        ]
    )


def build_ai_assisted(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """AI-assisted pipeline, targeting an issue evidenced in EDA (Stage 4).

    To be implemented once EDA shows which data-quality problem to address
    (e.g. KNN/iterative imputation, Isolation Forest, Cleanlab, SMOTE).
    """
    raise NotImplementedError("Defined in Stage 4, after EDA evidences a specific issue.")
