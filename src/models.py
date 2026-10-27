"""The shared model set, trained on both the baseline and the AI-assisted pipeline."""

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.config import RANDOM_STATE, TASK


def get_models(task: str = TASK) -> dict:
    """Return fresh, unfitted models keyed by name."""
    if task == "classification":
        return {
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "random_forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "gradient_boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        }
    if task == "regression":
        return {
            "linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            "gradient_boosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        }
    raise ValueError(f"Unknown task: {task!r}")
