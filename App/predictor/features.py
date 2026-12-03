"""Turn one ticket's fields into the 229-column vector the models were trained on.

This mirrors the Phase 3 encoding (notebooks/03-Baseline_pipline-final.ipynb, Part 2):

    DateTimeTransformer     Issue Date -> issue_month, issue_weekday
                            Violation Time -> hour_sin, hour_cos, hour_missing
    CategoricalTransformer  county / precinct / agency / body / make / state / plate -> *_clean
    RareCategoryGrouper     values outside the training vocabulary -> "OTHER"
    OneHotEncoder           sparse one-hot, plus the three numeric columns passed through

The column order is read from `artifacts/feature_names.json`, the list the fitted
encoder saved on Kaggle, so the vector lines up with the trained weights by
construction instead of by convention.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, time
from functools import lru_cache

import numpy as np

from predictor import ARTIFACTS_DIR

FEATURE_NAMES_FILE = ARTIFACTS_DIR / "feature_names.json"

UNKNOWN = "UNKNOWN"
OTHER = "OTHER"

# Same mapping as CategoricalTransformer in the encoding notebook.
COUNTY_MAPPING = {
    "NY": "NY", "MN": "NY", "NEWY": "NY",
    "K": "K", "BK": "K",
    "Q": "Q", "QN": "Q", "QU": "Q",
    "BX": "BX",
    "R": "R", "ST": "R",
}

# Encoded column groups, in the encoder's order.
RARE_COLUMNS = (
    "precinct_clean", "agency_clean", "body_clean",
    "make_clean", "state_clean", "plate_clean",
)
OTHER_CATEGORICAL = ("issue_month", "issue_weekday", "county_clean")
CATEGORICAL_COLUMNS = RARE_COLUMNS + OTHER_CATEGORICAL
NUMERICAL_COLUMNS = ("hour_sin", "hour_cos", "hour_missing")


@dataclass(frozen=True)
class Ticket:
    """The nine predictors the models use, as a user would enter them."""

    issue_date: date | None
    violation_time: time | None
    county: str
    precinct: int | str | None  # a number, "OTHER", or None / "UNKNOWN"
    agency: str
    body_type: str
    make: str
    state: str
    plate_type: str


def _text(value: str | None) -> str:
    """Strip + upper-case; blank becomes UNKNOWN (CategoricalTransformer rule)."""
    cleaned = (value or "").strip().upper()
    return cleaned or UNKNOWN


class FeatureEncoder:
    """Rebuilds the Phase 3 encoding from the saved feature names."""

    def __init__(self, feature_names: list[str]):
        self.feature_names = list(feature_names)
        self.index = {name: i for i, name in enumerate(self.feature_names)}
        self.vocab: dict[str, list[str]] = {
            col: [n[len(col) + 1 :] for n in self.feature_names if n.startswith(col + "_")]
            for col in CATEGORICAL_COLUMNS
        }
        encoded = sum(len(v) for v in self.vocab.values()) + len(NUMERICAL_COLUMNS)
        if encoded != len(self.feature_names) or not all(
            n in self.index for n in NUMERICAL_COLUMNS
        ):
            raise ValueError(
                f"feature_names.json does not match the Phase 3 layout "
                f"({encoded} parsed vs {len(self.feature_names)} names)."
            )

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def clean(self, ticket: Ticket) -> dict[str, str | float]:
        """Apply the Phase 3 cleaning + rare-category rules; returns what the model sees.

        One deliberate difference: Phase 3 maps dates outside FY2014-FY2017 to UNKNOWN
        (a data-quality guard). A user entering today's date is not an error, and only
        the month and weekday reach the model, so they are taken from any valid date.
        """
        row: dict[str, str | float] = {}

        if ticket.issue_date is None:
            row["issue_month"] = row["issue_weekday"] = UNKNOWN
        else:
            row["issue_month"] = str(ticket.issue_date.month)
            row["issue_weekday"] = str(ticket.issue_date.weekday())  # Monday = 0, as pandas

        if ticket.violation_time is None:
            row["hour_sin"] = row["hour_cos"] = 0.0
            row["hour_missing"] = 1.0
        else:
            minutes = ticket.violation_time.hour * 60 + ticket.violation_time.minute
            row["hour_sin"] = math.sin(2 * math.pi * minutes / 1440)
            row["hour_cos"] = math.cos(2 * math.pi * minutes / 1440)
            row["hour_missing"] = 0.0

        row["county_clean"] = COUNTY_MAPPING.get(_text(ticket.county), UNKNOWN)

        # Phase 3: numeric codes become strings; 0, blank or non-numeric means UNKNOWN.
        precinct = _text(None if ticket.precinct is None else str(ticket.precinct))
        if precinct.isdigit():
            precinct = str(int(precinct)) if int(precinct) > 0 else UNKNOWN
        elif precinct != OTHER:
            precinct = UNKNOWN
        row["precinct_clean"] = precinct

        row["agency_clean"] = _text(ticket.agency)
        row["body_clean"] = _text(ticket.body_type)
        row["make_clean"] = _text(ticket.make)
        row["state_clean"] = _text(ticket.state)
        row["plate_clean"] = _text(ticket.plate_type)

        # RareCategoryGrouper: anything outside the training vocabulary becomes OTHER.
        for col in RARE_COLUMNS:
            if row[col] != UNKNOWN and row[col] not in self.vocab[col]:
                row[col] = OTHER
        return row

    def encode(self, ticket: Ticket) -> tuple[np.ndarray, dict[str, str | float]]:
        """Return a (1, 229) float32 vector and the cleaned row behind it."""
        row = self.clean(ticket)
        x = np.zeros((1, self.n_features), dtype=np.float32)
        for col in CATEGORICAL_COLUMNS:
            # OneHotEncoder(handle_unknown="ignore"): an unseen value leaves the block at zero.
            i = self.index.get(f"{col}_{row[col]}")
            if i is not None:
                x[0, i] = 1.0
        for col in NUMERICAL_COLUMNS:
            x[0, self.index[col]] = float(row[col])
        return x, row


@lru_cache(maxsize=1)
def load_encoder() -> FeatureEncoder:
    with open(FEATURE_NAMES_FILE, encoding="utf-8") as f:
        return FeatureEncoder(json.load(f))
