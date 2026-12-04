"""End-to-end check of the app's encoder and models on real tickets.

Samples raw tickets from data/raw/, cleans them with the Phase 3 data-quality rules
(notebooks/03-Baseline_pipline-final.ipynb, section 1.4), encodes them with the app's
FeatureEncoder and scores every exported model. If a single column were misaligned,
accuracy would collapse; matching the notebooks' test accuracy (about 42% for SGD,
45% for MLP and random forest) shows the app sees tickets the way the models were trained to.

The sample mixes train/validation/test rows and skips de-duplication, so expect
numbers close to, not identical with, the reported test metrics.

Usage, from the repository root:
    python App/scripts/sanity_check.py [--per-file 50000]
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, time
from pathlib import Path

import numpy as np
import pyarrow.csv as pv

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from predictor.features import UNKNOWN, Ticket, load_encoder  # noqa: E402
from predictor.models import MODELS, code_for_index, load_model  # noqa: E402
from predictor.results import test_results  # noqa: E402

RAW_DIR = APP_DIR.parent / "data" / "raw"
COLUMNS = [
    "Violation Code", "Issue Date", "Violation Time", "Violation County",
    "Violation Precinct", "Issuing Agency", "Vehicle Body Type", "Vehicle Make",
    "Registration State", "Plate Type",
]

# Phase 3 data-quality rules (section 1.4), restricted to the nine predictors.
NULL_TOKENS = {"", "UNKNOWN", "UNK", "N/A", "NA", "NULL", "NONE", "NAN", "-", "--", "?"}
MAKE_ALIASES = {
    "MERCEDES": "ME/BE", "MERCEDES BENZ": "ME/BE", "MERCEDES-BENZ": "ME/BE", "MERCEDEZ": "ME/BE",
    "MERCE": "ME/BE", "MBENZ": "ME/BE", "BENZ": "ME/BE", "MERZ": "ME/BE",
    "CHEVY": "CHEVR", "CHEV": "CHEVR", "VW": "VOLKS", "TOYT": "TOYOT", "HOND": "HONDA",
}
BODY_TYPE_MAP = {"SDN": "SEDAN", "4DSD": "SEDAN", "2DSD": "SEDAN", "SEDAN": "SEDAN",
                 "P-U": "PICK", "PICKUP": "PICK"}
COUNTY_MAP = {
    "NY": "NY", "MN": "NY", "NEWY": "NY", "NEW YORK": "NY", "MANHATTAN": "NY",
    "K": "K", "BK": "K", "KINGS": "K", "BROOKLYN": "K",
    "Q": "Q", "QN": "Q", "QU": "Q", "QUEENS": "Q",
    "BX": "BX", "BRONX": "BX",
    "R": "R", "ST": "R", "RICH": "R", "RICHMOND": "R", "SI": "R",
}
FY_START, FY_END = date(2013, 7, 1), date(2017, 6, 30)
_WS = re.compile(r"\s+")
_TIME = re.compile(r"^(\d{2})(\d{2})([AP])$")


def norm(value: str | None) -> str:
    text = _WS.sub(" ", (value or "").strip().upper())
    return UNKNOWN if text in NULL_TOKENS else text


def clean_time(value: str | None) -> time | None:
    m = _TIME.match(norm(value).replace(" ", ""))
    if not m:
        return None
    hh, mm, ap = int(m[1]), int(m[2]), m[3]
    if hh > 12 or mm > 59 or (hh == 0 and ap == "P"):
        return None
    if ap == "A" and hh == 12:
        hh = 0
    elif ap == "P" and 0 < hh < 12:
        hh += 12
    return time(hh, mm)


def clean_date(value: str | None) -> date | None:
    try:
        month, day, year = (int(p) for p in (value or "").strip().split("/"))
        parsed = date(year, month, day)
    except ValueError:
        return None
    return parsed if FY_START <= parsed <= FY_END else None


def clean_precinct(value: str | None) -> int | None:
    try:
        number = float((value or "").strip())
    except ValueError:
        return None
    return int(number) if number > 0 and number.is_integer() else None


def to_ticket(r: dict) -> Ticket:
    make = MAKE_ALIASES.get(norm(r["Vehicle Make"]), norm(r["Vehicle Make"]))
    state = norm(r["Registration State"])
    plate = norm(r["Plate Type"])
    return Ticket(
        issue_date=clean_date(r["Issue Date"]),
        violation_time=clean_time(r["Violation Time"]),
        county=COUNTY_MAP.get(norm(r["Violation County"]), UNKNOWN),
        precinct=clean_precinct(r["Violation Precinct"]),
        agency=norm(r["Issuing Agency"]),
        body_type=BODY_TYPE_MAP.get(norm(r["Vehicle Body Type"]), norm(r["Vehicle Body Type"])),
        make=make if make == UNKNOWN else make[:5].strip(),
        state=UNKNOWN if state == "99" else state,
        plate_type=UNKNOWN if plate == "999" else plate,
    )


def sample_rows(path: Path, n: int, rng: np.random.Generator) -> list[dict]:
    options = pv.ConvertOptions(
        include_columns=COLUMNS, column_types=dict.fromkeys(COLUMNS, "string")
    )
    reader = pv.open_csv(path, convert_options=options)
    rows: list[dict] = []
    for batch in reader:
        keep = rng.random(batch.num_rows) < n / 10_000_000
        if keep.any():
            rows.extend(batch.filter(keep).to_pylist())
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--per-file", type=int, default=50_000, help="approx. rows per year")
    args = parser.parse_args()

    files = sorted(RAW_DIR.glob("Parking_Violations_Issued_*.csv"))
    if not files:
        print(f"No raw CSV files in {RAW_DIR}. See the README's Dataset section.")
        return 1

    rng = np.random.default_rng(42)
    rows = [r for f in files for r in sample_rows(f, args.per_file, rng)]
    rows = [r for r in rows if (r["Violation Code"] or "").strip().isdigit()
            and 1 <= int(r["Violation Code"]) <= 99]
    encoder = load_encoder()
    X = np.vstack([encoder.encode(to_ticket(r))[0] for r in rows])
    y = np.array([int(r["Violation Code"]) for r in rows])
    print(f"Sampled {len(y):,} tickets from {len(files)} raw files\n")

    reported = test_results().set_index(["model", "pipeline"])
    print(f"{'run':<10}{'accuracy':>10}{'reported':>10}{'weighted-F1':>13}{'reported':>10}")
    status = 0
    for spec in MODELS.values():
        for p in spec.pipelines:
            if not spec.is_available(p):
                continue
            pred = load_model(spec.key, p).predict_proba(X).argmax(axis=1) + code_for_index(0)
            acc = float((pred == y).mean())
            labels = np.unique(y)
            f1 = []
            for c in labels:
                tp = np.sum((pred == c) & (y == c))
                prec = tp / max(np.sum(pred == c), 1)
                rec = tp / np.sum(y == c)
                f1.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
            wf1 = float(np.average(f1, weights=[np.sum(y == c) for c in labels]))
            ref = reported.loc[(spec.key, p)]
            print(f"{spec.short + ' ' + p:<10}{acc:>10.3f}{ref['accuracy']:>10.3f}"
                  f"{wf1:>13.3f}{ref['weighted_f1']:>10.3f}")
            if abs(acc - ref["accuracy"]) > 0.03:
                status = 1
    print("\nOK: within 3 points of the reported test accuracy." if status == 0
          else "\nWARNING: accuracy differs from the notebooks by more than 3 points.")
    return status


if __name__ == "__main__":
    sys.exit(main())
