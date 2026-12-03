"""Build artifacts/violation_codes.json from the raw ticket files.

For each violation code 1-99 it records the most frequent non-empty
`Violation Description` across FY2014-FY2017 and the number of raw tickets.
`Violation Description` is excluded from modelling (it encodes the target);
here it only labels the predicted code for the user.

Usage, from the repository root:
    python App/scripts/build_violation_codes.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pv

APP_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = APP_DIR.parent / "data" / "raw"
OUT = APP_DIR / "artifacts" / "violation_codes.json"
COLUMNS = ["Violation Code", "Violation Description"]


def main() -> int:
    files = sorted(RAW_DIR.glob("Parking_Violations_Issued_*.csv"))
    if not files:
        print(f"No raw CSV files in {RAW_DIR}.")
        return 1

    labels: dict[int, Counter] = defaultdict(Counter)
    tickets: Counter = Counter()
    for path in files:
        table = pv.read_csv(
            path,
            convert_options=pv.ConvertOptions(
                include_columns=COLUMNS, column_types=dict.fromkeys(COLUMNS, pa.string())
            ),
        )
        grouped = table.group_by(COLUMNS).aggregate([([], "count_all")]).to_pylist()
        for row in grouped:
            code = (row["Violation Code"] or "").strip()
            if not code.isdigit() or not 1 <= int(code) <= 99:
                continue
            tickets[int(code)] += row["count_all"]
            text = (row["Violation Description"] or "").strip()
            if text:
                labels[int(code)][text] += row["count_all"]
        print(f"read {path.name}")

    codes = {
        str(c): {
            "label": labels[c].most_common(1)[0][0] if labels[c] else None,
            "tickets": tickets[c],
        }
        for c in range(1, 100)
    }
    payload = {
        "source": "Most frequent non-empty 'Violation Description' per code, "
                  "raw FY2014-FY2017 files",
        "codes": codes,
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    missing = [c for c, v in codes.items() if v["label"] is None]
    print(f"Wrote {OUT.relative_to(APP_DIR.parent)}; codes without a description: {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
