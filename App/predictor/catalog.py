"""Human-readable labels for the encoded categories, violation codes and pipelines.

Category codes are the dataset's own (TOYOT, SUBN, PAS, ...); the app always shows
the code next to its label so nothing is hidden behind a translation. Codes whose
meaning is not certain keep the code alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from predictor import ARTIFACTS_DIR
from predictor.features import OTHER, UNKNOWN

BOROUGHS: dict[str, str] = {
    "NY": "Manhattan",
    "K": "Brooklyn",
    "Q": "Queens",
    "BX": "Bronx",
    "R": "Staten Island",
    UNKNOWN: "Not recorded",
}


def precinct_borough(precinct: int) -> str:
    """NYPD precinct numbering: 1-34 Manhattan, 40-52 Bronx, 60-94 Brooklyn,
    100-115 Queens, 120-123 Staten Island."""
    if precinct <= 34:
        return "NY"
    if 40 <= precinct <= 52:
        return "BX"
    if 60 <= precinct <= 94:
        return "K"
    if 100 <= precinct <= 115:
        return "Q"
    if 120 <= precinct <= 123:
        return "R"
    return UNKNOWN


AGENCIES = {
    "P": "Police Department",
    "T": "Traffic enforcement",
    "S": "Department of Sanitation",
    "V": "Department of Transportation",
    "X": "Other agencies",
}

BODY_TYPES = {
    "SEDAN": "Sedan",
    "SUBN": "Suburban / SUV",
    "4 DR": "Four-door",
    "4D": "Four-door",
    "4S": "Four-door sedan",
    "VAN": "Van",
    "DELV": "Delivery truck",
    "PICK": "Pickup truck",
    "TK": "Truck",
    "UTIL": "Utility vehicle",
    "TAXI": "Taxi",
    "BUS": "Bus",
    "CONV": "Convertible",
    "SW": "Station wagon",
    "WAGO": "Wagon",
    "MCY": "Motorcycle",
    "DUMP": "Dump truck",
    "FLAT": "Flatbed truck",
    "REFG": "Refrigerated truck",
    "TRAC": "Tractor",
    "TRLR": "Trailer",
}

MAKES = {
    "ACURA": "Acura", "AUDI": "Audi", "BMW": "BMW", "BUICK": "Buick", "CADIL": "Cadillac",
    "CHEVR": "Chevrolet", "CHRYS": "Chrysler", "DODGE": "Dodge", "FIAT": "Fiat", "FORD": "Ford",
    "GMC": "GMC", "HINO": "Hino", "HONDA": "Honda", "HYUND": "Hyundai", "INFIN": "Infiniti",
    "INTER": "International", "ISUZU": "Isuzu", "JAGUA": "Jaguar", "JEEP": "Jeep",
    "KENWO": "Kenworth", "KIA": "Kia", "LEXUS": "Lexus", "LINCO": "Lincoln", "MACK": "Mack",
    "MAZDA": "Mazda", "ME/BE": "Mercedes-Benz", "MERCU": "Mercury", "MINI": "Mini",
    "MITSU": "Mitsubishi", "NISSA": "Nissan", "PETER": "Peterbilt", "PONTI": "Pontiac",
    "PORSC": "Porsche", "ROVER": "Land Rover", "SAAB": "Saab", "SATUR": "Saturn",
    "SMART": "Smart", "SUBAR": "Subaru", "TOYOT": "Toyota", "UD": "UD Trucks",
    "VOLKS": "Volkswagen", "VOLVO": "Volvo", "WORKH": "Workhorse",
}

STATES = {
    "NY": "New York", "NJ": "New Jersey", "PA": "Pennsylvania", "CT": "Connecticut",
    "FL": "Florida", "MA": "Massachusetts", "MD": "Maryland", "VA": "Virginia",
    "NC": "North Carolina", "SC": "South Carolina", "GA": "Georgia", "TX": "Texas",
    "CA": "California", "IL": "Illinois", "IN": "Indiana", "OH": "Ohio", "MI": "Michigan",
    "MN": "Minnesota", "ME": "Maine", "RI": "Rhode Island", "DE": "Delaware",
    "TN": "Tennessee", "OK": "Oklahoma", "AZ": "Arizona",
}

PLATE_TYPES = {
    "PAS": "Passenger",
    "COM": "Commercial",
    "OMT": "Taxi",
    "OML": "Livery",
    "OMS": "Rental",
    "OMR": "Bus",
    "SRF": "Special passenger (vanity)",
    "IRP": "International Registration Plan",
    "APP": "Apportioned",
    "CMB": "Combination",
    "MED": "Medical doctor",
    "MOT": "Motorcycle",
    "ORG": "Organization",
    "TRC": "Tractor",
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def option_label(code: str, names: dict[str, str]) -> str:
    """'Toyota · TOYOT', or just 'Honda' when the name is the code; rare and missing
    buckets get plain-language labels."""
    if code == OTHER:
        return "Other (rare in training data)"
    if code == UNKNOWN:
        return "Not recorded"
    name = names.get(code)
    if not name:
        return code
    return name if name.upper() == code else f"{name} · {code}"


def ordered_options(vocab: list[str], names: dict[str, str], first: str | None = None) -> list[str]:
    """Vocabulary sorted by label, an optional favourite first, OTHER and UNKNOWN last."""
    regular = sorted(
        (v for v in vocab if v not in (OTHER, UNKNOWN)),
        key=lambda v: option_label(v, names).lower(),
    )
    if first in regular:
        regular.remove(first)
        regular.insert(0, first)
    return regular + [v for v in (OTHER, UNKNOWN) if v in vocab]


# Readable titles, written from the dataset's own (abbreviated) descriptions,
# which the app shows underneath. Codes with no description in the data are absent.
VIOLATION_TITLES = {
    1: "No intercity bus permit displayed",
    2: "No operator (N/A / PH)",
    3: "Unauthorized passenger pick-up",
    4: "Downtown bus area, non-bus vehicle",
    5: "Bus lane violation",
    6: "Nighttime parking (trailer)",
    7: "Failure to stop at red light",
    8: "Engine idling",
    9: "Blocking the box",
    10: "No stopping",
    11: "No standing, except hotel loading",
    12: "No standing, snow emergency",
    13: "No standing, taxi stand",
    14: "No standing",
    16: "No standing, commercial-vehicle zone (non-commercial vehicle)",
    17: "No standing, except authorized vehicles",
    18: "No standing, bus lane",
    19: "No standing, bus stop",
    20: "No parking (non-commercial vehicle)",
    21: "No parking, street cleaning",
    22: "No parking, except hotel loading",
    23: "No parking, taxi stand",
    24: "No parking, except authorized vehicles",
    25: "No standing, commuter van stop",
    26: "No standing, for-hire vehicles only",
    27: "No parking, except disability permit",
    28: "Overtime standing, diplomat/consular (D decal)",
    29: "Altered intercity bus permit",
    30: "No stopping or standing",
    31: "No standing, commercial meter zone",
    32: "Overtime parking, missing meter",
    33: "Feeding the meter",
    34: "Expired meter",
    35: "Selling or offering merchandise",
    36: "School zone speed violation (photo)",
    37: "Expired muni-meter",
    38: "Failure to display muni-meter receipt",
    39: "Overtime parking, posted time limit",
    40: "Fire hydrant",
    42: "Expired muni-meter, commercial meter zone",
    43: "Expired meter, commercial meter zone",
    44: "Exceeding limit, commercial meter zone",
    45: "Traffic lane",
    46: "Double parking (non-commercial vehicle)",
    47: "Double parking, Midtown",
    48: "Bike lane",
    49: "Excavation obstructing traffic",
    50: "Crosswalk",
    51: "Sidewalk",
    52: "Intersection",
    53: "Safety zone",
    55: "Tunnel or elevated roadway",
    56: "Divided highway",
    57: "Blue zone",
    58: "Marginal street or waterfront",
    59: "Angle parking, commercial vehicle",
    60: "Angle parking",
    61: "Wrong way",
    62: "Beyond marked space",
    63: "Nighttime standing or parking in a park",
    64: "No standing except diplomat/consular (D/S decal)",
    65: "Overtime standing, diplomat/consular (D/S decal)",
    66: "Detached trailer",
    67: "Blocking pedestrian ramp",
    68: "Not complying with posted sign",
    69: "Failure to display muni-meter receipt",
    70: "Registration sticker expired (NYS)",
    71: "Inspection sticker expired (NYS)",
    72: "Inspection sticker mutilated",
    73: "Registration sticker mutilated",
    74: "Missing display plate",
    75: "Plate does not match registration sticker",
    77: "Parked bus outside designated area",
    78: "Nighttime parking on residential street",
    79: "Bus layover (no passengers)",
    80: "Missing equipment",
    81: "No standing except C/A/D decal, 30 min",
    82: "Unaltered commercial vehicle",
    83: "Improper registration",
    84: "Platform lift in low position",
    85: "Storage over 3 hours, commercial",
    86: "Midtown parking or standing, 3-hour limit",
    89: "No standing except commercial plates",
    91: "Vehicle for sale (dealers only)",
    92: "Washing or repairing vehicle",
    93: "Repairing flat tire on major road",
    94: "Field release agreement",
    96: "Railroad crossing",
    97: "Vacant lot",
    98: "Obstructing driveway",
}


@dataclass(frozen=True)
class ViolationInfo:
    code: int
    title: str
    dataset_label: str | None
    raw_tickets: int
    raw_share: float


@lru_cache(maxsize=1)
def _violation_codes() -> dict:
    path = ARTIFACTS_DIR / "violation_codes.json"
    return json.loads(path.read_text())["codes"] if path.is_file() else {}


def violation_info(code: int) -> ViolationInfo:
    codes = _violation_codes()
    entry = codes.get(str(code), {})
    total = sum(v["tickets"] for v in codes.values()) or 1
    return ViolationInfo(
        code=code,
        title=VIOLATION_TITLES.get(code, "No description recorded in the dataset"),
        dataset_label=entry.get("label"),
        raw_tickets=int(entry.get("tickets", 0)),
        raw_share=entry.get("tickets", 0) / total,
    )


@dataclass(frozen=True)
class PipelineInfo:
    key: str
    name: str
    kind: str
    summary: str
    train_rows: int
    added_rows: int
    notebook: str


PIPELINES = {
    "A": PipelineInfo(
        key="A",
        name="Conventional",
        kind="Baseline",
        summary="The Phase 3 pipeline alone: cleaning, stratified split, feature "
                "engineering, rare-category grouping and sparse one-hot encoding.",
        train_rows=28_877_485,
        added_rows=0,
        notebook="03-Baseline_pipline-final.ipynb",
    ),
    "B": PipelineInfo(
        key="B",
        name="SMOTEN",
        kind="AI-assisted",
        summary="Pipeline A plus synthetic tickets for the 40 rarest codes, generated by "
                "SMOTEN (k = 5) from nearest neighbours in the categorical feature space.",
        train_rows=28_925_524,
        added_rows=48_039,
        notebook="04-AI-assisted-preprocessing.ipynb",
    ),
    "C": PipelineInfo(
        key="C",
        name="Random oversampling",
        kind="Control",
        summary="Pipeline A plus exact copies of existing tickets for the same 40 codes and "
                "targets. Tests whether SMOTEN adds anything beyond duplication.",
        train_rows=28_925_534,
        added_rows=48_049,
        notebook="05-sgd-logistic-regression-pipeline-C-FINAL.ipynb",
    ),
}
