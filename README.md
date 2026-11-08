<div align="center">

# AI-Assisted Data Preprocessing & Comparative ML Modeling

**Does AI-assisted preprocessing actually beat a well-built conventional pipeline?**
A controlled, leakage-free experiment across three or more machine learning models.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![Status](https://img.shields.io/badge/status-stage%203–4%20·%20preprocessing-informational)

*Master's in Data Science: Data Science Programming · Machine Learning · Data Analysis*

[Overview](#overview) · [Methodology](#methodology) · [Getting started](#getting-started) · [Dataset](#dataset) · [EDA findings](#eda-findings) · [Roadmap](#roadmap) · [Contributing](#contributing) · [Team](#team)

</div>

---

## Overview

Real-world data is messy, and the way it is cleaned shapes every model trained on it. This project builds a
small but complete system that takes one real-world dataset and processes it **twice**:

1. with a **conventional preprocessing pipeline** (the baseline), and
2. with an **AI-assisted preprocessing pipeline** that targets a specific data-quality problem found during EDA.

Both versions are then used to train the **same set of models**, on the **same splits**, scored by the **same
evaluation function**. Any difference in results can therefore be attributed to the preprocessing alone.

> [!IMPORTANT]
> The quality of the reasoning and the experimental design matters more than the highest score.
> A negative or mixed result is a valid outcome if the experiment is sound.

## Methodology

```mermaid
flowchart LR
    A[Raw dataset<br/><i>never modified</i>] --> B[EDA<br/>evidence data-quality issues]
    B --> C[Fixed train / val / test split]
    C --> D1[Baseline pipeline<br/>impute · scale · encode]
    C --> D2[AI-assisted pipeline<br/>targets an evidenced issue]
    D1 --> E[Same model set<br/>3+ algorithms]
    D2 --> E
    E --> F["Shared evaluate()<br/>same metrics"]
    F --> G[Comparative experiment<br/>performance · runtime · cost]
```

<details>
<summary><b>Which AI-assisted method?</b> It is chosen from the EDA evidence, not in advance (click to expand)</summary>

<br/>

| Data issue found in EDA | Candidate method | Guard rail |
|---|---|---|
| Missing values | KNN / iterative (model-based) imputation | Fit on training data only; score imputation against known values |
| Anomalies & outliers | Isolation Forest, autoencoder | An unusual value is not automatically an error; justify every removal |
| Potentially incorrect labels | Cleanlab (confident learning) | Never uses test labels |
| Class imbalance | SMOTE, CTGAN | Training folds only; check that synthetic records are plausible |
| Inconsistent text categories | LLM-assisted category normalization | Keep raw values; log prompts and manual checks |
| Unstructured text | Pretrained embeddings | Compared against a TF-IDF baseline |

</details>

<details>
<summary><b>Experimental protocol</b>: the rules every pull request is checked against</summary>

<br/>

- [x] **One fixed split.** The test set is created once by `src/data.py`, saved to disk, and only used for final evaluation.
- [x] **No leakage.** Imputers, scalers, encoders and every AI-assisted transformer are fit on training data only, inside a scikit-learn `Pipeline`.
- [x] **Resampling only inside training folds.** SMOTE / CTGAN are never applied before splitting.
- [x] **Fair comparison.** Same models, same splits, same `evaluate()`, same `RANDOM_STATE`.
- [x] **Honest metrics.** Classification: F1, precision, recall, ROC-AUC, confusion matrix (never accuracy alone). Regression: MAE, RMSE, R². Plus runtime, complexity, interpretability and API cost.
- [x] **Traceability.** Raw data stays untouched; every run is logged in `results/experiments.csv` with its commit hash.

</details>

<details>
<summary><b>Repository structure</b></summary>

<br/>

```
ML-Expirment/
├── data/                  # gitignored. See "Dataset" below
│   ├── raw/               # original files, never modified
│   ├── interim/           # saved split indices, intermediate outputs
│   └── processed/         # final pipeline outputs
├── notebooks/             # one structured notebook per milestone
│   ├── 00_dataset_selection.ipynb
│   ├── 01-Data_understanding-Final.ipynb   # Stage 1–2: merged team EDA
│   └── scratch/           # personal exploration: <name>_<topic>.ipynb
│       ├── douaa_eda_overview_missing.ipynb
│       ├── iyed_target_outliers_categories.ipynb
│       └── radja-eda-relationships-bias.ipynb
├── src/                   # shared code, imported by every notebook
│   ├── config.py          # paths, RANDOM_STATE, target, split sizes
│   ├── data.py            # loading + the one fixed train/val/test split
│   ├── preprocessing.py   # baseline and AI-assisted pipelines
│   ├── models.py          # the shared model set
│   └── evaluation.py      # evaluate() + experiment logging
├── results/
│   ├── experiments.csv    # one row per run (created on first run)
│   └── figures/
├── requirements.txt
└── pyproject.toml         # package + ruff configuration
```

Folders for the Streamlit app, the LaTeX report and LLM prompts are added at the stage that needs them.

</details>

<p align="right"><a href="#ai-assisted-data-preprocessing--comparative-ml-modeling">↑ back to top</a></p>

## Getting started

**Prerequisites:** Python 3.11+ and Git.

```bash
git clone https://github.com/Iyadbelala/ML-Expirment.git
cd ML-Expirment

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .                   # makes `from src import ...` work in notebooks
pre-commit install                 # strips notebook outputs, runs ruff

jupyter lab
```

<details>
<summary><b>Using the shared code from a notebook</b></summary>

<br/>

```python
import time
from sklearn.pipeline import Pipeline

from src.data import load_raw, load_splits, get_xy
from src.preprocessing import build_baseline
from src.models import get_models
from src.evaluation import evaluate, log_experiment

df = load_raw()
split = load_splits()                       # the one saved split, shared by everyone
X_train, y_train = get_xy(df, split, "train")
X_val, y_val = get_xy(df, split, "val")
numeric, categorical = [...], [...]         # column lists decided in EDA

for name, model in get_models().items():
    pipe = Pipeline([("prep", build_baseline(numeric, categorical)), ("model", model)])
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    scores = evaluate(y_val, pipe.predict(X_val), pipe.predict_proba(X_val))
    log_experiment("baseline", name, scores, time.perf_counter() - start, author="your-name")
```

</details>

<details>
<summary><b>Troubleshooting</b></summary>

<br/>

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run `pip install -e .` from the repo root, inside the virtual environment |
| `FileExistsError` from `make_splits()` | The split already exists. Use `load_splits()` so everyone shares the same test set |
| Huge notebook diffs | Run `pre-commit install` once; `nbstripout` then strips outputs on every commit |
| XGBoost / LightGBM fail to load on macOS | `brew install libomp` |

</details>

## Dataset

**Chosen: NYC Parking Tickets**, a multiclass classification task with target `Violation Code`.

| | |
|---|---|
| **Source** | NYC Department of Finance parking violations, as published on Kaggle ([NYC Parking Tickets](https://www.kaggle.com/datasets/new-york-city/nyc-parking-tickets)) |
| **Coverage** | Fiscal years 2014–2017 (Aug 2013 – Jun 2017), one CSV per year |
| **Size** | ~42.3 M tickets: FY2014 9.10 M · FY2015 11.81 M · FY2016 10.63 M · FY2017 10.80 M |
| **Schema** | 51 columns in FY2014–FY2016, 43 in FY2017 |
| **Target** | `Violation Code`: highly imbalanced, the top 12 codes cover ~80% of tickets |

**Setup:** download the four `Parking_Violations_Issued_-_Fiscal_Year_20XX_*.csv` files into `data/raw/`.
The EDA notebook also finds them in Colab (`/content`, Google Drive) or Kaggle (`/kaggle/input`), or in any
folder you set with the `DATA_DIR` environment variable.

<details>
<summary><b>How it was chosen</b>: the five candidates explored in Stage 0</summary>

<br/>

| Candidate | Likely task | Explored by |
|---|---|---|
| **NYC Parking Tickets** ✅ | Violation-type classification | [@Iyadbelala](https://github.com/Iyadbelala) |
| Hotel Reservation | Booking-cancellation prediction | [@Iyadbelala](https://github.com/Iyadbelala) |
| CMS Open Payments 2025 | Payment-nature classification / amount regression | [@radjaa-b](https://github.com/radjaa-b) |
| ACS PUMS 2022 California | Income classification / regression | [@radjaa-b](https://github.com/radjaa-b) |
| Divvy Bike Trips | Member vs. casual classification / trip-duration regression | [@douaa-kk](https://github.com/douaa-kk) |

</details>

> [!NOTE]
> Data is **never committed**. Raw files stay untouched in `data/raw/` (gitignored).

## EDA findings

Stage 1–2 is complete: [`notebooks/01-Data_understanding-Final.ipynb`](notebooks/01-Data_understanding-Final.ipynb)
brings together the three team investigations. Quality scans run on the **full data** in chunks. Relationship
and bias analyses use a reproducible **~1% sample** (`RANDOM_STATE = 42`).

| Issue | Evidence | Priority |
|---|---|:-:|
| Target leakage | `Violation Description`, `Sub Division`, `Law Section` and `Violation Legal Code` encode the target | High |
| Duplicate records | 857,976 extra exact duplicates in FY2015 | High |
| Class imbalance | Top 12 of the violation codes ≈ 80% of tickets | High |
| Missing / placeholder values | 11 columns fully empty; `Vehicle Year = 0` in >10 M rows; placeholder dates | High |
| Inconsistent categories | Many spellings of the same color, make or body type (`BLK` / `BK` / `BLACK`, …) | High |
| Geographic missingness | County missing or unmapped for 75% of code `7` and 57% of code `36` tickets | High |
| Temporal anomalies | Dates outside the fiscal-year window, hour `00` in 12-hour times | Medium |
| Distribution shift | Code `36` rises from 1.0% (FY2014) to 12.9% (FY2017) as camera agency `V` grows | Medium |
| Representation | Manhattan holds 34.9% of sampled tickets, Staten Island 1.4% | Medium |

**Most informative features (Cramér's V):** `Issuing Agency` 0.29 · `County` 0.28 · `Hour` 0.16 ·
`Vehicle Body Type` 0.15 · `Registration State` 0.08.

<details>
<summary><b>Proposed preprocessing</b>: conventional vs. AI-assisted (Stage 3–4 input)</summary>

<br/>

| Issue | Conventional approach | AI-assisted approach |
|---|---|---|
| Missing county | Explicit `Unknown` after mapping county codes | Contextual imputation |
| Inconsistent labels | Rule-based standardization | Similarity-based / LLM-assisted matching |
| Invalid dates and times | Fixed parsing rules; flag invalid values as missing | Anomaly detection |
| Vehicle-year and curb anomalies | Plausibility ranges | Isolation Forest |
| Class imbalance | Stratified split, macro-F1, per-class recall, class weights | Optional rebalancing in training folds only |
| Target leakage | Drop leakage-prone columns | Not applicable |

Any transformer that learns from the data is fit on the training split only. Evaluation also compares
performance across fiscal years, counties and issuing agencies.

</details>

## Roadmap

![Progress](https://img.shields.io/badge/progress-stage%202%20of%2010-blue)

| | Stage | Deliverable | Due |
|:-:|---|---|---|
| 🟢 | 0 | Group creation & dataset selection: NYC Parking Tickets | Oct 31, 2026 |
| 🟢 | 1–2 | Problem statement, dataset card, EDA | Nov 7, 2026 |
| 🟡 | 3–4 | Baseline pipeline + AI-assisted pipeline with before/after evidence | Nov 21, 2026 |
| ⚪ | 5–6 | Comparative modeling + baseline vs. AI-assisted experiment | Dec 3, 2026 |
| ⚪ | 7–9 | LaTeX report, final notebooks, Google Sites portfolio | Dec 7, 2026 |
| ⚪ | 10 | Project defense | Dec 8–9, 2026 |
| ⭐ | Bonus | Interactive Streamlit interface | Dec 6, 2026 |

<sub>🟢 done · 🟡 in progress · ⚪ upcoming · ⭐ bonus</sub>

<p align="right"><a href="#ai-assisted-data-preprocessing--comparative-ml-modeling">↑ back to top</a></p>

## Contributing

`main` always runs end to end and only changes through reviewed pull requests.

<details>
<summary><b>Workflow: branch → commit → pull request</b></summary>

<br/>

```bash
git checkout main && git pull
git checkout -b eda/missing-values          # <stage>/<short-name>
# ... work ...
git commit -m "docs(eda): write observations on missing values"
git push -u origin eda/missing-values       # then open a pull request
```

- **Branches:** `<stage>/<short-name>`, e.g. `eda/missing-values`, `prep/knn-imputer`, `model/random-forest`
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) with types `feat`, `fix`, `docs`, `exp`, `refactor`, `chore`
- **Reviews:** every pull request is read by at least one teammate and must pass the leakage checklist in the PR template.
- **Notebooks:** reusable code goes in `src/`; only one person edits a milestone notebook at a time; outputs are stripped automatically.
- **Milestones** are tagged: `stage-0`, `stage-1-2`, `stage-3-4`, `stage-5-6`, `final`.

</details>

## Team

<table align="center">
  <tr>
    <td align="center" width="180">
      <a href="https://github.com/Iyadbelala">
        <img src="https://github.com/Iyadbelala.png?size=200" width="100" alt="Iyed"/><br/>
        <b>Iyed</b>
      </a><br/>
      <sub>@Iyadbelala</sub>
    </td>
    <td align="center" width="180">
      <a href="https://github.com/radjaa-b">
        <img src="https://github.com/radjaa-b.png?size=200" width="100" alt="Radja"/><br/>
        <b>Radja</b>
      </a><br/>
      <sub>@radjaa-b</sub>
    </td>
    <td align="center" width="180">
      <a href="https://github.com/douaa-kk">
        <img src="https://github.com/douaa-kk.png?size=200" width="100" alt="Douaa"/><br/>
        <b>Douaa</b>
      </a><br/>
      <sub>@douaa-kk</sub>
    </td>
  </tr>
</table>

<p align="center">No one owns a stage: all three of us work on and review every part, from EDA to the final defense.</p>

---

<div align="center">
<sub>Academic project · Master's in Data Science · 2026</sub>
</div>
