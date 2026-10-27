<div align="center">

# AI-Assisted Data Preprocessing & Comparative ML Modeling

**Does AI-assisted preprocessing actually beat a well-built conventional pipeline?**
A controlled, leakage-free experiment across three or more machine learning models.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![Status](https://img.shields.io/badge/status-stage%200%20·%20dataset%20selection-informational)

*Master's in Data Science: Data Science Programming · Machine Learning · Data Analysis*

</div>

---

## Overview

Real-world data is messy, and the way it is cleaned shapes every model trained on it. This project builds a
small but complete system that takes one real-world dataset and processes it **twice**:

1. with a **conventional preprocessing pipeline** (the baseline), and
2. with an **AI-assisted preprocessing pipeline** that targets a specific data-quality problem found during EDA.

Both versions are then used to train the **same set of models**, on the **same splits**, scored by the **same
evaluation function**. Any difference in results can therefore be attributed to the preprocessing alone.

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

The AI-assisted method is chosen **from the evidence, not in advance**:

| Data issue found in EDA | Candidate method |
|---|---|
| Missing values | KNN / iterative (model-based) imputation |
| Anomalies & outliers | Isolation Forest, autoencoder |
| Potentially incorrect labels | Cleanlab (confident learning) |
| Class imbalance | SMOTE, CTGAN (training folds only) |
| Inconsistent text categories | LLM-assisted category normalization |
| Unstructured text | Pretrained embeddings vs. a TF-IDF baseline |

## Experimental protocol

Every pull request is checked against these rules:

- **One fixed split.** The test set is created once by `src/data.py`, saved to disk, and only used for final evaluation.
- **No leakage.** Imputers, scalers, encoders and every AI-assisted transformer are fit on training data only, inside a scikit-learn `Pipeline`.
- **Resampling only inside training folds.** SMOTE / CTGAN are never applied before splitting.
- **Fair comparison.** Same models, same splits, same `evaluate()`, same `RANDOM_STATE`.
- **Honest metrics.** Classification: F1, precision, recall, ROC-AUC, confusion matrix (never accuracy alone).
  Regression: MAE, RMSE, R². Plus runtime, complexity, interpretability and API cost.
- **Traceability.** Raw data stays untouched; every run is logged in `results/experiments.csv` with its commit hash.

## Repository structure

```
ML-Expirment/
├── data/                  # gitignored. See "Dataset" below
│   ├── raw/               # original files, never modified
│   ├── interim/           # saved split indices, intermediate outputs
│   └── processed/         # final pipeline outputs
├── notebooks/             # one structured notebook per milestone
│   ├── 00_dataset_selection.ipynb
│   └── scratch/           # personal exploration: <name>_<topic>.ipynb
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

## Getting started

**Prerequisites:** Python 3.11+ and Git.

```bash
# 1. Clone
git clone https://github.com/Iyadbelala/ML-Expirment.git
cd ML-Expirment

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies and the project package
pip install -r requirements.txt
pip install -e .                   # makes `from src import ...` work in notebooks

# 4. Enable the Git hooks (strips notebook outputs, runs ruff)
pre-commit install

# 5. Launch
jupyter lab
```

Using the shared code from a notebook:

```python
from src import config
from src.data import load_raw, make_splits, get_xy
from src.preprocessing import build_baseline
from src.models import get_models
from src.evaluation import evaluate, log_experiment
```

## Dataset

The dataset is selected on **October 31, 2026** from the five proposed candidates:

| Candidate | Likely task |
|---|---|
| NYC Parking Tickets | Violation-type classification |
| CMS Open Payments 2025 | Payment-nature classification / amount regression |
| Divvy Bike Trips | Member vs. casual classification / trip-duration regression |
| ACS PUMS 2022 California | Income classification / regression |
| Hotel Reservation | Booking-cancellation prediction |

Data is **never committed**. Download instructions, source, license and a dataset card will be added here once
the choice is made. Raw files go in `data/raw/`.

## Roadmap

| Stage | Deliverable | Due |
|---|---|---|
| 0 | Group creation & dataset selection | Oct 31, 2026 |
| 1–2 | Problem statement, dataset card, EDA | Nov 7, 2026 |
| 3–4 | Baseline pipeline + AI-assisted pipeline with before/after evidence | Nov 21, 2026 |
| 5–6 | Comparative modeling + baseline vs. AI-assisted experiment | Dec 3, 2026 |
| 7–9 | LaTeX report, final notebooks, Google Sites portfolio | Dec 7, 2026 |
| 10 | Project defense | Dec 8–9, 2026 |
| ★ | Bonus: interactive Streamlit interface | Dec 6, 2026 |

## Contributing

`main` always runs end to end and only changes through reviewed pull requests.

- **Branches:** `<stage>/<short-name>`, e.g. `eda/missing-values`, `prep/knn-imputer`, `model/random-forest`
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) with types `feat`, `fix`, `docs`, `exp`, `refactor`, `chore`
  ```
  feat(prep): add KNN imputation for station coordinates
  exp(models): run random forest on both pipelines
  ```
- **Notebooks:** reusable code goes in `src/`; only one person edits a milestone notebook at a time;
  outputs are stripped automatically by `nbstripout`.
- **Milestones** are tagged: `stage-0`, `stage-1-2`, `stage-3-4`, `stage-5-6`, `final`.

## Team

**Iyed** · **Radja** · **Douaa**

No one owns a stage: all three of us work on and review every part, from EDA to the final defense.

---

<div align="center">
<sub>Academic project · Master's in Data Science · 2026</sub>
</div>
