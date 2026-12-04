# NYC Parking Intelligence (Streamlit app)

An interface for the project's violation-code models. You describe a ticket (where, when,
which vehicle), choose a model and a preprocessing pipeline, and get the most likely
violation code out of 99, with the runners-up. Two more tabs compare the models and the
three pipelines using the test-set results from the notebooks.

## Run it

```bash
pip install -r App/requirements.txt     # streamlit, numpy, pandas
cd App
streamlit run app.py
```

Run it from inside `App/` so Streamlit loads `.streamlit/config.toml`, which holds the black-on-white
theme. The page CSS covers most of the look if you start it from somewhere else.

The app needs no scikit-learn, PyTorch or raw data. Every file it reads is in `artifacts/`.

## What is in the folder

```
App/
├── app.py                  page layout: Prediction, Models, Pipelines tabs
├── predictor/
│   ├── features.py         turns a ticket into the 229 one-hot features (mirrors Phase 3)
│   ├── models.py           NumPy inference for SGD, MLP and random forest + model registry
│   ├── results.py          test metrics and per-class scores for the Models/Pipelines tabs
│   └── catalog.py          readable labels for codes, boroughs, makes, pipelines
├── ui/
│   ├── theme.py            all CSS (type, motion, Streamlit widget overrides)
│   └── components.py       HTML building blocks (hero, result card, bars, tables)
├── artifacts/              everything the app loads (about 66 MB, mostly the forest's trees)
│   ├── feature_names.json  the 229 encoded columns, in training order
│   ├── models/*.npz        model weights (and the forest's trees) as plain arrays
│   ├── results/            per-run test metrics and per-class CSVs
│   ├── violation_codes.json  dataset description and ticket count per code
│   └── manifest.json       where each artifact came from (with SHA-256 of the source zip)
├── scripts/                one-off tools that build artifacts/ (not used at runtime)
└── .streamlit/config.toml
```

## How the artifacts were made

| Script | What it does | Needs |
|---|---|---|
| `scripts/export_artifacts.py` | Reads the SGD zips in `results/figures/`, checks each model (log-loss SGDClassifier, 99 × 229 weights, labels 1 to 99) and writes the weights and results. | joblib, scikit-learn |
| `scripts/export_mlp.py <zip or folder>` | Converts the MLP checkpoints to `.npz` and checks that the NumPy forward pass matches PyTorch (max gap under 1e-4, same argmax; the actual gap was 1.9e-6). | torch |
| `scripts/export_rf.py <zip or folder>` | Flattens the random-forest trees into arrays (`rf_{A,B}.npz`), checks that the NumPy forest matches scikit-learn's `predict_proba` (max gap under 1e-5, same argmax; the actual gap was 5.3e-9, with the same top 5 on every check row), and copies the results CSVs as `rf_{A,B}_*.csv`. | joblib, scikit-learn |
| `scripts/build_violation_codes.py` | Takes the most common description for each code from the raw CSVs. | pyarrow, `data/raw/` |
| `scripts/sanity_check.py` | Samples raw tickets, cleans them with the Phase 3 rules, runs them through the app's encoder and models, and compares accuracy and weighted-F1 with the reported test results. | pyarrow, `data/raw/` |

Run them from the repository root, for example `python App/scripts/sanity_check.py`.

The SGD models were pickled with scikit-learn 1.6.1 and do not load on newer versions.
`export_artifacts.py` unpickles them with one narrow workaround: it stubs only the private `_loss`
module, which inference never uses. It then saves the coefficients, so the app does not depend on
the scikit-learn version.

### Check that the app matches the notebooks

`sanity_check.py` is the end-to-end test. If a feature were in the wrong column, or a label
mapping were off by one, accuracy would collapse. The latest run on 211,139 sampled tickets:

| Run | Accuracy | Reported | Weighted-F1 | Reported |
|---|---|---|---|---|
| SGD A | 0.422 | 0.422 | 0.368 | 0.368 |
| SGD B | 0.420 | 0.421 | 0.364 | 0.364 |
| SGD C | 0.422 | 0.421 | 0.364 | 0.364 |
| MLP A | 0.449 | 0.447 | 0.427 | 0.425 |
| MLP B | 0.448 | 0.446 | 0.424 | 0.422 |
| RF A | 0.453 | 0.452 | 0.396 | 0.395 |
| RF B | 0.452 | 0.452 | 0.395 | 0.395 |

The sample is drawn from all four years, not from the exact test split, so small differences are
expected.

## Models in the app

| Model | Pipelines | Source |
|---|---|---|
| SGD logistic regression | A, B, C | `results/figures/SGD_AB_Complete_Final_Backup.zip`, `SGD_Pipeline_C_COMPLETE.zip` |
| Multilayer perceptron | A, B | `results/figures/mlp_final_results.zip` (Kaggle output of `05-06-MLP-Final-Neutral`) |
| Random forest | A, B | `results/figures/Random_forest_delivrebles.zip` (Stage 5–6 random-forest run) |

The app opens on the MLP, the best run on macro-F1. `artifacts/manifest.json` records which file
inside which zip each artifact came from, with its SHA-256.

After retraining the MLP, re-export it with
`python App/scripts/export_mlp.py results/figures/mlp_final_results.zip`. This rewrites
`artifacts/models/mlp_{A,B}.npz` and the MLP results CSVs. The random forest works the same way:
`python App/scripts/export_rf.py results/figures/Random_forest_delivrebles.zip` rewrites
`artifacts/models/rf_{A,B}.npz` and the RF results CSVs. Restart the app afterwards.

To add another model:

1. Write a class with `load(path)` and `predict_proba(X)`.
2. Add a `ModelSpec` for it to `MODELS` in `predictor/models.py`.
3. Put its results CSVs in `artifacts/results/`.

## Things to know

- **Scores are not probabilities.** SGD scores are one-vs-rest sigmoids rescaled to sum to 1,
  which is scikit-learn's own `predict_proba`. MLP scores are softmax outputs. Random-forest scores
  are the mean share of each code in the leaves the 100 trees reach. None of the models was
  calibrated, and the page says so.
- **Month and weekday come from any date you pick.** Phase 3 set both to UNKNOWN for dates outside
  FY2014–FY2017. Applying that rule here would make every present-day date "UNKNOWN", so the app
  reads the month and weekday from whatever date is entered.
- **Rare and missing values follow training.** Values seen in under 0.1% of training rows become
  OTHER, and blanks become UNKNOWN. The result card outlines every input that was grouped this way.
- **The mockup listed three inputs; the models use nine.** Borough, body type and time alone would
  leave most of the 229 features empty. The form also asks for precinct, date, agency, make,
  registration state and plate type, and four example tickets fill it in one click.
