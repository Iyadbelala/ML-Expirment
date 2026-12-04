"""NYC Parking Intelligence: Streamlit front end for the violation-code models.

Run it from this folder so Streamlit picks up .streamlit/config.toml:

    cd App
    streamlit run app.py
"""

from __future__ import annotations

from datetime import date, time

import pandas as pd
import streamlit as st
from predictor.catalog import (
    AGENCIES,
    BODY_TYPES,
    BOROUGHS,
    MAKES,
    MONTHS,
    PIPELINES,
    PLATE_TYPES,
    STATES,
    WEEKDAYS,
    option_label,
    ordered_options,
    precinct_borough,
    violation_info,
)
from predictor.features import OTHER, UNKNOWN, Ticket, load_encoder
from predictor.models import MODELS, predict
from predictor.results import METRICS, per_class, test_results
from ui import components as ui
from ui.theme import inject

st.set_page_config(
    page_title="NYC Parking Intelligence",
    page_icon=":material/local_parking:",
    layout="wide",
)
inject()

ENCODER = load_encoder()
RESULTS = test_results()

DEFAULTS = {
    # MLP A is the best run on macro-F1; fall back to SGD if its weights are absent.
    "model": "mlp" if MODELS["mlp"].any_available() else "sgd",
    "pipeline": "A",
    "borough": "NY",
    "precinct": "14",
    "issue_date": date.today(),
    "violation_time": time(10, 30),
    "agency": "T",
    "body": "SEDAN",
    "make": "HONDA",
    "state": "NY",
    "plate": "PAS",
}
EXAMPLES = {
    "Midtown delivery van": dict(
        borough="NY", precinct="14", agency="T", body="VAN", make="FORD", state="NY",
        plate="COM", violation_time=time(11, 15), issue_date=date(2016, 3, 8)),
    "Morning sedan in Brooklyn": dict(
        borough="K", precinct="78", agency="T", body="SEDAN", make="HONDA", state="NY",
        plate="PAS", violation_time=time(9, 5), issue_date=date(2016, 5, 16)),
    "Queens SUV, school hours": dict(
        borough="Q", precinct="109", agency="V", body="SUBN", make="TOYOT", state="NY",
        plate="PAS", violation_time=time(14, 20), issue_date=date(2016, 10, 12)),
    "Late night in the Bronx": dict(
        borough="BX", precinct="44", agency="P", body="SEDAN", make="NISSA", state="NJ",
        plate="PAS", violation_time=time(23, 40), issue_date=date(2016, 7, 23)),
}
INPUT_KEYS = tuple(DEFAULTS)

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_example() -> None:
    name = st.session_state.get("example")
    if name:
        st.session_state.update(EXAMPLES[name])
    st.session_state["example"] = None


def run_label(model: str, pipeline: str) -> str:
    return f"{MODELS[model].short} · {pipeline}"


# ---------------------------------------------------------------- header
top_codes = sorted(range(1, 100), key=lambda c: -violation_info(c).raw_tickets)[:14]
ui.render(ui.hero(
    "NYC Parking Intelligence",
    "Machine learning prediction & analysis system",
    "Violation-code classifier · NYC tickets FY2014–2017",
))
ui.render(ui.stat_strip([
    ("tickets modelled", "41.3M"),
    ("violation codes", 99),
    ("encoded features", ENCODER.n_features),
    ("preprocessing pipelines", len(PIPELINES)),
    ("model runs compared", len(RESULTS)),
]))
ui.render(ui.ticker([(c, violation_info(c).title) for c in top_codes]))

tab_predict, tab_models, tab_pipelines = st.tabs(["Prediction", "Models", "Pipelines"])


# ---------------------------------------------------------------- prediction
def precinct_options(borough: str) -> list[str]:
    numbers = sorted(int(v) for v in ENCODER.vocab["precinct_clean"] if v.isdigit())
    if borough != UNKNOWN:
        numbers = [n for n in numbers if precinct_borough(n) == borough]
    return [str(n) for n in numbers] + [OTHER, UNKNOWN]


def precinct_label(value: str) -> str:
    if value == OTHER:
        return "Other precinct (rare in training data)"
    if value == UNKNOWN:
        return "Not recorded"
    return f"Precinct {value}"


def select(label: str, key: str, column: str, names: dict[str, str], first: str | None = None):
    options = ordered_options(ENCODER.vocab[column], names, first)
    return st.selectbox(label, options, key=key, format_func=lambda v: option_label(v, names))


def ticket_from_state() -> Ticket:
    s = st.session_state
    return Ticket(
        issue_date=s.issue_date, violation_time=s.violation_time, county=s.borough,
        precinct=s.precinct, agency=s.agency, body_type=s.body, make=s.make,
        state=s.state, plate_type=s.plate,
    )


def chips_for(row: dict, when: time | None) -> list[tuple[str, str, bool]]:
    def flag(value) -> bool:
        return value in (OTHER, UNKNOWN)

    month, weekday = row["issue_month"], row["issue_weekday"]
    county = row["county_clean"]
    return [
        ("Month", MONTHS[int(month) - 1] if month != UNKNOWN else "Not recorded", flag(month)),
        ("Weekday", WEEKDAYS[int(weekday)] if weekday != UNKNOWN else "Not recorded",
         flag(weekday)),
        ("Time", when.strftime("%H:%M") if when else "Missing", when is None),
        ("Borough", BOROUGHS.get(county, county), flag(county)),
        ("Precinct", row["precinct_clean"], flag(row["precinct_clean"])),
        ("Agency", row["agency_clean"], flag(row["agency_clean"])),
        ("Body", row["body_clean"], flag(row["body_clean"])),
        ("Make", row["make_clean"], flag(row["make_clean"])),
        ("State", row["state_clean"], flag(row["state_clean"])),
        ("Plate", row["plate_clean"], flag(row["plate_clean"])),
    ]


with tab_predict:
    ui.render(ui.section(
        "01 · Predict",
        "Predict a parking violation",
        "Describe a ticket's place, time and vehicle. The model returns the most likely "
        "violation code out of 99, with its runners-up.",
    ))
    st.pills("Try an example", list(EXAMPLES), key="example", on_change=apply_example)

    form_col, gap, result_col = st.columns([1.08, 0.06, 1])

    with form_col:
        ui.render(ui.step("Model"))
        model_key = st.selectbox(
            "Machine learning model", list(MODELS), key="model",
            format_func=lambda k: MODELS[k].name if MODELS[k].any_available()
            else f"{MODELS[k].name} · not connected",
        )
        spec = MODELS[model_key]
        if st.session_state.pipeline not in spec.pipelines:
            st.session_state.pipeline = spec.pipelines[0]
        pipeline = st.segmented_control(
            "Preprocessing pipeline", list(spec.pipelines), key="pipeline", required=True,
            format_func=lambda p: f"{p} · {PIPELINES[p].name}", width="stretch",
        )

        ui.render(ui.step("Where & when"))
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Borough", list(BOROUGHS), key="borough", format_func=BOROUGHS.get)
        options = precinct_options(st.session_state.borough)
        if st.session_state.precinct not in options:
            st.session_state.precinct = options[0]
        with c2:
            st.selectbox("Precinct", options, key="precinct", format_func=precinct_label)
        c3, c4 = st.columns(2)
        with c3:
            st.date_input("Issue date", key="issue_date", format="YYYY/MM/DD")
        with c4:
            st.time_input("Violation time", key="violation_time", step=300)
        select("Issuing agency", "agency", "agency_clean", AGENCIES)

        ui.render(ui.step("Vehicle"))
        v1, v2 = st.columns(2)
        with v1:
            select("Vehicle body type", "body", "body_clean", BODY_TYPES, first="SEDAN")
        with v2:
            select("Vehicle make", "make", "make_clean", MAKES)
        v3, v4 = st.columns(2)
        with v3:
            select("Registration state", "state", "state_clean", STATES, first="NY")
        with v4:
            select("Plate type", "plate", "plate_clean", PLATE_TYPES, first="PAS")

        available = spec.is_available(pipeline)
        st.write("")
        clicked = st.button(
            "Predict violation" if available else "Model not connected",
            type="primary", width="stretch", disabled=not available,
        )

    signature = tuple(str(st.session_state[k]) for k in INPUT_KEYS)
    if clicked and available:
        ticket = ticket_from_state()
        x, row = ENCODER.encode(ticket)
        previous = st.session_state.get("result")
        st.session_state.result = {
            "signature": signature,
            "model": model_key,
            "pipeline": pipeline,
            "candidates": predict(model_key, pipeline, x, top_k=5),
            "row": row,
            "time": ticket.violation_time,
            "active": int((x != 0).sum()),
            "run": (previous["run"] + 1) if previous else 1,
        }

    with result_col:
        ui.render(ui.step("Prediction output"))
        result = st.session_state.get("result")
        if not available:
            ui.render(ui.notice(
                f"{spec.name} weights are not in the app yet",
                f"Pipeline {pipeline} for this model was trained on Kaggle and its weights were "
                "never committed. Export them once and restart the app:",
                spec.how_to_enable,
            ))
        elif result is None:
            ui.render(ui.empty_state(
                "Fill in the ticket, then press Predict.",
                f"Selected: {spec.name}, pipeline {pipeline} ({PIPELINES[pipeline].name}).",
            ))
        else:
            r_model, r_pipe = result["model"], result["pipeline"]
            best = result["candidates"][0]
            info = violation_info(best.code)
            facts = []
            pc = per_class(r_model, r_pipe)
            if pc is not None and best.code in pc.index:
                c = pc.loc[best.code]
                facts = [
                    ("Precision", f"{c['precision'] * 100:.0f}%"),
                    ("Recall", f"{c['recall'] * 100:.0f}%"),
                    ("F1", f"{c['f1']:.2f}"),
                    ("Test tickets", ui.compact(c["support"])),
                ]
            ui.render(ui.result_card(
                run_id=result["run"],
                stale=result["signature"] != signature,
                eyebrow=f"{MODELS[r_model].name} · Pipeline {r_pipe} · {PIPELINES[r_pipe].name}",
                code=best.code,
                title=info.title,
                dataset_label=info.dataset_label,
                score=best.score,
                candidates=[(c.code, violation_info(c.code).title, c.score)
                            for c in result["candidates"]],
                facts=facts,
                chips=chips_for(result["row"], result["time"]),
                active=result["active"],
                total=ENCODER.n_features,
            ))


# ---------------------------------------------------------------- models
SGD_LAYERS = [("229", 22, False), ("99", 10, False)]
MLP_LAYERS = [("229", 22, False), ("1024", 100, True), ("512", 50, True), ("99", 10, False)]
RF_LAYERS = [("229", 22, False), ("100 trees", 100, True), ("99", 10, False)]
FAMILIES = {"sgd": "Linear", "mlp": "Neural network", "rf": "Tree ensemble"}

with tab_models:
    ui.render(ui.section(
        "02 · Models",
        "Three model families, one evaluation",
        "All three read the same 229 features and are scored by the same evaluation function on "
        "the untouched test split of 6,188,140 tickets.",
    ))
    left, middle, right = st.columns(3, gap="medium")
    for column, key, layers, text, spec_rows in (
        (left, "sgd", SGD_LAYERS,
         "A linear classifier: one logistic model per violation code, trained by stochastic "
         "gradient descent on batches of 500,000 tickets.",
         [("Estimator", "SGDClassifier, log-loss (one-vs-rest)"),
          ("Regularisation", "L2, alpha = 1e-6"),
          ("Training", "9 epochs, batches of 500,000, reshuffled each epoch"),
          ("Parameters", "22,770"),
          ("Notebooks", "05-sgd-logistic-regression-pipeline-{A,B,C}")]),
        (middle, "mlp", MLP_LAYERS,
         "A neural network with two hidden layers, trained on GPU with a class-weighted loss "
         "so rare violation codes carry more weight.",
         [("Architecture", "229 → 1024 → 512 → 99"),
          ("Hidden layers", "BatchNorm, ReLU, dropout 0.1"),
          ("Optimiser", "AdamW, lr 1e-3 with cosine decay"),
          ("Loss", "Cross-entropy weighted by 1 / count^0.35"),
          ("Training", "50 epochs, batch 4,096; best epoch A 42, B 48"),
          ("Parameters", "814,179"),
          ("Notebook", "05-06-MLP-Final-Neutral")]),
        (right, "rf", RF_LAYERS,
         "An ensemble of 100 decision trees, each grown on its own bootstrap sample; the "
         "forest's score for a code is the mean of the trees' leaf shares.",
         [("Estimator", "RandomForestClassifier, 100 trees"),
          ("Splits", "√229 ≈ 15 candidate features per split"),
          ("Sampling", "Bootstrap of 1,000,000 tickets per tree"),
          ("Leaves", "At least 20 tickets, tuned on validation macro-F1"),
          ("Class weights", "None"),
          ("Size", "About 2.0M nodes, 1.0M leaves")]),
    ):
        spec = MODELS[key]
        live = [p for p in spec.pipelines if spec.is_available(p)]
        with column:
            ui.render(ui.model_card(
                name=spec.name,
                family=FAMILIES[key],
                status=f"Live · {' '.join(live)}" if live else "Not connected",
                live=bool(live),
                text=text,
                layers=layers,
                spec=spec_rows,
            ))

    ui.render(ui.section(
        "Test-set performance",
        "How every run scores",
        "Pick a metric. The best run is drawn in black.",
    ))
    metric = st.segmented_control(
        "Metric", list(METRICS), key="metric", default="macro_f1", required=True,
        format_func=lambda k: METRICS[k][0], label_visibility="collapsed",
    )
    ranked = RESULTS.dropna(subset=[metric]).sort_values(metric, ascending=False)
    scale = ranked[metric].max() / 0.92
    ui.render(ui.ranked_bars(
        [(run_label(r.model, r.pipeline), PIPELINES[r.pipeline].name, r[metric],
          ui.pct(r[metric], 2))
         for _, r in ranked.iterrows()],
        highlight=0,
        scale=scale,
    ))
    ui.render(f'<p class="npi-caption">{ui.esc(METRICS[metric][1])} One run per configuration '
              "(seed 42), so gaps under about one point may not hold on another seed.</p>")

    table_rows = [
        [run_label(r.model, r.pipeline),
         *[ui.pct(r[k], 2) if pd.notna(r[k]) else "–" for k in METRICS],
         f"{r.train_time_s / 60:.0f} min", f"{r.predict_time_s:.1f} s", f"{r.peak_ram_gb:.1f} GiB"]
        for _, r in RESULTS.iterrows()
    ]
    ui.render(ui.details("Table view: all metrics and compute cost", ui.table(
        ["Run", *[METRICS[k][0] for k in METRICS], "Training", "Test prediction", "Peak RAM"],
        table_rows,
    )))


# ---------------------------------------------------------------- pipelines
def delta(model: str, pipeline: str, metric: str) -> float | None:
    rows = RESULTS.set_index(["model", "pipeline"])
    if (model, pipeline) not in rows.index or (model, "A") not in rows.index:
        return None
    return rows.loc[(model, pipeline), metric] - rows.loc[(model, "A"), metric]


with tab_pipelines:
    ui.render(ui.section(
        "03 · Pipelines",
        "Same tickets, three ways to handle imbalance",
        "Every pipeline shares the Phase 3 foundation. B and C only change the training set, "
        "adding rows for the 40 rarest violation codes; validation and test sets are identical.",
    ))
    ui.render(ui.step("Shared foundation · Phase 3"))
    ui.render(ui.timeline([
        ("42.3M", "Raw tickets", "Four fiscal years, FY2014–FY2017, never modified."),
        ("41.26M", "De-duplicated", "Exact and confirmed cross-year duplicates removed."),
        ("24 cols", "Cleaned", "Leaking and empty columns dropped; fixed rules for dates, "
                               "times, makes and body types."),
        ("70/15/15", "Stratified split", "Code 0 excluded: 28.9M train, 6.19M validation, "
                                         "6.19M test."),
        ("9 → 12", "Feature engineering", "Month, weekday and cyclic hour; values under 0.1% "
                                          "of training rows grouped into OTHER."),
        ("229", "One-hot encoded", "Sparse matrix; every encoder fitted on training data only."),
    ]))

    ui.render(ui.step("Three training sets"))
    trained = {p: [MODELS[k].short for k in MODELS if p in MODELS[k].pipelines] for p in PIPELINES}
    cols = st.columns(3, gap="medium")
    for i, (column, info) in enumerate(zip(cols, PIPELINES.values(), strict=True)):
        added_label = {"A": "Added rows", "B": "Synthetic rows", "C": "Copied rows"}[info.key]
        with column:
            ui.render(ui.pipeline_card(
                letter=info.key, name=info.name, kind=info.kind, text=info.summary,
                nums=[("Training rows", ui.compact(info.train_rows)),
                      (added_label, f"{info.added_rows:,}"),
                      ("Codes oversampled", "–" if info.key == "A" else "40"),
                      ("Models trained", " · ".join(trained[info.key]))],
                delay=i * 90,
            ))

    ui.render(ui.step("Who gets oversampled"))
    ui.render(ui.table(
        ["Tier", "Training tickets per code", "Target after oversampling", "Codes"],
        [["Tier 1", "fewer than 1,000", "1,000", "28"],
         ["Tier 2", "1,000 to 4,999", "5,000", "12"],
         ["Untouched", "5,000 or more", "unchanged", "59"]],
        bold_col=3,
    ))
    ui.render('<p class="npi-caption">The smallest class, code 87, has 34 training tickets. '
              "SMOTEN generated 48,049 rows and geographic plausibility filtering kept 48,039; "
              "random oversampling copies 48,049 existing rows to the same targets.</p>")

    ui.render(ui.step("What changed vs Pipeline A · test set"))
    delta_metrics = ["macro_f1", "macro_recall", "macro_f1_treated", "macro_recall_treated"]
    delta_rows = [
        (run_label(m, p), [delta(m, p, k) for k in delta_metrics])
        for m, p in (("sgd", "B"), ("sgd", "C"), ("mlp", "B"), ("rf", "B"))
        if delta(m, p, "macro_f1") is not None
    ]
    ui.render(ui.delta_grid([METRICS[k][0] for k in delta_metrics], delta_rows))

    sgd_b, sgd_c = delta("sgd", "B", "macro_f1"), delta("sgd", "C", "macro_f1")
    mlp_b = delta("mlp", "B", "macro_f1")
    mlp_rec = delta("mlp", "B", "macro_recall_treated")
    scores = RESULTS.set_index(["model", "pipeline"])["macro_f1"]
    st.write("")
    if None not in (sgd_b, sgd_c, mlp_b, mlp_rec):
        ui.render(ui.takeaways([
            ("SGD gains a little",
             f"Macro-F1 moves {sgd_b * 100:+.2f} pp with SMOTEN and {sgd_c * 100:+.2f} pp with "
             "random oversampling, mostly from the 40 treated codes."),
            ("MLP trades precision for recall",
             f"SMOTEN lifts treated-code recall {mlp_rec * 100:+.1f} pp, but overall macro-F1 "
             f"moves {mlp_b * 100:+.2f} pp because precision drops."),
            ("Copies keep pace with synthesis",
             f"For SGD, plain duplication (C) reaches {ui.pct(scores['sgd', 'C'], 2)} macro-F1 "
             f"against {ui.pct(scores['sgd', 'B'], 2)} for SMOTEN (B): synthetic variety shows "
             "no advantage over copying in this experiment."),
        ]))

ui.render(ui.footer(
    "Test metrics · 6,188,140 held-out tickets · seed 42",
    "Inference runs locally in NumPy · Streamlit",
))
