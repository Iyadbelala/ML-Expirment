# NYC Parking Tickets — Phases 3 & 4: Preprocessing & Team Work Plan

**Project:** AI-Assisted Data Preprocessing and Comparative Machine Learning Modeling  
**Dataset:** NYC Parking Tickets (FY2014–FY2017)  
**Target:** `violation_code`  
**Task:** Supervised multiclass classification  
**Team:** Bennamoun Radja, Karboua Douaa (Doudi), Belala Iyed  
**Deadline for both phases:** November 21, 2026  
**Status:** Proposed plan — subject to approval and review of Phase 2 EDA outputs.

## 1. Project context

Phase 2 (EDA) examines dataset structure, column types, missing values, duplicates, target distribution, class imbalance, outliers, inconsistencies, relationships between variables, fiscal-year differences, and potential leakage. These are investigation areas; they should **not** be treated as confirmed findings until the actual notebook results are reviewed.

The project asks whether AI-assisted preprocessing improves downstream machine-learning performance compared with conventional preprocessing. Later phases will train and compare **at least three ML algorithms** under fair experimental conditions.

- **Phase 3 — Conventional / baseline preprocessing:** Use justified standard cleaning and feature-transformation methods to prepare data for ML.
- **Phase 4 — AI-assisted preprocessing:** Address a demonstrated data-quality or representation problem using a justified AI/ML-based method.
- **Phases 5–6 — Modeling and comparison:** Evaluate models trained with the two preprocessing approaches, including predictive performance, computational costs, limitations, and interpretation.

The two pipelines should share the same data population, target definition, feature eligibility rules, split indices, and evaluation strategy wherever appropriate. Only the preprocessing choices being tested should differ.

## 2. Complete workload

| Step | Task | Phase | Estimated difficulty |
|---|---|---|---|
| 1 | Review EDA findings and select preprocessing priorities | Shared | Easy–Moderate |
| 2 | Define input features, target, exclusions, shared data scope, and splitting | Shared | Moderate |
| 3 | Implement justified conventional cleaning and missing-value treatment | 3 | Moderate |
| 4 | Implement categorical encoding and numerical scaling where needed | 3 | Moderate |
| 5 | Assemble and validate the conventional baseline pipeline | 3 | Moderate |
| 6 | Select and justify one AI-assisted method for a demonstrated problem | 4 | Moderate |
| 7 | Implement the selected AI-assisted preprocessing technique | 4 | Moderate–High |
| 8 | Integrate and validate the alternative AI pipeline | 4 | High |
| 9 | Document both approaches and prepare reproducible deliverables | Both | Moderate |

The precise methods and difficulty depend on confirmed Phase 2 findings. Missing-value treatment, scaling, duplicate removal, class balancing, etc. are **not automatically mandatory** merely because they are common techniques.

## 3. Proposed team distribution

### Bennamoun Radja — Data quality & AI method selection

**Phase 3 responsibilities**
- Translate confirmed EDA data-quality findings into a cleaning strategy.
- Identify appropriate rules for missing, invalid, and duplicate records.
- Implement justified conventional cleaning/imputation as reusable transformations.
- Record before/after quality checks and explain each decision.

**Phase 4 responsibilities**
- Investigate candidate AI-assisted techniques for the demonstrated problems.
- Lead the discussion and justification of the proposed method (team approval required).
- Define diagnostics and criteria to evaluate the preprocessing effect.
- Document expected benefits, limitations, leakage risks, and computational costs.
- Take substantial responsibility for AI diagnostics and final documentation to balance implementation workload.

**Deliverables**
- `P3_cleaning.ipynb`
- Reusable conventional cleaning component
- Before/after cleaning summary and EDA-based justifications
- `P4_method_selection.ipynb` (or a dedicated method-selection section)
- AI-method justification, evaluation criteria, and diagnostic documentation

**Difficulty:** Moderate–High.  
**Dependencies:** Agreed EDA findings, feature rules, and training-only fitting conventions.

### Karboua Douaa (Doudi) — Feature transformations & AI implementation

**Phase 3 responsibilities**
- Investigate categorical and numerical feature types.
- Choose and implement suitable categorical encoding.
- Address high-cardinality categories if necessary.
- Apply numerical scaling only when justified.
- Test that learned transformations fitted on training data work consistently on validation and test data.

**Phase 4 responsibilities**
- Implement the AI-assisted technique approved by the team.
- Ensure all learned parameters are fitted on training data only.
- Test the technique's settings, output, execution time, and memory demands.
- Record the data changes produced by the AI method.

**Deliverables**
- `P3_transformations.ipynb`
- Reusable encoding/scaling components
- Feature transformation summary and justifications
- `P4_ai_method.ipynb`
- AI preprocessing component and diagnostic results

**Difficulty:** High.  
**Dependencies:** Agreed features/splits; approved AI method for final implementation. Preliminary feasibility research can run in parallel.

### Belala Iyed — Experimental setup, integration & validation

**Phase 3 responsibilities**
- Define reproducible train/validation/test splitting before any data-dependent preprocessing is fitted.
- Establish shared data loading, input/output interfaces, feature names, and random seeds.
- Integrate Radja's cleaning and Doudi's transformations into the baseline pipeline.
- Validate shapes, consistent columns, leakage prevention, and reproducibility.

**Phase 4 responsibilities**
- Integrate the approved AI preprocessing component into the alternative pipeline.
- Reuse the same experimental split and shared components where appropriate.
- Verify training-only fitting and proper handling of validation/test data.
- Test reproducibility and prepare pipeline outputs for comparative modeling.

**Deliverables**
- `P3_baseline_pipeline.ipynb`
- Reusable conventional pipeline
- `P4_ai_pipeline.ipynb`
- AI pipeline integration and validation report
- Shared splitting/configuration conventions

**Difficulty:** High.  
**Dependencies:** Initial EDA/feature agreement; Radja and Doudi's reusable components for final integration. Splitting and pipeline scaffolding can start early.

## 4. Everyone must learn every major requirement

Primary ownership does not mean exclusive understanding. Each member should run the final pipelines, practice an end-to-end example, review teammates' code, and be able to explain the rationale for each step.

| Requirement | Radja | Doudi | Iyed |
|---|---|---|---|
| Cleaning and imputation | **Lead** | Review | Validate |
| Encoding and scaling | Review/test | **Lead** | Integrate |
| Data splitting | Practice | Practice | **Lead** |
| Baseline pipeline | Contribute | Contribute | **Lead** |
| AI method selection | **Lead** | Evaluate | Evaluate |
| AI implementation | Test | **Lead** | Integrate |
| Leakage prevention and reproducibility | Verify | Verify | **Lead** |
| Documentation | Own sections | Own sections | Own sections |

## 5. Work order and dependencies

1. **All three:** Review EDA, confirm dataset scope and target, agree on feature eligibility, leakage exclusions, split strategy, interfaces, and the AI problem to investigate.
2. **Parallel work:** Radja develops the cleaning component and researches AI methods; Doudi develops feature transformations and prototypes AI options; Iyed establishes splits and pipeline structure.
3. **Team decision:** Approve the AI-assisted method based on demonstrated EDA evidence and practical feasibility.
4. **Integration:** Combine conventional components into Phase 3's baseline; incorporate the AI technique into a separately identifiable Phase 4 pipeline.
5. **All three:** Run, cross-review, validate, explain, and document both pipelines.

**Critical order:** Define the split before fitting learned preprocessing transformations. Fit imputers, encoders, scalers, anomaly detectors, or other learned preprocessing only on training data. If SMOTE or similar resampling is selected, apply it to training data only. Do not use the test set to choose methods or tune parameters.

## 6. Shared conventions

- Preserve the original raw dataset.
- Agree on whether to use all FY2014–FY2017 files, a harmonized combined dataset, or a justified subset; do not assume a particular choice.
- Use the same target and feature eligibility rules in both pipelines.
- Use the same reproducible train/validation/test split indices.
- Prevent target leakage and train/validation/test leakage.
- Fit learned transformations using training data only and apply them consistently elsewhere.
- Keep components reusable, avoid duplicate or conflicting notebook transformations, and document any pipeline-specific differences.
- Record random seeds, software versions, parameters, memory and execution time where feasible.
- Reserve the test set for final evaluation, not preprocessing selection.

## 7. Final deliverables

- [ ] **Phase 3:** Structured conventional preprocessing notebook.
- [ ] **Phase 4:** Structured AI-assisted preprocessing notebook.
- [ ] Shared reproducible training/validation/test split.
- [ ] Reusable baseline and AI preprocessing components.
- [ ] EDA-backed decisions and explanations of transformations.
- [ ] Validation checks for leakage, output consistency, and reproducibility.
- [ ] AI-method diagnostics, parameters, limitations, and computational considerations.
- [ ] All three team members review and understand both pipelines.

## 8. Proposed timeline

| Dates | Priority |
|---|---|
| November 11–12 | Review EDA evidence, agree on shared setup, identify AI problem |
| November 13–15 | Build conventional components and investigate AI technique |
| November 16–18 | Implement AI method and integrate both pipelines |
| November 19–20 | Validate, cross-review, and document |
| November 21 | Final submission |

## 9. Decisions still pending

1. Review the actual Phase 2 notebook outputs and confirm the data-quality problems.
2. Confirm dataset scope, feature eligibility, and train/validation/test strategy.
3. Choose a suitable AI-assisted method only after reviewing the evidence.
4. Adjust the task balance if the AI technique or integration proves more demanding than expected.
5. Approve this **provisional** distribution before implementation.

**Planning principle:** Phase 3 and Phase 4 remain separate deliverables, but are designed together to enable a fair downstream comparison.
