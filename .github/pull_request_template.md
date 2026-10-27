## What & why

<!-- One or two sentences. Link the issue: Closes #… -->

## Checklist

- [ ] Notebook runs top to bottom (Restart & Run All)
- [ ] Every chart or table has a written observation
- [ ] Reusable code is in `src/`, not copied between notebooks
- [ ] Results logged in `results/experiments.csv` (if this PR runs experiments)

## Leakage checklist (for preprocessing / modeling PRs)

- [ ] Learned transformations are fit on training data only (inside a `Pipeline`)
- [ ] Resampling (SMOTE / CTGAN) happens only inside training folds
- [ ] Label-quality methods never see test labels
- [ ] No feature uses information unavailable at prediction time
- [ ] Same splits (`src/data.py`) and same `evaluate()` as every other model
- [ ] Test set untouched; tuning used validation data or CV
