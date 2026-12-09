# Day 4 Submission Email

**Subject:** Day 4 Submission - VJ Assist AI: TF-IDF + Logistic Regression Pipeline

---

Dear [Recipient Name],

I am submitting Day 4 of the VJ Assist AI project.

Day 4 adds a complete scikit-learn Pipeline that combines TF-IDF vectorization
with Logistic Regression, evaluates it on held-out data, saves the fitted
pipeline as a single artifact, and exposes it through a new prediction
endpoint.

What was delivered:

- Training pipeline (`train.py`): TF-IDF + Logistic Regression using the
  deterministic 75/25 split (24 training rows, 8 test rows, random_state=42).
- Held-out evaluation: accuracy 0.7500, macro F1 0.3750, including the
  per-class classification report and confusion matrix.
- Single saved artifact: `models/model.joblib` (31,852 bytes), reload-verified.
- Reusable inference module (`models/pipeline_predict.py`) with cached loading,
  input validation, and probability checks.
- New API route: `POST /predict/logistic`, returning `predicted_category`,
  `confidence`, and `class_probabilities`, with explicit 422/503/500 handling.
- Reports: `reports/metrics_latest.json`, a labeled
  `reports/confusion_matrix.csv`, and an append-only
  `reports/experiments.json`.
- Run comparison: `compare_runs.py` ranks at least two recorded runs by
  held-out macro F1.
- Documentation updated: README, implementation guide, and submission report.
- Tests: 29 Day 4 tests; the full suite passes with 81 tests.

Day 1, Day 2, and Day 3 functionality is preserved. The Day 3 `/predict`
route is unchanged, and the smoke runner passes for every route and both
prediction endpoints.

Repository: https://github.com/Trinath8055/AIFullStackProject (branch: main)
Full report: docs/submission-report.md

Known limitation: the dataset contains 32 cleaned tickets, so this is a working
baseline rather than a production model. The metrics are sensitive to the small
split and imbalanced classes.

Please let me know if you need any additional information.

Best regards,
[Your Name]
[Your Phone / Email - optional]
