# Executive Memo: Home Credit Default Risk Modeling & Calibration

## Decision Summary
A tuned **LightGBM** model with **isotonic probability calibration** outperforms the naive base-rate benchmark and logistic regression on held-out Home Credit loan applications (`application_train.csv`), lifting held-out ROC AUC from **0.5000** (naive) and **0.7483** (Logistic Regression) to **0.7704** (uncalibrated LightGBM) and **0.7712** (calibrated LightGBM), with Log Loss of **0.2419** and Brier Score of **0.0669**.

## Dataset & Leak-Free Setup
- **Source:** `application_train.csv` (`307,511` rows, `122` raw columns, `8.0729%` default base rate across `24,825` defaults).
- **Split & Feature Guard:** Stratified 80/20 split (`246,008` train / `61,503` held-out) fit strictly on training data, dropping `SK_ID_CURR` and `FLAG_DOCUMENT_2` to retain **119** features in the base pipeline alongside `bureau.csv` and `installments_payments.csv` feature aggregations.

## Operational Triage & Slice Risks
- **Alert Tier:** Targeting the top-15% risk band (`PD >= 0.1491`) provides a structured triage threshold for underwriting review.
- **Slice Vulnerabilities:** False Negative Rate (FNR) and False Positive Rate (FPR) diagnostics across contract types, region tiers, and loan sizes flag **Revolving loans** and **Region Rating 3** as higher-error slices requiring closer review.
- **Local Explainability:** SHAP waterfall analysis on high-risk (`SK_ID_CURR=250277`), low-risk (`172286`), and borderline (`224183`) applications supports case-level review.
