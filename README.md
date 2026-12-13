# Home Credit Default Risk — Predictive Modeling & Calibration

End-to-end credit default risk pipeline on the **Home Credit Default Risk** dataset (`application_train.csv`), covering leak-free splits, baseline comparisons, `bureau.csv` and `installments_payments.csv` feature aggregations, tuned `LightGBM`, isotonic calibration, SHAP waterfall explanations, and slice risk diagnostics.

## Dataset Overview (`application_train.csv`)
- **Records & Columns:** 307,511 loan applications across 122 raw columns
- **Default Base Rate (`TARGET`):** 8.0729% (24,825 positive cases)
- **Train / Held-Out Split:** Stratified 80/20 split fit strictly on training data (246,008 train; 61,503 held-out)
- **Excluded Columns:** Dropped `SK_ID_CURR` and `FLAG_DOCUMENT_2` prior to fitting, passing **119 features** into the pipeline
- **Data Loader:** Checks `/kaggle/input/home-credit-default-risk/application_train.csv` first, then falls back to `kagglehub.competition_download("home-credit-default-risk")`

## Held-Out Performance (61,503 Rows)

| Model / Stage | ROC AUC | PR AUC | Log Loss | Brier Score | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Naive Baseline (Train Base Rate) | 0.5000 | 0.0807 | 0.2805 | 0.0742 | Constant probability benchmark |
| Logistic Regression Pipeline | 0.7483 | 0.2282 | 0.2492 | 0.0685 | Linear baseline with preprocessing |
| Tuned LightGBM (5-Fold Stratified CV) | 0.7704 | 0.2620 | 0.2423 | 0.0669 | `RandomizedSearchCV` (0.7659 mean CV ROC AUC) |
| Calibrated LightGBM (Isotonic) | **0.7712** | — | **0.2419** | **0.0669** | Calibrated probabilities & top-15% alert threshold (`PD >= 0.1491`) |

## Key Highlights
- **Slice Diagnostics:** Evaluates False Negative Rate (FNR) and False Positive Rate (FPR) across contract types, region tiers, and loan sizes, highlighting weaker performance on **Revolving loans** and **Region Rating 3**.
- **SHAP Explanations:** Inspects local drivers on high-risk (`SK_ID_CURR=250277`), low-risk (`172286`), and borderline (`224183`) applicants.
- **Repository Layout:** `README.md`, `.gitignore`, `src/load_data.py`, and `notebooks/home_credit_modeling.ipynb`.
