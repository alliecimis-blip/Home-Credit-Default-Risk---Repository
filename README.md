# Home-Credit-Default-Risk---Repository
### How to Write This Directly Into Your Codespace
Run this in your Codespace terminal (`verbose carnival`), then commit and push:

```bash
cat << 'EOF' > README.md
# Home Credit Default Risk — Predictive Modeling & Calibration

End-to-end credit default risk pipeline on the **Home Credit Default Risk** dataset (`application_train.csv`), progressing from leak-free baselines and feature engineering (`bureau.csv` and `installments_payments.csv`) to tuned `LightGBM`, probability calibration, SHAP local explanations, and slice-level risk diagnostics.

## Dataset Overview (`application_train.csv`)
- **Total Records & Columns:** 307,511 loan applications across 122 raw columns
- **Target Base Rate (`TARGET`):** 8.0729% default rate (24,825 positive default cases)
- **Train / Held-Out Split:** Stratified 80/20 split fit strictly on training data (246,008 training rows; 61,503 held-out evaluation rows)
- **Excluded / Leakage-Guard Columns:** Dropped `SK_ID_CURR` and `FLAG_DOCUMENT_2` prior to fitting, passing **119 features** into the modeling pipeline
- **Data Loader:** Checks `/kaggle/input/home-credit-default-risk/application_train.csv` first and falls back to `kagglehub.competition_download("home-credit-default-risk")`

## Model Performance on Held-Out Set (61,503 Rows)

| Model / Stage | ROC AUC | PR AUC | Log Loss | Brier Score | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Naive Baseline (Train Base Rate) | 0.5000 | 0.0807 | 0.2805 | 0.0742 | Constant probability benchmark |
| Logistic Regression Pipeline | 0.7483 | 0.2282 | 0.2492 | 0.0685 | Linear baseline with preprocessing |
| Tuned LightGBM (5-Fold Stratified CV) | 0.7704 | 0.2620 | 0.2423 | 0.0669 | `RandomizedSearchCV` (0.7659 mean CV ROC AUC) |
| Calibrated LightGBM (Isotonic) | **0.7712** | — | **0.2419** | **0.0669** | Improved probability calibration & ranking |

## Key Analytical & Operational Findings
- **Top-15% Alert Threshold:** At the top-15% risk tier (`PD >= 0.1491`), predicted default probabilities can be triaged for targeted underwriting review while tracking false negative and false positive trade-offs.
- **Slice Risk Diagnostics:** Evaluating False Negative Rate (FNR) and False Positive Rate (FPR) across contract types, region tiers, and loan sizes highlights weaker performance on **Revolving loans** and **Region Rating 3**, guiding where additional bureau and installment aggregations add value.
- **Local Explainability (SHAP):** Waterfall plots on representative applicants—high-risk (`SK_ID_CURR=250277`), low-risk (`172286`), and borderline (`224183`)—clarify how individual credit history and application attributes shift predicted default risk.
- **Supplementary Aggregations:** Designed to extend base application features with aggregated credit bureau (`bureau.csv`) and repayment history (`installments_payments.csv`) signals while guarding against data leakage and high-cardinality/missingness artifacts.

## Repository Structure
```text
Home-Credit-Default-Risk---Repository/
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   └── home_credit_modeling.ipynb
└── src/
    └── load_data.py
