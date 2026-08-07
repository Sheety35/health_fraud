# Healthcare Provider Fraud Detection

**Live App:** https://healthfraud-3pnaupg92is2crbyhjzzkp.streamlit.app/

**Author:** Shashank K

A machine learning system that predicts potentially fraudulent healthcare providers
from their Inpatient, Outpatient, and Beneficiary claims history.

## Problem Statement

Healthcare provider fraud costs insurers billions annually through billing for
services not rendered, duplicate claims, misrepresented services, and upcoding.
This project predicts **potentially fraudulent providers** based on the claims
they've filed, and surfaces which variables are most indicative of fraudulent
behaviour.

## Approach

Fraud is predicted at the **Provider level**, not the claim level. The pipeline:

1. **Data Management** — Inpatient, Outpatient, and Beneficiary claims are cleaned
   (dates parsed, chronic condition flags normalized, patient age/mortality derived)
   and merged.
2. **Feature Engineering** — ~37 features aggregated per provider, covering:
   - Billing volume & variability (total/avg/max/std reimbursement, deductibles)
   - Patient reach (unique patients, claims per patient)
   - Physician network breadth (unique attending/operating physicians)
   - Claim characteristics (% inpatient, avg claim/admission duration, diagnosis/procedure code counts)
   - Patient risk profile (age, mortality rate, chronic condition rates)
3. **Modelling** — Logistic Regression (interpretable baseline) and XGBoost
   (final model), both class-weighted to handle the ~9.4% fraud base rate.
4. **Evaluation** — 80/20 stratified train/validation split.

| Model | AUC | F1-score |
|---|---|---|
| Logistic Regression | 0.956 | 0.549 |
| **XGBoost (deployed)** | 0.953 | **0.628** |

XGBoost was selected for its higher F1-score (better precision/recall balance on
the minority fraud class) and its ability to capture non-linear feature interactions.

## Key Fraud Indicators

- Claim volume relative to patient base (claims per patient)
- Average / total / variability of reimbursement amount
- Number of unique physicians associated with a provider
- % of inpatient claims and average admission duration
- Average number of diagnosis codes per claim

## App Features

- **📊 Unseen Data Results** — precomputed predictions on the case study's unseen
  provider set, with filtering, search, probability histogram, and CSV export.
- **📤 Score New Data** — upload new raw Inpatient/Outpatient/Beneficiary CSVs
  (matching the original schema) and get live predictions using the same feature
  pipeline as training.
- **ℹ️ About the Model** — approach, metrics, top fraud indicators, and business
  recommendations.

## Repository Structure

```
├── app.py                      # Streamlit app
├── fraud_utils.py               # Shared feature engineering pipeline
├── train_and_save.py            # Offline script to retrain & persist the model
├── requirements.txt              # Python dependencies
├── model/
│   ├── xgb_fraud_model.pkl      # Trained XGBoost model (final)
│   ├── feature_cols.json        # Feature column order used at inference
│   └── feature_medians.json     # Reference stats from training population
└── sample_data/
    └── precomputed_predictions.csv   # Predictions on the provided unseen set
```

> **Note:** Raw claims data is intentionally excluded from this repo (per the case
> study's data-privacy requirement). The deployed app only needs the trained model
> artifacts above — training data is not required at runtime.

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads the pre-trained model from `model/` — no training step is needed
to run it.

## Retraining (optional)

`train_and_save.py` can regenerate the model from scratch if you have the
original raw data locally in a `Case Study/Training Data/` folder alongside the
script:

```bash
python train_and_save.py
```

This is not required for normal use — it's provided for reproducibility.

## Business Recommendations

- Use the model's probability score to build a **prioritized audit queue** rather
  than a hard yes/no cutoff, focusing investigation resources on the highest-risk
  providers first.
- Benchmark providers against **specialty/regional peers** rather than absolute
  values — deviation from peer norms is more informative.
- Monitor providers whose **physician network** grows unusually fast — a common
  signature of claim-mill fraud.
- Periodically retrain with confirmed audit outcomes, since fraud patterns evolve
  adversarially over time.

## Limitations & Next Steps

- Single-year data (2009) limits detection of behaviour that changes over time.
- Diagnosis/procedure codes were used only as counts; grouping by clinical
  category (e.g. ICD-9 chapter) could reveal specialty-specific patterns.
- Provider specialty and state were not available in this extract; adding them
  would enable fairer peer benchmarking.
- A cost-sensitive decision threshold (rather than 0.5), tuned to the business
  cost of false negatives vs. false positives, would likely improve real-world
  audit ROI.

## Tech Stack

Python · pandas · scikit-learn · XGBoost · Streamlit · Plotly