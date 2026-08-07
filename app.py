import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from fraud_utils import build_provider_features

st.set_page_config(page_title="Provider Fraud Detection", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------
# Load model artifacts (cached so they load once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model/xgb_fraud_model.pkl")
    feature_cols = json.load(open("model/feature_cols.json"))
    medians = pd.read_json("model/feature_medians.json", typ="series")
    return model, feature_cols, medians

@st.cache_data
def load_precomputed():
    return pd.read_csv("sample_data/precomputed_predictions.csv")

model, feature_cols, medians = load_model()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🩺 Healthcare Provider Fraud Detection")
st.caption("Predicts potentially fraudulent healthcare providers from Inpatient, Outpatient, and Beneficiary claims data · Model: XGBoost (AUC 0.95, F1 0.63 on validation)")

tab1, tab2, tab3 = st.tabs(["📊 Unseen Data Results", "📤 Score New Data", "ℹ️ About the Model"])

# ---------------------------------------------------------------------------
# TAB 1 — Precomputed results on the provided Unseen dataset
# ---------------------------------------------------------------------------
with tab1:
    preds = load_precomputed()

    c1, c2, c3 = st.columns(3)
    c1.metric("Providers Scored", len(preds))
    c2.metric("Flagged as Fraud", int((preds["PredictedClass"] == "Yes").sum()))
    c3.metric("Fraud Rate", f"{(preds['PredictedClass']=='Yes').mean()*100:.1f}%")

    st.markdown("#### Filter results")
    fc1, fc2 = st.columns([1, 2])
    with fc1:
        class_filter = st.selectbox("Predicted class", ["All", "Yes", "No"])
    with fc2:
        min_prob = st.slider("Minimum fraud probability", 0.0, 1.0, 0.0, 0.01)

    filtered = preds.copy()
    if class_filter != "All":
        filtered = filtered[filtered["PredictedClass"] == class_filter]
    filtered = filtered[filtered["Probability"] >= min_prob]

    search = st.text_input("Search Provider ID", "")
    if search:
        filtered = filtered[filtered["Provider"].str.contains(search, case=False, na=False)]

    st.dataframe(filtered, use_container_width=True, height=380)

    st.download_button(
        "⬇️ Download filtered predictions as CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="provider_fraud_predictions.csv",
        mime="text/csv",
    )

    fig = px.histogram(preds, x="Probability", nbins=40, color="PredictedClass",
                        title="Distribution of Predicted Fraud Probability",
                        color_discrete_map={"Yes": "#C44E52", "No": "#4C72B0"})
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2 — Upload new raw claims data and score it live
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("""
    Upload the three raw claims files (same schema as the case study data) to score a
    **new set of providers** using the same feature pipeline as training.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        ben_file = st.file_uploader("Beneficiary data (CSV)", type="csv", key="ben")
    with col2:
        inp_file = st.file_uploader("Inpatient data (CSV)", type="csv", key="inp")
    with col3:
        outp_file = st.file_uploader("Outpatient data (CSV)", type="csv", key="outp")

    if st.button("Run predictions", type="primary", disabled=not (ben_file and inp_file and outp_file)):
        try:
            with st.spinner("Engineering features and scoring providers..."):
                ben = pd.read_csv(ben_file)
                inp = pd.read_csv(inp_file)
                outp = pd.read_csv(outp_file)

                provider_feats = build_provider_features(inp, outp, ben)

                # Align columns to training schema (fill any missing engineered col with 0)
                for c in feature_cols:
                    if c not in provider_feats.columns:
                        provider_feats[c] = 0
                X_new = provider_feats[feature_cols].fillna(0)

                probs = model.predict_proba(X_new)[:, 1]
                result = pd.DataFrame({
                    "Provider": provider_feats["Provider"],
                    "Probability": probs.round(4),
                    "PredictedClass": np.where(probs > 0.5, "Yes", "No"),
                }).sort_values("Probability", ascending=False)

            st.success(f"Scored {len(result)} providers.")
            st.dataframe(result, use_container_width=True, height=380)
            st.download_button(
                "⬇️ Download predictions as CSV",
                result.to_csv(index=False).encode("utf-8"),
                file_name="new_provider_predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Couldn't process the uploaded files: {e}")
            st.info("Make sure the files match the original schema (same column names as the case study Inpatient/Outpatient/Beneficiary CSVs).")
    elif not (ben_file and inp_file and outp_file):
        st.info("Upload all three files to enable scoring.")

# ---------------------------------------------------------------------------
# TAB 3 — About
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("""
    ### Approach
    Inpatient, Outpatient, and Beneficiary claims are aggregated to the **Provider** level
    (~37 engineered features covering billing volume/variability, patient reach, physician
    network breadth, inpatient mix, and patient risk profile), then classified with an
    **XGBoost** model trained with class-weighting to handle the ~9% fraud base rate.

    ### Validation Performance
    | Model | AUC | F1 |
    |---|---|---|
    | Logistic Regression | 0.956 | 0.549 |
    | **XGBoost (deployed)** | 0.953 | **0.628** |

    ### Top Fraud Indicators
    - Claim volume relative to patient base (claims per patient)
    - Average / total / variability of reimbursement amount
    - Number of unique physicians associated with a provider
    - % of claims that are inpatient, and average admission duration
    - Average number of diagnosis codes per claim

    ### Business Recommendations
    - Use the probability score to build a **prioritized audit queue** rather than a hard cutoff.
    - Benchmark providers against **specialty/regional peers**, not absolute values.
    - Monitor rapid growth in a provider's associated **physician network** (claim-mill signature).
    - Periodically retrain with confirmed audit outcomes — fraud patterns evolve over time.
    """)
