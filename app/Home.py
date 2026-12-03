"""FMCSA Vehicle Out-of-Service Risk - Streamlit entry page.

Run:  streamlit run app/Home.py
"""
import streamlit as st

from utils import load_metrics, load_prepared, pct

st.set_page_config(page_title="Vehicle OOS Risk", page_icon="🚚", layout="wide")

st.title("🚚 Predicting Vehicle Out-of-Service Orders")
st.caption("Machine Learning and Data Analytics CW1 · Student 00019110 · "
           "Data: U.S. DOT FMCSA Vehicle Inspection File + Company Census File (public)")

st.markdown("""
**Problem.** Roadside inspectors can only stop a small share of the trucks and buses that pass. If the
vehicles most likely to have serious defects could be identified *before* the inspection starts,
inspection time could be focused where it prevents the most crashes.

**Research question.** Can carrier characteristics and inspection context predict whether a commercial
vehicle will be placed **out of service** (target: `VEHICLE_OOS_TOTAL > 0`)?

**Approach.** 200,000 inspections from 2025 (levels 1, 2 and 5) were joined with each carrier's census
record and used to train and compare Logistic Regression, Random Forest and Histogram Gradient Boosting.
Only information available before the inspection is used as model input. Post-inspection fields are
excluded to prevent target leakage.
""")

df = load_prepared()
m = load_metrics()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Inspections in sample", f"{len(df):,}")
c2.metric("Distinct carriers", f"{df['dot_number'].nunique():,}")
c3.metric("Vehicle OOS rate", pct(df["vehicle_oos"].mean()))
if m:
    fm = m["final_model"]
    c4.metric(f"Final model PR-AUC ({fm})", f"{m['test'][fm]['PR-AUC']:.3f}",
              help="Average precision on the held-out test set")

st.subheader("Pages")
st.markdown("""
| Page | What it shows |
|---|---|
| **📊 Data Exploration** | filter the data and explore OOS rates, distributions and correlations |
| **🧹 Preprocessing** | the cleaning, missing-value, outlier, encoding and leakage decisions, applied live |
| **🏋️ Model Training** | train any of the three algorithms with your own hyper-parameters and see validation results |
| **🔮 Inference** | score a vehicle/carrier profile with the final tuned model |
| **📈 Evaluation** | dashboard comparing the tuned models on the held-out test set |
""")
st.info("Use the sidebar to move between pages.")
