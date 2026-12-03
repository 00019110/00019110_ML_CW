import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from utils import get_splits, load_metrics, load_model, np, pd

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
st.title("📈 Model evaluation dashboard")

m = load_metrics()
if m is None:
    st.error("reports/metrics.json not found - run the notebook first.")
    st.stop()
FINAL = m["final_model"]
models = [k for k in m["test"] if not k.startswith("Dummy")]
COLORS = {"Logistic Regression": "#4C72B0", "Random Forest": "#DD8452", "HistGradientBoosting": "#55A868"}
test = pd.DataFrame(m["test"]).T

st.subheader(f"Final model: {FINAL}")
r = m["test"][FINAL]
c = st.columns(6)
c[0].metric("ROC-AUC", f"{r['ROC-AUC']:.3f}", help=f"95% CI {m['ci'][FINAL]['ROC-AUC 95% CI']}")
c[1].metric("PR-AUC", f"{r['PR-AUC']:.3f}", help=f"95% CI {m['ci'][FINAL]['PR-AUC 95% CI']}")
c[2].metric("Recall (TPR)", f"{r['TPR (Recall)']:.3f}")
c[3].metric("Specificity (TNR)", f"{r['TNR (Specificity)']:.3f}")
c[4].metric("Precision", f"{r['Precision']:.3f}")
c[5].metric("OOS found in top 20%", f"{m['gains'][FINAL]['top 20%']:.0%}",
            help="Share of all OOS vehicles caught by inspecting the 20% highest-risk vehicles")

st.subheader("All models on the held-out test set")
cols = ["threshold", "TPR (Recall)", "TNR (Specificity)", "ROC-AUC", "PR-AUC", "Precision", "F1",
        "Balanced acc.", "Accuracy", "Brier"]
st.dataframe(test[cols].style.format("{:.3f}").highlight_max(subset=["ROC-AUC", "PR-AUC", "F1"], color="#d4edda"),
             width="stretch")
st.caption(f"Test set: {m['y_test_size']:,} inspections, OOS rate {m['y_test_rate']:.1%}. "
           "Thresholds were chosen on the validation split to maximise F1.")

tab1, tab2, tab3, tab4 = st.tabs(["Curves", "Threshold explorer", "Feature importance", "Tuning"])
with tab1:
    c1, c2, c3 = st.columns(3)
    f1 = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), name="no skill")])
    f2 = go.Figure([go.Scatter(x=[0, 1], y=[m["y_test_rate"]] * 2, line=dict(dash="dash", color="grey"),
                               name="no skill")])
    f3 = go.Figure([go.Scatter(x=[0, 100], y=[0, 100], line=dict(dash="dash", color="grey"), name="random")])
    for name in models:
        cv = m["curves"][name]
        line = dict(color=COLORS.get(name))
        f1.add_trace(go.Scatter(x=cv["fpr"], y=cv["tpr"], name=name, line=line))
        f2.add_trace(go.Scatter(x=cv["recall"], y=cv["precision"], name=name, line=line))
        g = m["gains_curve"][name]
        f3.add_trace(go.Scatter(x=np.linspace(0, 100, len(g)), y=np.array(g) * 100, name=name, line=line))
    f1.update_layout(title="ROC", xaxis_title="FPR", yaxis_title="TPR", legend=dict(orientation="h"))
    f2.update_layout(title="Precision-Recall", xaxis_title="Recall", yaxis_title="Precision", legend=dict(orientation="h"))
    f3.update_layout(title="Cumulative gains", xaxis_title="% inspected (highest risk first)",
                     yaxis_title="% of OOS vehicles found", legend=dict(orientation="h"))
    c1.plotly_chart(f1, width="stretch")
    c2.plotly_chart(f2, width="stretch")
    c3.plotly_chart(f3, width="stretch")
    st.dataframe(pd.DataFrame(m["gains"]).T.style.format("{:.1%}"), width="stretch")

with tab2:
    model = load_model()
    _, _, X_test, _, _, y_test = get_splits()

    @st.cache_data(show_spinner="Scoring test set...")
    def probs():
        return model.predict_proba(X_test)[:, 1]

    p = probs()
    thr = st.slider("Decision threshold", 0.05, 0.95, float(round(m["thresholds"][FINAL], 2)), 0.01)
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y_test, pred)
    c1, c2 = st.columns([1, 1])
    fig = px.imshow(cm, text_auto=",d", color_continuous_scale="Blues",
                    x=["pred. not OOS", "pred. OOS"], y=["not OOS", "OOS"], title=f"Confusion matrix - {FINAL}")
    fig.update_coloraxes(showscale=False)
    c1.plotly_chart(fig, width="stretch")
    c2.metric("Vehicles flagged for inspection", f"{pred.mean():.1%}")
    c2.metric("Recall - OOS vehicles caught", f"{recall_score(y_test, pred):.1%}")
    c2.metric("Precision - flagged vehicles that are OOS", f"{precision_score(y_test, pred, zero_division=0):.1%}")
    c2.metric("F1", f"{f1_score(y_test, pred):.3f}")
    c2.caption("Lower thresholds catch more defective vehicles but flag more good ones - the trade-off an "
               "enforcement agency must set according to its inspection capacity.")

with tab3:
    imp = pd.Series(m["permutation_importance"]).sort_values().tail(15)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(imp, orientation="h", title=f"Permutation importance - {FINAL} (PR-AUC drop)",
                           labels={"value": "PR-AUC drop", "index": "feature"}).update_layout(showlegend=False),
                    width="stretch")
    coef = pd.Series(m["lr_coefficients"]).sort_values()
    c2.plotly_chart(px.bar(coef, orientation="h", color=coef > 0, title="Logistic Regression coefficients",
                           labels={"value": "log-odds", "index": "feature"},
                           color_discrete_map={True: "#C44E52", False: "#4C72B0"}).update_layout(showlegend=False),
                    width="stretch")

with tab4:
    tun = pd.DataFrame(m["tuning"]).T
    tun["best parameters"] = tun["best parameters"].astype(str)
    st.dataframe(tun, width="stretch")
    st.caption("Randomised search, 3-fold stratified CV on a 60k-row training subset, scoring = PR-AUC.")
