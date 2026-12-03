import time

import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import build_preprocessor, get_splits, load_metrics, np, pd

st.set_page_config(page_title="Model Training", page_icon="🏋️", layout="wide")
st.title("🏋️ Interactive model training")
st.markdown("Train one of the three algorithms on a subset of the **training split** with your own "
            "hyper-parameters; results are measured on the **validation split**. The tuned values found by "
            "cross-validated randomised search in the notebook are shown for comparison.")

X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
metrics = load_metrics()

algo = st.selectbox("Algorithm", ["Logistic Regression", "Random Forest", "HistGradientBoosting"])
tuned = (metrics or {}).get("tuning", {}).get(algo, {}).get("best parameters", {})
if tuned:
    st.caption("Tuned parameters (notebook): " + ", ".join(f"`{k}={v}`" for k, v in tuned.items()))

with st.form("train"):
    c1, c2 = st.columns(2)
    n = c1.select_slider("Training rows", [5_000, 10_000, 20_000, 40_000, 80_000], value=20_000)
    weight = c2.toggle("Re-weight minority class (class_weight)", value=True)
    c1, c2, c3 = st.columns(3)
    if algo == "Logistic Regression":
        C = c1.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if weight else None)
        scale = True
    elif algo == "Random Forest":
        ne = c1.slider("n_estimators", 50, 300, 150, step=50)
        md = c2.select_slider("max_depth", [4, 8, 12, 16, 24, None], value=16)
        msl = c3.select_slider("min_samples_leaf", [1, 5, 20, 50, 100], value=20)
        clf = RandomForestClassifier(n_estimators=ne, max_depth=md, min_samples_leaf=msl, max_features="sqrt",
                                     n_jobs=-1, random_state=42,
                                     class_weight="balanced_subsample" if weight else None)
        scale = False
    else:
        lr = c1.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2], value=0.05)
        it = c2.slider("max_iter (boosting rounds)", 50, 600, 300, step=50)
        leaves = c3.select_slider("max_leaf_nodes", [7, 15, 31, 63], value=31)
        clf = HistGradientBoostingClassifier(learning_rate=lr, max_iter=it, max_leaf_nodes=leaves,
                                             random_state=42, class_weight="balanced" if weight else None)
        scale = False
    go_btn = st.form_submit_button("Train model", type="primary")

if go_btn:
    if n < len(y_train):
        Xs, _, ys, _ = train_test_split(X_train, y_train, train_size=n, stratify=y_train, random_state=42)
    else:
        Xs, ys = X_train, y_train
    pipe = Pipeline([("prep", build_preprocessor(scale_numeric=scale)), ("clf", clf)])
    t0 = time.time()
    with st.spinner("Training..."):
        pipe.fit(Xs, ys)
    secs = time.time() - t0
    p = pipe.predict_proba(X_val)[:, 1]
    pr, rc, thr = precision_recall_curve(y_val, p)
    f1s = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    i = int(np.nanargmax(f1s[:-1]))
    t = float(thr[i])
    pred = (p >= t).astype(int)

    st.subheader("Validation results")
    c = st.columns(6)
    c[0].metric("ROC-AUC", f"{roc_auc_score(y_val, p):.3f}")
    c[1].metric("PR-AUC", f"{average_precision_score(y_val, p):.3f}")
    c[2].metric("Recall", f"{recall_score(y_val, pred):.3f}")
    c[3].metric("Precision", f"{precision_score(y_val, pred):.3f}")
    c[4].metric("F1", f"{f1_score(y_val, pred):.3f}")
    c[5].metric("Train time", f"{secs:.1f}s")
    st.caption(f"Decision threshold {t:.3f} = the value that maximises F1 on the validation split.")

    if metrics:
        ref = metrics["validation"][algo]
        st.markdown(f"**Tuned {algo} (trained on the full training split):** ROC-AUC {ref['ROC-AUC']:.3f} · "
                    f"PR-AUC {ref['PR-AUC']:.3f} · F1 {ref['F1']:.3f}")

    fpr, tpr, _ = roc_curve(y_val, p)
    c1, c2 = st.columns(2)
    fig = go.Figure([go.Scatter(x=fpr, y=tpr, name="model"),
                     go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="no skill")])
    fig.update_layout(title="ROC curve (validation)", xaxis_title="FPR", yaxis_title="TPR")
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure([go.Scatter(x=rc, y=pr, name="model"),
                     go.Scatter(x=[0, 1], y=[y_val.mean()] * 2, line=dict(dash="dash"), name="no skill")])
    fig.update_layout(title="Precision-recall curve (validation)", xaxis_title="Recall", yaxis_title="Precision")
    c2.plotly_chart(fig, width="stretch")
else:
    st.info("Choose settings and press **Train model**.")
