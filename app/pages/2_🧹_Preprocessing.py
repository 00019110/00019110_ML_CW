import plotly.express as px
import streamlit as st

from utils import (BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES, LEAKAGE_COLS, NUMERIC_FEATURES,
                   build_preprocessor, get_splits, load_prepared, load_raw, np, pd)

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("🧹 Preprocessing choices")

raw = load_raw()
df = load_prepared()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["1 · Join & leakage", "2 · Error correction", "3 · Missing values",
                                        "4 · Outliers & transforms", "5 · Encoding & scaling"])

with tab1:
    st.subheader("Joining two sources")
    c1, c2, c3 = st.columns(3)
    c1.metric("Inspections", f"{len(raw):,}")
    c2.metric("Carriers matched in census", f"{1 - raw['census_missing'].mean():.1%}")
    c3.metric("Joined columns", raw.shape[1])
    st.markdown("Left join on `dot_number` (many inspections → one carrier), validated as many-to-one, so "
                "no inspection is duplicated or lost.")
    st.subheader("Leakage control")
    leak = raw[["vehicle_oos_total", "viol_total", "vehicle_viol_total", "oos_total", "driver_oos_total"]].apply(
        pd.to_numeric, errors="coerce")
    y = (leak["vehicle_oos_total"] > 0).astype(int)
    corr = leak.drop(columns="vehicle_oos_total").corrwith(y, method="spearman").rename("Spearman ρ with target")
    st.dataframe(corr.to_frame().style.format("{:.3f}"), use_container_width=True)
    st.markdown(f"""
These outcome fields (and `insp_end_time`) are recorded **during/after** the inspection, so they are
dropped: `{", ".join(LEAKAGE_COLS)}`. The census `status_code` and `safety_rating` are also excluded
because the census is a 2026 snapshot and these can be *consequences* of 2025 OOS orders.
""")

with tab2:
    gvw = pd.to_numeric(raw["gross_comb_veh_wt"], errors="coerce")
    pu = pd.to_numeric(raw["power_units"], errors="coerce")
    t = pd.to_numeric(raw["insp_start_time"], errors="coerce")
    add = pd.to_datetime(raw["add_date"], format="%Y%m%d", errors="coerce")
    dt = pd.to_datetime(raw["insp_date"], format="%Y%m%d", errors="coerce")
    corr_tbl = pd.DataFrame({
        "rule": ["Gross weight = 0 or > 200,000 lb", "Power units ≤ 0", "Carrier added after inspection date",
                 "Start time not a valid clock time"],
        "action": ["set missing → median imputation + gvw_missing flag", "set missing → median imputation",
                   "set missing → median imputation of company age", "set missing → median imputation"],
        "rows affected": [int(((gvw <= 0) | (gvw > 200_000)).sum()), int((pu <= 0).sum()),
                          int((add > dt).sum()), int((((t // 100) > 23) | ((t % 100) > 59)).sum())],
    })
    st.dataframe(corr_tbl, use_container_width=True, hide_index=True)
    lim = st.slider("Show gross weights up to (lb)", 10_000, 250_000, 120_000, step=10_000)
    fig = px.histogram(gvw[gvw.between(0, lim)], nbins=80, title="Raw gross combination weight (note the spike at 0)")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    miss_raw = raw.isna().mean().sort_values(ascending=False)
    miss_feat = df[FEATURES].isna().mean().sort_values(ascending=False)
    c1, c2 = st.columns(2)
    c1.markdown("**Raw joined columns (top 15 % missing)**")
    c1.dataframe((miss_raw.head(15) * 100).round(2).rename("% missing"), use_container_width=True)
    c2.markdown("**Model features before imputation**")
    c2.dataframe((miss_feat[miss_feat > 0] * 100).round(2).rename("% missing"), use_container_width=True)
    st.markdown("""
- numeric → **median** (robust to the heavy skew), learned on the training set only;
- binary / categorical → **most frequent** value; categorical gaps are labelled `unknown`;
- missing weight and missing census record are kept as explicit flags (`gvw_missing`, `census_missing`).
""")

with tab4:
    pairs = {"power_units": "log_power_units", "total_drivers": "log_total_drivers",
             "mcs150_mileage": "log_mcs150_mileage"}
    var = st.selectbox("Variable", list(pairs))
    transform = st.toggle("Apply log(1 + x) transform", value=True)
    s = df[pairs[var]] if transform else df[var]
    s = s.dropna()
    q1, q3 = s.quantile([.25, .75])
    out = ((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Skewness", f"{s.skew():.2f}")
    c2.metric("IQR outliers", f"{out:.1%}")
    c3.metric("Max", f"{s.max():,.1f}")
    st.plotly_chart(px.histogram(s.clip(upper=s.quantile(0.995)), nbins=80,
                                 title=f"{'log(1+' + var + ')' if transform else var} (display clipped at 99.5th pct)"),
                    use_container_width=True)
    st.caption("Large fleets are genuine, so outliers are kept; the log transform makes the distribution usable for "
               "Logistic Regression. Tree models are unaffected by monotonic transforms.")

with tab5:
    st.markdown("Try the encoding / scaling settings: the transformer is fitted on the training split only.")
    c1, c2 = st.columns(2)
    scale = c1.toggle("Standard-scale numeric features", value=True)
    minf = c2.select_slider("Group rare categories below (share of rows)", [0.0, 0.001, 0.005, 0.01, 0.05], value=0.005)
    X_train = get_splits()[0]
    pre = build_preprocessor(scale_numeric=scale)
    pre.set_params(cat__min_frequency=minf if minf > 0 else None)
    Xt = pre.fit_transform(X_train.head(20_000))
    names = pre.get_feature_names_out()
    st.metric("Model columns after encoding", Xt.shape[1],
              help=f"{len(NUMERIC_FEATURES)} numeric + {len(BINARY_FEATURES)} binary + one-hot of "
                   f"{len(CATEGORICAL_FEATURES)} categorical features")
    show = pd.DataFrame(Xt[:, :len(NUMERIC_FEATURES)], columns=names[:len(NUMERIC_FEATURES)])
    st.dataframe(show.describe().T[["mean", "std", "min", "max"]].style.format("{:.2f}"), use_container_width=True)
    st.caption("With scaling on, numeric columns have mean 0 and standard deviation 1.")
