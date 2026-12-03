import plotly.express as px
import streamlit as st

from utils import LEVEL_NAMES, OP_NAMES, load_prepared, np, pct

st.set_page_config(page_title="Data Exploration", page_icon="📊", layout="wide")
st.title("📊 Data Exploration")

df = load_prepared().copy()
df["level"] = df["insp_level_id"].map(LEVEL_NAMES).fillna(df["insp_level_id"])
df["operation"] = df["carrier_operation"].map(OP_NAMES).fillna(df["carrier_operation"])
df["outcome"] = np.where(df["vehicle_oos"] == 1, "Vehicle OOS", "Not OOS")

# ---- filters ---------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    levels = st.multiselect("Inspection level", sorted(df["level"].unique()), default=sorted(df["level"].unique()))
    ops = st.multiselect("Carrier operation", sorted(df["operation"].unique()), default=sorted(df["operation"].unique()))
    states = st.multiselect("Inspecting state (empty = all)", sorted(df["report_state"].unique()))
    months = st.slider("Inspection month", 1, 12, (1, 12))
f = df[df["level"].isin(levels) & df["operation"].isin(ops) & df["insp_month"].between(*months)]
if states:
    f = f[f["report_state"].isin(states)]
if f.empty:
    st.warning("No inspections match the filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Inspections", f"{len(f):,}")
c2.metric("Carriers", f"{f['dot_number'].nunique():,}")
c3.metric("Vehicle OOS rate", pct(f["vehicle_oos"].mean()))
c4.metric("Median GVW (lb)", f"{f['gross_comb_veh_wt'].median():,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["OOS rate by category", "Distributions", "Correlations", "Time & place"])

with tab1:
    cat = st.selectbox("Group by", ["level", "insp_facility", "operation", "fleetsize", "business_org_desc",
                                    "weight_band", "post_acc_ind", "traffic_enf", "hazmat_placard_req",
                                    "for_hire", "out_of_home_state", "census_missing"])
    g = f.groupby(cat, dropna=False)["vehicle_oos"].agg(rate="mean", inspections="size").reset_index()
    g = g[g["inspections"] >= 50].sort_values("rate")
    g[cat] = g[cat].astype(str)
    fig = px.bar(g, x="rate", y=cat, orientation="h", text=g["rate"].map(lambda v: f"{v:.1%}"),
                 hover_data=["inspections"], labels={"rate": "vehicle OOS rate"})
    fig.add_vline(x=f["vehicle_oos"].mean(), line_dash="dash", line_color="red",
                  annotation_text="overall")
    fig.update_layout(xaxis_tickformat=".0%", height=max(300, 30 * len(g) + 100))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Categories with fewer than 50 inspections are hidden.")

with tab2:
    num = st.selectbox("Numeric variable", ["gross_comb_veh_wt", "log_power_units", "log_total_drivers",
                                            "company_age_years", "log_mcs150_mileage", "miles_per_power_unit",
                                            "drivers_per_power_unit", "cdl_share", "insp_hour"])
    kind = st.radio("Chart", ["Histogram", "Box plot"], horizontal=True)
    d = f[[num, "outcome"]].dropna()
    if kind == "Histogram":
        fig = px.histogram(d, x=num, color="outcome", nbins=60, histnorm="probability density",
                           barmode="overlay", opacity=0.6)
    else:
        fig = px.box(d, x="outcome", y=num, color="outcome", points=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(d.groupby("outcome")[num].describe().T.style.format("{:,.2f}"), use_container_width=True)

with tab3:
    default = ["vehicle_oos", "gross_comb_veh_wt", "log_power_units", "log_total_drivers", "company_age_years",
               "log_mcs150_mileage", "miles_per_power_unit", "cdl_share", "insp_hour"]
    cols = st.multiselect("Variables", ["vehicle_oos"] + [c for c in f.columns if f[c].dtype.kind in "fi"
                                                         and c != "vehicle_oos"], default=default)
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True)
    if len(cols) >= 2:
        corr = f[cols].corr(method=method)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Spearman is the default because the size variables are highly skewed.")

with tab4:
    c1, c2 = st.columns(2)
    h = f.dropna(subset=["insp_hour"]).groupby("insp_hour")["vehicle_oos"].mean().reset_index()
    c1.plotly_chart(px.bar(h, x="insp_hour", y="vehicle_oos", labels={"vehicle_oos": "OOS rate"},
                           title="OOS rate by hour of day").update_layout(yaxis_tickformat=".0%"),
                    use_container_width=True)
    mth = f.groupby("insp_month")["vehicle_oos"].agg(["mean", "size"]).reset_index()
    c2.plotly_chart(px.line(mth, x="insp_month", y="mean", markers=True, labels={"mean": "OOS rate"},
                            title="OOS rate by month").update_layout(yaxis_tickformat=".0%"),
                    use_container_width=True)
    s = f.groupby("report_state")["vehicle_oos"].agg(rate="mean", inspections="size").reset_index()
    fig = px.choropleth(s, locations="report_state", locationmode="USA-states", color="rate", scope="usa",
                        hover_data=["inspections"], color_continuous_scale="Reds",
                        title="Vehicle OOS rate by inspecting state")
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Show filtered data (first 500 rows)"):
    st.dataframe(f.head(500), use_container_width=True)
