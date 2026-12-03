import datetime as dt

import plotly.graph_objects as go
import streamlit as st

from utils import FEATURES, LEVEL_NAMES, OP_NAMES, get_splits, load_metrics, load_model, load_prepared, np, pd

st.set_page_config(page_title="Inference", page_icon="🔮", layout="wide")
st.title("🔮 Out-of-service risk for a vehicle")

model, metrics = load_model(), load_metrics()
if model is None or metrics is None:
    st.error("Model artefacts not found - run the notebook first.")
    st.stop()
FINAL = metrics["final_model"]
THR = metrics["thresholds"][FINAL]
df = load_prepared()
X_test = get_splits()[2]


@st.cache_data(show_spinner=False)
def test_probabilities():
    return model.predict_proba(X_test)[:, 1]


ref_p = test_probabilities()
st.caption(f"Final model: **{FINAL}** · decision threshold {THR:.3f} (chosen on the validation split)")


def build_row(v):
    """Turn form inputs into one row of model features (same definitions as src/pipeline.py)."""
    gvw = v["gvw"] or np.nan
    pu, drv = v["power_units"], v["drivers"]
    tractors = v["tractors"] or np.nan
    row = {
        "gross_comb_veh_wt": gvw, "insp_hour": v["hour"], "insp_month": v["date"].month,
        "insp_dow": v["date"].weekday(),
        "company_age_years": (v["date"].year + v["date"].timetuple().tm_yday / 365.25) - v["start_year"],
        "log_power_units": np.log1p(pu), "log_total_drivers": np.log1p(drv),
        "log_mcs150_mileage": np.log1p(v["mileage"]),
        "miles_per_power_unit": min(v["mileage"] / pu, 500_000) if pu else np.nan,
        "drivers_per_power_unit": min(drv / pu, 20) if pu else np.nan,
        "cdl_share": min(v["cdl"] / drv, 1) if drv else np.nan,
        "leased_tractor_share": min(v["leased"] / tractors, 1.0) if tractors == tractors else np.nan,
        "long_haul_driver_share": v["long_haul"], "cargo_type_count": v["cargo_types"],
        "mileage_report_age": v["date"].year - v["mileage_year"],
        "post_acc_ind": int(v["post_acc"]), "size_weight_enf": int(v["size_weight"]),
        "traffic_enf": int(v["traffic"]), "local_enf_jurisdiction": v["local"],
        "insp_interstate": int(v["interstate"]), "hazmat_placard_req": "Y" if v["placard"] else "unknown",
        "cargo_tank": int(v["cargo_tank"]), "hm_ind": int(v["hm"]),
        "is_weekend": int(v["date"].weekday() >= 5), "is_night": int(v["hour"] < 6 or v["hour"] >= 20),
        "out_of_home_state": int(v["home_state"] != v["state"]), "for_hire": int(v["for_hire"]),
        "passenger_carrier": int(v["passenger"]), "census_missing": 0, "gvw_missing": int(np.isnan(gvw)),
        "insp_level_id": v["level"], "insp_facility": v["facility"], "carrier_operation": v["operation"],
        "fleetsize": v["fleetsize"], "business_org_desc": v["org"], "report_state": v["state"],
        "weight_band": ("unknown" if np.isnan(gvw) else "<=26k" if gvw <= 26_000 else "26-60k" if gvw <= 60_000
                        else "60-80k" if gvw <= 80_000 else "80-105.5k" if gvw <= 105_500 else ">105.5k"),
    }
    return pd.DataFrame([row])[FEATURES]


tab1, tab2 = st.tabs(["Score a profile", "Score real test-set inspections"])

with tab1:
    states = sorted(df["report_state"].unique())
    with st.form("profile"):
        st.markdown("**Inspection context**")
        c = st.columns(4)
        level = c[0].selectbox("Inspection level", ["1", "2", "5"], format_func=lambda k: LEVEL_NAMES[k])
        facility = c[1].selectbox("Facility", ["R", "F"], format_func={"R": "Roadside", "F": "Fixed site"}.get)
        state = c[2].selectbox("Inspecting state", states, index=states.index("TX") if "TX" in states else 0)
        date = c[3].date_input("Date", dt.date(2025, 6, 17))
        c = st.columns(4)
        hour = c[0].slider("Hour of day", 0, 23, 10)
        gvw = c[1].number_input("Gross combination weight (lb, 0 = unknown)", 0, 200_000, 70_000, step=1_000)
        placard = c[2].checkbox("Hazmat placard required")
        cargo_tank = c[3].checkbox("Cargo tank")
        c = st.columns(5)
        post_acc = c[0].checkbox("Post-accident")
        traffic = c[1].checkbox("Traffic enforcement stop")
        size_weight = c[2].checkbox("Size/weight enforcement")
        local = c[3].selectbox("Local jurisdiction", ["U", "N", "Y"],
                               format_func={"U": "Unknown", "N": "No", "Y": "Yes"}.get)
        interstate = c[4].checkbox("Interstate trip", value=True)

        st.markdown("**Carrier profile (from the census)**")
        c = st.columns(4)
        operation = c[0].selectbox("Carrier operation", ["A", "B", "C"], format_func=OP_NAMES.get)
        fleets = sorted(df["fleetsize"].unique())
        fleetsize = c[1].selectbox("Fleet-size class (census code)", fleets,
                                   index=fleets.index(df["fleetsize"].mode()[0]))
        orgs = sorted(df["business_org_desc"].unique())
        org = c[2].selectbox("Business type", orgs, index=orgs.index("CORPORATION") if "CORPORATION" in orgs else 0)
        home_state = c[3].selectbox("Carrier home state", states, index=states.index("TX") if "TX" in states else 0)
        c = st.columns(4)
        power_units = c[0].number_input("Power units", 1, 100_000, 5)
        drivers = c[1].number_input("Drivers", 0, 200_000, 6)
        cdl = c[2].number_input("CDL holders", 0, 200_000, 6)
        start_year = c[3].number_input("Year carrier registered", 1950, 2025, 2018)
        c = st.columns(4)
        mileage = c[0].number_input("Annual mileage (MCS-150)", 0, 2_000_000_000, 400_000, step=10_000)
        mileage_year = c[1].number_input("Mileage reported for year", 1990, 2026, 2024)
        tractors = c[2].number_input("Tractors (owned + term-leased)", 0, 100_000, 5)
        leased = c[3].number_input("of which term-leased", 0, 100_000, 0)
        c = st.columns(5)
        long_haul = c[0].slider("Share of drivers > 100 miles", 0.0, 1.0, 0.8)
        cargo_types = c[1].slider("Number of cargo types", 0, 16, 2)
        hm = c[2].checkbox("Hazmat carrier (census)")
        for_hire = c[3].checkbox("Authorised for hire", value=True)
        passenger = c[4].checkbox("Passenger carrier")
        submitted = st.form_submit_button("Predict risk", type="primary")

    if submitted:
        v = locals()
        X = build_row({k: v[k] for k in ["gvw", "power_units", "drivers", "tractors", "hour", "date", "start_year",
                                          "mileage", "cdl", "leased", "long_haul", "cargo_types", "mileage_year",
                                          "post_acc", "size_weight", "traffic", "local", "interstate", "placard",
                                          "cargo_tank", "hm", "home_state", "state", "for_hire", "passenger",
                                          "level", "facility", "operation", "fleetsize", "org"]})
        p = float(model.predict_proba(X)[:, 1][0])
        pctile = (ref_p < p).mean()
        flagged = p >= THR
        c1, c2 = st.columns([1, 1])
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                     title={"text": "Predicted probability of vehicle OOS"},
                                     gauge={"axis": {"range": [0, 100]},
                                            "bar": {"color": "#C44E52" if flagged else "#4C72B0"},
                                            "threshold": {"line": {"color": "black", "width": 3},
                                                          "value": THR * 100}}))
        c1.plotly_chart(fig, width="stretch")
        c2.metric("Decision", "INSPECT (high risk)" if flagged else "Lower priority")
        c2.metric("Risk percentile among test-set vehicles", f"{pctile:.0%}")
        c2.caption("The black line on the gauge is the decision threshold.")
        with st.expander("Model input row"):
            st.dataframe(X.T.rename(columns={0: "value"}), width="stretch")

with tab2:
    st.markdown("Draw random inspections from the held-out **test set** and compare predictions with what "
                "actually happened.")
    k = st.slider("How many", 5, 50, 10)
    if st.button("Draw sample"):
        idx = np.random.default_rng().choice(len(X_test), k, replace=False)
        y_test = get_splits()[5]
        out = X_test.iloc[idx][["insp_level_id", "report_state", "carrier_operation", "log_power_units",
                                "gross_comb_veh_wt"]].copy()
        out["power_units"] = np.expm1(out.pop("log_power_units")).round()
        out["predicted P(OOS)"] = ref_p[idx]
        out["flagged"] = ref_p[idx] >= THR
        out["actual OOS"] = y_test[idx].astype(bool)
        st.dataframe(out.style.format({"predicted P(OOS)": "{:.1%}", "gross_comb_veh_wt": "{:,.0f}"}),
                     width="stretch")
