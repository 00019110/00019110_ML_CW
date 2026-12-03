"""
Shared data-preparation code for the FMCSA vehicle out-of-service project.

The Jupyter notebook defines the same functions (section "Shared data-preparation
functions") and the Streamlit app imports this file, so the notebook,
the app and the saved model all use exactly the same transformations.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "vehicle_oos"

# Columns produced by the inspection itself. They are only used to build the
# target (or to demonstrate leakage) and must never be model inputs.
LEAKAGE_COLS = ["insp_end_time", "viol_total", "oos_total", "driver_oos_total",
                "vehicle_viol_total", "vehicle_oos_total"]

# Census fields that describe the carrier *after* the 2025 inspections (the
# census file is a Nov-2026 snapshot) and can be consequences of OOS orders.
POST_HOC_CENSUS = ["status_code", "safety_rating"]

CARGO_COLS = ["crgo_genfreight", "crgo_household", "crgo_bldgmat", "crgo_machlrg",
              "crgo_produce", "crgo_liqgas", "crgo_intermodal", "crgo_passengers",
              "crgo_oilfield", "crgo_livestock", "crgo_grainfeed", "crgo_coldfood",
              "crgo_construct", "crgo_chem", "crgo_drybulk", "crgo_garbage"]

YN_COLS = ["post_acc_ind", "size_weight_enf", "traffic_enf", "insp_interstate", "hm_ind"]

COUNT_COLS = ["power_units", "truck_units", "bus_units", "total_drivers",
              "total_cdl", "driver_inter_total", "total_intrastate_drivers",
              "owntract", "owntruck", "owntrail", "trmtract", "trmtruck", "trmtrail",
              "interstate_beyond_100_miles", "interstate_within_100_miles",
              "intrastate_beyond_100_miles", "intrastate_within_100_miles"]

# ---- final model inputs -------------------------------------------------------
NUMERIC_FEATURES = [
    "gross_comb_veh_wt", "insp_hour", "insp_month", "insp_dow",
    "company_age_years", "log_power_units", "log_total_drivers",
    "log_mcs150_mileage", "miles_per_power_unit", "drivers_per_power_unit",
    "cdl_share", "leased_tractor_share", "long_haul_driver_share",
    "cargo_type_count", "mileage_report_age",
]
BINARY_FEATURES = [
    "post_acc_ind", "size_weight_enf", "traffic_enf",
    "insp_interstate", "cargo_tank", "hm_ind",
    "is_weekend", "is_night", "out_of_home_state", "for_hire",
    "passenger_carrier", "census_missing", "gvw_missing",
]
CATEGORICAL_FEATURES = [
    "insp_level_id", "insp_facility", "carrier_operation", "fleetsize",
    "business_org_desc", "report_state", "weight_band",
    "local_enf_jurisdiction", "hazmat_placard_req",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def load_and_join(inspections_path, census_path):
    """Load both sources and LEFT-join carrier census data onto each inspection."""
    insp = pd.read_csv(inspections_path, dtype=str)
    census = pd.read_csv(census_path, dtype=str)
    # normalise the join key: DOT numbers are integers stored as text
    insp["dot_number"] = pd.to_numeric(insp["dot_number"], errors="coerce").astype("Int64")
    census["dot_number"] = pd.to_numeric(census["dot_number"], errors="coerce").astype("Int64")
    census = census.dropna(subset=["dot_number"]).drop_duplicates("dot_number")
    df = insp.merge(census, on="dot_number", how="left", validate="many_to_one",
                    indicator="_census_join")
    df["census_missing"] = (df.pop("_census_join") == "left_only").astype(int)
    return df


def clean(df):
    """Type conversion, error correction and target construction."""
    df = df.copy()
    df = df.drop_duplicates("inspection_id")

    # --- target: vehicle placed out of service (one or more vehicle OOS violations)
    df["vehicle_oos_total"] = pd.to_numeric(df["vehicle_oos_total"], errors="coerce").astype(float)
    df = df.dropna(subset=["vehicle_oos_total"])
    df[TARGET] = (df["vehicle_oos_total"] > 0).astype(int)

    # --- dates and times
    df["insp_date"] = pd.to_datetime(df["insp_date"], format="%Y%m%d", errors="coerce")
    df["add_date"] = pd.to_datetime(df["add_date"], format="%Y%m%d", errors="coerce")
    t = pd.to_numeric(df["insp_start_time"], errors="coerce").astype(float)
    hour, minute = t // 100, t % 100
    df["insp_hour"] = hour.where((hour >= 0) & (hour <= 23) & (minute <= 59))  # invalid clock times -> NaN

    # --- Y/N flags -> 1/0 (anything else -> NaN, imputed later)
    for c in YN_COLS:
        if c in df:
            df[c] = df[c].astype("string").str.upper().map({"Y": 1.0, "N": 0.0, "TRUE": 1.0, "FALSE": 0.0}).astype(float)

    # cargo_tank holds a tank specification code (406, 331, 407, OTH...) or NON;
    # blank means no cargo tank was recorded
    df["cargo_tank"] = (df["cargo_tank"].notna() & (df["cargo_tank"] != "NON")).astype(float)

    # --- numerics
    df["gross_comb_veh_wt"] = pd.to_numeric(df["gross_comb_veh_wt"], errors="coerce").astype(float)
    df["mcs150_mileage"] = pd.to_numeric(df["mcs150_mileage"], errors="coerce").astype(float)
    df["mcs150_mileage_year"] = pd.to_numeric(df["mcs150_mileage_year"], errors="coerce").astype(float)
    for c in COUNT_COLS:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    # --- correct impossible values (treated as missing, then imputed)
    # GVW: 0 means "not recorded"; > 200,000 lb exceeds even super-load permits
    df.loc[(df["gross_comb_veh_wt"] <= 0) | (df["gross_comb_veh_wt"] > 200_000),
           "gross_comb_veh_wt"] = np.nan
    # a carrier that was inspected must operate at least one power unit
    df.loc[df["power_units"] <= 0, "power_units"] = np.nan
    # registration dates after the inspection or before 1900 are errors
    bad_add = (df["add_date"] > df["insp_date"]) | (df["add_date"].dt.year < 1900)
    df.loc[bad_add, "add_date"] = pd.NaT
    # mileage: negative values are errors; > 1 billion miles/yr is implausible
    df.loc[(df["mcs150_mileage"] < 0) | (df["mcs150_mileage"] > 1e9), "mcs150_mileage"] = np.nan
    df.loc[(df["mcs150_mileage_year"] < 1980) | (df["mcs150_mileage_year"] > 2026),
           "mcs150_mileage_year"] = np.nan
    for c in COUNT_COLS:
        if c in df:
            df.loc[df[c] < 0, c] = np.nan
    return df


def engineer(df):
    """Create model features. Uses only information available before inspection."""
    df = df.copy()
    df["insp_month"] = df["insp_date"].dt.month.astype(float)
    df["insp_dow"] = df["insp_date"].dt.day_of_week.astype(float)
    df["is_weekend"] = (df["insp_dow"] >= 5).astype(int)
    df["is_night"] = ((df["insp_hour"] < 6) | (df["insp_hour"] >= 20)).astype(float)
    df.loc[df["insp_hour"].isna(), "is_night"] = np.nan

    df["company_age_years"] = (df["insp_date"] - df["add_date"]).dt.days / 365.25
    df["mileage_report_age"] = df["insp_date"].dt.year - df["mcs150_mileage_year"]

    pu = df["power_units"]
    df["log_power_units"] = np.log1p(pu)
    df["log_total_drivers"] = np.log1p(df["total_drivers"])
    df["log_mcs150_mileage"] = np.log1p(df["mcs150_mileage"])
    df["miles_per_power_unit"] = (df["mcs150_mileage"] / pu).clip(upper=500_000)
    df["drivers_per_power_unit"] = (df["total_drivers"] / pu).clip(upper=20)
    df["cdl_share"] = (df["total_cdl"] / df["total_drivers"].replace(0, np.nan)).clip(0, 1)
    tractors = df[["owntract", "trmtract"]].sum(axis=1, min_count=1)
    df["leased_tractor_share"] = (df["trmtract"] / tractors.replace(0, np.nan)).clip(0, 1)
    long_haul = df[["interstate_beyond_100_miles", "intrastate_beyond_100_miles"]].sum(axis=1, min_count=1)
    df["long_haul_driver_share"] = (long_haul / df["total_drivers"].replace(0, np.nan)).clip(0, 1)

    present = [c for c in CARGO_COLS if c in df]
    df["cargo_type_count"] = df[present].notna().sum(axis=1).astype(float)
    df.loc[df["census_missing"] == 1, "cargo_type_count"] = np.nan
    df["passenger_carrier"] = (df.get("crgo_passengers").notna()
                               | (df["bus_units"].fillna(0) > 0)).astype(int)
    df["for_hire"] = df["classdef"].fillna("").str.contains("AUTHORIZED FOR HIRE").astype(int)
    df["out_of_home_state"] = ((df["phy_state"].notna())
                               & (df["phy_state"] != df["report_state"])).astype(int)
    df["gvw_missing"] = df["gross_comb_veh_wt"].isna().astype(int)
    df["weight_band"] = pd.cut(df["gross_comb_veh_wt"],
                               [0, 26_000, 60_000, 80_000, 105_500, np.inf],
                               labels=["<=26k", "26-60k", "60-80k", "80-105.5k", ">105.5k"]
                               ).cat.add_categories("unknown").fillna("unknown").astype(str)
    for c in ["insp_level_id", "insp_facility", "carrier_operation", "fleetsize",
              "business_org_desc", "report_state", "local_enf_jurisdiction",
              "hazmat_placard_req"]:
        df[c] = df[c].astype("string").fillna("unknown").astype(str)
    return df


def prepare(inspections_path, census_path):
    """Full data preparation: load + join, clean, engineer."""
    return engineer(clean(load_and_join(inspections_path, census_path)))


def build_preprocessor(scale_numeric=True):
    """ColumnTransformer fitted on TRAINING data only (no test leakage).

    numeric     : median imputation (+ standard scaling for distance/gradient models)
    binary      : most-frequent imputation
    categorical : most-frequent imputation + one-hot encoding; rare levels
                  (<0.5% of rows) are grouped into an 'infrequent' column
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=0.005, sparse_output=False), CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)
