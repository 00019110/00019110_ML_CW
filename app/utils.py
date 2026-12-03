"""Shared, cached helpers for the Streamlit pages."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES,  # noqa: E402
                          LEAKAGE_COLS, NUMERIC_FEATURES, TARGET, build_preprocessor,
                          clean, engineer, load_and_join)

INSP_PATH = ROOT / "data" / "inspections_sample.csv"
CENSUS_PATH = ROOT / "data" / "raw" / "company_census_subset.csv"
SEED = 42

# raw / descriptive columns kept for exploration pages
EDA_COLS = ["inspection_id", "dot_number", "insp_date", "report_state", "insp_level_id",
            "insp_facility", "carrier_operation", "fleetsize", "business_org_desc",
            "power_units", "total_drivers", "mcs150_mileage", "gross_comb_veh_wt",
            "insp_hour", "vehicle_oos_total"]

LEVEL_NAMES = {"1": "1 - Full", "2": "2 - Walk-around", "5": "5 - Vehicle only"}
OP_NAMES = {"A": "A - Interstate", "B": "B - Intrastate hazmat", "C": "C - Intrastate non-hazmat",
            "unknown": "unknown"}


@st.cache_data(show_spinner="Loading and joining FMCSA data...")
def load_raw():
    return load_and_join(INSP_PATH, CENSUS_PATH)


@st.cache_data(show_spinner="Cleaning and engineering features...")
def load_prepared():
    df = engineer(clean(load_raw()))
    keep = list(dict.fromkeys(EDA_COLS + FEATURES + [TARGET]))
    return df[keep].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_splits():
    """Exactly the notebook's stratified 70/15/15 split (same seed, same order)."""
    df = load_prepared()
    X, y = df[FEATURES], df[TARGET].astype(int).values
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp,
                                                    random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


@st.cache_data(show_spinner=False)
def load_metrics():
    p = ROOT / "reports" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_eda_stats():
    p = ROOT / "reports" / "eda_stats.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner="Loading model...")
def load_model(name="final_model"):
    p = ROOT / "models" / f"{name}.joblib"
    return joblib.load(p) if p.exists() else None


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


__all__ = ["ROOT", "FEATURES", "NUMERIC_FEATURES", "BINARY_FEATURES", "CATEGORICAL_FEATURES",
           "TARGET", "LEAKAGE_COLS", "build_preprocessor", "load_raw", "load_prepared",
           "get_splits", "load_metrics", "load_eda_stats", "load_model", "pct",
           "LEVEL_NAMES", "OP_NAMES", "np", "pd"]
