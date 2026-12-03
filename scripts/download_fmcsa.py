"""
Download the raw FMCSA data used in this project via the Socrata (SODA) API.

Source 1  Vehicle Inspection File (MCMIS)  dataset fx4q-ay7w
          -> data/raw/inspections_2025_full.csv
          all 2025 inspections of vehicle-relevant levels 1, 2 and 5
Source 2  Company Census File               dataset az4n-8mr2
          -> data/raw/company_census_subset.csv
          census rows for every carrier (DOT number) in the modelling sample

The modelling sample itself is created by scripts/make_sample.py, which must be
run between the two steps:

    python scripts/download_fmcsa.py inspections
    python scripts/make_sample.py
    python scripts/download_fmcsa.py census

Publisher: U.S. DOT Federal Motor Carrier Safety Administration (public data).
Optional: set the SOCRATA_APP_TOKEN environment variable to avoid throttling.
"""
import io
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

try:  # use the operating-system certificate store (needed behind TLS-inspecting proxies/antivirus)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://data.transportation.gov/resource"
PAGE_SIZE = 50_000
HEADERS = {"User-Agent": "fmcsa-coursework-downloader/1.0"}
if os.environ.get("SOCRATA_APP_TOKEN"):
    HEADERS["X-App-Token"] = os.environ["SOCRATA_APP_TOKEN"]

INSPECTION_COLS = [
    # identifiers / join key
    "inspection_id", "dot_number",
    # inspection context known BEFORE the inspection starts
    "report_state", "insp_date", "insp_start_time", "insp_level_id",
    "insp_facility", "post_acc_ind", "gross_comb_veh_wt", "size_weight_enf",
    "traffic_enf", "local_enf_jurisdiction", "insp_interstate",
    "hazmat_placard_req", "cargo_tank",
    # outcome / post-inspection fields: used ONLY to build the target or to
    # demonstrate leakage, then dropped before modelling
    "insp_end_time", "viol_total", "oos_total", "driver_oos_total",
    "vehicle_viol_total", "vehicle_oos_total",
]

CENSUS_COLS = [
    "dot_number", "add_date", "status_code", "carrier_operation",
    "business_org_desc", "truck_units", "power_units", "bus_units",
    "fleetsize", "carship", "classdef", "hm_ind",
    "total_intrastate_drivers", "driver_inter_total", "total_drivers",
    "total_cdl", "mcs150_mileage", "mcs150_mileage_year", "phy_state",
    "interstate_beyond_100_miles", "interstate_within_100_miles",
    "intrastate_beyond_100_miles", "intrastate_within_100_miles",
    "owntruck", "owntract", "owntrail", "trmtruck", "trmtract", "trmtrail",
    "crgo_genfreight", "crgo_household", "crgo_bldgmat", "crgo_machlrg",
    "crgo_produce", "crgo_liqgas", "crgo_intermodal", "crgo_passengers",
    "crgo_oilfield", "crgo_livestock", "crgo_grainfeed", "crgo_coldfood",
    "crgo_construct", "crgo_chem", "crgo_drybulk", "crgo_garbage",
    "safety_rating",
]


def get_csv(dataset, params):
    """GET one page as a DataFrame, retrying on throttling / network errors."""
    url = f"{BASE}/{dataset}.csv"
    for attempt in range(8):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=300)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text), dtype=str)
        except (requests.RequestException, requests.HTTPError) as e:
            wait = 10 * (attempt + 1)
            print(f"  {e}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit("Too many failures - rerun to resume.")


def download_inspections():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "inspections_2025_full.csv"
    offset, first = 0, True
    if path.exists():  # resume
        offset = sum(1 for _ in open(path, encoding="utf-8")) - 1
        first = offset <= 0
        offset = max(offset, 0)
        print(f"Resuming from row {offset:,}")
    where = ("insp_date between '20250101' and '20251231' "
             "AND insp_level_id in ('1','2','5')")
    while True:
        chunk = get_csv("fx4q-ay7w", {
            "$select": ",".join(INSPECTION_COLS), "$where": where,
            "$order": "inspection_id", "$limit": PAGE_SIZE, "$offset": offset})
        if chunk.empty:
            break
        chunk.to_csv(path, mode="w" if first else "a", header=first, index=False)
        first = False
        offset += len(chunk)
        print(f"  inspections: {offset:,} rows", flush=True)
        if len(chunk) < PAGE_SIZE:
            break
    print(f"Done: {path}")


def download_census(batch=250):
    """Fetch census rows only for DOT numbers present in the modelling sample."""
    sample = pd.read_csv(ROOT / "data" / "inspections_sample.csv",
                         usecols=["dot_number"], dtype=str)
    dots = sorted(set(sample["dot_number"].dropna().str.lstrip("0")) - {""}, key=int)
    print(f"{len(dots):,} unique carriers to fetch")
    out = RAW / "company_census_subset.csv"
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        ids = ",".join(dots[i:i + batch])  # dot_number is numeric in SODA
        return get_csv("az4n-8mr2", {"$select": ",".join(CENSUS_COLS),
                                     "$where": f"dot_number in ({ids})", "$limit": batch * 2})

    frames = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, f in enumerate(ex.map(one, range(0, len(dots), batch))):
            frames.append(f)
            if k % 20 == 0:
                print(f"  census: {min((k + 1) * batch, len(dots)):,}/{len(dots):,}", flush=True)
    census = pd.concat(frames, ignore_index=True)
    census.to_csv(out, index=False)
    print(f"Done: {out} ({len(census):,} rows)")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "inspections"
    {"inspections": download_inspections, "census": download_census}[step]()
