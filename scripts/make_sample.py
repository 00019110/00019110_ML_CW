"""
Draw the reproducible modelling sample from the full 2025 inspection download.

Input : data/raw/inspections_2025_full.csv   (~1.8M level 1/2/5 inspections)
Output: data/inspections_sample.csv          (200,000 rows)
        data/population_summary.json         (population stats for the report)

The sample is stratified on the target (vehicle OOS yes/no) and on the
inspection level so the class balance and level mix match the population.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_SAMPLE = 200_000
SEED = 42

full = pd.read_csv(ROOT / "data" / "raw" / "inspections_2025_full.csv", dtype=str)
full = full.drop_duplicates("inspection_id")
full["_oos"] = pd.to_numeric(full["vehicle_oos_total"], errors="coerce").fillna(0) > 0

frac = N_SAMPLE / len(full)
sample = (full.groupby(["_oos", "insp_level_id"], group_keys=False)
              .sample(frac=frac, random_state=SEED))
sample = sample.sample(frac=1, random_state=SEED).drop(columns="_oos")
sample.to_csv(ROOT / "data" / "inspections_sample.csv", index=False)

summary = {
    "population_rows": int(len(full)),
    "population_vehicle_oos_rate": float(full["_oos"].mean()),
    "population_level_counts": full["insp_level_id"].value_counts().to_dict(),
    "population_unique_carriers": int(full["dot_number"].nunique()),
    "sample_rows": int(len(sample)),
    "sample_vehicle_oos_rate": float(
        (pd.to_numeric(sample["vehicle_oos_total"], errors="coerce").fillna(0) > 0).mean()),
    "sample_unique_carriers": int(sample["dot_number"].nunique()),
    "seed": SEED,
}
(ROOT / "data" / "population_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
