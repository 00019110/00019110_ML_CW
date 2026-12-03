# Predicting Vehicle Out-of-Service Orders in US Roadside Inspections

Machine Learning and Data Analytics — Coursework 1 (Student ID 00019110)

End-to-end machine-learning project that predicts whether a commercial truck or bus will be placed
**out of service (OOS)** at a roadside inspection, using only information available *before* the
inspection starts (carrier profile + inspection context). The aim is risk-based selection of vehicles
for inspection.

**Live app:** _add your Streamlit Community Cloud link here after deploying (see below)_

## Data

| Source | Publisher | Link | Use |
|---|---|---|---|
| Vehicle Inspection File (MCMIS) | U.S. DOT FMCSA | https://data.transportation.gov/Trucking-and-Motorcoaches/Vehicle-Inspection-File/fx4q-ay7w | one row per inspection; target `VEHICLE_OOS_TOTAL > 0` |
| Company Census File | U.S. DOT FMCSA | https://data.transportation.gov/Trucking-and-Motorcoaches/Company-Census-File/az4n-8mr2 | carrier attributes, joined on `DOT_NUMBER` |

Both are U.S. federal government open data (public domain). The project uses a stratified random sample
of 200,000 of the ~1.8M inspections carried out in 2025 at the vehicle-relevant levels 1, 2 and 5, plus the
census records of the inspected carriers:

- `data/inspections_sample.csv`: modelling sample (raw columns)
- `data/raw/company_census_subset.csv`: census rows for the carriers in the sample
- `data/population_summary.json`: statistics of the full 2025 population

## Repository layout

```
app/                    Streamlit multi-page app (Home.py + pages/)
data/                   sample data used by the notebook and the app
models/                 trained scikit-learn pipelines (.joblib)
notebooks/              FMCSA_OOS_Prediction.ipynb, the full analysis
reports/                metrics.json, eda_stats.json, figures/
scripts/                data download and sampling
src/pipeline.py         shared join / cleaning / feature-engineering code
requirements.txt        pinned direct dependencies
requirements.lock       full pinned lock file (pip freeze)
Dockerfile              container for the app
```

## Setup

Python 3.12 or 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock        # exact versions (or: pip install -r requirements.txt)
```

### Run the notebook

```bash
jupyter notebook notebooks/FMCSA_OOS_Prediction.ipynb
# or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/FMCSA_OOS_Prediction.ipynb
```

Running the notebook re-creates `models/`, `reports/metrics.json`, `reports/eda_stats.json` and
`reports/figures/`. It takes about 10–20 minutes, most of it hyper-parameter search.

### Run the app

```bash
streamlit run app/Home.py
```

### Run with Docker

```bash
docker build -t fmcsa-oos .
docker run -p 8501:8501 fmcsa-oos
# open http://localhost:8501
```

### Re-download the raw data (optional)

```bash
python scripts/download_fmcsa.py inspections   # ~1.8M rows from the FMCSA API (~20 min)
python scripts/make_sample.py                  # stratified 200k sample, seed 42
python scripts/download_fmcsa.py census        # census rows for the sampled carriers
```

Set the environment variable `SOCRATA_APP_TOKEN` to a free Socrata app token if the API throttles requests.

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. On https://share.streamlit.io choose **Create app**, select the repository, branch `main`, and set the
   main file path to `app/Home.py`. Under *Advanced settings* choose Python 3.13.
3. Copy the app URL into the **Live app** line at the top of this README.

## Method summary

1. **Join**: left join of inspections to the census on `dot_number` (validated many-to-one).
2. **Leakage control**: post-inspection fields (violation counts, OOS counts, end time) and post-hoc
   census fields (`status_code`, `safety_rating`) are excluded from the features.
3. **Cleaning**: impossible values (zero weights, zero power units, registration after inspection,
   invalid clock times) are set to missing; duplicates are removed.
4. **Feature engineering**: 37 features, including time of inspection, company age, log fleet size,
   utilisation ratios, workforce structure, cargo types and an out-of-home-state flag.
5. **Preprocessing pipeline**: median / mode imputation, standard scaling (Logistic Regression only)
   and one-hot encoding with rare-level grouping, fitted on training data only.
6. **Models**: Logistic Regression, Random Forest and Histogram Gradient Boosting, tuned with
   randomised search and 3-fold stratified cross-validation on PR-AUC, using a stratified 70/15/15
   train/validation/test split.
7. **Evaluation**: TPR, TNR, precision, F1, ROC-AUC and PR-AUC with bootstrap confidence intervals,
   cumulative gains, calibration and permutation importance.

## Licence

MIT — see `LICENSE`. Data: U.S. DOT FMCSA public data.
