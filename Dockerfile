# Reproducible container for the Streamlit app
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.lock .
RUN pip install -r requirements.lock

COPY src/ src/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY models/ models/
COPY reports/metrics.json reports/eda_stats.json reports/
COPY data/inspections_sample.csv data/
COPY data/raw/company_census_subset.csv data/raw/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
