# RetentionIQ — Churn Prediction Platform

End-to-end MLOps stack for **subscriber churn scoring**, **artifact versioning**, **inference-time drift signals**, and **operations-facing monitoring**. The training data path is the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset, extended in-repo with a **monthly drift simulator** that appends synthetic cohorts to a rolling master table.

---

## System overview

```mermaid
flowchart LR
  subgraph Data
    RAW[(Raw CSV)]
    SIM[Monthly drift simulator]
    MASTER[(master_train.csv)]
    RAW --> SIM
    SIM --> MASTER
    RAW -.-> MASTER
  end

  subgraph Training
    ING[Ingest]
    CLN[Clean]
    FE[Preprocess / dummies]
    SPLIT[Train-test split]
    LR[LogisticRegression]
    ING --> CLN --> FE --> SPLIT --> LR
    MASTER --> ING
  end

  subgraph Artifacts
    M[models/churn_model_*.pkl + latest]
    B[models/baseline_stats_*.json + latest]
    F[models/feature_columns_*.pkl + latest]
    LR --> M
    LR --> B
    LR --> F
  end

  subgraph Serving
    API[FastAPI /predict]
    DASH[Streamlit RetentionIQ]
    M --> API
    B --> API
    DASH -->|HTTP JSON| API
  end
```

```mermaid
sequenceDiagram
  participant Op as Operator / Airflow
  participant Sim as simulate_month
  participant Tr as train_model
  participant API as FastAPI
  participant UI as Streamlit

  Op->>Sim: execution_date (YYYY-MM-DD)
  Sim->>Sim: sample, shift charges/tenure, label noise
  Sim->>Sim: write new_YYYY_MM.csv, update master_train.csv
  Op->>Tr: RUN_DATE (optional, via run_pipeline)
  Tr->>Tr: ingest, clean, preprocess, fit, evaluate
  Tr->>Tr: write versioned + *_latest artifacts
  UI->>API: GET /model-info
  UI->>API: POST /predict
  API->>API: z-score drift vs baseline
  API-->>UI: probability, class, drift_alerts
```

---

## Capabilities

| Area | Behavior |
|------|------------|
| **Data generation** | `simulate_month` draws rows from the raw distribution, applies configurable shifts (monthly charge bump + noise, tenure bias toward newer accounts), recomputes `TotalCharges`, optionally flips a small fraction of labels, writes `data/simulated/new_YYYY_MM.csv`, and merges into `data/simulated/master_train.csv` (initializing from raw CSV if no master exists). |
| **Training** | Loads `master_train.csv` when present, otherwise raw Telco CSV; drops `customerID`; coerces and fills `TotalCharges`; binarizes `Churn`; one-hot encodes with `drop_first=True`; stratified 80/20 split (`random_state=42`); fits `sklearn.linear_model.LogisticRegression(solver="liblinear")`; logs accuracy, precision, recall, ROC AUC, confusion matrix. |
| **Versioning** | When `RUN_DATE` is set (e.g. by `src.run_pipeline`), artifacts use a `YYYY_MM` tag; always refreshed `*_latest` files supply the API. |
| **Inference** | FastAPI loads `churn_model_latest.pkl`; aligns dummy columns to `model.feature_names_in_`; returns `churn_probability`, `churn_prediction`, and `drift_alerts`. |
| **Drift signals** | For each request, numeric `tenure`, `MonthlyCharges`, and `TotalCharges` are compared to training baseline mean/std (population std, ddof=0); \|z\| > 3.0 yields alerts. Missing baseline disables checks. |
| **Observability** | Structured logs to stdout (`timestamp | level | logger | message`) across ingestion, cleaning, training, simulation, and API; request logging middleware records method, path, status, and latency. |
| **UI** | Streamlit **RetentionIQ** dashboard: health against `/model-info`, form-driven `/predict`, metrics, and **DriftAlertIQ** panel. |

---

## Repository layout

```
retentioniq-churn-prediction-mlops/
├── airflow/
│   ├── dags/churn_training_dag.py   # Monthly DAG: simulate → train
│   └── docker-compose.yaml          # Local Airflow stack (Apache template)
├── dashboard/
│   └── app_dashboard.py             # Streamlit UI
├── src/
│   ├── app.py                       # FastAPI application
│   ├── ingest_data.py               # CSV → DataFrame
│   ├── clean_data.py                # ID drop, TotalCharges handling
│   ├── preprocess.py                # Label + dummies
│   ├── simulate_new_data.py         # Drift simulator + master merge
│   ├── run_pipeline.py              # CLI: simulate + train with RUN_DATE
│   ├── training/train_model.py      # Train, evaluate, persist artifacts
│   └── utils/logging_config.py      # Shared logging helper
├── Dockerfile.api
├── Dockerfile.dashboard
├── docker-compose.yml               # api + dashboard
├── requirements.txt
└── conda.yaml                       # Optional conda env (mlflow, shap, etc.)
```

---

## Execution paths

### 1. Full batch pipeline (recommended for tagged artifacts)

```bash
python -m src.run_pipeline --date 2026-03-01
```

This runs `simulate_month(execution_date)`, sets `RUN_DATE` for the training step, then executes `train_model`, producing `models/churn_model_2026_03.pkl` (and matching baseline/features files) plus `*_latest` copies.

### 2. Training only

```bash
python -m src.training.train_model
```

Uses `master_train.csv` if it exists. Without `RUN_DATE`, the version tag defaults to `v1` while `*_latest` paths are still updated.

### 3. Airflow (scheduled automation)

The DAG `churn_training_pipeline` runs **monthly** (`schedule="@monthly"`, `catchup=False`): first task `simulate_month` with `execution_date="{{ ds }}"`, second task runs `python -m src.training.train_model` via subprocess. To align tagged filenames with the DAG date, set `RUN_DATE` in the training task environment to the same logical date (mirroring `run_pipeline`).

Bring up the vendor compose file under `airflow/` and mount or copy this project’s `src` and `data` into the worker context as required for your deployment.

### 4. API and dashboard (Docker)

```bash
docker compose up --build
```

| Service | Port | Notes |
|---------|------|--------|
| API | [http://localhost:8000](http://localhost:8000) | OpenAPI at `/docs` |
| Dashboard | [http://localhost:8501](http://localhost:8501) | `API_URL` defaults to `http://api:8000` inside Compose |

The API and dashboard images expect **`models/`** (and training data under **`data/`** for retraining inside containers). Generate artifacts on the host before first run, or mount writable volumes (already mapped in `docker-compose.yml`).

---

## API contract

**`GET /`** — Service banner and routing hint.

**`GET /model-info`** — `model_path`, `baseline_path`, `n_features`.

**`POST /predict`** — JSON body matching `CustomerFeatures` (`tenure`, `MonthlyCharges`, `TotalCharges`, demographics, services, contract, billing fields). Response:

```json
{
  "churn_probability": 0.73,
  "churn_prediction": 1,
  "drift_alerts": []
}
```

---

## Configuration reference

| Component | Mechanism |
|-----------|-----------|
| Simulator | `SimulatorConfig` dataclass in `simulate_new_data.py` (`num_new_rows_per_month`, `label_flip_rate`, `monthly_charge_shift`, `tenure_bias_to_new`, paths). |
| Training source | `csv_path_master` if `data/simulated/master_train.csv` exists, else raw CSV path in `train_model.py`. |
| Dashboard API base | Environment variable `API_URL` (default `http://127.0.0.1:8000` local; `http://api:8000` in Compose). |
| Drift threshold | `z_thresh=3.0` in `drift_check_single_request` (`app.py`). |

---

## Cloud deployment (reference)

A typical pattern on **Amazon Linux 2023** (e.g. `t3.small`): install Docker and Compose, clone the repository, create a virtual environment, `pip install -r requirements.txt`, run `python -m src.run_pipeline --date <YYYY-MM-DD>` to materialize artifacts, then `docker compose up -d --build`. Restrict security groups (SSH from known IPs, expose **8501** only if the dashboard is public; keep **8000** internal or behind a private network / reverse proxy as appropriate).

---

## Technology stack

- **Python 3.11** (container base images); **conda.yaml** documents an alternate **3.10** environment with additional analysis packages.
- **scikit-learn**, **pandas**, **joblib** — training and persistence.
- **FastAPI**, **uvicorn**, **Pydantic** — REST inference.
- **Streamlit** — RetentionIQ UI.
- **Apache Airflow 2.x** (optional) — CeleryExecutor compose template under `airflow/`.
- **Docker** / **Docker Compose** — multi-service runtime.

---

## License and data

Application code is provided as-is for demonstration and extension. The Telco Customer Churn dataset is a public benchmark; ensure compliance with its original license terms when redistributing data files.
