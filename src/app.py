import pandas as pd
import joblib
import json
import time

from fastapi import FastAPI, Request
from pydantic import BaseModel
from pathlib import Path

from src.utils.logging_config import get_logger

logger = get_logger("api")

class CustomerFeatures(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "churn_model_latest.pkl" 
BASELINE_PATH = BASE_DIR / "models" / "baseline_stats_latest.json"

model = joblib.load(MODEL_PATH)

if BASELINE_PATH.exists():
    with open(BASELINE_PATH, "r") as f:
        BASELINE = json.load(f)
    logger.info(f"Loaded baseline stats -> {BASELINE_PATH}")
else:
    BASELINE = {}
    logger.warning(f"Baseline stats not found at {BASELINE_PATH}. Drift checks disabled.")


def z_score(value: float, mean: float, std: float) -> float:
    if std is None or std == 0:
        return 0.0
    return (value - mean) / std


def drift_check_single_request(data_dict: dict, z_thresh: float = 3.0) -> list[str]:
    """
    Lightweight drift signal:
    compares numeric fields to training baseline mean or standard-deviation and flags z-score outliers.
    """
    if not BASELINE:
        return []

    alerts = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col not in data_dict or col not in BASELINE:
            continue

        try:
            val = float(data_dict[col])
            mean = float(BASELINE[col]["mean"])
            std = float(BASELINE[col]["std"])
            z = z_score(val, mean, std)
            if abs(z) > z_thresh:
                alerts.append(f"{col}: z={z:.2f} (val={val}, mean={mean:.2f}, std={std:.2f})")
        except Exception as e:
            alerts.append(f"{col}: drift_check_error={str(e)}")

    return alerts


app = FastAPI(title="Churn Prediction API")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(f"{request.method} {request.url.path} status={response.status_code} duration={duration:.3f}s")
    return response


@app.get("/")
def read_root():
    return {
        "message": "Churn Prediction API is running. Send a POST request to /predict to get churn probability."
    }

@app.get("/model-info")
def model_info():
    return {
        "model_path": str(MODEL_PATH),
        "baseline_path": str(BASELINE_PATH),
        "n_features": int(len(model.feature_names_in_)),
    }

@app.post("/predict")
def predict_churn(features: CustomerFeatures):
    data_dict = features.dict()

    drift_alerts = drift_check_single_request(data_dict, z_thresh=3.0)
    if drift_alerts:
        logger.warning(f"DATA DRIFT SIGNAL: {drift_alerts}")

    df_input = pd.DataFrame([data_dict])
    df_input["TotalCharges"] = pd.to_numeric(df_input["TotalCharges"], errors="coerce").fillna(0)

    df_input = pd.get_dummies(df_input)

    for col in model.feature_names_in_:
        if col not in df_input:
            df_input[col] = 0
    df_input = df_input[model.feature_names_in_]

    churn_prob = float(model.predict_proba(df_input)[:, 1][0])
    churn_pred = int(model.predict(df_input)[0])

    logger.info(f"Prediction made | prob={churn_prob:.3f} pred={churn_pred}")

    result = {
        "churn_probability": churn_prob,
        "churn_prediction": churn_pred,
        "drift_alerts": drift_alerts,
    }


    return result
