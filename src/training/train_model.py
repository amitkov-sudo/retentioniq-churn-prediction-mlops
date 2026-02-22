import os
import json
import joblib

from src.utils.logging_config import get_logger
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

from src.ingest_data import ingest_data
from src.clean_data import clean_data
from src.preprocess import preprocess_features


def main():
    logger = get_logger("training")

    csv_path_raw = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    csv_path_master = "data/simulated/master_train.csv"
    csv_path = csv_path_master if os.path.exists(csv_path_master) else csv_path_raw
    logger.info(f"Training data source -> {csv_path}")

    run_date = os.getenv("RUN_DATE")
    if run_date:
        tag = run_date[:7].replace("-", "_")  # YYYY_MM
    else:
        tag = "v1"

    model_path = f"models/churn_model_{tag}.pkl"
    baseline_path = f"models/baseline_stats_{tag}.json"
    features_path = f"models/feature_columns_{tag}.pkl"

    latest_model_path = "models/churn_model_latest.pkl"
    latest_baseline_path = "models/baseline_stats_latest.json"
    latest_features_path = "models/feature_columns_latest.pkl"

    os.makedirs("models", exist_ok=True)

    df = ingest_data(csv_path)
    df = clean_data(df)
    X, y = preprocess_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    baseline = {}

    for col in numeric_cols:
        if col in X_train.columns:
            baseline[col] = {
                "mean": float(X_train[col].mean()),
                "std": float(X_train[col].std(ddof=0)),
            }
        else:
            logger.warning(f"Baseline stat skipped: '{col}' not found in X_train columns")

    with open(baseline_path, "w") as f:
        json.dump(baseline, f, indent=2)
    logger.info(f"Saved baseline stats -> {baseline_path}")

    with open(latest_baseline_path, "w") as f:
        json.dump(baseline, f, indent=2)
    logger.info(f"Updated baseline stats (latest) -> {latest_baseline_path}")

    model = LogisticRegression(solver="liblinear")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"AUC={auc:.3f} | Precision={prec:.3f} | Recall={rec:.3f}")

    print("\n=== Model Evaluation (Test Set) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    joblib.dump(model, model_path)
    logger.info(f"Saved model -> {model_path}")
    print(f"\nSaved model -> {model_path}")

    joblib.dump(list(X.columns), features_path)
    logger.info(f"Saved feature columns -> {features_path}")
    print(f"Saved feature columns -> {features_path}")

    joblib.dump(model, latest_model_path)
    logger.info(f"Updated model (latest) -> {latest_model_path}")

    joblib.dump(list(X.columns), latest_features_path)
    logger.info(f"Updated feature columns (latest) -> {latest_features_path}")


if __name__ == "__main__":
    main()