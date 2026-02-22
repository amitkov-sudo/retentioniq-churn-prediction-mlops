# Monthly Data Drift Simulator
# ----------------------------
#
# Generates synthetic monthly customer data to simulate production data drift (i.e. real-world noise)
#
# The script:
#
#   - Samples new customers
#   - Applies feature shifts to Monthly Charges, and Tenure
#   - Injects small label noise
#   - Appends results to the master training dataset
#
# Used to simulate real-world data shifts when retraining the model.
#
#
# Usage:
#   python -m src.simulate_new_data 2026-03-01
# Or (local convenience):
#   python -m src.simulate_new_data   -> uses today's date
#
#
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from src.utils.logging_config import get_logger

logger = get_logger("simulate")

@dataclass
class SimulatorConfig:
    base_csv: str = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    out_dir: str = "data/simulated"
    master_csv: str = "data/simulated/master_train.csv"
    num_new_rows_per_month: int = 400
    label_flip_rate: float = 0.01
    monthly_charge_shift: float = 2.0
    tenure_bias_to_new: bool = True

def simulate_month(execution_date: str, cfg: SimulatorConfig = SimulatorConfig()) -> str:
    os.makedirs(cfg.out_dir, exist_ok=True)

    seed = int(datetime.fromisoformat(execution_date).strftime("%Y%m%d"))
    rng = np.random.default_rng(seed)

    df = pd.read_csv(cfg.base_csv)

    new = df.sample(
        n=cfg.num_new_rows_per_month,
        replace=True,
        random_state=seed
    ).copy()

    new["MonthlyCharges"] = (
        new["MonthlyCharges"] + cfg.monthly_charge_shift + rng.normal(0, 1.0, size=len(new))
    )

    if cfg.tenure_bias_to_new:
        new["tenure"] = np.clip(
            (new["tenure"] * 0.6 + rng.normal(0, 2.0, size=len(new))),
            0,
            None,
        )

    new["TotalCharges"] = (new["MonthlyCharges"] * new["tenure"]).round(2)

    if "Churn" in new.columns and cfg.label_flip_rate > 0:
        flip_mask = rng.random(len(new)) < cfg.label_flip_rate
        new.loc[flip_mask, "Churn"] = new.loc[flip_mask, "Churn"].map({"Yes": "No", "No": "Yes"})

    month_tag = execution_date[:7].replace("-", "_")
    month_path = os.path.join(cfg.out_dir, f"new_{month_tag}.csv")
    new.to_csv(month_path, index=False)
    logger.info(f"Saved simulated month data -> {month_path} ({len(new)} rows)")

    if os.path.exists(cfg.master_csv):
        master = pd.read_csv(cfg.master_csv)
        master = pd.concat([master, new], ignore_index=True)
    else:
        master = pd.concat([df.copy(), new], ignore_index=True)

    master.to_csv(cfg.master_csv, index=False)
    logger.info(f"Updated master training set -> {cfg.master_csv} (rows={len(master)})")

    return month_path