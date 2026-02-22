import pandas as pd
from src.utils.logging_config import get_logger

logger = get_logger("cleaning")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Starting data cleaning step")

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
        logger.info("Dropped customerID column")
    else:
        logger.warning("customerID column not found")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        null_count = df["TotalCharges"].isnull().sum()

        if null_count > 0:
            logger.info(f"Filling {null_count} null TotalCharges values with 0")

        df["TotalCharges"] = df["TotalCharges"].fillna(0)

    else:
        logger.warning("TotalCharges column not found")

    logger.info(f"Cleaning complete | Shape: {df.shape}")
    logger.info(f"Null summary:\n{df.isnull().sum()}")

    return df
