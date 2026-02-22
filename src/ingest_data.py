import pandas as pd
from src.utils.logging_config import get_logger

logger = get_logger("ingestion")

def ingest_data(csv_path: str) -> pd.DataFrame:
    logger.info(f"Starting ingestion from {csv_path}")

    df = pd.read_csv(csv_path)

    logger.info(f"Ingested {len(df)} records with {df.shape[1]} columns")

    return df
