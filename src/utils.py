import pandas as pd
import os
from .logger import get_logger

logger = get_logger(__name__)

def load_data(path):
    """Load and validate CSV data."""
    if not os.path.exists(path):
        logger.error(f"Data file not found: {path}")
        raise FileNotFoundError(f"Data file not found: {path}")
    try:
        df = pd.read_csv(path)
        logger.info(f"Loaded data from {path} with {len(df)} rows")
        # Basic validation
        required_cols = ['transaction_id','amount','country','sender_id','receiver_id','channel','merchant_id','transaction_type','purpose','date']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            logger.error(f"Missing columns: {missing}")
            raise ValueError(f"Missing columns: {missing}")
        return df
    except Exception as e:
        logger.error(f"Failed to load/validate data: {e}")
        raise

def generate_report(df, flags, output_path='data/STR_CTR_report.csv'):
    """Generate STR/CTR report from flagged transactions."""
    try:
        report = df[df[flags].any(axis=1)]
        report.to_csv(output_path, index=False)
        logger.info(f"Generated report with {len(report)} rows at {output_path}")
        return report
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")
        raise
