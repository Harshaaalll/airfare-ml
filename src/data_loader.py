"""
data_loader.py — Data ingestion and validation module.

Handles loading raw Excel/CSV datasets, performing initial validation,
and providing clean DataFrames for downstream processing.
"""

import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load a dataset from an Excel or CSV file.

    Parameters
    ----------
    filepath : str
        Path to the data file (.xlsx or .csv).

    Returns
    -------
    pd.DataFrame
        Raw DataFrame loaded from the file.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If the file format is unsupported.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".xlsx":
        df = pd.read_excel(filepath)
    elif ext == ".csv":
        df = pd.read_csv(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    logger.info(f"Loaded dataset from {filepath}: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def validate_dataset(df: pd.DataFrame, required_columns: list = None) -> pd.DataFrame:
    """
    Validate the loaded dataset for expected schema and data quality.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame to validate.
    required_columns : list, optional
        List of column names that must be present.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with missing rows removed.
    """
    if required_columns:
        missing = set(required_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # Log missing value summary
    null_counts = df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Missing values detected:\n{null_counts[null_counts > 0]}")

    # Drop rows with any missing values (minimal impact: typically 1 row)
    initial_rows = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = initial_rows - len(df)
    if dropped > 0:
        logger.info(f"Dropped {dropped} rows with missing values")

    # Remove duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info(f"Removed {dup_count} duplicate rows")

    logger.info(f"Validated dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Generate a summary of the dataset for reporting.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to summarize.

    Returns
    -------
    dict
        Summary statistics including shape, dtypes, and null counts.
    """
    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
    }
    return summary
