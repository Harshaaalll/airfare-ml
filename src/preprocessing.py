"""
preprocessing.py — Data cleaning and preprocessing module.

Handles datetime parsing, duration extraction, categorical encoding,
and outlier detection for the flight price dataset.
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def parse_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal features from Date_of_Journey, Dep_Time, and Arrival_Time.

    Creates: Journey_day, Journey_month, Journey_day_of_week, is_weekend,
             Dep_hour, Dep_minute, Arrival_hour, Arrival_minute.
    """
    df = df.copy()

    # Parse Date_of_Journey
    df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y")
    df["Journey_day"] = df["Date_of_Journey"].dt.day
    df["Journey_month"] = df["Date_of_Journey"].dt.month
    df["Journey_day_of_week"] = df["Date_of_Journey"].dt.dayofweek
    df["is_weekend"] = (df["Journey_day_of_week"] >= 5).astype(int)

    # Parse Dep_Time
    df["Dep_hour"] = pd.to_datetime(df["Dep_Time"]).dt.hour
    df["Dep_minute"] = pd.to_datetime(df["Dep_Time"]).dt.minute

    # Parse Arrival_Time — handle multi-format (e.g., "13:15" or "01:10 22 Mar")
    df["Arrival_hour"] = pd.to_datetime(df["Arrival_Time"]).dt.hour
    df["Arrival_minute"] = pd.to_datetime(df["Arrival_Time"]).dt.minute

    # Drop original datetime columns
    df.drop(columns=["Date_of_Journey", "Dep_Time", "Arrival_Time"], inplace=True)

    logger.info("Extracted datetime features: Journey_day, Journey_month, day_of_week, etc.")
    return df


def parse_duration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert 'Duration' string (e.g., '2h 50m', '19h') to numeric features.

    Creates: Duration_hours, Duration_mins, Duration_total_mins.
    """
    df = df.copy()

    def _extract_duration_mins(duration_str: str) -> int:
        """Parse duration string into total minutes."""
        hours, mins = 0, 0
        if "h" in duration_str:
            hours = int(duration_str.split("h")[0].strip())
        if "m" in duration_str:
            mins_part = duration_str.split("m")[0]
            if "h" in mins_part:
                mins_part = mins_part.split("h")[1]
            mins = int(mins_part.strip())
        return hours * 60 + mins

    df["Duration_total_mins"] = df["Duration"].apply(_extract_duration_mins)
    df["Duration_hours"] = df["Duration_total_mins"] // 60
    df["Duration_mins"] = df["Duration_total_mins"] % 60

    df.drop(columns=["Duration"], inplace=True)
    logger.info("Parsed duration into Duration_hours, Duration_mins, Duration_total_mins")
    return df


def encode_categorical_features(df: pd.DataFrame, target_col: str = "Price") -> pd.DataFrame:
    """
    Encode categorical features using target-guided ordinal encoding for
    high-cardinality columns and one-hot encoding for low-cardinality columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with categorical columns.
    target_col : str
        Name of the target variable for mean encoding.

    Returns
    -------
    pd.DataFrame
        DataFrame with encoded features.
    """
    df = df.copy()

    # --- Target-Guided Ordinal Encoding for Airline ---
    if "Airline" in df.columns:
        airline_means = df.groupby("Airline")[target_col].mean().sort_values()
        airline_map = {airline: idx for idx, airline in enumerate(airline_means.index)}
        df["Airline"] = df["Airline"].map(airline_map)
        logger.info(f"Encoded Airline (target-guided): {len(airline_map)} categories")

    # --- Target-Guided Ordinal Encoding for Destination ---
    if "Destination" in df.columns:
        dest_means = df.groupby("Destination")[target_col].mean().sort_values()
        dest_map = {dest: idx for idx, dest in enumerate(dest_means.index)}
        df["Destination"] = df["Destination"].map(dest_map)
        logger.info(f"Encoded Destination (target-guided): {len(dest_map)} categories")

    # --- One-Hot Encoding for Source ---
    if "Source" in df.columns:
        source_dummies = pd.get_dummies(df["Source"], prefix="Source", drop_first=True)
        df = pd.concat([df, source_dummies], axis=1)
        df.drop(columns=["Source"], inplace=True)
        logger.info(f"One-hot encoded Source: {source_dummies.shape[1]} new columns")

    # --- Ordinal Encoding for Total_Stops ---
    if "Total_Stops" in df.columns:
        stops_map = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}
        df["Total_Stops"] = df["Total_Stops"].map(stops_map)
        logger.info("Encoded Total_Stops (ordinal)")

    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cyclical (sin/cos) encoding for time-based features.

    This prevents the model from interpreting hour=23 and hour=0
    as being 23 units apart (they are actually 1 hour apart).
    """
    df = df.copy()

    # Cyclical encoding for departure hour
    df["Dep_hour_sin"] = np.sin(2 * np.pi * df["Dep_hour"] / 24)
    df["Dep_hour_cos"] = np.cos(2 * np.pi * df["Dep_hour"] / 24)

    # Cyclical encoding for journey month
    df["Journey_month_sin"] = np.sin(2 * np.pi * df["Journey_month"] / 12)
    df["Journey_month_cos"] = np.cos(2 * np.pi * df["Journey_month"] / 12)

    # Cyclical encoding for day of week
    df["Day_of_week_sin"] = np.sin(2 * np.pi * df["Journey_day_of_week"] / 7)
    df["Day_of_week_cos"] = np.cos(2 * np.pi * df["Journey_day_of_week"] / 7)

    logger.info("Added cyclical features for Dep_hour, Journey_month, Day_of_week")
    return df


def remove_outliers(df: pd.DataFrame, target_col: str = "Price", threshold: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers from the target variable using IQR method.

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
    threshold : float
        IQR multiplier (default 1.5 for standard, 3.0 for extreme).
    """
    df = df.copy()
    Q1 = df[target_col].quantile(0.25)
    Q3 = df[target_col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR

    initial = len(df)
    df = df[(df[target_col] >= lower) & (df[target_col] <= upper)]
    removed = initial - len(df)

    logger.info(f"Removed {removed} outliers from {target_col} (IQR×{threshold})")
    return df.reset_index(drop=True)


def drop_unnecessary_columns(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """Drop columns that are not useful for modeling."""
    df = df.copy()
    if columns is None:
        columns = ["Route", "Additional_Info"]

    existing = [c for c in columns if c in df.columns]
    if existing:
        df.drop(columns=existing, inplace=True)
        logger.info(f"Dropped columns: {existing}")
    return df


def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full preprocessing pipeline on raw data.

    Steps:
    1. Drop unnecessary columns
    2. Parse datetime features
    3. Parse duration
    4. Encode categoricals
    5. Add cyclical features
    6. Remove outliers
    """
    df = drop_unnecessary_columns(df)
    df = parse_datetime_features(df)
    df = parse_duration(df)
    df = encode_categorical_features(df)
    df = add_cyclical_features(df)
    df = remove_outliers(df)

    logger.info(f"Preprocessing complete: {df.shape[0]} rows × {df.shape[1]} columns")
    return df
