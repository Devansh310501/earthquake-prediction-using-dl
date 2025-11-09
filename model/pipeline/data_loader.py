"""
Data loading and preprocessing module.

Loads earthquake data from CSV, normalizes column names, maps config columns,
parses datetime, validates required columns, and filters invalid data.
Includes debug logs and safety checks.

This version retains original Year/Week columns and also derives new datetime features.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import yaml


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lower_snake_case."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df


def parse_datetime_column(df: pd.DataFrame, date_column_candidates: List[str]) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Parse datetime column using multiple fallbacks.

    Args:
        df: Input DataFrame (with normalized col names)
        date_column_candidates: possible datetime col names

    Returns:
        (df, datetime_col_name or None)
    """
    df = df.copy()
    datetime_col = None

    # Find the first matching column
    for col in date_column_candidates:
        if col in df.columns:
            datetime_col = col
            break

    # Try to infer if none provided
    if datetime_col is None:
        for col in df.columns:
            try:
                pd.to_datetime(df[col].iloc[0])
                datetime_col = col
                break
            except Exception:
                continue

    if datetime_col:
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
        print(f"✅ Using datetime column: {datetime_col}")
    else:
        print("⚠️ No datetime column detected — continuing without one")

    return df, datetime_col


def filter_valid_data(df: pd.DataFrame, lat_col: str, lon_col: str, depth_col: str, mag_col: str) -> pd.DataFrame:
    """
    Filter rows with non-null and plausible values.

    Raises clear errors if required columns are missing.

    Returns:
        Filtered DataFrame
    """
    df = df.copy()

    print("\n🔍 [DEBUG] Columns available before filtering:", df.columns.tolist())
    print("🔍 [DEBUG] Expecting required columns:", [lat_col, lon_col, depth_col, mag_col])

    required_cols = [lat_col, lon_col, depth_col, mag_col]

    # Check for missing columns
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"❌ Missing required columns for filtering: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # Drop NaN rows
    df = df.dropna(subset=required_cols)

    # Apply valid ranges
    valid = (
        df[lat_col].between(-90, 90)
        & df[lon_col].between(-180, 180)
        & (df[depth_col] >= 0)
        & (df[depth_col] <= 700)
        & (df[mag_col] >= 0)
        & (df[mag_col] <= 10)
    )
    df = df[valid]

    print(f"✅ Rows remaining after filtering: {len(df)}")
    return df.reset_index(drop=True)


def load_data(data_path: str, config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Load and preprocess earthquake data.

    Steps:
    1. Read CSV
    2. Normalize col names
    3. Parse datetime col
    4. Rename cols based on config
    5. Filter invalid data
    6. Derive datetime features

    Returns:
        Preprocessed DataFrame
    """

    data_path = str(data_path)
    if not Path(data_path).exists():
        raise FileNotFoundError(f"❌ Data file not found: {data_path}")

    print(f"\n📥 Loading data from: {data_path}")
    df = pd.read_csv(data_path, low_memory=False)

    # Normalize names
    df = normalize_column_names(df)

    # Detect & parse datetime
    date_candidates = ["timestamp", "time", "date", "datetime"]
    df, detected_datetime_col = parse_datetime_column(df, date_candidates)

    # Map config columns if provided
    if config and "columns" in config:
        cfg_cols = config["columns"]
        col_map = {}
        for key, col_name in cfg_cols.items():
            col_name = col_name.lower()
            if col_name in df.columns and col_name != key:
                col_map[col_name] = key  # rename actual col → config key name

        if col_map:
            df = df.rename(columns=col_map)

        print("🔁 [DEBUG] Column mapping applied:", col_map)

    # Determine final column names
    # After mapping, use config keys as column names (since columns were renamed to keys)
    if config and "columns" in config:
        lat_col = "latitude"  # Use key name after mapping
        lon_col = "longitude"  # Use key name after mapping
        depth_col = "depth"  # Use key name after mapping
        mag_col = "magnitude"  # Use key name after mapping (was mapped from "mag")
        datetime_col = "datetime"  # Use key name after mapping
    else:
        lat_col = "latitude"
        lon_col = "longitude"
        depth_col = "depth"
        mag_col = "mag"
        datetime_col = detected_datetime_col

    # Filter invalid rows
    df = filter_valid_data(df, lat_col, lon_col, depth_col, mag_col)

    # Derive datetime features if timestamp exists
    if datetime_col and datetime_col in df.columns:
        df["year"] = df[datetime_col].dt.year
        df["month"] = df[datetime_col].dt.month
        df["weekofyear"] = df[datetime_col].dt.isocalendar().week.astype(int)

        print("📆 Derived datetime features added: year, month, weekofyear")
    else:
        print("⚠️ No datetime column to derive features from")

    print(f"✅ Final DataFrame shape: {df.shape}")
    print(f"🧠 Columns: {df.columns.tolist()}")

    return df


if __name__ == "__main__":
    # Smoke test
    config_path = Path(__file__).parent.parent / "config" / "data_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    df = load_data(config["paths"]["merged"], config)
    print("\n✅ Smoke test complete.")
    print(df.head())
