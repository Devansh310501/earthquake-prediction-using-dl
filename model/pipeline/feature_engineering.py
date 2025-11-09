"""
Feature engineering module.

Adds time features (month, weekofyear) with cyclical encoding,
and optional spatial gridding features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from geopy.distance import geodesic


def add_time_features(df: pd.DataFrame, 
                     datetime_col: str,
                     add_month: bool = True,
                     add_weekofyear: bool = True) -> pd.DataFrame:
    """
    Add time-based features (month, weekofyear).
    
    Args:
        df: Input DataFrame
        datetime_col: Name of the datetime column
        add_month: Whether to add month feature
        add_weekofyear: Whether to add weekofyear feature
        
    Returns:
        DataFrame with time features added
    """
    df = df.copy()
    
    if datetime_col not in df.columns:
        raise ValueError(f"Datetime column '{datetime_col}' not found in DataFrame")
    
    # Ensure datetime column is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df[datetime_col] = pd.to_datetime(df[datetime_col])
    
    if add_month:
        df['month'] = df[datetime_col].dt.month
    
    if add_weekofyear:
        df['weekofyear'] = df[datetime_col].dt.isocalendar().week
    
    return df


def add_cyclical_features(df: pd.DataFrame, 
                         cyclical_cols: List[str]) -> pd.DataFrame:
    """
    Add cyclical (sin/cos) encoding for specified columns.
    
    Args:
        df: Input DataFrame
        cyclical_cols: List of column names to encode cyclically
        
    Returns:
        DataFrame with cyclical features added
    """
    df = df.copy()
    
    for col in cyclical_cols:
        if col not in df.columns:
            continue
        
        # Determine max value based on column name
        if col == 'month':
            max_val = 12
        elif col == 'weekofyear':
            max_val = 52
        else:
            # Default: use max value in column
            max_val = df[col].max()
        
        # Create sin/cos features
        df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / max_val)
        df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / max_val)
    
    return df


def create_spatial_grid(df: pd.DataFrame,
                       lat_col: str = 'latitude',
                       lon_col: str = 'longitude',
                       grid_cell_km: float = 50.0) -> pd.DataFrame:
    """
    Create spatial grid features using approximate grid cells.
    
    Uses simple lat/long binning (~0.5° for ~50km cells).
    For more accuracy, could use Haversine distance.
    
    Args:
        df: Input DataFrame
        lat_col: Latitude column name
        lon_col: Longitude column name
        grid_cell_km: Approximate grid cell size in kilometers
        
    Returns:
        DataFrame with grid_row and grid_col features added
    """
    df = df.copy()
    
    # Approximate: 1 degree latitude ≈ 111 km
    # For ~50km cells, use ~0.45 degrees
    # For longitude, adjust by cos(latitude) for accuracy
    cell_size_deg = grid_cell_km / 111.0
    
    # Create grid indices
    # Use floor division to create grid cells
    df['grid_row'] = ((df[lat_col] - df[lat_col].min()) / cell_size_deg).astype(int)
    
    # For longitude, adjust by average latitude
    avg_lat = df[lat_col].mean()
    lon_scale = np.cos(np.radians(avg_lat))
    df['grid_col'] = ((df[lon_col] - df[lon_col].min()) / (cell_size_deg / lon_scale)).astype(int)
    
    return df


def engineer_features(df: pd.DataFrame,
                     config: Dict[str, Any],
                     datetime_col: Optional[str] = None) -> pd.DataFrame:
    """
    Apply all feature engineering based on config.
    
    Args:
        df: Input DataFrame
        config: Configuration dictionary
        datetime_col: Name of datetime column (if None, inferred from config)
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    
    # Get datetime column name
    # After column mapping in data_loader, the column is renamed to the config key "datetime"
    if datetime_col is None:
        # Check if mapping was applied (column exists as "datetime")
        if 'datetime' in df.columns:
            datetime_col = 'datetime'
        else:
            # Fallback to config value (lowercased)
            datetime_col = config.get('columns', {}).get('datetime', 'timestamp')
            datetime_col = datetime_col.lower()
    
    # Add time features
    time_config = config.get('features', {}).get('time', {})
    if time_config.get('add_month', False) or time_config.get('add_weekofyear', False):
        df = add_time_features(
            df,
            datetime_col,
            add_month=time_config.get('add_month', False),
            add_weekofyear=time_config.get('add_weekofyear', False)
        )
    
    # Add cyclical features
    cyclical_cols = time_config.get('cyclical', [])
    if cyclical_cols:
        df = add_cyclical_features(df, cyclical_cols)
    
    # Add spatial grid features
    spatial_config = config.get('features', {}).get('spatial', {})
    if spatial_config.get('grid_cell_km'):
        lat_col = config.get('columns', {}).get('latitude', 'latitude').lower()
        lon_col = config.get('columns', {}).get('longitude', 'longitude').lower()
        df = create_spatial_grid(
            df,
            lat_col=lat_col,
            lon_col=lon_col,
            grid_cell_km=spatial_config.get('grid_cell_km', 50.0)
        )
    
    return df


def get_feature_columns(df: pd.DataFrame, config: Dict[str, Any]) -> List[str]:
    """
    Get the list of feature columns based on config.
    
    Args:
        df: Input DataFrame
        config: Configuration dictionary
        
    Returns:
        List of feature column names
    """
    features = []
    
    # Base columns from config
    use_columns = config.get('features', {}).get('use_columns', [])
    for col in use_columns:
        col_lower = col.lower()
        if col_lower in df.columns:
            features.append(col_lower)
    
    # Time features
    time_config = config.get('features', {}).get('time', {})
    if time_config.get('add_month', False) and 'month' in df.columns:
        features.append('month')
    if time_config.get('add_weekofyear', False) and 'weekofyear' in df.columns:
        features.append('weekofyear')
    
    # Cyclical features
    cyclical_cols = time_config.get('cyclical', [])
    for col in cyclical_cols:
        if f'{col}_sin' in df.columns:
            features.append(f'{col}_sin')
        if f'{col}_cos' in df.columns:
            features.append(f'{col}_cos')
    
    # Spatial grid features
    if 'grid_row' in df.columns:
        features.append('grid_row')
    if 'grid_col' in df.columns:
        features.append('grid_col')
    
    return features


if __name__ == "__main__":
    # Smoke test
    import os
    import yaml
    from pathlib import Path
    from data_loader import load_data
    
    # Load config
    config_path = Path(__file__).parent.parent / "config" / "data_config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load data
    data_path = config['paths']['merged']
    if not os.path.isabs(data_path):
        data_path = Path(__file__).parent.parent.parent / data_path
    
    df = load_data(str(data_path), config)
    
    # Engineer features
    df = engineer_features(df, config)
    
    # Get feature columns
    feature_cols = get_feature_columns(df, config)
    
    print(f"Feature columns: {feature_cols}")
    print(f"Total features: {len(feature_cols)}")
    print(f"\nSample features:")
    print(df[feature_cols].head())

