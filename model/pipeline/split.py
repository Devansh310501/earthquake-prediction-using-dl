"""
Data splitting and sequence building module.

Performs time-based train/test split and builds supervised sequences
for time series prediction.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import yaml
from pathlib import Path


def time_based_split(df: pd.DataFrame,
                    datetime_col: str,
                    train_end: str,
                    test_start: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data based on time boundaries.
    
    Args:
        df: Input DataFrame
        datetime_col: Name of datetime column
        train_end: End date for training set (inclusive)
        test_start: Start date for test set (inclusive)
        
    Returns:
        Tuple of (train_df, test_df)
    """
    # Ensure datetime column is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df[datetime_col] = pd.to_datetime(df[datetime_col])
    
    train_end_dt = pd.to_datetime(train_end)
    test_start_dt = pd.to_datetime(test_start)
    
    train_df = df[df[datetime_col] <= train_end_dt].copy()
    test_df = df[df[datetime_col] >= test_start_dt].copy()
    
    return train_df, test_df


def build_sequences(X: np.ndarray,
                   y: np.ndarray,
                   lookback_steps: int,
                   forecast_horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build supervised sequences from time series data.
    
    Args:
        X: Feature array (N, F) where N is number of samples, F is number of features
        y: Target array (N,)
        lookback_steps: Number of time steps to look back
        forecast_horizon: Number of steps ahead to forecast (default: 1)
        
    Returns:
        Tuple of (X_sequences, y_sequences)
        X_sequences: (N', lookback_steps, F) where N' = N - lookback_steps - forecast_horizon + 1
        y_sequences: (N',) target values
    """
    n_samples, n_features = X.shape
    
    if n_samples < lookback_steps + forecast_horizon:
        raise ValueError(
            f"Not enough samples ({n_samples}) for lookback_steps ({lookback_steps}) "
            f"and forecast_horizon ({forecast_horizon})"
        )
    
    X_sequences = []
    y_sequences = []
    
    for i in range(n_samples - lookback_steps - forecast_horizon + 1):
        # Input sequence: lookback_steps consecutive samples
        X_seq = X[i:i + lookback_steps]
        # Target: value at lookback_steps + forecast_horizon - 1 steps ahead
        y_target = y[i + lookback_steps + forecast_horizon - 1]
        
        X_sequences.append(X_seq)
        y_sequences.append(y_target)
    
    return np.array(X_sequences), np.array(y_sequences)


def prepare_data(df: pd.DataFrame,
                config: Dict[str, Any],
                feature_cols: List[str],
                target_col: str,
                datetime_col: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    Prepare data for training: split, scale, and build sequences.
    
    Args:
        df: Input DataFrame with features and target
        config: Configuration dictionary
        feature_cols: List of feature column names
        target_col: Name of target column
        datetime_col: Name of datetime column
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test, scaler)
    """
    # Time-based split
    split_config = config.get('split', {})
    train_end = split_config.get('train_end', '2020-12-31')
    test_start = split_config.get('test_start', '2021-01-01')
    
    train_df, test_df = time_based_split(df, datetime_col, train_end, test_start)
    
    # Extract features and target
    X_train_raw = train_df[feature_cols].values
    y_train_raw = train_df[target_col].values
    
    X_test_raw = test_df[feature_cols].values
    y_test_raw = test_df[target_col].values
    
    # Scale features
    train_config = config.get('train_config', {})
    scaler_type = train_config.get('scaler', 'StandardScaler')
    
    if scaler_type == 'StandardScaler':
        scaler = StandardScaler()
    elif scaler_type == 'MinMaxScaler':
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    
    # Fit scaler on training data only
    X_train_scaled = scaler.fit_transform(X_train_raw)
    # Apply same scaler to test data
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Build sequences
    lookback_steps = split_config.get('lookback_steps', 12)
    forecast_horizon = split_config.get('forecast_horizon', 1)
    
    X_train, y_train = build_sequences(X_train_scaled, y_train_raw, lookback_steps, forecast_horizon)
    X_test, y_test = build_sequences(X_test_scaled, y_test_raw, lookback_steps, forecast_horizon)
    
    return X_train, y_train, X_test, y_test, scaler


if __name__ == "__main__":
    # Smoke test
    import os
    import sys
    
    # Add parent directory to path for imports
    sys.path.insert(0, str(Path(__file__).parent))
    
    from data_loader import load_data
    from feature_engineering import engineer_features, get_feature_columns
    
    # Load configs
    config_path = Path(__file__).parent.parent / "config" / "data_config.yaml"
    with open(config_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    train_config_path = Path(__file__).parent.parent / "config" / "train_config.yaml"
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    # Combine configs
    config = {**data_config, 'train_config': train_config}
    
    # Load and prepare data
    data_path = data_config['paths']['merged']
    if not os.path.isabs(data_path):
        data_path = Path(__file__).parent.parent.parent / data_path
    
    print("Loading data...")
    df = load_data(str(data_path), data_config)
    print(f"Loaded {len(df)} rows")
    
    print("Engineering features...")
    df = engineer_features(df, data_config)
    
    feature_cols = get_feature_columns(df, data_config)
    target_col = data_config['target']['name'].lower()
    datetime_col = data_config['columns']['datetime'].lower()
    
    print(f"Features: {feature_cols}")
    print(f"Target: {target_col}")
    
    print("Splitting and building sequences...")
    X_train, y_train, X_test, y_test, scaler = prepare_data(
        df, config, feature_cols, target_col, datetime_col
    )
    
    print("\n" + "="*50)
    print("Data Shapes:")
    print("="*50)
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_test: {y_test.shape}")
    print(f"Scaler type: {type(scaler).__name__}")
    print("="*50)
    
    print("\nSample statistics:")
    print(f"y_train - min: {y_train.min():.2f}, max: {y_train.max():.2f}, mean: {y_train.mean():.2f}")
    print(f"y_test - min: {y_test.min():.2f}, max: {y_test.max():.2f}, mean: {y_test.mean():.2f}")

