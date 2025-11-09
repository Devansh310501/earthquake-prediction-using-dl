"""
Train XGBoost model for earthquake magnitude prediction.

Flattens lookback sequences into aggregated statistics (mean, std, last).
"""

import numpy as np
import xgboost as xgb
from pathlib import Path
from typing import Dict, Any
import joblib
import yaml


def flatten_sequences(X: np.ndarray) -> np.ndarray:
    """
    Flatten lookback sequences into aggregated statistics.
    
    For each sequence, compute:
    - Mean across time steps for each feature
    - Std across time steps for each feature
    - Last value for each feature
    
    Args:
        X: Input sequences (N, lookback, F)
        
    Returns:
        Flattened features (N, F*3) where F*3 = [mean, std, last] for each feature
    """
    n_samples, lookback, n_features = X.shape
    
    # Compute statistics
    mean_features = np.mean(X, axis=1)  # (N, F)
    std_features = np.std(X, axis=1)     # (N, F)
    last_features = X[:, -1, :]          # (N, F)
    
    # Concatenate
    flattened = np.concatenate([mean_features, std_features, last_features], axis=1)
    
    return flattened


def train_xgboost(X_train: np.ndarray,
                 y_train: np.ndarray,
                 config: Dict[str, Any],
                 saved_dir: str,
                 validation_split: float = 0.1) -> xgb.XGBRegressor:
    """
    Train XGBoost model.
    
    Args:
        X_train: Training sequences (N, lookback, F)
        y_train: Training targets (N,)
        config: Training configuration
        saved_dir: Directory to save model
        validation_split: Fraction of training data to use for validation
        
    Returns:
        Trained XGBoost model
    """
    # Set random seed
    np.random.seed(config.get('seed', 42))
    
    # Flatten sequences
    print("Flattening sequences for XGBoost...")
    X_train_flat = flatten_sequences(X_train)
    
    print(f"Original shape: {X_train.shape}")
    print(f"Flattened shape: {X_train_flat.shape}")
    
    # Split validation from tail of training set
    n_train = len(X_train_flat)
    n_val = int(n_train * validation_split)
    
    X_train_split = X_train_flat[:-n_val]
    y_train_split = y_train[:-n_val]
    X_val = X_train_flat[-n_val:]
    y_val = y_train[-n_val:]
    
    print(f"\nTraining samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Get XGBoost config
    xgb_config = config.get('train_config', {}).get('xgboost', {})
    
    # Check XGBoost version for API compatibility
    import xgboost as xgb_module
    xgb_version = tuple(map(int, xgb_module.__version__.split('.')[:2]))
    
    # Create model with appropriate parameters based on version
    model_params = {
        'n_estimators': xgb_config.get('n_estimators', 400),
        'max_depth': xgb_config.get('max_depth', 6),
        'learning_rate': xgb_config.get('learning_rate', 0.05),
        'subsample': xgb_config.get('subsample', 0.8),
        'colsample_bytree': xgb_config.get('colsample_bytree', 0.8),
        'random_state': config.get('seed', 42),
        'n_jobs': -1,
        'verbosity': 1
    }
    
    # For XGBoost 2.0+, early_stopping_rounds goes in constructor
    if xgb_version >= (2, 0):
        model_params['early_stopping_rounds'] = 20
    
    model = xgb.XGBRegressor(**model_params)
    
    # Train model
    print("\nTraining XGBoost model...")
    if xgb_version >= (2, 0):
        # XGBoost 2.0+ API - early_stopping_rounds already in constructor
        model.fit(
            X_train_split,
            y_train_split,
            eval_set=[(X_val, y_val)],
            verbose=True
        )
    else:
        # XGBoost < 2.0 API - early_stopping_rounds in fit()
        model.fit(
            X_train_split,
            y_train_split,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=20,
            verbose=True
        )
    
    # Save model
    saved_dir = Path(saved_dir)
    saved_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = saved_dir / "xgb_model.pkl"
    joblib.dump(model, model_path)
    print(f"\nSaved XGBoost model to {model_path}")
    
    return model


if __name__ == "__main__":
    # Smoke test
    import sys
    from pathlib import Path
    
    # Add parent directories to path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from model.pipeline.split import prepare_data
    from model.pipeline.feature_engineering import engineer_features, get_feature_columns
    from model.pipeline.data_loader import load_data
    
    # Load configs
    config_path = Path(__file__).parent.parent / "config" / "data_config.yaml"
    with open(config_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    train_config_path = Path(__file__).parent.parent / "config" / "train_config.yaml"
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    config = {**data_config, 'train_config': train_config}
    
    # Load and prepare data
    data_path = data_config['paths']['merged']
    if not Path(data_path).is_absolute():
        data_path = Path(__file__).parent.parent.parent.parent / data_path
    
    print("Loading data...")
    df = load_data(str(data_path), data_config)
    df = engineer_features(df, data_config)
    
    feature_cols = get_feature_columns(df, data_config)
    target_col = data_config['target']['name'].lower()
    datetime_col = data_config['columns']['datetime'].lower()
    
    X_train, y_train, X_test, y_test, scaler = prepare_data(
        df, config, feature_cols, target_col, datetime_col
    )
    
    print(f"\nTraining XGBoost model...")
    saved_dir = data_config['paths']['saved_dir']
    if not Path(saved_dir).is_absolute():
        saved_dir = Path(__file__).parent.parent.parent.parent / saved_dir
    
    model = train_xgboost(X_train, y_train, config, str(saved_dir))
    
    # Evaluate on test set
    X_test_flat = flatten_sequences(X_test)
    y_pred = model.predict(X_test_flat)
    
    from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    
    print(f"\nTest Results:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAPE: {mape:.4f}%")

