"""
Evaluate trained models and produce visualizations.

Loads both CNN-LSTM and XGBoost models, evaluates on test set,
produces charts, and selects the best serving model.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)
import json
import hashlib
import yaml
from datetime import datetime


def load_models(saved_dir: str) -> Tuple[keras.Model, xgb.XGBRegressor]:
    """
    Load both trained models.
    
    Args:
        saved_dir: Directory containing saved models
        
    Returns:
        Tuple of (cnn_lstm_model, xgb_model)
    """
    saved_dir = Path(saved_dir)
    
    # Load CNN-LSTM
    cnn_lstm_path = saved_dir / "cnn_lstm.keras"
    if not cnn_lstm_path.exists():
        cnn_lstm_path = saved_dir / "cnn_lstm_best.keras"
    
    if cnn_lstm_path.exists():
        cnn_lstm_model = keras.models.load_model(str(cnn_lstm_path))
        print(f"Loaded CNN-LSTM from {cnn_lstm_path}")
    else:
        raise FileNotFoundError(f"CNN-LSTM model not found in {saved_dir}")
    
    # Load XGBoost
    xgb_path = saved_dir / "xgb_model.pkl"
    if xgb_path.exists():
        xgb_model = joblib.load(xgb_path)
        print(f"Loaded XGBoost from {xgb_path}")
    else:
        raise FileNotFoundError(f"XGBoost model not found in {saved_dir}")
    
    return cnn_lstm_model, xgb_model


def evaluate_models(cnn_lstm_model: keras.Model,
                   xgb_model: xgb.XGBRegressor,
                   X_test: np.ndarray,
                   y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
    """
    Evaluate both models on test set.
    
    Args:
        cnn_lstm_model: Trained CNN-LSTM model
        xgb_model: Trained XGBoost model
        X_test: Test sequences (N, lookback, F)
        y_test: Test targets (N,)
        
    Returns:
        Dictionary with metrics for both models
    """
    # CNN-LSTM predictions
    y_pred_cnn_lstm = cnn_lstm_model.predict(X_test, verbose=0).flatten()
    
    # XGBoost predictions (flatten sequences)
    from .train_xgboost import flatten_sequences
    X_test_flat = flatten_sequences(X_test)
    y_pred_xgb = xgb_model.predict(X_test_flat)
    
    # Calculate metrics
    metrics = {}
    
    # CNN-LSTM metrics
    metrics['cnn_lstm'] = {
        'mae': mean_absolute_error(y_test, y_pred_cnn_lstm),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred_cnn_lstm)),
        'mape': mean_absolute_percentage_error(y_test, y_pred_cnn_lstm) * 100
    }
    
    # XGBoost metrics
    metrics['xgboost'] = {
        'mae': mean_absolute_error(y_test, y_pred_xgb),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred_xgb)),
        'mape': mean_absolute_percentage_error(y_test, y_pred_xgb) * 100
    }
    
    return metrics, y_pred_cnn_lstm, y_pred_xgb


def create_plots(y_test: np.ndarray,
                y_pred_cnn_lstm: np.ndarray,
                y_pred_xgb: np.ndarray,
                saved_dir: str) -> None:
    """
    Create evaluation plots.
    
    Args:
        y_test: True values
        y_pred_cnn_lstm: CNN-LSTM predictions
        y_pred_xgb: XGBoost predictions
        saved_dir: Directory to save plots
    """
    saved_dir = Path(saved_dir)
    plots_dir = saved_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    
    # 1. True vs Predicted line plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # CNN-LSTM
    axes[0].plot(y_test[:100], label='True', alpha=0.7, linewidth=2)
    axes[0].plot(y_pred_cnn_lstm[:100], label='Predicted (CNN-LSTM)', alpha=0.7, linewidth=2)
    axes[0].set_xlabel('Sample Index')
    axes[0].set_ylabel('Magnitude')
    axes[0].set_title('CNN-LSTM: True vs Predicted (First 100 samples)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # XGBoost
    axes[1].plot(y_test[:100], label='True', alpha=0.7, linewidth=2)
    axes[1].plot(y_pred_xgb[:100], label='Predicted (XGBoost)', alpha=0.7, linewidth=2)
    axes[1].set_xlabel('Sample Index')
    axes[1].set_ylabel('Magnitude')
    axes[1].set_title('XGBoost: True vs Predicted (First 100 samples)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "true_vs_predicted.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved true vs predicted plot to {plots_dir / 'true_vs_predicted.png'}")
    
    # 2. Error histograms
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    errors_cnn_lstm = y_test - y_pred_cnn_lstm
    errors_xgb = y_test - y_pred_xgb
    
    axes[0].hist(errors_cnn_lstm, bins=30, alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Prediction Error')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('CNN-LSTM: Error Distribution')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(errors_xgb, bins=30, alpha=0.7, edgecolor='black', color='orange')
    axes[1].set_xlabel('Prediction Error')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('XGBoost: Error Distribution')
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "error_histogram.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved error histogram to {plots_dir / 'error_histogram.png'}")
    
    # 3. Calibration plot (scatter: predicted vs true)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # CNN-LSTM
    axes[0].scatter(y_test, y_pred_cnn_lstm, alpha=0.5, s=20)
    min_val = min(y_test.min(), y_pred_cnn_lstm.min())
    max_val = max(y_test.max(), y_pred_cnn_lstm.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    axes[0].set_xlabel('True Magnitude')
    axes[0].set_ylabel('Predicted Magnitude')
    axes[0].set_title('CNN-LSTM: Calibration Plot')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # XGBoost
    axes[1].scatter(y_test, y_pred_xgb, alpha=0.5, s=20, color='orange')
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    axes[1].set_xlabel('True Magnitude')
    axes[1].set_ylabel('Predicted Magnitude')
    axes[1].set_title('XGBoost: Calibration Plot')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "calibration.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved calibration plot to {plots_dir / 'calibration.png'}")


def select_serving_model(metrics: Dict[str, Dict[str, float]],
                         threshold: float = 0.05) -> str:
    """
    Select the best serving model based on MAE.
    
    Prefers CNN-LSTM if within threshold (default 5%) of XGBoost MAE.
    
    Args:
        metrics: Dictionary with metrics for both models
        threshold: Relative threshold (0.05 = 5%)
        
    Returns:
        Name of selected model ('cnn_lstm' or 'xgboost')
    """
    mae_cnn_lstm = metrics['cnn_lstm']['mae']
    mae_xgb = metrics['xgboost']['mae']
    
    # Find best MAE
    best_mae = min(mae_cnn_lstm, mae_xgb)
    
    # Check if CNN-LSTM is within threshold of best
    if mae_cnn_lstm <= best_mae * (1 + threshold):
        return 'cnn_lstm'
    else:
        return 'xgboost'


def save_metadata(serving_model: str,
                 metrics: Dict[str, Dict[str, float]],
                 feature_list: list,
                 scaler_type: str,
                 lookback_steps: int,
                 saved_dir: str,
                 config: Dict[str, Any]) -> None:
    """
    Save metadata JSON with model information.
    
    Args:
        serving_model: Name of selected serving model
        metrics: Evaluation metrics
        feature_list: List of feature names
        scaler_type: Type of scaler used
        lookback_steps: Number of lookback steps
        saved_dir: Directory to save metadata
        config: Configuration dictionary
    """
    saved_dir = Path(saved_dir)
    saved_dir.mkdir(parents=True, exist_ok=True)
    
    # Create version hash from config
    config_str = json.dumps(config, sort_keys=True)
    version_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    metadata = {
        'serving_model': serving_model,
        'metrics': metrics,
        'feature_list': feature_list,
        'scaler_type': scaler_type,
        'lookback_steps': lookback_steps,
        'version': version_hash,
        'created_at': datetime.now().isoformat()
    }
    
    metadata_path = saved_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSaved metadata to {metadata_path}")
    print(f"Serving model: {serving_model}")
    print(f"Version: {version_hash}")


def run_evaluation(saved_dir: str,
            X_test: np.ndarray,
            y_test: np.ndarray,
            feature_list: list,
            scaler_type: str,
            lookback_steps: int,
            config: Dict[str, Any]) -> str:
    """
    Main evaluation function.
    
    Args:
        saved_dir: Directory containing saved models
        X_test: Test sequences
        y_test: Test targets
        feature_list: List of feature names
        scaler_type: Type of scaler used
        lookback_steps: Number of lookback steps
        config: Configuration dictionary
        
    Returns:
        Name of selected serving model
    """
    print("Loading models...")
    cnn_lstm_model, xgb_model = load_models(saved_dir)
    
    print("\nEvaluating models on test set...")
    metrics, y_pred_cnn_lstm, y_pred_xgb = evaluate_models(
        cnn_lstm_model, xgb_model, X_test, y_test
    )
    
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    print("\nCNN-LSTM:")
    print(f"  MAE:  {metrics['cnn_lstm']['mae']:.4f}")
    print(f"  RMSE: {metrics['cnn_lstm']['rmse']:.4f}")
    print(f"  MAPE: {metrics['cnn_lstm']['mape']:.4f}%")
    
    print("\nXGBoost:")
    print(f"  MAE:  {metrics['xgboost']['mae']:.4f}")
    print(f"  RMSE: {metrics['xgboost']['rmse']:.4f}")
    print(f"  MAPE: {metrics['xgboost']['mape']:.4f}%")
    print("="*50)
    
    print("\nCreating plots...")
    create_plots(y_test, y_pred_cnn_lstm, y_pred_xgb, saved_dir)
    
    print("\nSelecting serving model...")
    serving_model = select_serving_model(metrics)
    
    print(f"\nSelected serving model: {serving_model}")
    
    print("\nSaving metadata...")
    save_metadata(
        serving_model, metrics, feature_list, scaler_type,
        lookback_steps, saved_dir, config
    )
    
    return serving_model


if __name__ == "__main__":
    # Smoke test
    import sys
    from pathlib import Path
    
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
    
    df = load_data(str(data_path), data_config)
    df = engineer_features(df, data_config)
    
    feature_cols = get_feature_columns(df, data_config)
    target_col = data_config['target']['name'].lower()
    datetime_col = data_config['columns']['datetime'].lower()
    
    X_train, y_train, X_test, y_test, scaler = prepare_data(
        df, config, feature_cols, target_col, datetime_col
    )
    
    saved_dir = data_config['paths']['saved_dir']
    if not Path(saved_dir).is_absolute():
        saved_dir = Path(__file__).parent.parent.parent.parent / saved_dir
    
    serving_model = run_evaluation(
        str(saved_dir), X_test, y_test, feature_cols,
        type(scaler).__name__, config['split']['lookback_steps'], config
    )

