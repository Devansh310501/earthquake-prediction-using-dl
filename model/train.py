"""
Main training CLI script.

Runs the complete training pipeline:
load → featurize → split → train both → evaluate → save
"""

import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
import joblib

# Ensure project root is in PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# Add parent directory to path (for safety)
sys.path.insert(0, str(Path(__file__).parent.parent))


from model.pipeline.data_loader import load_data
from model.pipeline.feature_engineering import engineer_features, get_feature_columns
from model.pipeline.split import prepare_data
from model.training.train_cnn_lstm import train_cnn_lstm
from model.training.train_xgboost import train_xgboost
from model.training.evaluate import run_evaluation


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(
        description='Train earthquake magnitude prediction models'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to data config YAML file'
    )
    parser.add_argument(
        '--train-config',
        type=str,
        required=True,
        help='Path to training config YAML file'
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip training and only evaluate existing models'
    )
    
    args = parser.parse_args()
    
    # Load configs
    print("="*60)
    print("Loading Configuration Files")
    print("="*60)
    
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    train_config_path = Path(args.train_config)
    if not train_config_path.exists():
        raise FileNotFoundError(f"Training config file not found: {train_config_path}")
    
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    config = {**data_config, 'train_config': train_config}
    
    print(f"Data config: {config_path}")
    print(f"Training config: {train_config_path}")
    
    # Load data
    print("\n" + "="*60)
    print("Loading Data")
    print("="*60)
    
    data_path = data_config['paths']['merged']
    if not Path(data_path).is_absolute():
        data_path = Path(__file__).parent.parent / data_path
    
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = load_data(str(data_path), data_config)
    print(f"Loaded {len(df)} rows")
    
    # Engineer features
    print("\n" + "="*60)
    print("Engineering Features")
    print("="*60)
    
    df = engineer_features(df, data_config)
    feature_cols = get_feature_columns(df, data_config)
    target_col = data_config['target']['name'].lower()
    # After column mapping, datetime column is renamed to "datetime" (the config key)
    datetime_col = 'datetime' if 'datetime' in df.columns else data_config['columns']['datetime'].lower()
    
    print(f"Features: {feature_cols}")
    print(f"Target: {target_col}")
    print(f"Number of features: {len(feature_cols)}")
    
    # Split and prepare data
    print("\n" + "="*60)
    print("Splitting Data and Building Sequences")
    print("="*60)
    
    X_train, y_train, X_test, y_test, scaler = prepare_data(
        df, config, feature_cols, target_col, datetime_col
    )
    
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")
    print(f"Scaler type: {type(scaler).__name__}")
    
    # Get saved directory
    saved_dir = data_config['paths']['saved_dir']
    if not Path(saved_dir).is_absolute():
        saved_dir = Path(__file__).parent.parent / saved_dir
    
    saved_dir = Path(saved_dir)
    saved_dir.mkdir(parents=True, exist_ok=True)
    
    # Save scaler (needed for prediction)
    scaler_path = saved_dir / "cnn_lstm_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    print(f"\n💾 Saved scaler to {scaler_path}")
    
    # Also save as xgb_model_scaler.joblib for compatibility
    scaler_path_xgb = saved_dir / "xgb_model_scaler.joblib"
    joblib.dump(scaler, scaler_path_xgb)
    
    # Train models
    if not args.skip_training:
        # Train CNN-LSTM
        print("\n" + "="*60)
        print("Training CNN-LSTM Model")
        print("="*60)
        
        train_cnn_lstm(
            X_train, y_train, config, str(saved_dir)
        )
        
        # Train XGBoost
        print("\n" + "="*60)
        print("Training XGBoost Model")
        print("="*60)
        
        train_xgboost(
            X_train, y_train, config, str(saved_dir)
        )
    else:
        print("\nSkipping training (using existing models)")
    
    # Evaluate models
    print("\n" + "="*60)
    print("Evaluating Models")
    print("="*60)
    
    serving_model = run_evaluation(
        str(saved_dir),
        X_test,
        y_test,
        feature_cols,
        type(scaler).__name__,
        config['split']['lookback_steps'],
        config
    )
    
    print("\n" + "="*60)
    print("Training Pipeline Complete!")
    print("="*60)
    print(f"Serving model: {serving_model}")
    print(f"Models saved to: {saved_dir}")
    print(f"Plots saved to: {saved_dir / 'plots'}")
    print(f"Metadata saved to: {saved_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()

