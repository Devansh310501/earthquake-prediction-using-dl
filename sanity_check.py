#!/usr/bin/env python3
"""
Sanity check script for the earthquake prediction project.

Verifies:
- Config paths exist
- Data file exists and has required columns
- Pipeline imports work
- Can run a tiny training on sample data
"""

import sys
import os
from pathlib import Path
import pandas as pd
import yaml
import numpy as np

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# ANSI color codes for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'
BOLD = '\033[1m'


def print_banner(message, color=GREEN):
    """Print a colored banner."""
    width = 60
    print(f"\n{color}{'=' * width}{RESET}")
    print(f"{color}{BOLD}{message.center(width)}{RESET}")
    print(f"{color}{'=' * width}{RESET}\n")


def print_error(message):
    """Print an error message."""
    print(f"{RED}❌ ERROR: {message}{RESET}")


def print_success(message):
    """Print a success message."""
    print(f"{GREEN}✅ {message}{RESET}")


def print_warning(message):
    """Print a warning message."""
    print(f"{YELLOW}⚠️  {message}{RESET}")


def check_config_paths():
    """Check if config paths exist."""
    print("\n📋 Checking config paths...")
    
    config_dir = project_root / "model" / "config"
    data_config_path = config_dir / "data_config.yaml"
    train_config_path = config_dir / "train_config.yaml"
    
    errors = []
    
    if not config_dir.exists():
        errors.append(f"Config directory not found: {config_dir}")
    else:
        print_success(f"Config directory exists: {config_dir}")
    
    if not data_config_path.exists():
        errors.append(f"Data config not found: {data_config_path}")
    else:
        print_success(f"Data config exists: {data_config_path}")
    
    if not train_config_path.exists():
        errors.append(f"Train config not found: {train_config_path}")
    else:
        print_success(f"Train config exists: {train_config_path}")
    
    if errors:
        for error in errors:
            print_error(error)
        return False
    
    return True


def check_data_file():
    """Check if data file exists and has required columns."""
    print("\n📊 Checking data file...")
    
    data_config_path = project_root / "model" / "config" / "data_config.yaml"
    
    if not data_config_path.exists():
        print_error("Cannot check data file: config not found")
        return False
    
    # Load config to get data path
    with open(data_config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config.get('paths', {}).get('merged', 'data/merged.csv')
    
    if not Path(data_path).is_absolute():
        data_path = project_root / data_path
    
    data_path = Path(data_path)
    
    if not data_path.exists():
        print_error(f"Data file not found: {data_path}")
        return False
    
    print_success(f"Data file exists: {data_path}")
    
    # Check required columns
    try:
        df = pd.read_csv(data_path, nrows=100)
        print_success(f"Data file is readable (checked {len(df)} rows)")
        
        # Get required columns from config
        required_cols = []
        if 'columns' in config:
            required_cols = [
                config['columns'].get('latitude', 'latitude'),
                config['columns'].get('longitude', 'longitude'),
                config['columns'].get('depth', 'depth'),
                config['columns'].get('magnitude', 'mag'),
            ]
        
        # Normalize column names (lowercase, replace spaces)
        df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
        required_cols_lower = [col.lower() for col in required_cols]
        
        missing_cols = [col for col in required_cols_lower if col not in df.columns]
        
        if missing_cols:
            print_error(f"Missing required columns: {missing_cols}")
            print_warning(f"Available columns: {list(df.columns)}")
            return False
        
        print_success(f"All required columns present: {required_cols_lower}")
        
        # Check for non-null values
        for col in required_cols_lower:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                print_warning(f"Column '{col}' has {null_count} null values")
        
        return True
        
    except Exception as e:
        print_error(f"Error reading data file: {e}")
        return False


def check_pipeline_imports():
    """Check if pipeline modules can be imported."""
    print("\n🔧 Checking pipeline imports...")
    
    try:
        from model.pipeline.data_loader import load_data
        print_success("✓ data_loader imported")
        
        from model.pipeline.feature_engineering import engineer_features, get_feature_columns
        print_success("✓ feature_engineering imported")
        
        from model.pipeline.split import prepare_data
        print_success("✓ split imported")
        
        from model.pipeline.save_load import save_scaler, load_scaler
        print_success("✓ save_load imported")
        
        return True
        
    except ImportError as e:
        print_error(f"Import error: {e}")
        return False
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        return False


def run_tiny_training():
    """Run a tiny training on sample data to validate shapes."""
    print("\n🚀 Running tiny training validation...")
    
    try:
        # Load configs
        data_config_path = project_root / "model" / "config" / "data_config.yaml"
        train_config_path = project_root / "model" / "config" / "train_config.yaml"
        
        with open(data_config_path, 'r') as f:
            data_config = yaml.safe_load(f)
        
        with open(train_config_path, 'r') as f:
            train_config = yaml.safe_load(f)
        
        config = {**data_config, 'train_config': train_config}
        
        # Load data
        from model.pipeline.data_loader import load_data
        from model.pipeline.feature_engineering import engineer_features, get_feature_columns
        from model.pipeline.split import prepare_data
        
        data_path = data_config['paths']['merged']
        if not Path(data_path).is_absolute():
            data_path = project_root / data_path
        
        print(f"Loading data from: {data_path}")
        df = load_data(str(data_path), data_config)
        
        # Sample 1000 rows for quick validation
        if len(df) > 1000:
            df = df.sample(n=1000, random_state=42).reset_index(drop=True)
            print_success(f"Sampled {len(df)} rows for validation")
        else:
            print_success(f"Using all {len(df)} rows")
        
        # Engineer features
        df = engineer_features(df, data_config)
        feature_cols = get_feature_columns(df, data_config)
        target_col = data_config['target']['name'].lower()
        datetime_col = data_config['columns']['datetime'].lower()
        
        print_success(f"Features: {len(feature_cols)}")
        print_success(f"Target: {target_col}")
        
        # Prepare data
        X_train, y_train, X_test, y_test, scaler = prepare_data(
            df, config, feature_cols, target_col, datetime_col
        )
        
        # Validate shapes
        print("\n📐 Validating shapes...")
        print(f"  X_train shape: {X_train.shape}")
        print(f"  y_train shape: {y_train.shape}")
        print(f"  X_test shape: {X_test.shape}")
        print(f"  y_test shape: {y_test.shape}")
        
        # Check expected shapes
        lookback_steps = config['split'].get('lookback_steps', 12)
        n_features = len(feature_cols)
        
        expected_train_shape = (X_train.shape[0], lookback_steps, n_features)
        expected_test_shape = (X_test.shape[0], lookback_steps, n_features)
        
        if X_train.shape[1:] != (lookback_steps, n_features):
            print_error(f"X_train shape mismatch. Expected: {expected_train_shape}, Got: {X_train.shape}")
            return False
        
        if X_test.shape[1:] != (lookback_steps, n_features):
            print_error(f"X_test shape mismatch. Expected: {expected_test_shape}, Got: {X_test.shape}")
            return False
        
        print_success("All shapes are correct!")
        print_success(f"Scaler type: {type(scaler).__name__}")
        
        return True
        
    except Exception as e:
        print_error(f"Error during tiny training: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all sanity checks."""
    print_banner("SANITY CHECK - Earthquake Predictor", GREEN)
    
    checks = [
        ("Config Paths", check_config_paths),
        ("Data File", check_data_file),
        ("Pipeline Imports", check_pipeline_imports),
        ("Tiny Training", run_tiny_training),
    ]
    
    results = []
    
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print_error(f"Unexpected error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        color = GREEN if result else RED
        print(f"{color}{status}{RESET} - {name}")
        if not result:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print_banner("ALL CHECKS PASSED ✓", GREEN)
        print(f"{GREEN}The project is ready to use!{RESET}\n")
        return 0
    else:
        print_banner("SOME CHECKS FAILED ✗", RED)
        print(f"{RED}Please fix the errors above before proceeding.{RESET}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())

