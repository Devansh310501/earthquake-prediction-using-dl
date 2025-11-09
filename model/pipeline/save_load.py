"""
Save and load utilities for models, scalers, and metadata.
"""

import json
import joblib
import yaml
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple 


def save_scaler(scaler: Any, filepath: str) -> None:
    """
    Save a scaler to disk.
    
    Args:
        scaler: Scaler object (StandardScaler, MinMaxScaler, etc.)
        filepath: Path to save the scaler
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, filepath)
    print(f"Scaler saved to {filepath}")


def load_scaler(filepath: str) -> Any:
    """
    Load a scaler from disk.
    
    Args:
        filepath: Path to the scaler file
        
    Returns:
        Loaded scaler object
    """
    return joblib.load(filepath)


def save_metadata(metadata: Dict[str, Any], filepath: str) -> None:
    """
    Save metadata to JSON file.
    
    Args:
        metadata: Dictionary containing metadata
        filepath: Path to save the metadata file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Add created_at timestamp if not present
    if 'created_at' not in metadata:
        metadata['created_at'] = datetime.now().isoformat()
    
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to {filepath}")


def load_metadata(filepath: str) -> Dict[str, Any]:
    """
    Load metadata from JSON file.
    
    Args:
        filepath: Path to the metadata file
        
    Returns:
        Dictionary containing metadata
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_model_pipeline(model: Any,
                       scaler: Any,
                       metadata: Dict[str, Any],
                       saved_dir: str,
                       model_name: str = "model") -> None:
    """
    Save model, scaler, and metadata together.
    
    Args:
        model: Model object to save
        scaler: Scaler object to save
        metadata: Metadata dictionary
        saved_dir: Directory to save files
        model_name: Base name for saved files
    """
    saved_dir = Path(saved_dir)
    saved_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = saved_dir / f"{model_name}.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Save scaler
    scaler_path = saved_dir / f"{model_name}_scaler.joblib"
    save_scaler(scaler, str(scaler_path))
    
    # Save metadata
    metadata_path = saved_dir / f"{model_name}_metadata.json"
    save_metadata(metadata, str(metadata_path))


def load_model_pipeline(saved_dir: str,
                       model_name: str = "model") -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load model, scaler, and metadata together.
    
    Args:
        saved_dir: Directory containing saved files
        model_name: Base name for saved files
        
    Returns:
        Tuple of (model, scaler, metadata)
    """
    saved_dir = Path(saved_dir)
    
    # Load model
    model_path = saved_dir / f"{model_name}.joblib"
    model = joblib.load(model_path)
    
    # Load scaler
    scaler_path = saved_dir / f"{model_name}_scaler.joblib"
    scaler = load_scaler(str(scaler_path))
    
    # Load metadata
    metadata_path = saved_dir / f"{model_name}_metadata.json"
    metadata = load_metadata(str(metadata_path))
    
    return model, scaler, metadata


def create_metadata(feature_list: List[str],
                    lookback_steps: int,
                    version: str = "1.0.0",
                    additional_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Create metadata dictionary.
    
    Args:
        feature_list: List of feature names
        lookback_steps: Number of lookback steps
        version: Model version
        additional_info: Additional metadata to include
        
    Returns:
        Metadata dictionary
    """
    metadata = {
        'feature_list': feature_list,
        'lookback_steps': lookback_steps,
        'version': version,
        'created_at': datetime.now().isoformat()
    }
    
    if additional_info:
        metadata.update(additional_info)
    
    return metadata


if __name__ == "__main__":
    # Smoke test
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    
    # Create dummy scaler
    scaler = StandardScaler()
    X_dummy = np.random.randn(100, 5)
    scaler.fit(X_dummy)
    
    # Create metadata
    metadata = create_metadata(
        feature_list=['lat', 'lon', 'depth', 'month', 'weekofyear'],
        lookback_steps=12,
        version="1.0.0",
        additional_info={'test_param': 42}
    )
    
    # Save
    test_dir = Path(__file__).parent.parent / "saved" / "test"
    save_scaler(scaler, str(test_dir / "test_scaler.joblib"))
    save_metadata(metadata, str(test_dir / "test_metadata.json"))
    
    # Load
    loaded_scaler = load_scaler(str(test_dir / "test_scaler.joblib"))
    loaded_metadata = load_metadata(str(test_dir / "test_metadata.json"))
    
    print("Scaler loaded successfully")
    print(f"Metadata: {loaded_metadata}")

