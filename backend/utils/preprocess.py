"""
Preprocessing utilities that replicate training preprocessing.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime
import yaml
import joblib
import json

from backend.core.config import settings
from backend.core.logger import logger


class Preprocessor:
    """Preprocessor that replicates training preprocessing."""
    
    def __init__(self, metadata_path: Path, scaler_path: Path, config_path: Path):
        """
        Initialize preprocessor.
        
        Args:
            metadata_path: Path to metadata.json
            scaler_path: Path to scaler file
            config_path: Path to data_config.yaml
        """
        self.metadata_path = metadata_path
        self.scaler_path = scaler_path
        self.config_path = config_path
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # Load scaler
        self.scaler = joblib.load(scaler_path)
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Extract metadata
        self.feature_list = self.metadata.get('feature_list', [])
        self.lookback_steps = self.metadata.get('lookback_steps', 12)
        self.scaler_type = self.metadata.get('scaler_type', 'StandardScaler')
        
        logger.info(f"Loaded preprocessor: {len(self.feature_list)} features, "
                   f"lookback={self.lookback_steps}")
    
    def add_time_features(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        """Add time features (month, weekofyear)."""
        df = df.copy()
        
        if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
            df[datetime_col] = pd.to_datetime(df[datetime_col])
        
        df['month'] = df[datetime_col].dt.month
        df['weekofyear'] = df[datetime_col].dt.isocalendar().week
        
        return df
    
    def add_cyclical_features(self, df: pd.DataFrame, cyclical_cols: List[str]) -> pd.DataFrame:
        """Add cyclical (sin/cos) encoding."""
        df = df.copy()
        
        for col in cyclical_cols:
            if col not in df.columns:
                continue
            
            if col == 'month':
                max_val = 12
            elif col == 'weekofyear':
                max_val = 52
            else:
                max_val = df[col].max()
            
            df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / max_val)
            df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / max_val)
        
        return df
    
    def create_spatial_grid(self, df: pd.DataFrame,
                           lat_col: str = 'latitude',
                           lon_col: str = 'longitude',
                           grid_cell_km: float = 50.0) -> pd.DataFrame:
        """Create spatial grid features."""
        df = df.copy()
        
        cell_size_deg = grid_cell_km / 111.0
        
        df['grid_row'] = ((df[lat_col] - df[lat_col].min()) / cell_size_deg).astype(int)
        
        avg_lat = df[lat_col].mean()
        lon_scale = np.cos(np.radians(avg_lat))
        df['grid_col'] = ((df[lon_col] - df[lon_col].min()) / (cell_size_deg / lon_scale)).astype(int)
        
        return df
    
    def engineer_features(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        """Apply all feature engineering."""
        df = df.copy()
        
        # Add time features
        time_config = self.config.get('features', {}).get('time', {})
        if time_config.get('add_month', False) or time_config.get('add_weekofyear', False):
            df = self.add_time_features(df, datetime_col)
        
        # Add cyclical features
        cyclical_cols = time_config.get('cyclical', [])
        if cyclical_cols:
            df = self.add_cyclical_features(df, cyclical_cols)
        
        # Add spatial grid
        spatial_config = self.config.get('features', {}).get('spatial', {})
        if spatial_config.get('grid_cell_km'):
            lat_col = self.config.get('columns', {}).get('latitude', 'latitude').lower()
            lon_col = self.config.get('columns', {}).get('longitude', 'longitude').lower()
            df = self.create_spatial_grid(
                df,
                lat_col=lat_col,
                lon_col=lon_col,
                grid_cell_km=spatial_config.get('grid_cell_km', 50.0)
            )
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Prepare features for prediction.
        
        Args:
            df: DataFrame with all features
            
        Returns:
            Feature array (N, F)
        """
        # Select feature columns
        feature_df = df[self.feature_list].copy()
        
        # Scale features
        features_scaled = self.scaler.transform(feature_df.values)
        
        return features_scaled
    
    def build_sequence(self, features: np.ndarray) -> np.ndarray:
        """
        Build sequence for prediction.
        
        Args:
            features: Feature array (N, F) or (F,)
            
        Returns:
            Sequence array (1, lookback, F)
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        n_samples, n_features = features.shape
        
        if n_samples < self.lookback_steps:
            # Pad with last value if not enough samples
            padding = np.tile(features[-1:], (self.lookback_steps - n_samples, 1))
            features = np.vstack([padding, features])
        
        # Take last lookback_steps
        sequence = features[-self.lookback_steps:].reshape(1, self.lookback_steps, n_features)
        
        return sequence


def load_preprocessor() -> Preprocessor:
    """Load preprocessor from saved model directory."""
    saved_dir = settings.MODEL_SAVED_DIR
    
    metadata_path = saved_dir / "metadata.json"
    scaler_path = saved_dir / "cnn_lstm_scaler.joblib"
    
    # Try alternative scaler paths
    if not scaler_path.exists():
        scaler_path = saved_dir / "xgb_model_scaler.joblib"
    
    if not scaler_path.exists():
        # Try to find any scaler file
        scaler_files = list(saved_dir.glob("*scaler*.joblib"))
        if scaler_files:
            scaler_path = scaler_files[0]
        else:
            raise FileNotFoundError(f"No scaler found in {saved_dir}")
    
    config_path = settings.DATA_CONFIG_PATH
    
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    return Preprocessor(metadata_path, scaler_path, config_path)

