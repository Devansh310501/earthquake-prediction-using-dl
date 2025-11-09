"""
Model prediction service.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import json

from backend.core.config import settings
from backend.core.logger import logger
from backend.utils.preprocess import Preprocessor, load_preprocessor
from backend.services.data_service import DataService


class PredictorService:
    """Service for making predictions."""
    
    def __init__(self):
        """Initialize predictor service."""
        self.model = None
        self.model_name = None
        self.preprocessor = None
        self.metadata = None
        self.data_service = None
        self._loaded = False
    
    def _ensure_loaded(self):
        """Ensure model is loaded (lazy loading)."""
        if not self._loaded:
            self._load_model()
            self._loaded = True
    
    def _load_model(self):
        """Load model, scaler, and metadata on startup."""
        saved_dir = settings.MODEL_SAVED_DIR
        
        # Load metadata
        metadata_path = saved_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # Determine serving model
        serving_model = self.metadata.get('serving_model', 'cnn_lstm')
        self.model_name = serving_model
        
        logger.info(f"Loading serving model: {serving_model}")
        
        # Load model
        if serving_model == 'cnn_lstm':
            model_path = saved_dir / "cnn_lstm.keras"
            if not model_path.exists():
                model_path = saved_dir / "cnn_lstm_best.keras"
            
            if model_path.exists():
                self.model = keras.models.load_model(str(model_path))
                logger.info(f"Loaded CNN-LSTM from {model_path}")
            else:
                raise FileNotFoundError(f"CNN-LSTM model not found in {saved_dir}")
        
        elif serving_model == 'xgboost':
            model_path = saved_dir / "xgb_model.pkl"
            if model_path.exists():
                self.model = joblib.load(model_path)
                logger.info(f"Loaded XGBoost from {model_path}")
            else:
                raise FileNotFoundError(f"XGBoost model not found in {saved_dir}")
        
        else:
            raise ValueError(f"Unknown serving model: {serving_model}")
        
        # Load preprocessor
        self.preprocessor = load_preprocessor()
        
        # Initialize data service
        self.data_service = DataService()
        
        logger.info("Predictor service initialized successfully")
    
    def _flatten_sequences(self, X: np.ndarray) -> np.ndarray:
        """Flatten sequences for XGBoost (mean, std, last)."""
        mean_features = np.mean(X, axis=1)
        std_features = np.std(X, axis=1)
        last_features = X[:, -1, :]
        return np.concatenate([mean_features, std_features, last_features], axis=1)
    
    def _build_sequence_from_data(self, lat: float, lon: float, depth: float,
                                  when: Optional[datetime],
                                  lookback_weeks: int = 12) -> Tuple[np.ndarray, bool]:
        """
        Build sequence using recent window from historical data.
        
        Args:
            lat: Latitude
            lon: Longitude
            depth: Depth
            when: Timestamp (if None, use current time)
            lookback_weeks: Number of weeks to look back
            
        Returns:
            Tuple of (sequence, found_exact)
        """
        if when is None:
            when = datetime.now()
        
        # Calculate date range
        end_date = when
        start_date = end_date - timedelta(weeks=lookback_weeks)
        
        # Get historical data
        df = self.data_service.get_historical_data(
            start_date=start_date,
            end_date=end_date,
            bbox=None,  # No bbox filter for now
            min_mag=None
        )
        
        if df.empty:
            logger.warning("No historical data found, using fallback")
            return self._build_fallback_sequence(lat, lon, depth, when), False
        
        # Try to find exact location match
        location_df = df[
            (np.abs(df['latitude'] - lat) < 0.1) &
            (np.abs(df['longitude'] - lon) < 0.1) &
            (np.abs(df['depth'] - depth) < 5)
        ].copy()
        
        if len(location_df) >= self.preprocessor.lookback_steps:
            # Use exact location data
            location_df = location_df.sort_values('timestamp').tail(self.preprocessor.lookback_steps)
            found_exact = True
        else:
            # Use nearest grid or global rolling window
            # For now, use global rolling window
            df = df.sort_values('timestamp').tail(self.preprocessor.lookback_steps)
            found_exact = False
        
        # Engineer features
        datetime_col = self.preprocessor.config.get('columns', {}).get('datetime', 'timestamp').lower()
        if datetime_col not in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            datetime_col = 'timestamp'
        
        df = self.preprocessor.engineer_features(df, datetime_col)
        
        # Prepare features
        features = self.preprocessor.prepare_features(df)
        
        # Build sequence
        sequence = self.preprocessor.build_sequence(features)
        
        return sequence, found_exact
    
    def _build_fallback_sequence(self, lat: float, lon: float, depth: float,
                                 when: datetime) -> np.ndarray:
        """Build fallback sequence using input location."""
        # Create a DataFrame with the input location
        df = pd.DataFrame({
            'latitude': [lat] * self.preprocessor.lookback_steps,
            'longitude': [lon] * self.preprocessor.lookback_steps,
            'depth': [depth] * self.preprocessor.lookback_steps,
            'timestamp': pd.date_range(
                end=when,
                periods=self.preprocessor.lookback_steps,
                freq='W'
            )
        })
        
        # Engineer features
        datetime_col = 'timestamp'
        df = self.preprocessor.engineer_features(df, datetime_col)
        
        # Prepare features
        features = self.preprocessor.prepare_features(df)
        
        # Build sequence
        sequence = self.preprocessor.build_sequence(features)
        
        return sequence
    
    def predict_point(self, lat: float, lon: float, depth: float,
                     when: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Predict earthquake magnitude for a point.
        
        Args:
            lat: Latitude
            lon: Longitude
            depth: Depth (km)
            when: Timestamp (optional)
            
        Returns:
            Dictionary with prediction results
        """
        self._ensure_loaded()
        # Build sequence
        sequence, found_exact = self._build_sequence_from_data(lat, lon, depth, when)
        
        # Make prediction
        if self.model_name == 'cnn_lstm':
            pred = self.model.predict(sequence, verbose=0)[0][0]
        else:  # xgboost
            flat_seq = self._flatten_sequences(sequence)
            pred = self.model.predict(flat_seq)[0]
        
        # Get risk label and confidence
        from backend.services.risk_service import RiskService
        risk_service = RiskService()
        risk_label, confidence = risk_service.get_risk_category(float(pred))
        
        return {
            'predicted_magnitude': float(pred),
            'risk_label': risk_label,
            'confidence': float(confidence),
            'model_name': self.model_name,
            'lookback_used': self.preprocessor.lookback_steps,
            'found_exact_sequence': found_exact
        }
    
    def get_model_metrics(self) -> Dict[str, Any]:
        """Get model metrics from metadata."""
        self._ensure_loaded()
        if self.metadata is None:
            return {}
        
        return {
            'serving_model': self.metadata.get('serving_model'),
            'metrics': self.metadata.get('metrics', {}),
            'feature_list': self.metadata.get('feature_list', []),
            'scaler_type': self.metadata.get('scaler_type'),
            'lookback_steps': self.metadata.get('lookback_steps'),
            'version': self.metadata.get('version'),
            'created_at': self.metadata.get('created_at')
        }


# Global predictor instance (lazy-loaded)
predictor = PredictorService()

