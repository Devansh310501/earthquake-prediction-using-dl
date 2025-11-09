"""
Historical data service.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from datetime import datetime

from backend.core.config import settings
from backend.core.logger import logger


class DataService:
    """Service for accessing historical earthquake data."""
    
    def __init__(self):
        """Initialize data service."""
        self.data_path = settings.MERGED_DATA_PATH
        self._df = None
        self._load_data()
    
    def _load_data(self):
        """Load historical data."""
        if not self.data_path.exists():
            logger.warning(f"Data file not found: {self.data_path}")
            self._df = pd.DataFrame()
            return
        
        try:
            self._df = pd.read_csv(self.data_path, low_memory=False)
            
            # Normalize column names
            self._df.columns = self._df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
            
            # Parse datetime
            datetime_col = None
            for col in ['timestamp', 'time', 'date', 'datetime']:
                if col in self._df.columns:
                    datetime_col = col
                    break
            
            if datetime_col:
                self._df[datetime_col] = pd.to_datetime(self._df[datetime_col], errors='coerce')
            
            logger.info(f"Loaded {len(self._df)} historical records")
        
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            self._df = pd.DataFrame()
    
    def get_historical_data(self,
                           start_date: Optional[datetime] = None,
                           end_date: Optional[datetime] = None,
                           bbox: Optional[Tuple[float, float, float, float]] = None,
                           min_mag: Optional[float] = None) -> pd.DataFrame:
        """
        Get historical data with filters.
        
        Args:
            start_date: Start date (inclusive)
            end_date: End date (inclusive)
            bbox: Bounding box (min_lon, min_lat, max_lon, max_lat)
            min_mag: Minimum magnitude
            
        Returns:
            Filtered DataFrame
        """
        df = self._df.copy()
        
        if df.empty:
            return df
        
        # Date range filter
        datetime_col = None
        for col in ['timestamp', 'time', 'date', 'datetime']:
            if col in df.columns:
                datetime_col = col
                break
        
        if datetime_col:
            if start_date:
                df = df[df[datetime_col] >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df[datetime_col] <= pd.to_datetime(end_date)]
        
        # Bounding box filter
        if bbox:
            min_lon, min_lat, max_lon, max_lat = bbox
            df = df[
                (df['longitude'] >= min_lon) & (df['longitude'] <= max_lon) &
                (df['latitude'] >= min_lat) & (df['latitude'] <= max_lat)
            ]
        
        # Magnitude filter
        if min_mag is not None:
            mag_col = None
            for col in ['mag', 'magnitude', 'mag_value']:
                if col in df.columns:
                    mag_col = col
                    break
            
            if mag_col:
                df = df[df[mag_col] >= min_mag]
        
        return df.reset_index(drop=True)

