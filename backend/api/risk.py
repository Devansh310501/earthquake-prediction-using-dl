"""
Risk zones API router.
"""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from backend.services.data_service import DataService
from backend.services.risk_service import RiskService
from backend.services.predictor import predictor
from backend.core.logger import logger

router = APIRouter(prefix="/risk", tags=["risk"])

data_service = DataService()
risk_service = RiskService()


@router.get("/zones")
async def get_risk_zones(
    grid_size: float = Query(0.5, description="Grid cell size in degrees"),
    min_lon: Optional[float] = Query(None, description="Minimum longitude"),
    min_lat: Optional[float] = Query(None, description="Minimum latitude"),
    max_lon: Optional[float] = Query(None, description="Maximum longitude"),
    max_lat: Optional[float] = Query(None, description="Maximum latitude"),
    lookback_weeks: int = Query(12, description="Number of weeks to look back")
):
    """
    Get aggregated grid risk zones.
    
    Computes average predicted magnitude over recent window for each grid cell,
    then maps to risk bins.
    
    Args:
        grid_size: Grid cell size in degrees
        min_lon, min_lat, max_lon, max_lat: Bounding box (optional)
        lookback_weeks: Number of weeks to look back
        
    Returns:
        Grid risk zones with risk labels
    """
    try:
        # Get historical data
        end_date = datetime.now()
        start_date = end_date - timedelta(weeks=lookback_weeks)
        
        # Build bounding box
        bbox = None
        if all([min_lon is not None, min_lat is not None, max_lon is not None, max_lat is not None]):
            bbox = (min_lon, min_lat, max_lon, max_lat)
        
        df = data_service.get_historical_data(
            start_date=start_date,
            end_date=end_date,
            bbox=bbox,
            min_mag=None
        )
        
        if df.empty:
            return {
                "count": 0,
                "zones": []
            }
        
        # Create grid
        if bbox:
            min_lon_val, min_lat_val, max_lon_val, max_lat_val = bbox
        else:
            min_lon_val = df['longitude'].min()
            min_lat_val = df['latitude'].min()
            max_lon_val = df['longitude'].max()
            max_lat_val = df['latitude'].max()
        
        # Create grid cells
        lon_bins = np.arange(min_lon_val, max_lon_val + grid_size, grid_size)
        lat_bins = np.arange(min_lat_val, max_lat_val + grid_size, grid_size)
        
        df['grid_lon'] = pd.cut(df['longitude'], bins=lon_bins, labels=False)
        df['grid_lat'] = pd.cut(df['latitude'], bins=lat_bins, labels=False)
        
        # Get magnitude column
        mag_col = None
        for col in ['mag', 'magnitude', 'mag_value']:
            if col in df.columns:
                mag_col = col
                break
        
        if mag_col is None:
            raise HTTPException(status_code=500, detail="Magnitude column not found")
        
        # Aggregate by grid cell
        grid_agg = df.groupby(['grid_lon', 'grid_lat']).agg({
            mag_col: 'mean',
            'longitude': 'mean',
            'latitude': 'mean',
            'depth': 'mean'
        }).reset_index()
        
        # Map to risk categories
        zones = []
        for _, row in grid_agg.iterrows():
            avg_mag = row[mag_col]
            risk_label, confidence = risk_service.get_risk_category(avg_mag)
            
            zones.append({
                'lon': float(row['longitude']),
                'lat': float(row['latitude']),
                'depth': float(row['depth']),
                'avg_magnitude': float(avg_mag),
                'risk_label': risk_label,
                'confidence': float(confidence),
                'grid_lon': int(row['grid_lon']),
                'grid_lat': int(row['grid_lat'])
            })
        
        return {
            "count": len(zones),
            "zones": zones,
            "grid_size": grid_size,
            "lookback_weeks": lookback_weeks
        }
    
    except Exception as e:
        logger.error(f"Error getting risk zones: {e}")
        raise HTTPException(status_code=500, detail=str(e))

