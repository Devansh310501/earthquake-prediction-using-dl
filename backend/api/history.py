"""
History API router.
"""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional
from datetime import datetime
from pydantic import BaseModel

from backend.services.data_service import DataService
from backend.core.logger import logger

router = APIRouter(prefix="/history", tags=["history"])

data_service = DataService()


@router.get("")
async def get_history(
    start: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    min_mag: Optional[float] = Query(None, description="Minimum magnitude"),
    min_lon: Optional[float] = Query(None, description="Minimum longitude"),
    min_lat: Optional[float] = Query(None, description="Minimum latitude"),
    max_lon: Optional[float] = Query(None, description="Maximum longitude"),
    max_lat: Optional[float] = Query(None, description="Maximum latitude"),
    limit: int = Query(1000, description="Maximum number of records to return")
):
    """
    Get historical earthquake data with filters.
    
    Args:
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
        min_mag: Minimum magnitude
        min_lon, min_lat, max_lon, max_lat: Bounding box
        limit: Maximum number of records
        
    Returns:
        List of historical earthquake records
    """
    try:
        # Parse dates
        start_date = None
        if start:
            try:
                start_date = datetime.fromisoformat(start.replace('Z', '+00:00'))
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid start date format: {start}")
        
        end_date = None
        if end:
            try:
                end_date = datetime.fromisoformat(end.replace('Z', '+00:00'))
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid end date format: {end}")
        
        # Build bounding box
        bbox = None
        if all([min_lon is not None, min_lat is not None, max_lon is not None, max_lat is not None]):
            bbox = (min_lon, min_lat, max_lon, max_lat)
        
        # Get data
        df = data_service.get_historical_data(
            start_date=start_date,
            end_date=end_date,
            bbox=bbox,
            min_mag=min_mag
        )
        
        # Limit results
        if len(df) > limit:
            df = df.head(limit)
        
        # Convert to dict
        records = df.to_dict(orient='records')
        
        return {
            "count": len(records),
            "records": records
        }
    
    except Exception as e:
        logger.error(f"Error getting history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

