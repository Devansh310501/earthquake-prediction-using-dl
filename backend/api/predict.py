"""
Prediction API router.
"""

from fastapi import APIRouter, HTTPException
from typing import Optional
from datetime import datetime
from pydantic import BaseModel, Field

from backend.services.predictor import predictor
from backend.services.alerts import alert_service
from backend.core.logger import logger

router = APIRouter(prefix="/predict", tags=["predict"])


class PredictionRequest(BaseModel):
    """Prediction request model."""
    lat: float = Field(..., description="Latitude", ge=-90, le=90)
    lon: float = Field(..., description="Longitude", ge=-180, le=180)
    depth: float = Field(..., description="Depth in km", ge=0, le=700)
    timestamp: Optional[str] = Field(None, description="Timestamp (YYYY-MM-DD or ISO format)")
    enable_alerts: Optional[bool] = Field(False, description="Enable alerts if threshold met (stub)")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    predicted_magnitude: float
    risk_label: str
    confidence: float
    model_name: str
    lookback_used: int
    found_exact_sequence: bool
    alert_sent: Optional[bool] = Field(None, description="Whether alert was sent (if enabled)")


@router.post("", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict earthquake magnitude for a point.
    
    Args:
        request: Prediction request with lat, lon, depth, and optional timestamp
        
    Returns:
        Prediction response with magnitude, risk label, confidence, etc.
    """
    try:
        # Parse timestamp
        when = None
        if request.timestamp:
            try:
                when = datetime.fromisoformat(request.timestamp.replace('Z', '+00:00'))
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid timestamp format: {request.timestamp}"
                )
        
        # Make prediction
        result = predictor.predict_point(
            lat=request.lat,
            lon=request.lon,
            depth=request.depth,
            when=when
        )
        
        # Send alert if enabled and threshold met
        alert_sent = False
        if request.enable_alerts:
            try:
                alert_result = await alert_service.send_alert(
                    magnitude=result['predicted_magnitude'],
                    risk_label=result['risk_label'],
                    location={'lat': request.lat, 'lon': request.lon, 'depth': request.depth},
                    confidence=result['confidence']
                )
                alert_sent = alert_result.get('sent', False)
            except Exception as e:
                logger.warning(f"Alert sending failed: {e}")
        
        result['alert_sent'] = alert_sent if request.enable_alerts else None
        
        return PredictionResponse(**result)
    
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model-metrics")
async def get_model_metrics():
    """
    Get model metrics and metadata.
    
    Returns:
        Model metrics and metadata
    """
    try:
        metrics = predictor.get_model_metrics()
        return metrics
    
    except Exception as e:
        logger.error(f"Error getting model metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

