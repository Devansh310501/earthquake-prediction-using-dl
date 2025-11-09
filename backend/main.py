"""
Main FastAPI application.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.core.config import settings
from backend.core.logger import logger
from backend.api import history, predict, risk, live

# Create FastAPI app
app = FastAPI(
    title="Earthquake Prediction API",
    description="API for earthquake magnitude prediction using ML/DL models",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allow_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(history.router)
app.include_router(predict.router)
app.include_router(risk.router)
app.include_router(live.router)


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status
    """
    return {
        "status": "healthy",
        "service": "earthquake-predictor",
        "version": "1.0.0"
    }


@app.get("/")
async def root():
    """
    Root endpoint.
    
    Returns:
        API information
    """
    return {
        "message": "Earthquake Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.on_event("startup")
async def startup_event():
    """Startup event handler."""
    logger.info("Starting Earthquake Prediction API...")
    logger.info(f"Model directory: {settings.MODEL_SAVED_DIR}")
    logger.info(f"Data directory: {settings.DATA_DIR}")
    logger.info("API started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event handler."""
    logger.info("Shutting down Earthquake Prediction API...")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level=settings.LOG_LEVEL.lower()
    )

