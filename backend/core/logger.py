"""
Uvicorn-style logging configuration.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from backend.core.config import settings


def setup_logger(name: str = "earthquake-predictor", level: Optional[str] = None) -> logging.Logger:
    """
    Setup uvicorn-style logger.
    
    Args:
        name: Logger name
        level: Log level (defaults to settings.LOG_LEVEL)
        
    Returns:
        Configured logger
    """
    if level is None:
        level = settings.LOG_LEVEL
    
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    log_dir = Path(__file__).parent.parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    
    file_handler = logging.FileHandler(log_dir / "app.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


# Create default logger
logger = setup_logger()

