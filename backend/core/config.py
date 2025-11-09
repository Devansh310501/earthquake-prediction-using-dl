"""
Backend configuration management.
"""

import os
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings."""
    
    # Server settings
    PORT: int = Field(default=8000, env="PORT")
    HOST: str = Field(default="0.0.0.0", env="HOST")
    
    # CORS settings
    ALLOW_ORIGINS: str = Field(
        default="http://localhost:5173,http://localhost:3000",
        env="ALLOW_ORIGINS"
    )
    
    # Model paths
    MODEL_SAVED_DIR: Path = Field(
        default=Path(__file__).parent.parent.parent / "model" / "saved",
        env="MODEL_SAVED_DIR"
    )
    
    DATA_DIR: Path = Field(
        default=Path(__file__).parent.parent.parent / "data",
        env="DATA_DIR"
    )
    
    MERGED_DATA_PATH: Path = Field(
        default=Path(__file__).parent.parent.parent / "data" / "merged.csv",
        env="MERGED_DATA_PATH"
    )
    
    # Model config paths
    DATA_CONFIG_PATH: Path = Field(
        default=Path(__file__).parent.parent.parent / "model" / "config" / "data_config.yaml",
        env="DATA_CONFIG_PATH"
    )
    
    TRAIN_CONFIG_PATH: Path = Field(
        default=Path(__file__).parent.parent.parent / "model" / "config" / "train_config.yaml",
        env="TRAIN_CONFIG_PATH"
    )
    
    # Logging
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    @property
    def allow_origins_list(self) -> List[str]:
        """Parse ALLOW_ORIGINS into a list."""
        return [origin.strip() for origin in self.ALLOW_ORIGINS.split(",")]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Convert string paths to Path objects if needed
        if isinstance(self.MODEL_SAVED_DIR, str):
            self.MODEL_SAVED_DIR = Path(self.MODEL_SAVED_DIR)
        if isinstance(self.DATA_DIR, str):
            self.DATA_DIR = Path(self.DATA_DIR)
        if isinstance(self.MERGED_DATA_PATH, str):
            self.MERGED_DATA_PATH = Path(self.MERGED_DATA_PATH)
        if isinstance(self.DATA_CONFIG_PATH, str):
            self.DATA_CONFIG_PATH = Path(self.DATA_CONFIG_PATH)
        if isinstance(self.TRAIN_CONFIG_PATH, str):
            self.TRAIN_CONFIG_PATH = Path(self.TRAIN_CONFIG_PATH)


# Global settings instance
settings = Settings()

