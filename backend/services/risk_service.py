"""
Risk scoring service.
"""

import numpy as np
from typing import Dict, Any, Tuple
import yaml
from pathlib import Path

from backend.core.config import settings
from backend.core.logger import logger


class RiskService:
    """Service for risk scoring."""
    
    def __init__(self):
        """Initialize risk service."""
        self.bin_edges = None
        self.bin_labels = None
        self._load_config()
    
    def _load_config(self):
        """Load risk bins from config."""
        train_config_path = settings.TRAIN_CONFIG_PATH
        
        if not train_config_path.exists():
            logger.warning(f"Train config not found: {train_config_path}")
            # Default bins
            self.bin_edges = np.array([0, 3.0, 4.0, 5.0, 10.0])
            self.bin_labels = ['Low', 'Moderate', 'High', 'Severe']
            return
        
        with open(train_config_path, 'r') as f:
            train_config = yaml.safe_load(f)
        
        risk_config = train_config.get('risk_bins', {})
        self.bin_edges = np.array(risk_config.get('edges', [0, 3.0, 4.0, 5.0, 10.0]))
        self.bin_labels = risk_config.get('labels', ['Low', 'Moderate', 'High', 'Severe'])
    
    def soft_binning(self, magnitude: float, temperature: float = 0.5) -> np.ndarray:
        """
        Soft binning: compute probability distribution over bins.
        
        Args:
            magnitude: Predicted magnitude value
            temperature: Temperature parameter for softmax
            
        Returns:
            Probability distribution over bins
        """
        n_bins = len(self.bin_edges) - 1
        bin_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2
        distances = np.abs(magnitude - bin_centers)
        
        logits = -distances / temperature
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / np.sum(exp_logits)
        
        return probabilities
    
    def get_risk_category(self, magnitude: float) -> Tuple[str, float]:
        """
        Get risk category and confidence for a magnitude.
        
        Args:
            magnitude: Predicted magnitude value
            
        Returns:
            Tuple of (risk_category, confidence)
        """
        # Find which bin the magnitude falls into
        bin_idx = np.digitize(magnitude, self.bin_edges) - 1
        bin_idx = max(0, min(bin_idx, len(self.bin_labels) - 1))
        
        category = self.bin_labels[bin_idx]
        
        # Compute confidence using soft binning
        probabilities = self.soft_binning(magnitude)
        confidence = probabilities[bin_idx]
        
        return category, confidence

