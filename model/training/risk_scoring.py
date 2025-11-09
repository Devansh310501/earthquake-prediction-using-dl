"""
Risk scoring module.

Maps predicted magnitude to categorical risk levels using soft binning.
"""

import numpy as np
from typing import Dict, Any, Tuple, List
import yaml
from pathlib import Path


def get_risk_bins(config: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
    """
    Get risk bins from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (bin_edges, bin_labels)
    """
    risk_config = config.get('train_config', {}).get('risk_bins', {})
    
    edges = np.array(risk_config.get('edges', [0, 3.0, 4.0, 5.0, 10.0]))
    labels = risk_config.get('labels', ['Low', 'Moderate', 'High', 'Severe'])
    
    return edges, labels


def soft_binning(magnitude: float,
                bin_edges: np.ndarray,
                temperature: float = 0.5) -> np.ndarray:
    """
    Soft binning: compute probability distribution over bins.
    
    Uses distance to bin edges to compute confidence/probability.
    
    Args:
        magnitude: Predicted magnitude value
        bin_edges: Array of bin edges
        temperature: Temperature parameter for softmax (lower = sharper)
        
    Returns:
        Probability distribution over bins
    """
    n_bins = len(bin_edges) - 1
    
    # Compute distances to bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    distances = np.abs(magnitude - bin_centers)
    
    # Convert distances to probabilities using softmax
    # Closer to center = higher probability
    logits = -distances / temperature
    exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
    probabilities = exp_logits / np.sum(exp_logits)
    
    return probabilities


def map_to_risk_category(magnitude: float,
                        bin_edges: np.ndarray,
                        bin_labels: List[str]) -> Tuple[str, float]:
    """
    Map magnitude to risk category with confidence.
    
    Args:
        magnitude: Predicted magnitude value
        bin_edges: Array of bin edges
        bin_labels: List of bin labels
        
    Returns:
        Tuple of (risk_category, confidence)
    """
    # Find which bin the magnitude falls into
    bin_idx = np.digitize(magnitude, bin_edges) - 1
    
    # Clamp to valid range
    bin_idx = max(0, min(bin_idx, len(bin_labels) - 1))
    
    category = bin_labels[bin_idx]
    
    # Compute confidence using soft binning
    probabilities = soft_binning(magnitude, bin_edges)
    confidence = probabilities[bin_idx]
    
    return category, confidence


def score_risk(predictions: np.ndarray,
              config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score risk for a batch of predictions.
    
    Args:
        predictions: Array of predicted magnitudes
        config: Configuration dictionary
        
    Returns:
        Dictionary with risk categories, confidences, and probabilities
    """
    bin_edges, bin_labels = get_risk_bins(config)
    
    categories = []
    confidences = []
    probabilities_list = []
    
    for mag in predictions:
        category, confidence = map_to_risk_category(mag, bin_edges, bin_labels)
        probs = soft_binning(mag, bin_edges)
        
        categories.append(category)
        confidences.append(float(confidence))
        probabilities_list.append(probs.tolist())
    
    return {
        'categories': categories,
        'confidences': confidences,
        'probabilities': probabilities_list,
        'bin_edges': bin_edges.tolist(),
        'bin_labels': bin_labels
    }


if __name__ == "__main__":
    # Smoke test
    from pathlib import Path
    
    # Load config
    config_path = Path(__file__).parent.parent / "config" / "train_config.yaml"
    with open(config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    config = {'train_config': train_config}
    
    # Test with sample predictions
    test_predictions = np.array([2.5, 3.5, 4.5, 5.5, 6.0])
    
    print("Testing risk scoring...")
    print(f"Predictions: {test_predictions}")
    
    results = score_risk(test_predictions, config)
    
    print("\nRisk Scoring Results:")
    print("="*50)
    for i, (mag, cat, conf) in enumerate(zip(test_predictions, results['categories'], results['confidences'])):
        print(f"Magnitude: {mag:.2f} → Category: {cat} (Confidence: {conf:.3f})")
        print(f"  Probabilities: {dict(zip(results['bin_labels'], results['probabilities'][i]))}")
    print("="*50)

