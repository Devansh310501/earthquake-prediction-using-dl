"""
Model training package.

Provides training scripts for CNN-LSTM and XGBoost models,
evaluation utilities, and risk scoring.
"""

from .train_cnn_lstm import train_cnn_lstm, create_cnn_lstm_model
from .train_xgboost import train_xgboost, flatten_sequences
from .evaluate import (
    run_evaluation,
    load_models,
    evaluate_models,
    create_plots,
    select_serving_model,
    save_metadata
)
from .risk_scoring import (
    score_risk,
    map_to_risk_category,
    soft_binning,
    get_risk_bins
)

__all__ = [
    # CNN-LSTM training
    'train_cnn_lstm',
    'create_cnn_lstm_model',
    # XGBoost training
    'train_xgboost',
    'flatten_sequences',
    # Evaluation
    'run_evaluation',
    'load_models',
    'evaluate_models',
    'create_plots',
    'select_serving_model',
    'save_metadata',
    # Risk scoring
    'score_risk',
    'map_to_risk_category',
    'soft_binning',
    'get_risk_bins',
]

