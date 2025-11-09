"""
Model pipeline package.

Provides data loading, feature engineering, splitting, and save/load utilities.
"""

from .data_loader import load_data, normalize_column_names, filter_valid_data
from .feature_engineering import (
    engineer_features,
    add_time_features,
    add_cyclical_features,
    create_spatial_grid,
    get_feature_columns
)
from .split import (
    time_based_split,
    build_sequences,
    prepare_data
)
from .save_load import (
    save_scaler,
    load_scaler,
    save_metadata,
    load_metadata,
    save_model_pipeline,
    load_model_pipeline,
    create_metadata
)

__all__ = [
    # Data loading
    'load_data',
    'normalize_column_names',
    'filter_valid_data',
    # Feature engineering
    'engineer_features',
    'add_time_features',
    'add_cyclical_features',
    'create_spatial_grid',
    'get_feature_columns',
    # Splitting
    'time_based_split',
    'build_sequences',
    'prepare_data',
    # Save/load
    'save_scaler',
    'load_scaler',
    'save_metadata',
    'load_metadata',
    'save_model_pipeline',
    'load_model_pipeline',
    'create_metadata',
]

