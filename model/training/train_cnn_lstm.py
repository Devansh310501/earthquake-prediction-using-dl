"""
Train CNN-LSTM model for earthquake magnitude prediction.

Architecture: 1D Conv → MaxPool → LSTM → Dense head
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.metrics import RootMeanSquaredError, MeanAbsolutePercentageError
from pathlib import Path
from typing import Dict, Any, Tuple
import yaml


def create_cnn_lstm_model(input_shape: Tuple[int, int],
                         config: Dict[str, Any]) -> keras.Model:
    """
    Build CNN-LSTM model architecture.
    
    Args:
        input_shape: (lookback_steps, n_features)
        config: Training configuration dictionary
        
    Returns:
        Compiled Keras model
    """
    cnn_lstm_config = config.get('cnn_lstm', {})
    
    conv_filters = cnn_lstm_config.get('conv_filters', 32)
    conv_kernel = cnn_lstm_config.get('conv_kernel', 3)
    lstm_units = cnn_lstm_config.get('lstm_units', 64)
    dropout = cnn_lstm_config.get('dropout', 0.2)
    dense_units = cnn_lstm_config.get('dense_units', 64)
    learning_rate = cnn_lstm_config.get('learning_rate', 1e-3)
    
    # Input layer
    inputs = layers.Input(shape=input_shape)
    
    # 1D Convolutional layer
    x = layers.Conv1D(
        filters=conv_filters,
        kernel_size=conv_kernel,
        activation='relu',
        padding='same'
    )(inputs)
    
    # MaxPooling
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    # LSTM layer
    x = layers.LSTM(units=lstm_units, return_sequences=False)(x)
    
    # Dropout
    x = layers.Dropout(dropout)(x)
    
    # Dense head
    x = layers.Dense(dense_units, activation='relu')(x)
    x = layers.Dropout(dropout)(x)
    
    # Output layer
    outputs = layers.Dense(1, activation='linear')(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs)
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    # Custom MAPE metric
    def mape_metric(y_true, y_pred):
        """Mean Absolute Percentage Error metric."""
        epsilon = tf.keras.backend.epsilon()
        return tf.reduce_mean(tf.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    
    model.compile(
        optimizer=optimizer,
        loss='mae',
        metrics=[
            'mae',
            RootMeanSquaredError(name='rmse'),
            MeanAbsolutePercentageError(name='mape')
        ]
    )
    
    return model


def train_cnn_lstm(X_train: np.ndarray,
                  y_train: np.ndarray,
                  config: Dict[str, Any],
                  saved_dir: str,
                  validation_split: float = 0.1) -> keras.Model:
    """
    Train CNN-LSTM model.
    
    Args:
        X_train: Training sequences (N, lookback, F)
        y_train: Training targets (N,)
        config: Training configuration
        saved_dir: Directory to save model
        validation_split: Fraction of training data to use for validation
        
    Returns:
        Trained model
    """
    # Set random seeds for reproducibility
    np.random.seed(config.get('seed', 42))
    tf.random.set_seed(config.get('seed', 42))
    
    cnn_lstm_config = config.get('cnn_lstm', {})
    batch_size = cnn_lstm_config.get('batch_size', 64)
    epochs = cnn_lstm_config.get('epochs', 30)
    
    # Create model
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = create_cnn_lstm_model(input_shape, config)
    
    print("CNN-LSTM Model Architecture:")
    model.summary()
    
    # Prepare saved directory
    saved_dir = Path(saved_dir)
    saved_dir.mkdir(parents=True, exist_ok=True)
    
    # Callbacks
    checkpoint_path = saved_dir / "cnn_lstm_best.keras"
    model_checkpoint = callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor='val_loss',
        save_best_only=True,
        mode='min',
        verbose=1
    )
    
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Split validation from tail of training set
    n_train = len(X_train)
    n_val = int(n_train * validation_split)
    
    X_train_split = X_train[:-n_val]
    y_train_split = y_train[:-n_val]
    X_val = X_train[-n_val:]
    y_val = y_train[-n_val:]
    
    print(f"\nTraining samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Train model
    history = model.fit(
        X_train_split,
        y_train_split,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=[model_checkpoint, early_stopping, reduce_lr],
        verbose=1
    )
    
    # Load best model
    if checkpoint_path.exists():
        model = keras.models.load_model(str(checkpoint_path))
        print(f"\nLoaded best model from {checkpoint_path}")
    
    # Save final model
    final_model_path = saved_dir / "cnn_lstm.keras"
    model.save(str(final_model_path))
    print(f"Saved final model to {final_model_path}")
    
    return model


if __name__ == "__main__":
    # Smoke test
    import sys
    from pathlib import Path
    
    # Add parent directories to path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from model.pipeline.split import prepare_data
    from model.pipeline.feature_engineering import engineer_features, get_feature_columns
    from model.pipeline.data_loader import load_data
    
    # Load configs
    config_path = Path(__file__).parent.parent / "config" / "data_config.yaml"
    with open(config_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    train_config_path = Path(__file__).parent.parent / "config" / "train_config.yaml"
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    
    config = {**data_config, 'train_config': train_config}
    
    # Load and prepare data
    data_path = data_config['paths']['merged']
    if not Path(data_path).is_absolute():
        data_path = Path(__file__).parent.parent.parent.parent / data_path
    
    print("Loading data...")
    df = load_data(str(data_path), data_config)
    df = engineer_features(df, data_config)
    
    feature_cols = get_feature_columns(df, data_config)
    target_col = data_config['target']['name'].lower()
    datetime_col = data_config['columns']['datetime'].lower()
    
    X_train, y_train, X_test, y_test, scaler = prepare_data(
        df, config, feature_cols, target_col, datetime_col
    )
    
    print(f"\nTraining CNN-LSTM model...")
    saved_dir = data_config['paths']['saved_dir']
    if not Path(saved_dir).is_absolute():
        saved_dir = Path(__file__).parent.parent.parent.parent / saved_dir
    
    model = train_cnn_lstm(X_train, y_train, config, str(saved_dir))
    
    # Evaluate on test set
    test_loss, test_mae, test_rmse, test_mape = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Results:")
    print(f"MAE: {test_mae:.4f}")
    print(f"RMSE: {test_rmse:.4f}")
    print(f"MAPE: {test_mape:.4f}%")

