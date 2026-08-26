"""
GRU Model Architecture
Bidirectional GRU network for sequence-based intrusion detection.
"""

from typing import Tuple
from tensorflow import keras


def build_gru(input_shape: Tuple[int, ...]) -> keras.Model:
    """
    Build and compile a bidirectional GRU model for binary classification.
    
    Architecture:
        - Bidirectional GRU layer (32 units, return sequences)
        - Bidirectional GRU layer (16 units)
        - Dense layer (64 units, ReLU)
        - Dense output layer (1 unit, sigmoid)
    
    Args:
        input_shape: Shape of input sequences (excluding batch dimension)
        
    Returns:
        Compiled GRU model
    """
    model = keras.Sequential([
        keras.layers.Bidirectional(
            keras.layers.GRU(32, return_sequences=True, dropout=0.2),
            input_shape=input_shape
        ),
        keras.layers.Bidirectional(keras.layers.GRU(16, dropout=0.2)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return model
