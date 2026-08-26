"""
CNN Model Architecture
1D Convolutional Neural Network for intrusion detection.
"""

from typing import Tuple
from tensorflow import keras


def build_cnn(input_shape: Tuple[int, ...]) -> keras.Model:
    """
    Build and compile a 1D CNN model for binary classification.
    
    Architecture:
        - Conv1D layer (32 filters, kernel size 3)
        - MaxPooling1D (pool size 2)
        - Flatten
        - Dense layer (64 units, ReLU)
        - Dense output layer (1 unit, sigmoid)
    
    Args:
        input_shape: Shape of input data (excluding batch dimension)
        
    Returns:
        Compiled CNN model
    """
    model = keras.Sequential([
        keras.layers.Conv1D(32, 3, activation="relu", input_shape=input_shape, padding="same"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return model
