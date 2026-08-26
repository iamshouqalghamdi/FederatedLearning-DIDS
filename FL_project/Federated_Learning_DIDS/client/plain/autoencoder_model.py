"""
Autoencoder Model Architecture
Deep autoencoder for anomaly detection in intrusion detection.
"""

from typing import Tuple
from tensorflow import keras


def build_autoencoder(input_dim: int) -> keras.Model:
    """
    Build and compile an autoencoder model for anomaly detection.
    
    Architecture:
        - Encoder: Dense(32) -> Dense(16)
        - Decoder: Dense(32) -> Dense(input_dim)
        - Reconstruction loss: MSE
    
    Args:
        input_dim: Dimension of input features
        
    Returns:
        Compiled autoencoder model
    """
    inp = keras.layers.Input(shape=(input_dim,))
    x = keras.layers.Dense(32, activation="relu")(inp)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(input_dim, activation="linear")(x)
    model = keras.Model(inputs=inp, outputs=out)
    model.compile("adam", "mse")
    return model
