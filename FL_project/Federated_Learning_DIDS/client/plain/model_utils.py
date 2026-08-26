"""
Model Utilities
Helper functions for model compilation and weight management.
"""

from typing import List, Tuple
import numpy as np
from tensorflow import keras


def compile_cnn_model(model: keras.Model) -> None:
    """Compile CNN model with standard configuration."""
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])


def compile_gru_model(model: keras.Model) -> None:
    """Compile GRU model with standard configuration."""
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])


def compile_ae_model(model: keras.Model) -> None:
    """Compile autoencoder model with standard configuration."""
    model.compile("adam", "mse")


def split_parameters(
    parameters: List[np.ndarray],
    cnn_layer_count: int,
    gru_layer_count: int
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Split concatenated parameters into CNN, GRU, and AE weights.
    
    Args:
        parameters: Concatenated list of all model weights [CNN, GRU, AE]
        cnn_layer_count: Number of CNN weight arrays
        gru_layer_count: Number of GRU weight arrays
        
    Returns:
        Tuple of (cnn_weights, gru_weights, ae_weights)
    """
    cnn_end = cnn_layer_count
    gru_end = cnn_end + gru_layer_count
    
    cnn_weights = parameters[:cnn_end]
    gru_weights = parameters[cnn_end:gru_end]
    ae_weights = parameters[gru_end:]
    
    return cnn_weights, gru_weights, ae_weights


def get_model_layer_counts(cnn_model, gru_model, ae_model) -> Tuple[int, int, int]:
    """
    Get the number of weight arrays for each model.
    
    Args:
        cnn_model: CNN model
        gru_model: GRU model
        ae_model: Autoencoder model
        
    Returns:
        Tuple of (cnn_layer_count, gru_layer_count, ae_layer_count)
    """
    return (
        len(cnn_model.get_weights()),
        len(gru_model.get_weights()),
        len(ae_model.get_weights())
    )

