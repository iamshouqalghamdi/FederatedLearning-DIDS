"""
Model Utilities for Server
Utility functions for handling multi-model weight serialization.
"""

from typing import Dict


def get_model_layer_counts() -> Dict[str, int]:
    """
    Returns the number of weight arrays for each model.
    This must match the actual model architectures.
    
    CNN: Conv1D (kernel, bias) + Dense(64) (kernel, bias) + Dense(1) (kernel, bias) = 6 arrays
    GRU: Bidirectional GRU(32) (6 arrays) + Bidirectional GRU(16) (6 arrays) + 
         Dense(64) (2 arrays) + Dense(1) (2 arrays) = 16 arrays
    AE:  Dense(32) (2) + Dense(16) (2) + Dense(32) (2) + Dense(input_dim) (2) = 8 arrays
    
    Returns:
        Dictionary mapping model names to layer counts
    """
    return {
        "cnn": 6,   # Conv1D(2) + Dense(2) + Dense(2)
        "gru": 16,  # Bidirectional GRU layers have multiple weight arrays
        "ae": 8     # 4 Dense layers x 2 (kernel + bias)
    }
