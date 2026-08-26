"""
Data Loading and Preprocessing Utilities
Functions for loading client data and splitting datasets.
"""

from typing import Tuple, Optional
import os
import numpy as np


def load_client_data(client_id: int, path_prefix: str = "data/") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load local partition for a given client ID.
    
    Tries to load client-specific data first, falls back to shared data.
    
    Args:
        client_id: Client identifier
        path_prefix: Path prefix for data files
        
    Returns:
        Tuple of (X, y) where X is features and y is labels
        
    Raises:
        FileNotFoundError: If no data file is found
    """
    client_path = f"{path_prefix}client_{client_id}.npz"
    shared_path = f"{path_prefix}data.npz"
    
    if os.path.exists(client_path):
        data = np.load(client_path)
    elif os.path.exists(shared_path):
        data = np.load(shared_path)
    else:
        raise FileNotFoundError(
            f"Data file not found. Tried: {client_path} and {shared_path}"
        )
    
    X, y = data["X_val"], data["y_val"]
    return X.astype("float32"), y.astype("int64")


def split_train_test(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    train_frac: float = 0.8
) -> Tuple[np.ndarray, ...]:
    """
    Simple train/test split.
    
    Args:
        X: Feature data
        y: Labels (optional)
        train_frac: Fraction of data to use for training
        
    Returns:
        If y is None: (X_train, X_test)
        If y is provided: (X_train, y_train, X_test, y_test)
    """
    n = int(len(X) * train_frac)
    if y is None:
        return X[:n], X[n:]
    return X[:n], y[:n], X[n:], y[n:]
