"""
Differential Privacy Utilities
Functions for applying differential privacy to federated learning updates.
"""

from typing import List, Optional, Tuple
import numpy as np

from plain.config import DIDSFALConfig

# Default DP parameters (can be overridden by config)
DEFAULT_CLIP_NORM = 1.0  # L2 norm bound
DEFAULT_SIGMA = 0.5  # Noise standard deviation


def get_dp_params(config: Optional[DIDSFALConfig] = None) -> Tuple[float, float]:
    """
    Get differential privacy parameters from config or use defaults.
    
    Args:
        config: Configuration object with DP parameters. If None, uses defaults.
        
    Returns:
        Tuple of (clip_norm, dp_sigma)
    """
    if config:
        return config.CLIPPING_NORM, config.DP_SIGMA
    return DEFAULT_CLIP_NORM, DEFAULT_SIGMA


def subtract_weights(weights_new: List[np.ndarray], weights_old: List[np.ndarray]) -> List[np.ndarray]:
    """
    Calculate weight update by subtracting old weights from new weights.
    
    Args:
        weights_new: New model weights
        weights_old: Old model weights
        
    Returns:
        Weight update (difference between new and old weights)
    """
    return [w_new - w_old for w_new, w_old in zip(weights_new, weights_old)]


def add_weights(weights_old: List[np.ndarray], update: List[np.ndarray]) -> List[np.ndarray]:
    """
    Add weight update to old weights.
    
    Args:
        weights_old: Old model weights
        update: Weight update to apply
        
    Returns:
        Updated weights
    """
    return [w_old + w_update for w_old, w_update in zip(weights_old, update)]


def clip_update(update: List[np.ndarray], clip_norm: float = DEFAULT_CLIP_NORM) -> List[np.ndarray]:
    """
    Clip weight update to have L2 norm at most clip_norm.
    
    Args:
        update: Weight update to clip
        clip_norm: Maximum allowed L2 norm
        
    Returns:
        Clipped weight update
    """
    total_norm = np.sqrt(sum([np.sum(np.square(w)) for w in update]))
    if total_norm > clip_norm:
        factor = clip_norm / (total_norm + 1e-8)
        return [w * factor for w in update]
    return update


def add_gaussian_noise(update: List[np.ndarray], sigma: float = DEFAULT_SIGMA) -> List[np.ndarray]:
    """
    Add Gaussian noise to weight update for differential privacy.
    
    Args:
        update: Weight update to add noise to
        sigma: Standard deviation of Gaussian noise
        
    Returns:
        Noisy weight update
    """
    noisy = []
    for w in update:
        noisy.append(w + np.random.normal(0.0, sigma, w.shape))
    return noisy

