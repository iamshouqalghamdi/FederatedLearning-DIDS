"""
DIDS-FAL Decision Fusion Module
Intelligently combine CNN, GRU, and Autoencoder predictions.
"""

from typing import Optional
import numpy as np

from plain.config import DIDSFALConfig


class DecisionFusion:
    """
    Fuse predictions from multiple models using weighted combination.
    
    Combines CNN, GRU, and Autoencoder predictions to produce
    more robust final predictions.
    """
    
    def __init__(self, config: Optional[DIDSFALConfig] = None):
        """
        Initialize decision fusion with weights.
        
        Args:
            config: Configuration object with fusion weights (uses defaults if None)
        """
        if config is None:
            # Default weights
            self.weights = {'cnn': 0.4, 'gru': 0.3, 'ae': 0.3}
        else:
            self.weights = config.FUSION_WEIGHTS
    
    def fuse_predictions(
        self,
        cnn_scores: np.ndarray,
        gru_scores: np.ndarray,
        ae_scores: np.ndarray
    ) -> np.ndarray:
        """
        Weighted fusion: Final = α₁·CNN + α₂·GRU + α₃·AE
        
        Args:
            cnn_scores: CNN predictions [0, 1]
            gru_scores: GRU predictions [0, 1]
            ae_scores: Autoencoder anomaly scores [0, 1]
        
        Returns:
            fusion_scores: Combined predictions [0, 1]
        """
        # Normalize all scores
        cnn_norm = self._normalize(cnn_scores)
        gru_norm = self._normalize(gru_scores)
        ae_norm = self._normalize(ae_scores)
        
        # Weighted combination
        min_len = min(len(cnn_norm), len(gru_norm), len(ae_norm))
        fusion_scores = (
            self.weights['cnn'] * cnn_norm[:min_len] +
            self.weights['gru'] * gru_norm[:min_len] +
            self.weights['ae'] * ae_norm[:min_len]
        )
        
        return fusion_scores
    
    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        """
        Min-max normalization to [0, 1].
        
        Args:
            scores: Input scores
            
        Returns:
            Normalized scores in [0, 1]
        """
        min_val, max_val = scores.min(), scores.max()
        if max_val - min_val == 0:
            return scores
        return (scores - min_val) / (max_val - min_val)


# Backward compatibility function
def weighted_fusion(
    cnn_scores: np.ndarray,
    gru_scores: np.ndarray,
    ae_scores: np.ndarray,
    w_cnn: float = 0.4,
    w_gru: float = 0.3,
    w_ae: float = 0.3
) -> np.ndarray:
    """
    Legacy function for backward compatibility.
    
    Args:
        cnn_scores: CNN predictions
        gru_scores: GRU predictions
        ae_scores: Autoencoder scores
        w_cnn: CNN weight
        w_gru: GRU weight
        w_ae: Autoencoder weight
        
    Returns:
        Fused predictions
    """
    fusion = DecisionFusion()
    fusion.weights = {'cnn': w_cnn, 'gru': w_gru, 'ae': w_ae}
    return fusion.fuse_predictions(cnn_scores, gru_scores, ae_scores)
