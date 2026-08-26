"""
DIDS-FAL Active Learning Module
Privacy-aware query strategy for sample selection.
"""

from typing import List, Set
import numpy as np

from plain.config import DIDSFALConfig

# Try to import sklearn, but make it optional
# Catch all exceptions since scipy/sklearn might be broken
HAS_SKLEARN = False
try:
    from sklearn.cluster import KMeans
    HAS_SKLEARN = True
except Exception:
    # Catch any exception (ImportError, broken scipy, etc.)
    HAS_SKLEARN = False
    # Silently use fallback - don't print errors for broken dependencies


class PrivacyAwareActiveLearning:
    """
    Active learning with privacy risk consideration.
    
    Combines uncertainty, diversity, disagreement, and privacy risk
    to select the most informative samples for labeling.
    """
    
    def __init__(self, config: DIDSFALConfig):
        """
        Initialize privacy-aware active learning.
        
        Args:
            config: Configuration object with AL parameters
        """
        self.config = config
    
    def select_samples(
        self,
        features: np.ndarray,
        fusion_scores: np.ndarray,
        cnn_scores: np.ndarray,
        gru_scores: np.ndarray,
        ae_scores: np.ndarray,
        unlabeled_indices: Set[int],
        n_samples: int
    ) -> tuple[List[int], np.ndarray]:
        """
        Combined query strategy: Uncertainty + Diversity + Disagreement - Privacy
        
        Args:
            features: Feature matrix for all samples
            fusion_scores: Fusion model predictions
            cnn_scores: CNN predictions
            gru_scores: GRU predictions
            ae_scores: Autoencoder scores
            unlabeled_indices: Set of unlabeled sample indices
            n_samples: Number of samples to select
            
        Returns:
            Tuple of (selected_indices, query_scores)
        """
        unlabeled_list = sorted(list(unlabeled_indices))
        n_unlabeled = len(unlabeled_list)
        
        if n_unlabeled == 0:
            return [], np.array([])
        
        unlabeled_features = features[unlabeled_list]
        total_scores = np.zeros(n_unlabeled)
        
        # 1. Uncertainty (model confidence)
        uncertainty = np.abs(fusion_scores[unlabeled_list] - 0.5)
        uncertainty_norm = 1 - (uncertainty / (uncertainty.max() + 1e-8))
        total_scores += self.config.UNCERTAINTY_WEIGHT * uncertainty_norm
        
        # 2. Diversity (feature space coverage)
        diversity = self._calculate_diversity(unlabeled_features, n_unlabeled)
        diversity_norm = diversity / (diversity.max() + 1e-8)
        total_scores += self.config.DIVERSITY_WEIGHT * diversity_norm
        
        # 3. Disagreement (model consensus)
        all_preds = np.column_stack([
            cnn_scores[unlabeled_list],
            gru_scores[unlabeled_list],
            ae_scores[unlabeled_list]
        ])
        disagreement = np.std(all_preds, axis=1)
        disagreement_norm = disagreement / (disagreement.max() + 1e-8)
        total_scores += self.config.DISAGREEMENT_WEIGHT * disagreement_norm
        
        # 4. Privacy Risk (data sensitivity) - SUBTRACT
        privacy_risk = self._calculate_privacy_risk(unlabeled_features)
        total_scores -= self.config.PRIVACY_RISK_WEIGHT * privacy_risk
        
        # Select top samples
        n_to_select = min(n_samples, n_unlabeled)
        top_indices = np.argsort(total_scores)[::-1][:n_to_select]
        selected = [unlabeled_list[i] for i in top_indices]
        
        return selected, total_scores[top_indices]
    
    def _calculate_diversity(
        self,
        unlabeled_features: np.ndarray,
        n_unlabeled: int
    ) -> np.ndarray:
        """
        Calculate diversity scores using clustering or distance to mean.
        
        Args:
            unlabeled_features: Features of unlabeled samples
            n_unlabeled: Number of unlabeled samples
            
        Returns:
            Diversity scores
        """
        if HAS_SKLEARN:
            n_clusters = min(50, n_unlabeled)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(unlabeled_features)
            
            diversity = np.array([
                np.linalg.norm(
                    unlabeled_features[i] - kmeans.cluster_centers_[kmeans.labels_[i]]
                )
                for i in range(n_unlabeled)
            ])
        else:
            # Fallback: Use distance to mean as diversity measure
            feature_mean = np.mean(unlabeled_features, axis=0)
            diversity = np.array([
                np.linalg.norm(unlabeled_features[i] - feature_mean)
                for i in range(n_unlabeled)
            ])
        
        return diversity
    
    def _calculate_privacy_risk(self, features: np.ndarray) -> np.ndarray:
        """
        Calculate privacy risk scores based on feature sensitivity and outliers.
        
        Args:
            features: Feature matrix
            
        Returns:
            Privacy risk scores
        """
        n_samples = len(features)
        
        # Feature sensitivity (simplified)
        sensitive_indices = (
            [0, 1, 2] if features.shape[1] > 2
            else list(range(features.shape[1]))
        )
        sensitivity = np.mean(features[:, sensitive_indices], axis=1)
        sensitivity_norm = (
            (sensitivity - sensitivity.min()) /
            (sensitivity.max() - sensitivity.min() + 1e-8)
        )
        
        # Outlier detection
        outlier_norm = self._calculate_outlier_scores(features, n_samples)
        
        # Combined privacy risk
        privacy_risk = 0.5 * sensitivity_norm + 0.5 * outlier_norm
        
        return privacy_risk
    
    def _calculate_outlier_scores(
        self,
        features: np.ndarray,
        n_samples: int
    ) -> np.ndarray:
        """
        Calculate outlier scores using clustering or distance to mean.
        
        Args:
            features: Feature matrix
            n_samples: Number of samples
            
        Returns:
            Normalized outlier scores
        """
        if HAS_SKLEARN:
            n_clusters = min(20, n_samples // 10)
            if n_clusters > 0:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                labels = kmeans.fit_predict(features)
                
                outlier_scores = np.array([
                    np.linalg.norm(
                        features[i] - kmeans.cluster_centers_[labels[i]]
                    )
                    for i in range(n_samples)
                ])
                outlier_norm = outlier_scores / (outlier_scores.max() + 1e-8)
            else:
                outlier_norm = np.zeros(n_samples)
        else:
            # Fallback: Use distance from mean as outlier score
            feature_mean = np.mean(features, axis=0)
            outlier_scores = np.array([
                np.linalg.norm(features[i] - feature_mean)
                for i in range(n_samples)
            ])
            outlier_norm = (
                outlier_scores / (outlier_scores.max() + 1e-8)
                if outlier_scores.max() > 0
                else np.zeros(n_samples)
            )
        
        return outlier_norm
