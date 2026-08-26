"""
DIDS-FAL Active Learning Workflow
Complete active learning cycle with query pool, pseudo-labeling, and self-training.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from plain.active_learning import PrivacyAwareActiveLearning
from plain.config import DIDSFALConfig


class ActiveLearningWorkflow:
    """
    Manages the complete active learning workflow:
    1. Query pool management (labeled/unlabeled)
    2. Sample selection and querying
    3. Pseudo-labeling for high-confidence samples
    4. Self-training loops
    """
    
    # Pseudo-labeling threshold
    DEFAULT_PSEUDO_LABEL_THRESHOLD = 0.9  # High confidence threshold
    
    def __init__(
        self,
        config: DIDSFALConfig,
        active_learner: PrivacyAwareActiveLearning
    ):
        """
        Initialize active learning workflow.
        
        Args:
            config: Configuration object
            active_learner: Privacy-aware active learning instance
        """
        self.config = config
        self.active_learner = active_learner
        
        # Query pools
        self.labeled_pool: Set[int] = set()
        self.unlabeled_pool: Set[int] = set()
        self.pseudo_labeled_pool: Set[int] = set()  # High-confidence pseudo-labels
        
        # Pseudo-labeling threshold
        self.pseudo_label_threshold = self.DEFAULT_PSEUDO_LABEL_THRESHOLD
    
    def initialize_pools(
        self,
        total_samples: int,
        initial_labeled_ratio: Optional[float] = None
    ) -> None:
        """
        Initialize labeled and unlabeled pools.
        
        Args:
            total_samples: Total number of samples
            initial_labeled_ratio: Ratio of initially labeled samples
                (from config if None)
        """
        if initial_labeled_ratio is None:
            initial_labeled_ratio = self.config.INITIAL_LABELED_RATIO
        
        # Randomly select initial labeled samples
        n_initial = int(total_samples * initial_labeled_ratio)
        initial_labeled = set(np.random.choice(
            total_samples,
            min(n_initial, total_samples),
            replace=False
        ))
        
        self.labeled_pool = initial_labeled
        self.unlabeled_pool = set(range(total_samples)) - self.labeled_pool
        self.pseudo_labeled_pool = set()
        
        print(f"[AL Workflow] Initialized pools:")
        print(f"  Labeled: {len(self.labeled_pool):,} "
              f"({len(self.labeled_pool)/total_samples*100:.2f}%)")
        print(f"  Unlabeled: {len(self.unlabeled_pool):,} "
              f"({len(self.unlabeled_pool)/total_samples*100:.2f}%)")
    
    def query_samples(
        self,
        X_all: np.ndarray,
        fusion_scores: np.ndarray,
        cnn_scores: np.ndarray,
        gru_scores: np.ndarray,
        ae_scores: np.ndarray,
        n_samples: Optional[int] = None
    ) -> Tuple[List[int], np.ndarray]:
        """
        Query samples from unlabeled pool using active learning strategy.
        
        Args:
            X_all: All feature data
            fusion_scores: Fusion model predictions
            cnn_scores: CNN predictions
            gru_scores: GRU predictions
            ae_scores: Autoencoder scores
            n_samples: Number of samples to query (from config if None)
            
        Returns:
            Tuple of (selected_indices, query_scores)
        """
        if n_samples is None:
            n_samples = int(len(X_all) * self.config.QUERY_BUDGET_RATIO)
        
        if len(self.unlabeled_pool) == 0:
            print("[AL Workflow] No unlabeled samples remaining")
            return [], np.array([])
        
        # Select samples using active learning strategy
        selected, scores = self.active_learner.select_samples(
            X_all,
            fusion_scores,
            cnn_scores,
            gru_scores,
            ae_scores,
            self.unlabeled_pool,
            n_samples
        )
        
        return selected, scores
    
    def update_pools_after_query(self, queried_indices: List[int]) -> None:
        """
        Move queried samples from unlabeled to labeled pool.
        (After they've been labeled by oracle/human)
        
        Args:
            queried_indices: Indices that were queried and now have labels
        """
        queried_set = set(queried_indices)
        self.labeled_pool.update(queried_set)
        self.unlabeled_pool -= queried_set
        
        print(f"[AL Workflow] Updated pools after query:")
        print(f"  Labeled: {len(self.labeled_pool):,}")
        print(f"  Unlabeled: {len(self.unlabeled_pool):,}")
    
    def pseudo_label(
        self,
        X_unlabeled: np.ndarray,
        fusion_scores: np.ndarray,
        threshold: Optional[float] = None
    ) -> Tuple[List[int], np.ndarray]:
        """
        Pseudo-label high-confidence unlabeled samples.
        
        Args:
            X_unlabeled: Unlabeled feature data
            fusion_scores: Fusion model predictions for unlabeled data
            threshold: Confidence threshold (from config if None)
            
        Returns:
            Tuple of (pseudo_labeled_indices, pseudo_labels)
        """
        if threshold is None:
            threshold = self.pseudo_label_threshold
        
        # Find high-confidence predictions
        # High confidence = far from 0.5 (decision boundary)
        confidence = np.abs(fusion_scores - 0.5) * 2  # Scale to [0, 1]
        high_confidence_mask = confidence >= threshold
        
        # Get indices of high-confidence samples
        unlabeled_list = sorted(list(self.unlabeled_pool))
        pseudo_labeled_indices = [
            unlabeled_list[i]
            for i in range(len(unlabeled_list))
            if high_confidence_mask[i]
        ]
        
        # Generate pseudo-labels
        pseudo_labels = (fusion_scores[high_confidence_mask] > 0.5).astype(int)
        
        # Update pools
        pseudo_set = set(pseudo_labeled_indices)
        self.pseudo_labeled_pool.update(pseudo_set)
        # Note: Pseudo-labeled samples stay in unlabeled_pool but are tracked separately
        
        print(f"[AL Workflow] Pseudo-labeled {len(pseudo_labeled_indices):,} samples "
              f"(confidence >= {threshold:.2f})")
        
        return pseudo_labeled_indices, pseudo_labels
    
    def get_training_data(
        self,
        X_all: np.ndarray,
        y_all: np.ndarray,
        include_pseudo_labels: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get training data including labeled and optionally pseudo-labeled samples.
        
        Args:
            X_all: All feature data
            y_all: All labels (for labeled samples, pseudo-labels for others)
            include_pseudo_labels: Whether to include pseudo-labeled samples
            
        Returns:
            Tuple of (X_train, y_train)
        """
        # Get labeled samples
        train_indices = list(self.labeled_pool)
        
        # Optionally include pseudo-labeled samples
        if include_pseudo_labels:
            train_indices.extend(list(self.pseudo_labeled_pool))
        
        train_indices = sorted(set(train_indices))
        
        X_train = X_all[train_indices]
        y_train = y_all[train_indices]
        
        return X_train, y_train
    
    def run_self_training_cycle(
        self,
        X_all: np.ndarray,
        y_labeled: np.ndarray,
        fusion_scores: np.ndarray,
        max_pseudo_labels: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Run one self-training cycle:
        1. Pseudo-label high-confidence samples
        2. Add them to training set
        3. Return updated training data
        
        Args:
            X_all: All feature data
            y_labeled: Labels for labeled samples (others can be dummy)
            fusion_scores: Fusion predictions for all samples
            max_pseudo_labels: Maximum number of pseudo-labels to add
            
        Returns:
            Tuple of (X_train, y_train, n_pseudo)
        """
        # Get unlabeled data
        unlabeled_list = sorted(list(self.unlabeled_pool))
        if len(unlabeled_list) == 0:
            # Return current training data if no unlabeled samples
            return self.get_training_data(X_all, y_labeled, include_pseudo_labels=True)
        
        X_unlabeled = X_all[unlabeled_list]
        fusion_unlabeled = fusion_scores[unlabeled_list]
        
        # Pseudo-label
        pseudo_indices, pseudo_labels = self.pseudo_label(
            X_unlabeled,
            fusion_unlabeled
        )
        
        # Limit number of pseudo-labels if specified
        if max_pseudo_labels and len(pseudo_indices) > max_pseudo_labels:
            # Select top confidence pseudo-labels
            unlabeled_sorted = sorted(list(self.unlabeled_pool))
            confidence_scores = np.abs(fusion_scores[unlabeled_sorted] - 0.5) * 2
            top_indices = np.argsort(confidence_scores)[::-1][:max_pseudo_labels]
            pseudo_indices = [unlabeled_sorted[i] for i in top_indices]
            pseudo_labels = (
                fusion_scores[unlabeled_sorted[top_indices]] > 0.5
            ).astype(int)
        
        # Update y_all with pseudo-labels
        y_all = y_labeled.copy()
        for idx, label in zip(pseudo_indices, pseudo_labels):
            y_all[idx] = label
        
        # Get training data
        X_train, y_train = self.get_training_data(
            X_all, y_all, include_pseudo_labels=True
        )
        
        return X_train, y_train, len(pseudo_indices)
    
    def get_pool_statistics(self, total_samples: int) -> Dict[str, float]:
        """
        Get statistics about current pool state.
        
        Args:
            total_samples: Total number of samples
            
        Returns:
            Dictionary with pool statistics
        """
        return {
            'labeled': len(self.labeled_pool),
            'labeled_pct': len(self.labeled_pool) / total_samples * 100,
            'unlabeled': len(self.unlabeled_pool),
            'unlabeled_pct': len(self.unlabeled_pool) / total_samples * 100,
            'pseudo_labeled': len(self.pseudo_labeled_pool),
            'pseudo_labeled_pct': (
                len(self.pseudo_labeled_pool) / total_samples * 100
            ),
            'total_used': len(self.labeled_pool) + len(self.pseudo_labeled_pool),
            'total_used_pct': (
                (len(self.labeled_pool) + len(self.pseudo_labeled_pool)) /
                total_samples * 100
            )
        }
