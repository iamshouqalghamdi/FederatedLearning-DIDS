"""
DIDS-FAL Federated Learning Client Core

Core implementation of the federated learning client with CNN, GRU, and Autoencoder models.
This module contains the main client logic without CLI entry point.
"""

import copy
import os
import json
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
from tensorflow import keras

from plain.config import DIDSFALConfig
from plain.dp_utils import (
    add_gaussian_noise,
    add_weights,
    clip_update,
    get_dp_params,
    subtract_weights,
)
from plain.data_utils import load_client_data, split_train_test
from plain.fusion import DecisionFusion
from plain.active_learning import PrivacyAwareActiveLearning
from plain.active_learning_workflow import ActiveLearningWorkflow
from plain.cnn_model import build_cnn
from plain.gru_model import build_gru
from plain.autoencoder_model import build_autoencoder
from plain.model_utils import (
    compile_ae_model,
    compile_cnn_model,
    compile_gru_model,
    get_model_layer_counts,
    split_parameters,
)


def build_datasets(client_id: int) -> Tuple[np.ndarray, ...]:
    """
    Build datasets for CNN, GRU, and Autoencoder models.
    
    Args:
        client_id: Client identifier
        
    Returns:
        Tuple containing all dataset splits:
        (Xtr_cnn, ytr_cnn, Xte_cnn, yte_cnn,
         Xtr_gru, ytr_gru, Xte_gru, yte_gru,
         Xtr_ae, Xte_ae)
    """
    config = DIDSFALConfig()
    X, y = load_client_data(client_id)

    # CNN input
    X_cnn = X.reshape(X.shape[0], X.shape[1], 1)
    Xtr_cnn, ytr_cnn, Xte_cnn, yte_cnn = split_train_test(X_cnn, y)

    # GRU sequences
    seq_len = config.SEQUENCE_LENGTH
    seq_stride = config.STRIDE
    X_gru, y_gru = [], []
    for i in range(0, len(X) - seq_len, seq_stride):
        X_gru.append(X[i:i + seq_len])
        y_gru.append(np.argmax(np.bincount(y[i:i + seq_len])))
    X_gru, y_gru = np.array(X_gru), np.array(y_gru)
    Xtr_gru, ytr_gru, Xte_gru, yte_gru = split_train_test(X_gru, y_gru)

    # AE input
    Xtr_ae, Xte_ae = split_train_test(X)

    return (
        Xtr_cnn, ytr_cnn, Xte_cnn, yte_cnn,
        Xtr_gru, ytr_gru, Xte_gru, yte_gru,
        Xtr_ae, Xte_ae
    )


class DIDSFALClient(fl.client.NumPyClient):
    """
    Federated Learning Client for DIDS-FAL system.
    
    Manages three models (CNN, GRU, Autoencoder) and implements
    federated learning with differential privacy and active learning.
    """
    
    def __init__(
        self,
        client_id: int,
        server_ip: str = "127.0.0.1",
        config: Optional[DIDSFALConfig] = None,
        model_dir: Optional[str] = None
    ):
        """
        Initialize the federated learning client.
        
        Args:
            client_id: Unique client identifier
            server_ip: Server IP address
            config: Configuration object (uses default if None)
            model_dir: Directory for saving/loading models
        """
        self.config = config if config else DIDSFALConfig()
        self.client_id = client_id
        self.server_ip = server_ip
        # Track how many federated training rounds this client has completed
        self._fit_rounds_done: int = 0
        # Device metadata (for IoT devices or external metadata injection)
        self.device_metadata: Optional[Dict] = None
        
        # Model storage directory
        if model_dir is None:
            # Use the original path for backwards compatibility
            model_dir = f"client/models/client_{client_id}"
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Load datasets
        (self.Xtr_cnn, self.ytr_cnn, self.Xte_cnn, self.yte_cnn,
         self.Xtr_gru, self.ytr_gru, self.Xte_gru, self.yte_gru,
         self.Xtr_ae, self.Xte_ae) = build_datasets(client_id)

        # Initialize models
        self.cnn = build_cnn(self.Xtr_cnn.shape[1:])
        self.gru = build_gru(self.Xtr_gru.shape[1:])
        self.ae = build_autoencoder(self.Xtr_ae.shape[1])
        
        # Initialize fusion and active learning
        self.fusion_engine = DecisionFusion(self.config)
        self.active_learner = PrivacyAwareActiveLearning(self.config)
        self.al_workflow = ActiveLearningWorkflow(self.config, self.active_learner)
        
        # Try to load local models
        self.load_local_models()

        print(f"[Client {client_id}] Initialized.")

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """
        Get all model parameters for federated aggregation.
        
        Returns concatenated weights: [CNN weights, GRU weights, AE weights]
        
        Args:
            config: Configuration dictionary (unused but required by interface)
            
        Returns:
            Concatenated list of all model weights
        """
        cnn_weights = self.cnn.get_weights()
        gru_weights = self.gru.get_weights()
        ae_weights = self.ae.get_weights()
        return cnn_weights + gru_weights + ae_weights

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Train models locally with federated parameters.
        
        This client is configured to run exactly one FL round and then exit.
        
        Args:
            parameters: Global model parameters from server
            config: Training configuration
            
        Returns:
            Tuple of (updated_parameters, num_samples, metrics)
        """
        # If this client has already completed one federated round, exit the process.
        # This ensures: "run one round and disconnect" semantics.
        if self._fit_rounds_done >= 1:
            print(f"[Client {self.client_id}] Completed one FL round previously, exiting client process.")
            os._exit(0)

        # Get layer counts for splitting parameters
        cnn_layer_count, gru_layer_count, _ = get_model_layer_counts(
            self.cnn, self.gru, self.ae
        )
        
        # Split parameters into model-specific weights
        old_cnn_weights, old_gru_weights, old_ae_weights = split_parameters(
            parameters, cnn_layer_count, gru_layer_count
        )
        
        # Deep copy for later comparison
        old_cnn_weights = copy.deepcopy(old_cnn_weights)
        old_gru_weights = copy.deepcopy(old_gru_weights)
        old_ae_weights = copy.deepcopy(old_ae_weights)
        
        # Set weights from global model
        self.cnn.set_weights(old_cnn_weights)
        self.gru.set_weights(old_gru_weights)
        self.ae.set_weights(old_ae_weights)
        
        # Recompile models to reset optimizer with new variables
        # This fixes the "Unknown variable" error when weights are updated
        compile_cnn_model(self.cnn)
        compile_gru_model(self.gru)
        compile_ae_model(self.ae)
        
        # Train locally
        self._train_models()
        
        # Apply differential privacy to updates
        dp_cnn_weights, dp_gru_weights, dp_ae_weights = self._apply_differential_privacy(
            old_cnn_weights, old_gru_weights, old_ae_weights
        )
        
        # Save local models after training
        self.save_local_models()
        
        # Prepare metrics (include device metadata if available)
        # NOTE: Flower metrics must be simple types (int/float/str/bool or lists of those),
        # so we JSON-encode the metadata dictionary.
        metrics = self._prepare_metrics()

        # Mark that we've just completed one federated round
        self._fit_rounds_done += 1
        
        # Return all three models' weights as concatenated list
        return (
            dp_cnn_weights + dp_gru_weights + dp_ae_weights,
            len(self.Xtr_cnn),
            metrics
        )

    def _prepare_metrics(self) -> Dict[str, str]:
        """
        Prepare metrics dictionary for server.
        
        Returns:
            Dictionary with device metadata if available, empty otherwise
        """
        metrics = {}
        if self.device_metadata:
            metrics["device_id"] = self.device_metadata.get("device_id")
            try:
                metrics["device_metadata"] = json.dumps(self.device_metadata)
            except TypeError:
                # Fallback: only include primitive fields if something isn't serializable
                safe_metadata = {
                    "device_id": self.device_metadata.get("device_id"),
                    "device_name": self.device_metadata.get("device_name"),
                    "device_type": self.device_metadata.get("device_type"),
                    "platform": self.device_metadata.get("platform"),
                    "architecture": self.device_metadata.get("architecture"),
                    "firmware_version": self.device_metadata.get("firmware_version"),
                }
                metrics["device_metadata"] = json.dumps(safe_metadata)
        return metrics

    def _train_models(self) -> None:
        """Train all three models locally."""
        self.cnn.fit(
            self.Xtr_cnn, self.ytr_cnn,
            epochs=self.config.LOCAL_EPOCHS,
            batch_size=self.config.BATCH_SIZE,
            verbose=0
        )

        self.gru.fit(
            self.Xtr_gru, self.ytr_gru,
            epochs=self.config.LOCAL_EPOCHS,
            batch_size=self.config.BATCH_SIZE,
            verbose=0
        )

        self.ae.fit(
            self.Xtr_ae, self.Xtr_ae,
            epochs=self.config.LOCAL_EPOCHS,
            batch_size=self.config.BATCH_SIZE,
            verbose=0
        )

    def _apply_differential_privacy(
        self,
        old_cnn_weights: List[np.ndarray],
        old_gru_weights: List[np.ndarray],
        old_ae_weights: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Apply differential privacy to model updates.
        
        Args:
            old_cnn_weights: CNN weights before training
            old_gru_weights: GRU weights before training
            old_ae_weights: AE weights before training
            
        Returns:
            Tuple of (dp_cnn_weights, dp_gru_weights, dp_ae_weights)
        """
        clip_norm, dp_sigma = get_dp_params(self.config)
        
        # CNN update with DP
        new_cnn_weights = self.cnn.get_weights()
        cnn_update = subtract_weights(new_cnn_weights, old_cnn_weights)
        cnn_update = clip_update(cnn_update, clip_norm)
        cnn_update = add_gaussian_noise(cnn_update, dp_sigma)
        dp_cnn_weights = add_weights(old_cnn_weights, cnn_update)
        
        # GRU update with DP
        new_gru_weights = self.gru.get_weights()
        gru_update = subtract_weights(new_gru_weights, old_gru_weights)
        gru_update = clip_update(gru_update, clip_norm)
        gru_update = add_gaussian_noise(gru_update, dp_sigma)
        dp_gru_weights = add_weights(old_gru_weights, gru_update)
        
        # AE update with DP
        new_ae_weights = self.ae.get_weights()
        ae_update = subtract_weights(new_ae_weights, old_ae_weights)
        ae_update = clip_update(ae_update, clip_norm)
        ae_update = add_gaussian_noise(ae_update, dp_sigma)
        dp_ae_weights = add_weights(old_ae_weights, ae_update)
        
        return dp_cnn_weights, dp_gru_weights, dp_ae_weights

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict
    ) -> Tuple[float, int, Dict[str, float]]:
        """
        Evaluate models on local test data.
        
        Args:
            parameters: Global model parameters from server
            config: Evaluation configuration
            
        Returns:
            Tuple of (loss, num_samples, metrics)
        """
        # Get layer counts and split parameters
        cnn_layer_count, gru_layer_count, _ = get_model_layer_counts(
            self.cnn, self.gru, self.ae
        )
        
        cnn_weights, gru_weights, ae_weights = split_parameters(
            parameters, cnn_layer_count, gru_layer_count
        )
        
        # Set weights
        self.cnn.set_weights(cnn_weights)
        self.gru.set_weights(gru_weights)
        self.ae.set_weights(ae_weights)

        # Get predictions
        cnn_scores, gru_scores, ae_norm = self._get_model_predictions()

        # Calculate accuracies
        cnn_acc = float(np.mean((cnn_scores > 0.5) == self.yte_cnn))
        gru_acc = float(np.mean((gru_scores > 0.5) == self.yte_gru))

        # Fusion predictions
        fusion_scores = self.fusion_engine.fuse_predictions(cnn_scores, gru_scores, ae_norm)
        fusion_pred = (fusion_scores > 0.5).astype(int)
        y_true = self.yte_cnn[:len(fusion_pred)]
        fusion_acc = float(np.mean(fusion_pred == y_true))

        print(f"[Client] CNN={cnn_acc:.3f}  GRU={gru_acc:.3f}  FUSION={fusion_acc:.3f}")

        # Calculate loss
        loss, _ = self.cnn.evaluate(self.Xte_cnn, self.yte_cnn, verbose=0)

        return float(loss), len(self.Xte_cnn), {
            "cnn_acc": cnn_acc,
            "gru_acc": gru_acc,
            "fusion_acc": fusion_acc,
        }

    def _get_model_predictions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get predictions from all three models.
        
        Returns:
            Tuple of (cnn_scores, gru_scores, ae_norm_scores)
        """
        # CNN predictions
        cnn_scores = self.cnn.predict(self.Xte_cnn, verbose=0).flatten()

        # GRU predictions
        gru_scores = self.gru.predict(self.Xte_gru, verbose=0).flatten()

        # AE anomaly scores
        ae_recon = self.ae.predict(self.Xte_ae, verbose=0)
        ae_scores = np.mean(np.square(self.Xte_ae - ae_recon), axis=1)
        ae_min, ae_max = ae_scores.min(), ae_scores.max()
        ae_norm = (ae_scores - ae_min) / (ae_max - ae_min + 1e-9)
        
        return cnn_scores, gru_scores, ae_norm
    
    def run_active_learning_cycle(
        self,
        X_all: np.ndarray,
        y_all: np.ndarray,
        al_round: int = 1
    ) -> Dict:
        """
        Run one complete active learning cycle.
        
        Args:
            X_all: All feature data
            y_all: All labels (labeled samples have real labels, others are dummy)
            al_round: Current active learning round
            
        Returns:
            Dictionary with AL statistics
        """
        print(f"\n[Client {self.client_id}] Active Learning Round {al_round}")
        
        # Initialize pools if not done
        if len(self.al_workflow.labeled_pool) == 0:
            self.al_workflow.initialize_pools(len(X_all))
        
        # Get predictions for all data
        cnn_scores, gru_scores, ae_norm = self._get_predictions_for_al(X_all)
        
        # Fusion scores
        fusion_scores = self.fusion_engine.fuse_predictions(cnn_scores, gru_scores, ae_norm)
        
        # Step 1: Query samples for labeling
        queried_indices, query_scores = self.al_workflow.query_samples(
            X_all, fusion_scores, cnn_scores, gru_scores, ae_norm
        )
        
        if len(queried_indices) > 0:
            print(f"  Queried {len(queried_indices):,} samples for labeling")
        
        # Step 2: Pseudo-label high-confidence samples
        unlabeled_list = sorted(list(self.al_workflow.unlabeled_pool))
        pseudo_indices, pseudo_labels = self.al_workflow.pseudo_label(
            X_all[unlabeled_list],
            fusion_scores[unlabeled_list]
        )
        
        # Step 3: Self-training - get updated training data
        X_train, y_train, n_pseudo = self.al_workflow.run_self_training_cycle(
            X_all, y_all, fusion_scores
        )
        
        # Get statistics
        stats = self.al_workflow.get_pool_statistics(len(X_all))
        stats['queried'] = len(queried_indices)
        stats['pseudo_labeled_this_round'] = n_pseudo
        
        print(f"  Training with {len(X_train):,} samples "
              f"({stats['labeled']:,} labeled + {stats['pseudo_labeled']:,} pseudo-labeled)")
        
        return stats

    def _get_predictions_for_al(self, X_all: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get predictions for active learning.
        
        Args:
            X_all: All feature data
            
        Returns:
            Tuple of (cnn_scores, gru_scores, ae_norm_scores)
        """
        X_all_cnn = X_all.reshape(X_all.shape[0], X_all.shape[1], 1)
        cnn_scores = self.cnn.predict(X_all_cnn, verbose=0).flatten()
        
        # GRU scores (simplified - would need sequences)
        gru_scores = np.ones(len(X_all)) * 0.5
        
        # AE scores
        ae_recon = self.ae.predict(X_all, verbose=0)
        ae_scores = np.mean(np.square(X_all - ae_recon), axis=1)
        ae_norm = (ae_scores - ae_scores.min()) / (ae_scores.max() - ae_scores.min() + 1e-9)
        
        return cnn_scores, gru_scores, ae_norm
    
    def select_samples_for_labeling(
        self,
        X_unlabeled: np.ndarray,
        n_samples: int
    ) -> Tuple[List[int], np.ndarray]:
        """
        Use active learning to select most informative samples for labeling.
        
        Args:
            X_unlabeled: Unlabeled feature data
            n_samples: Number of samples to select
            
        Returns:
            Tuple of (selected_indices, query_scores)
        """
        # Get predictions for unlabeled data
        cnn_scores, gru_scores, ae_norm = self._get_predictions_for_al(X_unlabeled)
        
        # Fusion scores
        fusion_scores = self.fusion_engine.fuse_predictions(cnn_scores, gru_scores, ae_norm)
        
        # Use active learning to select samples
        unlabeled_indices = set(range(len(X_unlabeled)))
        selected, scores = self.active_learner.select_samples(
            X_unlabeled, fusion_scores, cnn_scores, gru_scores, ae_norm,
            unlabeled_indices, n_samples
        )
        
        return selected, scores
    
    def save_local_models(self) -> None:
        """Save local models for offline use."""
        try:
            self.cnn.save(os.path.join(self.model_dir, "cnn_model.h5"))
            self.gru.save(os.path.join(self.model_dir, "gru_model.h5"))
            self.ae.save(os.path.join(self.model_dir, "ae_model.h5"))
            print(f"[Client {self.client_id}] Saved local models to {self.model_dir}")
        except Exception as e:
            print(f"[Client {self.client_id}] Error saving local models: {e}")
    
    def load_local_models(self) -> None:
        """Load local models if they exist."""
        try:
            cnn_path = os.path.join(self.model_dir, "cnn_model.h5")
            gru_path = os.path.join(self.model_dir, "gru_model.h5")
            ae_path = os.path.join(self.model_dir, "ae_model.h5")
            
            if os.path.exists(cnn_path):
                self.cnn = keras.models.load_model(cnn_path)
                compile_cnn_model(self.cnn)
                print(f"[Client {self.client_id}] Loaded local CNN model")
            if os.path.exists(gru_path):
                self.gru = keras.models.load_model(gru_path)
                compile_gru_model(self.gru)
                print(f"[Client {self.client_id}] Loaded local GRU model")
            if os.path.exists(ae_path):
                self.ae = keras.models.load_model(ae_path)
                compile_ae_model(self.ae)
                print(f"[Client {self.client_id}] Loaded local AE model")
        except Exception as e:
            print(f"[Client {self.client_id}] No local models found or error loading: {e}")

