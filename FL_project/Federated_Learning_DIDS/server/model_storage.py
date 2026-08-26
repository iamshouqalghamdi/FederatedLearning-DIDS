"""
Model Storage Utilities for Server
Save and load global model weights with versioning support.
"""

import os
from typing import Optional

import numpy as np
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays


class GlobalModelStorage:
    """
    Manage global model storage on server.
    
    Supports saving and loading global model weights with versioning.
    """
    
    def __init__(self, save_dir: str = "server/models"):
        """
        Initialize model storage.
        
        Args:
            save_dir: Directory for saving model files
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def save_global_model(self, parameters: Parameters, round_num: Optional[int] = None) -> None:
        """
        Save global model weights.
        
        Args:
            parameters: Global model parameters
            round_num: Round number (optional, for versioning)
        """
        # Convert to numpy arrays
        weights = parameters_to_ndarrays(parameters)
        
        # Save latest model
        latest_path = os.path.join(self.save_dir, "global_model_latest.npz")
        np.savez(latest_path, *weights)
        
        # Also save versioned model if round_num provided
        if round_num is not None:
            versioned_path = os.path.join(
                self.save_dir, f"global_model_round_{round_num}.npz"
            )
            np.savez(versioned_path, *weights)
        
        print(f"[Model Storage] Saved global model to {latest_path}")
        if round_num is not None:
            print(f"[Model Storage] Also saved version: round_{round_num}")
    
    def load_global_model(self) -> Optional[Parameters]:
        """
        Load latest global model weights.
        
        Returns:
            Parameters if model exists, None otherwise
        """
        latest_path = os.path.join(self.save_dir, "global_model_latest.npz")
        
        if not os.path.exists(latest_path):
            print(f"[Model Storage] No saved model found at {latest_path}")
            return None
        
        try:
            # Load weights
            data = np.load(latest_path)
            weights = [data[f'arr_{i}'] for i in range(len(data.files))]
            
            # Convert to Parameters
            parameters = ndarrays_to_parameters(weights)
            
            print(f"[Model Storage] Loaded global model from {latest_path}")
            return parameters
        except Exception as e:
            print(f"[Model Storage] Error loading model: {e}")
            return None
    
    def get_model_path(self, round_num: Optional[int] = None) -> str:
        """
        Get path to model file.
        
        Args:
            round_num: Round number (None for latest model)
            
        Returns:
            Path to model file
        """
        if round_num is not None:
            return os.path.join(self.save_dir, f"global_model_round_{round_num}.npz")
        return os.path.join(self.save_dir, "global_model_latest.npz")
