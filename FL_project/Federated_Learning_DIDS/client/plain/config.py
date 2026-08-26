"""
DIDS-FAL Configuration
Central configuration for federated learning client.
"""


class DIDSFALConfig:
    """
    Configuration class for DIDS-FAL system.
    
    Contains all hyperparameters and settings for:
    - Model architecture
    - Federated learning
    - Differential privacy
    - Active learning
    - Decision fusion
    """
    
    # ===== General =====
    RANDOM_SEED = 42
    
    # ===== Model Architecture =====
    CNN_FILTERS = [32, 64]
    GRU_UNITS = [64, 32]
    AE_ENCODING_DIM = 16
    LEARNING_RATE = 0.001
    BATCH_SIZE = 128
    EPOCHS = 1  # Per FL round
    
    # ===== Decision Fusion =====
    FUSION_WEIGHTS = {
        'cnn': 0.4,
        'gru': 0.3,
        'ae': 0.3
    }
    
    # ===== Active Learning =====
    INITIAL_LABELED_RATIO = 0.005
    QUERY_BUDGET_RATIO = 0.002
    AL_ROUNDS = 5
    UNCERTAINTY_WEIGHT = 0.4
    DIVERSITY_WEIGHT = 0.3
    DISAGREEMENT_WEIGHT = 0.2
    PRIVACY_RISK_WEIGHT = 0.1
    
    # ===== Federated Learning =====
    NUM_CLIENTS = 2
    FL_ROUNDS = 10
    LOCAL_EPOCHS = 1
    
    # ===== Differential Privacy =====
    EPSILON = 5.0
    DELTA = 1e-5
    CLIPPING_NORM = 1.0
    DP_SIGMA = 0.5  # Noise standard deviation
    
    # ===== GRU Sequences =====
    SEQUENCE_LENGTH = 10
    STRIDE = 5
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        return f"DIDSFALConfig(clients={self.NUM_CLIENTS}, ε={self.EPSILON})"
