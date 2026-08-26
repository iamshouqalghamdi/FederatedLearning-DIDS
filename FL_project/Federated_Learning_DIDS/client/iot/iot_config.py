"""
IoT Edge Device Configuration
Optimized settings for resource-constrained IoT edge devices.
"""

from client.plain.config import DIDSFALConfig


class IoTEdgeConfig(DIDSFALConfig):
    """
    Configuration optimized for IoT edge devices.
    
    Reduces resource usage while maintaining functionality:
    - Smaller batch sizes
    - Fewer training epochs
    - Lighter model architectures
    - Optimized for low memory/CPU
    """
    
    # ===== IoT-Specific Settings =====
    DEVICE_TYPE = "edge"  # "edge" or "gateway" or "cloud"
    MAX_MEMORY_MB = 512  # Maximum memory available (for resource checks)
    MAX_CPU_PERCENT = 80  # Maximum CPU usage before throttling
    
    # ===== Network Settings =====
    CONNECTION_RETRY_ATTEMPTS = 5
    CONNECTION_RETRY_DELAY = 5  # seconds
    CONNECTION_TIMEOUT = 30  # seconds
    HEARTBEAT_INTERVAL = 60  # seconds
    
    # ===== Resource-Constrained Training =====
    BATCH_SIZE = 32  # Smaller batches for edge devices
    LOCAL_EPOCHS = 1  # Minimal epochs to save compute
    MAX_TRAINING_TIME_SEC = 300  # Max training time per round
    
    # ===== Offline Mode =====
    OFFLINE_MODE_ENABLED = True
    OFFLINE_INFERENCE_ENABLED = True
    CACHE_MODEL_LOCALLY = True
    
    # ===== Model Optimization =====
    USE_QUANTIZATION = False  # Can enable for further optimization
    MODEL_COMPRESSION = False  # Can enable to reduce model size
    
    # ===== Data Collection =====
    MAX_SAMPLES_PER_ROUND = 1000  # Limit data processing
    DATA_BUFFER_SIZE = 5000  # Max samples to keep in memory
    
    # ===== Logging =====
    LOG_LEVEL = "INFO"  # "DEBUG", "INFO", "WARNING", "ERROR"
    LOG_TO_FILE = True
    LOG_FILE_PATH = "logs/iot_client.log"
    
    def __repr__(self) -> str:
        """String representation of IoT configuration."""
        return (
            f"IoTEdgeConfig(device={self.DEVICE_TYPE}, "
            f"memory={self.MAX_MEMORY_MB}MB, "
            f"batch={self.BATCH_SIZE})"
        )


class IoTGatewayConfig(DIDSFALConfig):
    """
    Configuration for IoT gateway devices.
    
    Gateways have more resources than edge devices but less than cloud.
    """
    
    DEVICE_TYPE = "gateway"
    MAX_MEMORY_MB = 2048
    MAX_CPU_PERCENT = 90
    
    BATCH_SIZE = 64
    LOCAL_EPOCHS = 2
    MAX_TRAINING_TIME_SEC = 600
    
    CONNECTION_RETRY_ATTEMPTS = 3
    CONNECTION_RETRY_DELAY = 3
    CONNECTION_TIMEOUT = 60

