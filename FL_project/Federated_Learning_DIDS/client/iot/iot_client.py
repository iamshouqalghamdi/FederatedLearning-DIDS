"""
IoT-Enhanced Federated Learning Client

Optimized for edge devices with connection resilience and resource monitoring.
Wraps the plain federated learning client with IoT-specific features.
"""

import os
import time
import logging
from typing import Optional, Dict, Any

import flwr as fl

from client.plain.client_core import DIDSFALClient
from iot.iot_config import IoTEdgeConfig
from iot.connection_manager import ConnectionManager
from iot.resource_monitor import ResourceMonitor
from iot.device_registry import DeviceRegistry


class IoTFederatedClient:
    """
    IoT-optimized federated learning client.
    
    Features:
    - Automatic reconnection on network failures
    - Resource monitoring and throttling
    - Device registration and authentication
    - Offline mode support
    - Health monitoring
    """
    
    def __init__(
        self,
        device_id: Optional[str] = None,
        server_address: str = "127.0.0.1:5000",
        config: Optional[IoTEdgeConfig] = None,
        enable_monitoring: bool = True
    ):
        """
        Initialize IoT federated learning client.
        
        Args:
            device_id: Device identifier (auto-generated if None)
            server_address: Server address (IP:PORT)
            config: IoT configuration (uses default if None)
            enable_monitoring: Enable resource monitoring
        """
        # Configuration - MUST be initialized before _setup_logging()
        self.config = config or IoTEdgeConfig()
        self.server_address = server_address
        
        # Setup logging (needs self.config) - called AFTER config initialization
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Device registry - use actual file location
        registry_file = "client/device_registry.json"
        self.device_registry = DeviceRegistry(registry_file=registry_file)
        if device_id:
            # Override device ID if provided
            self.device_registry.device_info.device_id = device_id
        
        self.device_id = self.device_registry.get_device_id()
        self.logger.info(f"Initialized IoT client for device: {self.device_id}")
        
        # Resource monitoring
        self.resource_monitor = None
        if enable_monitoring:
            self.resource_monitor = ResourceMonitor(
                max_memory_mb=self.config.MAX_MEMORY_MB,
                max_cpu_percent=self.config.MAX_CPU_PERCENT
            )
        
        # Connection manager
        self.connection_manager = ConnectionManager(
            server_address=server_address,
            max_retries=self.config.CONNECTION_RETRY_ATTEMPTS,
            retry_delay=self.config.CONNECTION_RETRY_DELAY,
            timeout=self.config.CONNECTION_TIMEOUT,
            logger=self.logger
        )
        
        # Create underlying FL client
        self.fl_client = DIDSFALClient(
            client_id=int(self.device_id, 16) % 10000,  # Convert to int
            server_ip=server_address.split(':')[0],
            config=self.config
        )
        
        # Add device metadata to client config
        self._register_device_metadata()
    
    def _setup_logging(self) -> None:
        """Setup logging for IoT client."""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(log_format))
        
        # File handler if configured
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, self.config.LOG_LEVEL))
        root_logger.addHandler(console_handler)
        
        if self.config.LOG_TO_FILE:
            os.makedirs(os.path.dirname(self.config.LOG_FILE_PATH), exist_ok=True)
            file_handler = logging.FileHandler(self.config.LOG_FILE_PATH)
            file_handler.setFormatter(logging.Formatter(log_format))
            root_logger.addHandler(file_handler)
    
    def _register_device_metadata(self) -> None:
        """Register device metadata with the FL client."""
        device_metadata = self.device_registry.get_device_metadata()
        # Store metadata for sending to server
        self.fl_client.device_metadata = device_metadata
    
    def check_resources(self) -> bool:
        """
        Check if device has sufficient resources.
        
        Returns:
            True if resources are sufficient
        """
        if not self.resource_monitor:
            return True
        
        status = self.resource_monitor.get_resource_status()
        
        if not status.is_healthy:
            self.logger.warning(f"Resource warnings: {status.warnings}")
            return False
        
        return self.resource_monitor.can_train()
    
    def connect(self, max_rounds: Optional[int] = None) -> bool:
        """
        Connect to server with automatic retry.
        
        Args:
            max_rounds: Maximum FL rounds (None for unlimited, stays connected)
            
        Returns:
            True if connection successful
        """
        # Check resources before connecting
        if not self.check_resources():
            self.logger.warning(
                "Insufficient resources, but attempting connection anyway"
            )
        
        # Convert NumPyClient to Client
        client = self.fl_client.to_client()
        
        # Connect with retry
        return self.connection_manager.connect_with_retry(
            client=client,
            max_rounds=max_rounds
        )
    
    def run_persistent(
        self,
        max_rounds: Optional[int] = None
    ) -> None:
        """
        Run client in persistent connection mode.
        
        Client stays connected to the server and participates in training rounds
        as they are initiated by the server. This is suitable for always-on devices.
        
        Args:
            max_rounds: Maximum FL rounds (None for unlimited)
        """
        self.logger.info(
            "Starting persistent connection mode - client will stay connected"
        )
        
        try:
            # Connect and stay connected
            success = self.connect(max_rounds=max_rounds)
            
            if success:
                self.logger.info("Persistent connection established")
            else:
                self.logger.error("Failed to establish persistent connection")
                
        except KeyboardInterrupt:
            self.logger.info("Stopped by user")
        except Exception as e:
            self.logger.error(f"Error in persistent mode: {e}")
            raise
    
    def run_continuous(
        self,
        interval_seconds: int = 3600,
        max_rounds_per_cycle: Optional[int] = None
    ) -> None:
        """
        Run client in continuous mode (for IoT devices).
        
        Connects periodically, trains, then disconnects.
        Suitable for battery-powered or resource-constrained devices.
        
        Args:
            interval_seconds: Time between connection cycles (seconds)
            max_rounds_per_cycle: Max FL rounds per connection cycle
        """
        self.logger.info(
            f"Starting continuous mode (interval: {interval_seconds}s)"
        )
        
        cycle = 0
        while True:
            cycle += 1
            self.logger.info(f"=== Connection Cycle {cycle} ===")
            
            try:
                # Check resources
                if not self.check_resources():
                    self.logger.warning(
                        "Skipping cycle due to insufficient resources"
                    )
                    time.sleep(interval_seconds)
                    continue
                
                # Connect and train
                success = self.connect(max_rounds=max_rounds_per_cycle)
                
                if success:
                    self.logger.info("Cycle completed successfully")
                else:
                    self.logger.warning("Cycle failed, will retry next interval")
                
            except KeyboardInterrupt:
                self.logger.info("Stopped by user")
                break
            except Exception as e:
                self.logger.error(f"Error in cycle {cycle}: {e}")
            
            # Wait before next cycle
            self.logger.info(f"Waiting {interval_seconds}s before next cycle...")
            time.sleep(interval_seconds)
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get client status information.
        
        Returns:
            Dictionary with status information
        """
        status = {
            "device_id": self.device_id,
            "server_address": self.server_address,
            "device_info": self.device_registry.get_device_metadata(),
            "connection_stats": self.connection_manager.get_connection_stats()
        }
        
        if self.resource_monitor:
            status["resources"] = self.resource_monitor.get_resource_summary()
        
        return status
    
    def run_offline_inference(self, X: Any) -> Dict[str, Any]:
        """
        Run inference using local models (offline mode).
        
        Args:
            X: Input data for inference
            
        Returns:
            Dictionary with predictions from all models
        """
        if not self.config.OFFLINE_INFERENCE_ENABLED:
            raise ValueError("Offline inference is not enabled")
        
        self.logger.info("Running offline inference")
        
        # Prepare data
        X_cnn = X.reshape(X.shape[0], X.shape[1], 1) if len(X.shape) == 2 else X
        
        # Get predictions
        cnn_pred = self.fl_client.cnn.predict(X_cnn, verbose=0)
        gru_pred = self.fl_client.gru.predict(X_cnn, verbose=0)  # Simplified
        ae_recon = self.fl_client.ae.predict(X, verbose=0)
        
        # Fusion
        fusion_scores = self.fl_client.fusion_engine.fuse_predictions(
            cnn_pred.flatten(),
            gru_pred.flatten(),
            (ae_recon - X).mean(axis=1)  # Simplified AE scores
        )
        
        return {
            "cnn": cnn_pred,
            "gru": gru_pred,
            "ae": ae_recon,
            "fusion": fusion_scores
        }

