"""
Connection Manager for IoT Edge Devices
Handles resilient connections, retries, and network errors.
"""

import time
import logging
from typing import Optional, Callable, Any
from functools import wraps

import flwr as fl


class ConnectionManager:
    """
    Manages resilient connections to the federated learning server.
    
    Handles:
    - Automatic reconnection on failures
    - Network timeout handling
    - Retry logic with exponential backoff
    - Connection health monitoring
    """
    
    def __init__(
        self,
        server_address: str,
        max_retries: int = 5,
        retry_delay: float = 5.0,
        timeout: int = 30,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize connection manager.
        
        Args:
            server_address: Server address (IP:PORT)
            max_retries: Maximum retry attempts
            retry_delay: Initial delay between retries (seconds)
            timeout: Connection timeout (seconds)
            logger: Logger instance (creates new one if None)
        """
        self.server_address = server_address
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.logger = logger or self._setup_logger()
        self.connection_attempts = 0
        self.last_connection_time: Optional[float] = None
        
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for connection manager."""
        logger = logging.getLogger(f"{__name__}.ConnectionManager")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def connect_with_retry(
        self,
        client: fl.client.Client,
        max_rounds: Optional[int] = None
    ) -> bool:
        """
        Connect to server with automatic retry on failure.
        
        Args:
            client: Flower client instance
            max_rounds: Maximum number of FL rounds (None for unlimited)
            
        Returns:
            True if connection successful, False otherwise
        """
        for attempt in range(self.max_retries):
            try:
                self.logger.info(
                    f"Connection attempt {attempt + 1}/{self.max_retries} "
                    f"to {self.server_address}"
                )
                
                # Attempt connection
                # Note: In this Flower version, ClientConfig is not available
                # The number of rounds is controlled by the server
                fl.client.start_client(
                    server_address=self.server_address,
                    client=client
                )
                
                # If we get here, connection was successful
                self.connection_attempts = 0
                self.last_connection_time = time.time()
                self.logger.info("Successfully connected to server")
                return True
                
            except Exception as e:
                self.connection_attempts += 1
                self.logger.warning(
                    f"Connection attempt {attempt + 1} failed: {e}"
                )
                
                if attempt < self.max_retries - 1:
                    # Exponential backoff
                    delay = self.retry_delay * (2 ** attempt)
                    self.logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    self.logger.error(
                        f"Failed to connect after {self.max_retries} attempts"
                    )
                    return False
        
        return False
    
    def is_connected(self) -> bool:
        """
        Check if currently connected (based on last connection time).
        
        Returns:
            True if recently connected, False otherwise
        """
        if self.last_connection_time is None:
            return False
        
        # Consider connected if last connection was within timeout period
        time_since_connection = time.time() - self.last_connection_time
        return time_since_connection < self.timeout * 2
    
    def get_connection_stats(self) -> dict:
        """
        Get connection statistics.
        
        Returns:
            Dictionary with connection stats
        """
        return {
            "server_address": self.server_address,
            "connection_attempts": self.connection_attempts,
            "last_connection_time": self.last_connection_time,
            "is_connected": self.is_connected()
        }


def retry_on_network_error(
    max_retries: int = 3,
    delay: float = 1.0,
    exceptions: tuple = (ConnectionError, TimeoutError, OSError)
):
    """
    Decorator to retry function calls on network errors.
    
    Args:
        max_retries: Maximum retry attempts
        delay: Delay between retries (seconds)
        exceptions: Tuple of exceptions to catch and retry
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt < max_retries - 1:
                        time.sleep(delay * (attempt + 1))
                        continue
                    else:
                        raise e
            return None
        return wrapper
    return decorator

