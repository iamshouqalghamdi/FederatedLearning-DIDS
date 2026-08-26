"""
Resource Monitor for IoT Edge Devices
Monitors CPU, memory, and other system resources.
"""

import os
import logging
from typing import Dict, Optional
from dataclasses import dataclass

# Optional dependency - gracefully handle if not available
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    psutil = None


@dataclass
class ResourceStatus:
    """Resource status information."""
    cpu_percent: float
    memory_percent: float
    memory_available_mb: float
    disk_percent: float
    is_healthy: bool
    warnings: list[str]


class ResourceMonitor:
    """
    Monitor system resources for IoT edge devices.
    
    Tracks CPU, memory, disk usage and provides health checks.
    """
    
    def __init__(
        self,
        max_memory_mb: int = 512,
        max_cpu_percent: float = 80.0,
        max_disk_percent: float = 90.0,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize resource monitor.
        
        Args:
            max_memory_mb: Maximum memory in MB before warning
            max_cpu_percent: Maximum CPU usage before warning
            max_disk_percent: Maximum disk usage before warning
            logger: Logger instance (creates new one if None)
        """
        self.max_memory_mb = max_memory_mb
        self.max_cpu_percent = max_cpu_percent
        self.max_disk_percent = max_disk_percent
        self.logger = logger or self._setup_logger()
        
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for resource monitor."""
        logger = logging.getLogger(f"{__name__}.ResourceMonitor")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def get_resource_status(self) -> ResourceStatus:
        """
        Get current resource status.
        
        Returns:
            ResourceStatus object with current metrics
        """
        if not HAS_PSUTIL:
            # Return safe defaults if psutil not available
            return ResourceStatus(
                cpu_percent=0.0,
                memory_percent=0.0,
                memory_available_mb=float('inf'),
                disk_percent=0.0,
                is_healthy=True,
                warnings=["psutil not available, resource monitoring disabled"]
            )
        
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_available_mb = memory.available / (1024 * 1024)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent
            
            # Health checks
            warnings = []
            is_healthy = True
            
            if cpu_percent > self.max_cpu_percent:
                warnings.append(f"High CPU usage: {cpu_percent:.1f}%")
                is_healthy = False
            
            if memory_available_mb < self.max_memory_mb:
                warnings.append(
                    f"Low memory: {memory_available_mb:.1f}MB available"
                )
                is_healthy = False
            
            if disk_percent > self.max_disk_percent:
                warnings.append(f"High disk usage: {disk_percent:.1f}%")
                is_healthy = False
            
            return ResourceStatus(
                cpu_percent=cpu_percent,
                memory_percent=memory_percent,
                memory_available_mb=memory_available_mb,
                disk_percent=disk_percent,
                is_healthy=is_healthy,
                warnings=warnings
            )
            
        except Exception as e:
            self.logger.error(f"Error getting resource status: {e}")
            # Return safe defaults
            return ResourceStatus(
                cpu_percent=0.0,
                memory_percent=0.0,
                memory_available_mb=0.0,
                disk_percent=0.0,
                is_healthy=False,
                warnings=[f"Error monitoring resources: {e}"]
            )
    
    def can_train(self) -> bool:
        """
        Check if device has enough resources to train.
        
        Returns:
            True if resources are sufficient for training
        """
        status = self.get_resource_status()
        
        # Need at least some memory available
        if status.memory_available_mb < self.max_memory_mb * 0.3:
            self.logger.warning("Insufficient memory for training")
            return False
        
        # CPU should not be maxed out
        if status.cpu_percent > self.max_cpu_percent:
            self.logger.warning("CPU usage too high for training")
            return False
        
        return True
    
    def get_resource_summary(self) -> Dict[str, float]:
        """
        Get resource summary as dictionary.
        
        Returns:
            Dictionary with resource metrics
        """
        status = self.get_resource_status()
        return {
            "cpu_percent": status.cpu_percent,
            "memory_percent": status.memory_percent,
            "memory_available_mb": status.memory_available_mb,
            "disk_percent": status.disk_percent,
            "is_healthy": status.is_healthy
        }

