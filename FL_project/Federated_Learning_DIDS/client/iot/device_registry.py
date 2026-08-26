"""
Device Registry for IoT Edge Devices
Manages device identification, authentication, and metadata.
"""

import os
import json
import hashlib
import platform
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class DeviceInfo:
    """Device information and metadata."""
    device_id: str
    device_name: str
    device_type: str  # "edge", "gateway", "cloud"
    platform: str
    architecture: str
    os_version: str
    python_version: str
    registered_at: str
    last_seen: str
    firmware_version: str = "1.0.0"
    capabilities: Dict[str, Any] = None
    
    def __post_init__(self):
        """Initialize default values."""
        if self.capabilities is None:
            self.capabilities = {
                "training": True,
                "inference": True,
                "offline_mode": True
            }


class DeviceRegistry:
    """
    Manages device registration and identification.
    
    Handles:
    - Device ID generation and persistence
    - Device metadata collection
    - Authentication tokens
    - Device capabilities
    """
    
    def __init__(self, registry_file: str = "client/device_registry.json"):
        """
        Initialize device registry.
        
        Args:
            registry_file: Path to registry file for persistence
        """
        self.registry_file = registry_file
        self.device_info: Optional[DeviceInfo] = None
        self._load_or_create_registry()
    
    def _load_or_create_registry(self) -> None:
        """Load existing registry or create new device info."""
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, 'r') as f:
                    data = json.load(f)
                    self.device_info = DeviceInfo(**data)
                    # Update last seen
                    self.device_info.last_seen = datetime.now().isoformat()
                    self._save_registry()
            except Exception as e:
                print(f"Error loading registry: {e}, creating new device")
                self._create_new_device()
        else:
            self._create_new_device()
    
    def _create_new_device(self) -> None:
        """Create new device registration."""
        device_id = self._generate_device_id()
        
        self.device_info = DeviceInfo(
            device_id=device_id,
            device_name=platform.node() or f"iot_device_{device_id[:8]}",
            device_type="edge",
            platform=platform.system(),
            architecture=platform.machine(),
            os_version=platform.version(),
            python_version=platform.python_version(),
            registered_at=datetime.now().isoformat(),
            last_seen=datetime.now().isoformat()
        )
        
        self._save_registry()
        print(f"[Device Registry] Created new device: {device_id}")
    
    def _generate_device_id(self) -> str:
        """
        Generate unique device ID based on hardware.
        
        Returns:
            Unique device identifier
        """
        # Use MAC address and machine ID to generate unique device ID
        try:
            import uuid
            mac = ':'.join(['{:02x}'.format((uuid.getnode() >> elements) & 0xff)
                          for elements in range(0, 2*6, 2)][::-1])
            machine_id = platform.node()
            combined = f"{mac}_{machine_id}"
            device_id = hashlib.sha256(combined.encode()).hexdigest()[:16]
            return device_id
        except Exception:
            # Fallback to random ID
            import random
            return f"{random.randint(100000, 999999)}"
    
    def _save_registry(self) -> None:
        """Save device registry to file."""
        try:
            os.makedirs(os.path.dirname(self.registry_file), exist_ok=True)
            with open(self.registry_file, 'w') as f:
                json.dump(asdict(self.device_info), f, indent=2)
        except Exception as e:
            print(f"Error saving registry: {e}")
    
    def get_device_id(self) -> str:
        """
        Get device ID.
        
        Returns:
            Device identifier
        """
        return self.device_info.device_id if self.device_info else "unknown"
    
    def get_device_info(self) -> DeviceInfo:
        """
        Get device information.
        
        Returns:
            DeviceInfo object
        """
        if self.device_info:
            self.device_info.last_seen = datetime.now().isoformat()
            self._save_registry()
        return self.device_info
    
    def update_capabilities(self, capabilities: Dict[str, Any]) -> None:
        """
        Update device capabilities.
        
        Args:
            capabilities: Dictionary of capability flags
        """
        if self.device_info:
            self.device_info.capabilities.update(capabilities)
            self._save_registry()
    
    def get_device_metadata(self) -> Dict[str, Any]:
        """
        Get device metadata for server registration.
        
        Returns:
            Dictionary with device metadata
        """
        if not self.device_info:
            return {}
        
        return {
            "device_id": self.device_info.device_id,
            "device_name": self.device_info.device_name,
            "device_type": self.device_info.device_type,
            "platform": self.device_info.platform,
            "architecture": self.device_info.architecture,
            "firmware_version": self.device_info.firmware_version,
            "capabilities": self.device_info.capabilities,
            "registered_at": self.device_info.registered_at,
            "last_seen": self.device_info.last_seen
        }

