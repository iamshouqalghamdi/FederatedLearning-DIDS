"""
Device Tracker for IoT Network
Tracks connected IoT devices, their status, and metadata.
"""

import json
import time
import os

from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from collections import defaultdict


@dataclass
class DeviceStatus:
    """Device status information."""
    device_id: str
    device_name: str
    device_type: str
    last_seen: float
    connection_count: int
    total_samples: int
    rounds_participated: int
    is_online: bool
    metadata: Dict


class DeviceTracker:
    """
    Tracks IoT devices in the federated learning network.
    
    Features:
    - Device registration
    - Connection tracking
    - Statistics collection
    - Health monitoring
    """
    
    def __init__(self, tracker_file: str = "server/device_tracker.json"):
        """
        Initialize device tracker.
        
        Args:
            tracker_file: Path to tracker file for persistence
        """
        self.tracker_file = tracker_file
        self.devices: Dict[str, DeviceStatus] = {}
        self._load_tracker()
    
    def _load_tracker(self) -> None:
        """Load device tracker from file."""
        if os.path.exists(self.tracker_file):
            try:
                with open(self.tracker_file, 'r') as f:
                    data = json.load(f)
                    for device_id, device_data in data.items():
                        self.devices[device_id] = DeviceStatus(**device_data)
            except Exception as e:
                print(f"Error loading tracker: {e}")
    
    def _save_tracker(self) -> None:
        """Save device tracker to file."""
        try:
            os.makedirs(os.path.dirname(self.tracker_file), exist_ok=True)
            with open(self.tracker_file, 'w') as f:
                data = {
                    device_id: asdict(status)
                    for device_id, status in self.devices.items()
                }
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving tracker: {e}")
    
    def register_device(
        self,
        device_id: str,
        metadata: Dict,
        num_samples: int = 0
    ) -> None:
        """
        Register or update device information.
        
        Args:
            device_id: Device identifier
            metadata: Device metadata
            num_samples: Number of samples from this device
        """
        current_time = time.time()
        
        if device_id in self.devices:
            # Update existing device
            device = self.devices[device_id]
            device.last_seen = current_time
            device.connection_count += 1
            device.total_samples += num_samples
            device.metadata.update(metadata)
            device.is_online = True
        else:
            # Register new device
            self.devices[device_id] = DeviceStatus(
                device_id=device_id,
                device_name=metadata.get("device_name", "unknown"),
                device_type=metadata.get("device_type", "edge"),
                last_seen=current_time,
                connection_count=1,
                total_samples=num_samples,
                rounds_participated=0,
                is_online=True,
                metadata=metadata
            )
            print(f"[Device Tracker] Registered new device: {device_id}")
        
        self._save_tracker()
    
    def update_device_round(self, device_id: str) -> None:
        """
        Update device participation in a round.
        
        Args:
            device_id: Device identifier
        """
        if device_id in self.devices:
            self.devices[device_id].rounds_participated += 1
            self._save_tracker()
    
    def mark_offline(self, timeout_seconds: int = 300) -> None:
        """
        Mark devices as offline if not seen recently.
        
        Args:
            timeout_seconds: Timeout for considering device offline
        """
        current_time = time.time()
        for device in self.devices.values():
            if current_time - device.last_seen > timeout_seconds:
                device.is_online = False
    
    def get_online_devices(self) -> List[DeviceStatus]:
        """
        Get list of online devices.
        
        Returns:
            List of online device statuses
        """
        self.mark_offline()
        return [d for d in self.devices.values() if d.is_online]
    
    def get_device_statistics(self) -> Dict:
        """
        Get overall device statistics.
        
        Returns:
            Dictionary with statistics
        """
        self.mark_offline()
        
        online_devices = [d for d in self.devices.values() if d.is_online]
        device_types = defaultdict(int)
        total_samples = 0
        total_rounds = 0
        
        for device in self.devices.values():
            device_types[device.device_type] += 1
            total_samples += device.total_samples
            total_rounds += device.rounds_participated
        
        return {
            "total_devices": len(self.devices),
            "online_devices": len(online_devices),
            "offline_devices": len(self.devices) - len(online_devices),
            "device_types": dict(device_types),
            "total_samples": total_samples,
            "total_rounds": total_rounds,
            "avg_samples_per_device": (
                total_samples / len(self.devices) if self.devices else 0
            )
        }
    
    def get_device_info(self, device_id: str) -> Optional[DeviceStatus]:
        """
        Get information for a specific device.
        
        Args:
            device_id: Device identifier
            
        Returns:
            DeviceStatus if found, None otherwise
        """
        return self.devices.get(device_id)

