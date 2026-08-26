"""
IoT-Enhanced Federated Learning Client (Backwards-Compatible Entry Point)

This file is kept for backwards compatibility.
For new code, use client.iot.main or client.iot.iot_client.IoTFederatedClient directly.
"""

# Handle both absolute and relative imports for backwards compatibility
try:
    # Try absolute import first (when run as module or from parent package)
    from client.iot.iot_client import IoTFederatedClient
    from client.iot.main import main
except ImportError:
    # Fall back to relative import (when run as script from client/ directory)
    from iot.iot_client import IoTFederatedClient
    from iot.main import main

__all__ = ["IoTFederatedClient", "main"]

# Re-export for backwards compatibility
if __name__ == "__main__":
    main()
