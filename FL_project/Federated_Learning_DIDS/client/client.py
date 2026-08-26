"""
DIDS-FAL Federated Learning Client (Backwards-Compatible Entry Point)

This file is kept for backwards compatibility.
For new code, use client.plain.main or client.plain.client_core.DIDSFALClient directly.
"""

# Handle both absolute and relative imports for backwards compatibility
try:
    # Try absolute import first (when run as module or from parent package)
    from client.plain.client_core import DIDSFALClient, build_datasets
    from client.plain.main import main
except ImportError:
    # Fall back to relative import (when run as script from client/ directory)
    from plain.client_core import DIDSFALClient, build_datasets
    from plain.main import main

__all__ = ["DIDSFALClient", "build_datasets", "main"]

# Re-export for backwards compatibility
if __name__ == "__main__":
    main()
