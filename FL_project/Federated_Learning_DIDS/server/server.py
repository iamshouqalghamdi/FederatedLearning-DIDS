"""
DIDS-FAL Federated Learning Server (Backwards-Compatible Entry Point)

This file is kept for backwards compatibility.
For new code, use server.app.main() or server.core.MultiModelFedAvg directly.
"""

# Handle both absolute and relative imports for backwards compatibility
try:
    # Try absolute import first (when run as module or from parent package)
    from server.app import main
    from server.core import MultiModelFedAvg
except ImportError:
    # Fall back to relative import (when run as script from server/ directory)
    from app import main
    from core import MultiModelFedAvg

__all__ = ["main", "MultiModelFedAvg"]

# Re-export for backwards compatibility
if __name__ == "__main__":
    main()
