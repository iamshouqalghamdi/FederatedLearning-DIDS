"""
DIDS-FAL Federated Learning Server Package
"""

from .core import MultiModelFedAvg
from .app import main

__all__ = ["MultiModelFedAvg", "main"]

