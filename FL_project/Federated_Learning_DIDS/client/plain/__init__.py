"""
Plain Federated Learning Client Package

Contains the standard federated learning client implementation without IoT-specific features.
"""

from plain.client_core import DIDSFALClient, build_datasets

__all__ = ["DIDSFALClient", "build_datasets"]

