"""
Plain Federated Learning Client Entry Point

Command-line interface for the standard federated learning client.
"""

import argparse
import flwr as fl

from plain.client_core import DIDSFALClient


def main() -> None:
    """Main entry point for plain federated learning client."""
    parser = argparse.ArgumentParser(description="DIDS-FAL Federated Learning Client")
    parser.add_argument(
        "client_id",
        type=int,
        nargs="?",
        default=0,
        help="Client identifier"
    )
    parser.add_argument(
        "--server",
        type=str,
        default="127.0.0.1:5000",
        help="Server address (IP:PORT)"
    )
    args = parser.parse_args()
    
    client_id = args.client_id
    server_address = args.server
    
    print("=" * 80)
    print(f"DIDS-FAL FEDERATED LEARNING CLIENT {client_id}")
    print("=" * 80)
    print(f"Server Address: {server_address}")
    print("Client will run one FL round and then disconnect.")
    print("=" * 80)
    print(f"\n[Client {client_id}] Connecting to server...")
    print("Client will participate in one training round\n")
    
    # Create client
    client = DIDSFALClient(client_id, server_ip=server_address.split(':')[0])
    
    # Connect to server
    # The client is configured to exit after one round (see client_core.py)
    fl.client.start_client(
        server_address=server_address,
        client=client.to_client()
    )


if __name__ == "__main__":
    main()

