"""
DIDS-FAL Federated Learning Server Application

Command-line interface and server startup logic.
"""

import argparse
import flwr as fl

from core import MultiModelFedAvg
from model_storage import GlobalModelStorage
from device_tracker import DeviceTracker


def create_strategy(
    model_dir: str = "server/models"
) -> MultiModelFedAvg:
    """
    Create and configure the federated learning strategy.
    
    Args:
        model_dir: Directory for model storage
        
    Returns:
        Configured MultiModelFedAvg strategy instance
    """
    model_storage = GlobalModelStorage(save_dir=model_dir)
    device_tracker = DeviceTracker()
    
    strategy = MultiModelFedAvg(
        model_storage=model_storage,
        device_tracker=device_tracker
    )
    
    return strategy


def main() -> None:
    """Main entry point for federated learning server."""
    parser = argparse.ArgumentParser(description="DIDS-FAL Federated Learning Server")
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Number of FL rounds (default: unlimited, runs continuously)"
    )
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="server/models",
        help="Model storage directory"
    )
    args = parser.parse_args()
    
    # Create strategy
    strategy = create_strategy(model_dir=args.model_dir)
    
    # Determine number of rounds (use very large number for continuous operation)
    num_rounds = args.rounds if args.rounds is not None else 999999
    
    # Print startup information
    print("=" * 80)
    print("DIDS-FAL FEDERATED LEARNING SERVER")
    print("=" * 80)
    print(f"Server Address: 0.0.0.0:{args.port}")
    if args.rounds is None:
        print("FL Rounds: UNLIMITED (continuous operation)")
    else:
        print(f"FL Rounds: {args.rounds}")
    print(f"Model Directory: {args.model_dir}")
    print("=" * 80)
    print("\n[Server] Running continuously - waiting for clients to connect...")
    print("Clients can connect anytime to upload weights and download global model")
    print("Server will stay active and accept new clients at any time")
    print("Server will wait for clients before starting training rounds\n")
    
    # Start server with continuous operation
    fl.server.start_server(
        server_address=f"0.0.0.0:{args.port}",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy
    )


if __name__ == "__main__":
    main()

