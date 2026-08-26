"""
IoT Federated Learning Client Entry Point

Command-line interface for the IoT-optimized federated learning client.
"""

import argparse
from iot.iot_client import IoTFederatedClient


def main() -> None:
    """Main entry point for IoT federated learning client."""
    parser = argparse.ArgumentParser(description="IoT Federated Learning Client")
    parser.add_argument(
        "--device-id",
        type=str,
        help="Device ID (auto-generated if not provided)"
    )
    parser.add_argument(
        "--server",
        type=str,
        default="127.0.0.1:5000",
        help="Server address"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["persistent", "continuous", "single"],
        default="single",
        help="Connection mode: persistent (stays connected), continuous (periodic cycles), single (one-time)"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=3600,
        help="Interval between cycles (seconds, for continuous mode)"
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="Maximum FL rounds (None for unlimited)"
    )
    args = parser.parse_args()
    
    # Create IoT client
    client = IoTFederatedClient(
        device_id=args.device_id,
        server_address=args.server
    )
    
    if args.mode == "persistent":
        # Persistent connection - stays connected and participates in rounds
        client.run_persistent(max_rounds=args.max_rounds)
    elif args.mode == "continuous":
        # Continuous mode - connects periodically, trains, then disconnects
        client.run_continuous(
            interval_seconds=args.interval,
            max_rounds_per_cycle=args.max_rounds
        )
    else:
        # Single connection
        client.connect(max_rounds=args.max_rounds)


if __name__ == "__main__":
    main()

