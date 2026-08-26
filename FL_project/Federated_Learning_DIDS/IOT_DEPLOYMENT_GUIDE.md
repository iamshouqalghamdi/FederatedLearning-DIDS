# IoT Network Deployment Guide

## Overview

This federated learning system is designed for IoT edge devices connecting to a global server. The system includes:

- **Edge Devices**: Resource-constrained IoT devices running lightweight clients
- **Global Server**: Cloud server aggregating models from all edge devices
- **Resilient Connections**: Automatic reconnection and retry logic
- **Resource Monitoring**: CPU, memory, and network monitoring
- **Device Tracking**: Registration and health monitoring of all devices

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Global Server                        │
│  - Model Aggregation                                    │
│  - Device Tracking                                      │
│  - Health Monitoring                                    │
└─────────────────────────────────────────────────────────┘
                          ▲
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
┌───────▼──────┐  ┌───────▼──────┐  ┌───────▼──────┐
│  Edge Device │  │  Edge Device │  │  Edge Device │
│      #1      │  │      #2      │  │      #N      │
│              │  │              │  │              │
│ - Local      │  │ - Local      │  │ - Local      │
│   Training   │  │   Training   │  │   Training   │
│ - Offline    │  │ - Offline    │  │ - Offline    │
│   Inference  │  │   Inference  │  │   Inference  │
└──────────────┘  └──────────────┘  └──────────────┘
```

## Key Features for IoT

### 1. Connection Resilience
- Automatic reconnection on network failures
- Exponential backoff retry logic
- Connection timeout handling
- Health monitoring

### 2. Resource Management
- CPU and memory monitoring
- Training throttling when resources are low
- Configurable resource limits
- Battery-aware operation

### 3. Offline Capabilities
- Local model storage
- Offline inference mode
- Model caching
- Graceful degradation

### 4. Device Management
- Automatic device registration
- Device metadata tracking
- Connection statistics
- Health status monitoring

## Installation

### Server Setup

```bash
# Install dependencies
pip install flwr numpy tensorflow psutil

# Start server
python server/server.py --port 5000 --rounds 10
```

### Edge Device Setup

```bash
# Install dependencies (minimal for edge devices)
pip install flwr numpy tensorflow psutil

# For very resource-constrained devices, consider:
# - TensorFlow Lite for mobile/edge
# - Model quantization
# - Reduced precision training
```

## Usage

### Starting the Global Server

```bash
cd server
python server.py --port 5000 --rounds 10 --model-dir server/models
```

The server will:
- Listen for connections on port 5000
- Track all connected devices
- Aggregate models from edge devices
- Save global models periodically

### Running Edge Devices

#### Option 1: Single Connection

```bash
cd client
python iot_client.py --server <SERVER_IP>:5000
```

#### Option 2: Continuous Mode (Recommended for IoT)

```bash
# Connect every hour, run 1 FL round per cycle
python iot_client.py \
    --server <SERVER_IP>:5000 \
    --continuous \
    --interval 3600 \
    --max-rounds 1
```

#### Option 3: Custom Device ID

```bash
python iot_client.py \
    --device-id my-device-001 \
    --server <SERVER_IP>:5000 \
    --continuous
```

## Configuration

### Edge Device Configuration

Edit `client/iot_config.py` to customize:

```python
class IoTEdgeConfig(DIDSFALConfig):
    # Resource limits
    MAX_MEMORY_MB = 512
    MAX_CPU_PERCENT = 80
    
    # Network settings
    CONNECTION_RETRY_ATTEMPTS = 5
    CONNECTION_RETRY_DELAY = 5  # seconds
    CONNECTION_TIMEOUT = 30
    
    # Training settings
    BATCH_SIZE = 32  # Smaller for edge devices
    LOCAL_EPOCHS = 1
    MAX_TRAINING_TIME_SEC = 300
    
    # Offline mode
    OFFLINE_MODE_ENABLED = True
    OFFLINE_INFERENCE_ENABLED = True
```

## Deployment Scenarios

### Scenario 1: Battery-Powered Sensors

```python
# Very conservative settings
config = IoTEdgeConfig()
config.BATCH_SIZE = 16
config.LOCAL_EPOCHS = 1
config.CONNECTION_RETRY_ATTEMPTS = 3
config.MAX_TRAINING_TIME_SEC = 60

# Connect once per day
client = IoTFederatedClient(config=config)
client.run_continuous(interval_seconds=86400, max_rounds_per_cycle=1)
```

### Scenario 2: Gateway Devices

```python
# More resources available
from iot_config import IoTGatewayConfig

config = IoTGatewayConfig()
config.BATCH_SIZE = 64
config.LOCAL_EPOCHS = 2

# Connect every hour
client = IoTFederatedClient(config=config)
client.run_continuous(interval_seconds=3600, max_rounds_per_cycle=2)
```

### Scenario 3: Always-On Edge Devices

```python
# Continuous connection
client = IoTFederatedClient()
client.connect()  # Stays connected
```

## Offline Inference

Edge devices can run inference locally without server connection:

```python
from iot_client import IoTFederatedClient

client = IoTFederatedClient()

# Load local models
client.fl_client.load_local_models()

# Run inference offline
predictions = client.run_offline_inference(X_test)

# Access individual model predictions
cnn_pred = predictions['cnn']
fusion_pred = predictions['fusion']
```

## Monitoring

### Server-Side Monitoring

The server tracks:
- Number of connected devices
- Device types (edge, gateway, cloud)
- Total samples processed
- Rounds participated
- Device health status

View statistics:
```python
from server.device_tracker import DeviceTracker

tracker = DeviceTracker()
stats = tracker.get_device_statistics()
print(f"Online devices: {stats['online_devices']}")
print(f"Total samples: {stats['total_samples']}")
```

### Client-Side Monitoring

```python
# Get client status
status = client.get_status()
print(f"Device ID: {status['device_id']}")
print(f"Resources: {status['resources']}")
print(f"Connection: {status['connection_stats']}")
```

## Network Requirements

### Minimum Requirements
- **Bandwidth**: ~1-10 MB per FL round (depends on model size)
- **Latency**: < 5 seconds for reliable operation
- **Reliability**: Handles intermittent connectivity

### Recommended
- **Bandwidth**: 10+ MB per FL round
- **Latency**: < 1 second
- **Reliability**: Stable connection preferred

## Security Considerations

### Current Implementation
- Device registration and tracking
- Differential privacy on updates
- Local model storage

### Recommended Additions
1. **TLS/SSL Encryption**: Encrypt all communications
2. **Device Authentication**: Token-based authentication
3. **Secure Storage**: Encrypt local models
4. **Access Control**: Whitelist device IDs

## Troubleshooting

### Connection Issues

```python
# Check connection status
status = client.get_status()
if not status['connection_stats']['is_connected']:
    print("Not connected, retrying...")
    client.connect()
```

### Resource Issues

```python
# Check resources before training
if not client.check_resources():
    print("Insufficient resources, skipping training")
```

### Model Loading Issues

```python
# Force reload models
client.fl_client.load_local_models()
```

## Best Practices

1. **Start with Continuous Mode**: Better for battery-powered devices
2. **Monitor Resources**: Check CPU/memory before training
3. **Use Offline Inference**: Reduce server dependency
4. **Configure Retries**: Adjust based on network reliability
5. **Monitor Device Health**: Track connection statistics

## Example: Complete IoT Deployment

```python
# edge_device.py
from iot_client import IoTFederatedClient
from iot_config import IoTEdgeConfig

# Configure for edge device
config = IoTEdgeConfig()
config.MAX_MEMORY_MB = 256  # Very constrained
config.BATCH_SIZE = 16
config.LOCAL_EPOCHS = 1

# Create client
client = IoTFederatedClient(
    server_address="your-server.com:5000",
    config=config
)

# Run in continuous mode (connects every 6 hours)
client.run_continuous(
    interval_seconds=21600,  # 6 hours
    max_rounds_per_cycle=1
)
```

## File Structure

```
project/
├── server/
│   ├── server.py              # Main server
│   ├── device_tracker.py      # Device tracking
│   ├── model_storage.py       # Model persistence
│   └── models/                 # Global models
│
└── client/
    ├── iot_client.py          # IoT-optimized client
    ├── client.py              # Base FL client
    ├── iot_config.py          # IoT configuration
    ├── connection_manager.py   # Connection handling
    ├── resource_monitor.py    # Resource monitoring
    ├── device_registry.py     # Device registration
    └── models/                # Local models
```

## Next Steps

1. **Deploy Server**: Set up on cloud infrastructure
2. **Configure Edge Devices**: Adjust configs for your hardware
3. **Test Connectivity**: Verify network connectivity
4. **Monitor Deployment**: Track device health and model performance
5. **Scale Up**: Add more edge devices gradually

