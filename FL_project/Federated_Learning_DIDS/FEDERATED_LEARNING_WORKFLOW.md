# Federated Learning Workflow

## Overview

This implementation follows the standard federated learning workflow where:
1. **Server** maintains and saves the global model
2. **Clients** connect anytime to upload their weights
3. **Server** aggregates weights and updates the global model
4. **Server** distributes the updated global model to clients
5. **Clients** save their local models for offline use

## Server Workflow

### 1. Server Startup
```bash
python server/server.py --rounds 10 --port 5000 --model-dir server/models
```

- Server loads existing global model if available
- If no model exists, waits for clients to provide initial weights
- Server stays running, accepting client connections

### 2. Model Storage
- **Location**: `server/models/`
- **Files**:
  - `global_model_latest.npz` - Latest global model (always updated)
  - `global_model_round_N.npz` - Versioned models per round

### 3. Aggregation Process
1. Client connects and uploads weights
2. Server aggregates weights using Federated Averaging (weighted by sample count)
3. Server updates global model
4. Server saves global model to disk
5. Server sends updated global model to client

## Client Workflow

### 1. Client Connection
```python
python client/client.py <client_id>
```

- Client can connect **anytime** (server must be running)
- Client receives latest global model from server
- Client loads local models if they exist

### 2. Local Training
1. Client receives global model weights
2. Client sets local models to global weights
3. Client trains locally on its data
4. Client applies differential privacy to updates
5. Client uploads updated weights to server

### 3. Model Storage (Client)
- **Location**: `client/models/client_<id>/`
- **Files**:
  - `cnn_model.h5` - Local CNN model
  - `gru_model.h5` - Local GRU model
  - `ae_model.h5` - Local Autoencoder model

### 4. Offline Use
- Clients save models after each training round
- Models can be used offline for local inference
- When reconnecting, clients load saved models

## Complete Workflow Example

### Step 1: Start Server
```bash
# Terminal 1
cd server
python server.py --rounds 10
```

Server output:
```
[Server] Waiting for clients to connect...
[Server] Loaded existing global model  # If model exists
```

### Step 2: Start Clients (can be anytime)
```bash
# Terminal 2 - Client 0
cd client
python client.py 0

# Terminal 3 - Client 1 (can start later)
cd client
python client.py 1
```

### Step 3: Training Round
1. **Client connects** → Receives global model
2. **Client trains** → Updates local models
3. **Client uploads** → Sends weights to server
4. **Server aggregates** → Updates global model
5. **Server saves** → Persists global model
6. **Client receives** → Gets updated global model
7. **Client saves** → Stores local models

### Step 4: Reconnection
- Clients can disconnect and reconnect anytime
- On reconnect, client receives latest global model
- Client can continue training from where it left off

## Key Features

### ✅ Persistent Global Model
- Server saves global model after each aggregation
- Model persists across server restarts
- Clients always get latest version

### ✅ Local Model Storage
- Clients save models after training
- Models available for offline inference
- Faster startup on reconnect

### ✅ Anytime Connection
- Clients can connect/disconnect freely
- Server handles multiple clients asynchronously
- No need to coordinate client connections

### ✅ Differential Privacy
- Client updates are protected with DP
- Privacy budget tracked per round
- Configurable epsilon/delta

## File Structure

```
project/
├── server/
│   ├── server.py              # Main server
│   ├── model_storage.py       # Model save/load utilities
│   ├── model_utils.py         # Weight splitting utilities
│   └── models/                # Global model storage
│       ├── global_model_latest.npz
│       └── global_model_round_*.npz
│
└── client/
    ├── client.py              # Main client
    ├── config.py              # Configuration
    ├── cnn_model.py           # CNN model
    ├── gru_model.py           # GRU model
    ├── autoencoder_model.py   # AE model
    └── models/                # Local model storage
        └── client_*/
            ├── cnn_model.h5
            ├── gru_model.h5
            └── ae_model.h5
```

## Configuration

Edit `client/config.py` to adjust:
- `LOCAL_EPOCHS`: Training epochs per round
- `BATCH_SIZE`: Batch size for training
- `EPSILON`, `DELTA`: Privacy parameters
- `CLIPPING_NORM`: Gradient clipping norm

## Usage Tips

1. **Start server first** - Server must be running before clients connect
2. **Multiple clients** - Can run multiple clients simultaneously
3. **Reconnection** - Clients can reconnect anytime to get latest model
4. **Model persistence** - Models are saved automatically
5. **Offline inference** - Use saved local models for predictions

## Example: Continuous Learning

```python
# Client can run in a loop, reconnecting periodically
while True:
    # Connect to server
    client = DIDSFALClient(client_id=0)
    fl.client.start_numpy_client(
        server_address="127.0.0.1:5000",
        client=client
    )
    
    # Use local models for inference
    predictions = client.cnn.predict(X_test)
    
    # Wait before next round
    time.sleep(3600)  # 1 hour
```

This workflow ensures:
- ✅ Global model is always saved and up-to-date
- ✅ Clients can connect anytime
- ✅ Local models are preserved for offline use
- ✅ Federated learning continues seamlessly

