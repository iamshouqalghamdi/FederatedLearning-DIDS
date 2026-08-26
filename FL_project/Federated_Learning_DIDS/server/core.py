"""
DIDS-FAL Federated Learning Server Core

Core implementation of the federated averaging strategy for multiple models (CNN, GRU, AE).
This module contains the strategy logic without CLI entry point.
"""

import json
import time
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
from flwr.common import (
    EvaluateRes,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

from model_utils import get_model_layer_counts
from model_storage import GlobalModelStorage
from device_tracker import DeviceTracker


class MultiModelFedAvg(fl.server.strategy.Strategy):
    """
    Custom strategy for federated averaging of multiple models (CNN, GRU, AE).
    
    Handles concatenated weight format from clients and aggregates each model separately.
    The server waits for clients to connect before starting training rounds.
    """
    
    def __init__(
        self,
        model_storage: Optional[GlobalModelStorage] = None,
        device_tracker: Optional[DeviceTracker] = None
    ):
        """
        Initialize the federated averaging strategy.
        
        Args:
            model_storage: Model storage instance (creates new one if None)
            device_tracker: Device tracker instance (creates new one if None)
        """
        super().__init__()
        self.model_structures = {}
        self.initialized = False
        self.model_storage = model_storage or GlobalModelStorage()
        self.device_tracker = device_tracker or DeviceTracker()
        
        # Try to load existing global model
        self.global_parameters = self.model_storage.load_global_model()
        if self.global_parameters is not None:
            self.initialized = True
            print("[Server] Loaded existing global model")
    
    def initialize_parameters(
        self,
        client_manager: fl.server.client_manager.ClientManager
    ) -> Optional[Parameters]:
        """
        Initialize model parameters from saved global model or clients.
        
        Args:
            client_manager: Client manager instance
            
        Returns:
            Initial parameters if available, None otherwise
        """
        if self.global_parameters is not None:
            return self.global_parameters
        return None
    
    def evaluate(
        self,
        server_round: int,
        parameters: Parameters
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """
        Evaluate model parameters on server side (optional).
        
        Args:
            server_round: Current server round
            parameters: Model parameters to evaluate
            
        Returns:
            None (using client-side evaluation instead)
        """
        return None
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, FitRes]],
        failures: List[Tuple[fl.server.client_proxy.ClientProxy, FitRes]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Aggregate fit results from multiple clients for multiple models.
        
        Args:
            server_round: Current server round
            results: List of (client, fit_result) tuples
            failures: List of failed fit attempts
            
        Returns:
            Tuple of (aggregated_parameters, aggregated_metrics)
        """
        if not results:
            return None, {}
        
        # Extract weights and sample counts
        weights_results = []
        total_samples = 0
        
        for client, fit_res in results:
            num_samples = fit_res.num_examples
            total_samples += num_samples
            weights_results.append((fit_res, num_samples))
            
            # Track device (if metadata available in metrics)
            self._register_client_metadata(client, fit_res, num_samples)
        
        # Convert parameters to numpy arrays
        all_weights = []
        for fit_res, num_samples in weights_results:
            weights = parameters_to_ndarrays(fit_res.parameters)
            all_weights.append((weights, num_samples))
        
        # Split weights by model type and aggregate each separately
        # Clients send weights in order: CNN, GRU, AE
        layer_counts = get_model_layer_counts()
        cnn_end = layer_counts["cnn"]
        gru_end = cnn_end + layer_counts["gru"]
        
        # Separate weights by model
        cnn_weights_list = []
        gru_weights_list = []
        ae_weights_list = []
        
        for weights, num_samples in all_weights:
            cnn_weights_list.append((weights[:cnn_end], num_samples))
            gru_weights_list.append((weights[cnn_end:gru_end], num_samples))
            ae_weights_list.append((weights[gru_end:], num_samples))
        
        # Aggregate each model separately using federated averaging
        aggregated_cnn = self._aggregate_model_weights(cnn_weights_list)
        aggregated_gru = self._aggregate_model_weights(gru_weights_list)
        aggregated_ae = self._aggregate_model_weights(ae_weights_list)
        
        # Concatenate back in the same order: CNN, GRU, AE
        aggregated_all = aggregated_cnn + aggregated_gru + aggregated_ae
        parameters_aggregated = ndarrays_to_parameters(aggregated_all)
        
        # Aggregate metrics from all clients
        metrics_aggregated = self._aggregate_metrics(results)
        
        print(f"[Server Round {server_round}] Aggregated weights from {len(results)} clients "
              f"({total_samples} total samples)")
        
        # Save updated global model
        if parameters_aggregated is not None:
            self.global_parameters = parameters_aggregated
            self.model_storage.save_global_model(parameters_aggregated, round_num=server_round)
            print(f"[Server Round {server_round}] Saved updated global model")
        
        return parameters_aggregated, metrics_aggregated
    
    def _register_client_metadata(
        self,
        client: fl.server.client_proxy.ClientProxy,
        fit_res: FitRes,
        num_samples: int
    ) -> None:
        """
        Register client device metadata if available.
        
        Args:
            client: Client proxy
            fit_res: Fit result from client
            num_samples: Number of samples from this client
        """
        if not fit_res.metrics:
            return
        
        device_id = fit_res.metrics.get("device_id")
        if not device_id:
            return
        
        raw_metadata = fit_res.metrics.get("device_metadata")
        device_metadata = {}
        if isinstance(raw_metadata, str):
            # Decode JSON-encoded metadata from client
            try:
                device_metadata = json.loads(raw_metadata)
            except json.JSONDecodeError:
                device_metadata = {}
        elif isinstance(raw_metadata, dict):
            # Backwards compatibility if a dict is ever sent directly
            device_metadata = raw_metadata

        self.device_tracker.register_device(
            device_id=device_id,
            metadata=device_metadata,
            num_samples=num_samples,
        )
        self.device_tracker.update_device_round(device_id)
    
    def _aggregate_model_weights(
        self,
        weights_list: List[Tuple[List[np.ndarray], int]]
    ) -> List[np.ndarray]:
        """
        Aggregate weights for a single model using weighted averaging.
        
        Args:
            weights_list: List of (weights, num_samples) tuples
            
        Returns:
            Aggregated weights
        """
        if not weights_list:
            return []
        
        num_layers = len(weights_list[0][0])
        aggregated = []
        
        for layer_idx in range(num_layers):
            weighted_sum = None
            total = 0
            for weights, num_samples in weights_list:
                layer_weights = weights[layer_idx]
                if weighted_sum is None:
                    weighted_sum = layer_weights * num_samples
                else:
                    weighted_sum += layer_weights * num_samples
                total += num_samples
            aggregated.append(weighted_sum / total if total > 0 else weighted_sum)
        
        return aggregated
    
    def _aggregate_metrics(
        self,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, FitRes]]
    ) -> Dict[str, Scalar]:
        """
        Aggregate metrics from all clients.
        
        Handles both numeric metrics (averaged) and non-numeric metrics (first value kept).
        
        Args:
            results: List of (client, fit_result) tuples
            
        Returns:
            Dictionary of aggregated metrics
        """
        metrics_aggregated: Dict[str, List[Scalar]] = {}
        for client, fit_res in results:
            if fit_res.metrics:
                for key, value in fit_res.metrics.items():
                    if key not in metrics_aggregated:
                        metrics_aggregated[key] = []
                    metrics_aggregated[key].append(value)
        
        # Post-process metrics:
        # - For numeric metrics, compute the mean
        # - For non-numeric metrics (e.g., strings like device_metadata), keep the first value
        processed: Dict[str, Scalar] = {}
        for key, values in metrics_aggregated.items():
            # Filter numeric values
            numeric_vals = [
                v for v in values
                if isinstance(v, (int, float, np.number))
            ]
            if numeric_vals:
                processed[key] = float(np.mean(numeric_vals))
            else:
                # Non-numeric: just keep the first value (e.g., JSON string metadata)
                processed[key] = values[0]
        
        return processed
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, EvaluateRes]],
        failures: List[Tuple[fl.server.client_proxy.ClientProxy, EvaluateRes]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """
        Aggregate evaluation results.
        
        Args:
            server_round: Current server round
            results: List of (client, evaluate_result) tuples
            failures: List of failed evaluation attempts
            
        Returns:
            Tuple of (aggregated_loss, aggregated_metrics)
        """
        if not results:
            return None, {}
        
        # Aggregate losses and metrics
        total_loss = 0.0
        total_samples = 0
        all_metrics = {}
        
        for client, evaluate_res in results:
            num_samples = evaluate_res.num_examples
            total_samples += num_samples
            total_loss += evaluate_res.loss * num_samples
            
            if evaluate_res.metrics:
                for key, value in evaluate_res.metrics.items():
                    if key not in all_metrics:
                        all_metrics[key] = []
                    all_metrics[key].append(value)
        
        # Calculate weighted average loss
        aggregated_loss = total_loss / total_samples if total_samples > 0 else 0.0
        
        # Calculate average metrics
        aggregated_metrics = {}
        for key, values in all_metrics.items():
            aggregated_metrics[key] = np.mean(values)
        
        return aggregated_loss, aggregated_metrics
    
    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: fl.server.client_manager.ClientManager
    ) -> List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitIns]]:
        """
        Configure the next round of training.
        
        Blocks until at least one client is available, ensuring the server
        only proceeds with rounds when clients are connected.
        
        Args:
            server_round: Current server round
            parameters: Current global parameters
            client_manager: Client manager instance
            
        Returns:
            List of (client, fit_instructions) tuples
        """
        # Block this round until at least one client is available.
        # This makes the server "sleep" here and only proceed with the
        # round when a client is actually connected.
        wait_printed = False
        while True:
            num_available = client_manager.num_available()
            if num_available > 0:
                break
            if not wait_printed:
                print(
                    f"[Server Round {server_round}] No clients available, "
                    "waiting for clients to connect..."
                )
                wait_printed = True
            time.sleep(5.0)

        # Get all available clients
        # min_num_clients=1 ensures we wait if clients disconnect during sampling
        clients = client_manager.sample(
            num_clients=num_available,
            min_num_clients=1
        )
        
        print(f"[Server Round {server_round}] Configuring training for {len(clients)} client(s)")
        
        # Create fit instructions
        fit_ins = []
        for client in clients:
            fit_ins.append((client, fl.common.FitIns(parameters, {})))
        
        return fit_ins
    
    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: fl.server.client_manager.ClientManager
    ) -> List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateIns]]:
        """
        Configure the evaluation round.
        
        Args:
            server_round: Current server round
            parameters: Current global parameters
            client_manager: Client manager instance
            
        Returns:
            List of (client, evaluate_instructions) tuples
        """
        # Only evaluate if clients are available
        num_available = client_manager.num_available()
        
        if num_available == 0:
            return []
        
        # Evaluate on all available clients
        clients = client_manager.sample(
            num_clients=num_available,
            min_num_clients=1
        )
        
        # Create evaluate instructions
        eval_ins = []
        for client in clients:
            eval_ins.append((client, fl.common.EvaluateIns(parameters, {})))
        
        return eval_ins

