"""
model.py - MLP Softmax architecture for M x K routing decisions
===============================================================
Multi-layer perceptron that predicts path-selection probabilities for each flow.
Output: probability matrix pi in R^(M x K), Softmax over the K dimension.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class RoutingMLP(nn.Module):
    """
    MLP that predicts path-selection probabilities for multi-flow routing.

    Architecture:
        Input (feat_dim) -> [Linear -> BatchNorm -> ReLU -> Dropout] x num_layers
                         -> Linear (M * K) -> Reshape (M, K) -> Softmax (dim K)

    Parameters
    ----------
    feat_dim : int
        Input feature vector dimension.
    M : int
        Number of data flows.
    K : int
        Number of candidate paths per flow.
    hidden_dims : list of int
        Number of neurons in each hidden layer.
    dropout : float
        Dropout rate.
    """

    def __init__(
        self,
        feat_dim: int,
        M: int,
        K: int,
        hidden_dims: List[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()

        self.M = M
        self.K = K
        self.feat_dim = feat_dim

        if hidden_dims is None:
            hidden_dims = [128, 64]

        # Build hidden layers
        layers = []
        in_dim = feat_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        self.hidden = nn.Sequential(*layers)

        # Output layer: M * K logits
        self.output_layer = nn.Linear(in_dim, M * K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, feat_dim)

        Returns
        -------
        probs : torch.Tensor, shape (batch, M, K)
            Softmax probabilities per flow.
        """
        h = self.hidden(x)
        logits = self.output_layer(h)  # (batch, M*K)
        logits = logits.view(-1, self.M, self.K)  # (batch, M, K)
        probs = F.softmax(logits, dim=2)  # Softmax over K dimension
        return probs

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict the optimal routing decision (argmax).

        Returns
        -------
        routing : torch.Tensor, shape (batch, M), dtype long
        """
        self.eval()
        with torch.no_grad():
            probs = self.forward(x)
            routing = torch.argmax(probs, dim=2)
        return routing

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits before Softmax, shape (batch, M, K)."""
        h = self.hidden(x)
        logits = self.output_layer(h)
        return logits.view(-1, self.M, self.K)


def create_model(config: dict, feat_dim: int) -> RoutingMLP:
    """Instantiate a RoutingMLP from config."""
    M = config['flows']['num_flows']
    K = config['flows']['num_paths']
    hidden_dims = config['ml']['hidden_dims']
    dropout = config['ml'].get('dropout', 0.1)

    model = RoutingMLP(
        feat_dim=feat_dim,
        M=M,
        K=K,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    return model


if __name__ == '__main__':
    # Architecture smoke-test
    feat_dim = 84  # Example: M=4, K=3, 6 features/path + 6 global
    M, K = 4, 3
    batch_size = 8

    model = RoutingMLP(feat_dim, M, K, hidden_dims=[128, 64], dropout=0.1)
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    x = torch.randn(batch_size, feat_dim)
    probs = model(x)
    print(f"\nInput shape:  {x.shape}")
    print(f"Output shape: {probs.shape}")
    print(f"Sum over K (should be ~1.0): {probs.sum(dim=2)}")

    # Test predict
    routing = model.predict(x)
    print(f"Routing shape:  {routing.shape}")
    print(f"Sample routing: {routing[0]}")
