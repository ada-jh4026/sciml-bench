from abc import ABC, abstractmethod

import torch
from torch import nn


def make_mlp(hidden_dim, num_layers, activation):
    activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}
    if activation.lower() not in activations:
        raise ValueError(f"Unknown activation: {activation}")
    if hidden_dim < 1 or num_layers < 1:
        raise ValueError("hidden_dim and num_layers must be positive")
    layers = []
    for i in range(num_layers):
        layers.extend(
            [nn.Linear(1 if i == 0 else hidden_dim, hidden_dim), activations[activation.lower()]()]
        )
    return nn.Sequential(*layers, nn.Linear(hidden_dim, 1))


class BaseModel(nn.Module, ABC):
    """Models produce raw outputs. The problem owns the boundary conditions."""

    def __init__(self, domain, num_subdomains):
        super().__init__()
        if num_subdomains < 1 or domain[0] >= domain[1]:
            raise ValueError("Expected a positive subdomain count and increasing domain")
        self.domain = domain
        self.num_subdomains = num_subdomains

    @abstractmethod
    def forward(self, x):
        """Map (points, 1) coordinates to (points, 1) raw predictions."""

    def get_subdomain_bounds(self):
        # A global network uses equal bins for quotas and diagnostics.
        edges = torch.linspace(*self.domain, self.num_subdomains + 1, dtype=torch.float64)
        return list(zip(edges[:-1].tolist(), edges[1:].tolist()))

    def get_window_weights(self, x):
        return torch.ones_like(x)
