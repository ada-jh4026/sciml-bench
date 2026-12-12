import math

import torch
from torch import nn

from .base import BaseModel, make_mlp


class FBPINN(BaseModel):
    def __init__(
        self,
        domain=(-1.0, 1.0),
        hidden_dim=16,
        num_layers=2,
        activation="tanh",
        num_subdomains=4,
        overlap_ratio=1.9,
    ):
        super().__init__(domain, num_subdomains)
        if not math.isfinite(overlap_ratio) or overlap_ratio <= 1:
            raise ValueError("overlap_ratio must exceed 1 to avoid uncovered points")
        a, b = domain
        n = num_subdomains
        # Put the two outer centers at the endpoints. This also keeps their
        # flat extensions outside the PDE interior for wide overlaps.
        centers = torch.linspace(a, b, n, dtype=torch.float64)
        if n == 1:
            centers.fill_((a + b) / 2)
        self.register_buffer("centers", centers)
        spacing = (b - a) / max(1, n - 1)
        self.h = overlap_ratio * spacing / 2
        self.nets = nn.ModuleList(make_mlp(hidden_dim, num_layers, activation) for _ in range(n))

    def get_subdomain_bounds(self):
        a, b = self.domain
        return [(max(a, mu - self.h), min(b, mu + self.h)) for mu in self.centers.tolist()]

    def _local_coords(self, x):
        return (x.reshape(-1, 1) - self.centers.to(x)) / self.h

    def _weights(self, local):
        if self.num_subdomains == 1:
            s = local * 0
        else:
            s = torch.cat(
                (local[:, :1].clamp(0, 1), local[:, 1:-1].clamp(-1, 1), local[:, -1:].clamp(-1, 0)),
                dim=1,
            )
        windows = (0.5 * (1 + torch.cos(math.pi * s))).square()
        # At |s|=1 the value and both derivatives vanish. Explicit zeros also
        # remove floating-point sin(pi) terms in the second backward pass.
        windows = torch.where(s.abs() < 1, windows, 0.0)
        return windows / windows.sum(dim=1, keepdim=True)

    def get_window_weights(self, x):
        return self._weights(self._local_coords(x))

    def forward(self, x):
        local = self._local_coords(x)
        outputs = torch.cat([net(local[:, j : j + 1]) for j, net in enumerate(self.nets)], dim=1)
        return (self._weights(local) * outputs).sum(dim=1, keepdim=True)
