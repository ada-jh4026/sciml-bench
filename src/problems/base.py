from abc import ABC, abstractmethod

import torch


class BaseProblem(ABC):
    """Each input and solution has shape (number of points, 1)."""

    domain: tuple[float, float]

    def __init__(self, bc_mode="hard"):
        if bc_mode not in ("hard", "soft"):
            raise ValueError("bc_mode must be 'hard' or 'soft'")
        self.bc_mode = bc_mode

    @abstractmethod
    def exact_solution(self, x):
        """Return the analytical solution."""

    @abstractmethod
    def pde_residual(self, x, u, u_x, u_xx):
        """Return the signed pointwise residual."""

    def boundary_values(self):
        return 0.0, 0.0

    @abstractmethod
    def hard_bc_ansatz(self, x, raw_out):
        """Impose both Dirichlet conditions exactly."""

    def solution(self, model, x):
        raw_out = model(x)
        return self.hard_bc_ansatz(x, raw_out) if self.bc_mode == "hard" else raw_out

    def validation_grid(self, dtype=torch.float64):
        return torch.linspace(*self.domain, 1001, dtype=dtype).reshape(-1, 1)
