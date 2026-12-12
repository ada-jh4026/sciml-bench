import math

import torch

from .base import BaseProblem


class Multiscale1D(BaseProblem):
    domain = (-1.0, 1.0)

    def __init__(self, omega1=math.pi, omega2=8 * math.pi, bc_mode="hard"):
        super().__init__(bc_mode)
        if omega2 == 0:
            raise ValueError("omega2 must be nonzero for residual scaling")
        # The solution is odd, so checking x = 1 also checks x = -1.
        if not math.isclose(math.sin(omega1) + 0.5 * math.sin(omega2), 0, abs_tol=1e-10):
            raise ValueError("Frequencies violate zero Dirichlet data. Try multiples of pi.")
        self.omega1, self.omega2 = omega1, omega2

    def exact_solution(self, x):
        return torch.sin(self.omega1 * x) + 0.5 * torch.sin(self.omega2 * x)

    def pde_residual(self, x, u, u_x, u_xx):
        w1, w2 = self.omega1, self.omega2
        f = -(w1**2) * torch.sin(w1 * x) - 0.5 * w2**2 * torch.sin(w2 * x)
        return (u_xx - f) / w2**2

    def hard_bc_ansatz(self, x, raw_out):
        return (1 - x.square()) * raw_out
