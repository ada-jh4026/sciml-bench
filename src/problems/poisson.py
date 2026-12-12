import math

import torch

from .base import BaseProblem


class Poisson1D(BaseProblem):
    domain = (0.0, 1.0)

    def exact_solution(self, x):
        return torch.sin(math.pi * x)

    def pde_residual(self, x, u, u_x, u_xx):
        return -u_xx - math.pi**2 * torch.sin(math.pi * x)

    def hard_bc_ansatz(self, x, raw_out):
        return x * (1 - x) * raw_out
