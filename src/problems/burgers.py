import math

import torch

from .base import BaseProblem


class Burgers1D(BaseProblem):
    domain = (-1.0, 1.0)

    def __init__(self, nu=0.03, bc_mode="hard"):
        super().__init__(bc_mode)
        if not math.isfinite(nu) or nu <= 0:
            raise ValueError("nu must be positive and finite")
        self.nu = nu

    def exact_solution(self, x):
        return -torch.tanh(x / (2 * self.nu))

    def pde_residual(self, x, u, u_x, u_xx):
        return u * u_x - self.nu * u_xx

    def boundary_values(self):
        left = math.tanh(1 / (2 * self.nu))
        return left, -left

    def hard_bc_ansatz(self, x, raw_out):
        left, right = self.boundary_values()
        return (1 - x) / 2 * left + (1 + x) / 2 * right + (1 - x.square()) * raw_out
