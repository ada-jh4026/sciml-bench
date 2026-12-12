import numpy as np
import torch

from ..engine.utils import solution_and_residual
from .base import uniform_points
from .uniform import UniformSampler


class GlobalRADSampler(UniformSampler):
    def __init__(
        self,
        resample_every=50,
        warmup_steps=200,
        candidate_pool_size=2000,
        k=1.0,
        c=1.0,
        grad_alpha=0.0,
    ):
        super().__init__(resample_every, warmup_steps)
        if candidate_pool_size < 1 or min(k, c, grad_alpha) < 0:
            raise ValueError("Need a positive candidate pool and nonnegative k, c, grad_alpha")
        self.candidate_pool_size = candidate_pool_size
        self.k, self.c, self.grad_alpha = k, c, grad_alpha

    def probabilities(self, scores):
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite RAD scores")
        peak = scores.max()
        if peak == 0:
            return np.full(scores.size, 1 / scores.size)
        # Rescaling before raising to k cancels in the mean and avoids overflow.
        powered = (scores / peak) ** self.k
        weights = powered / powered.mean() + self.c
        return weights / weights.sum()

    @torch.enable_grad()
    def _scores(self, model, problem, candidates):
        # Spatial derivatives require autograd. Only the detached scores escape.
        _, u_x, residual = solution_and_residual(model, problem, candidates)
        scores = residual.detach().abs() + self.grad_alpha * u_x.detach().abs()
        return scores.cpu().numpy().ravel()

    def sample(self, model, problem, step, num_points, rng):
        if step < self.warmup_steps:
            return super().sample(model, problem, step, num_points, rng)
        pool = uniform_points(model, problem.domain, self.candidate_pool_size, rng)
        p = self.probabilities(self._scores(model, problem, pool))
        # Prefer distinct points. A sparse distribution (c=0) may require repeats.
        ids = rng.choice(len(pool), num_points, replace=np.count_nonzero(p) < num_points, p=p)
        return pool[ids].detach(), {"adaptive": True}
