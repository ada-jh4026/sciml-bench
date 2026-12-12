from abc import ABC, abstractmethod

import torch


def uniform_points(model, bounds, count, rng):
    values = rng.uniform(*bounds, size=(count, 1))
    return next(model.parameters()).new_tensor(values)


class BaseSampler(ABC):
    def __init__(self, resample_every=50, warmup_steps=0):
        if resample_every < 1 or warmup_steps < 0:
            raise ValueError("Need resample_every >= 1 and warmup_steps >= 0")
        self.resample_every = resample_every
        self.warmup_steps = warmup_steps

    def should_resample(self, step):
        # step counts completed Adam updates. Start a new round exactly at warmup.
        offset = self.warmup_steps if step >= self.warmup_steps else 0
        return (step - offset) % self.resample_every == 0

    @abstractmethod
    def sample(self, model, problem, step, num_points, rng):
        """Return a fresh (num_points, 1) tensor and graph-free diagnostics."""
