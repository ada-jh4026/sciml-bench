import math

import numpy as np
import torch

from .base import uniform_points
from .global_rad import GlobalRADSampler


class SubdomainQuotaRADSampler(GlobalRADSampler):
    """Reserve uniform points in each support, then fill the rest by global RAD."""

    def __init__(self, subdomain_bounds=None, min_quota_ratio=0.4, **rad_options):
        super().__init__(**rad_options)
        if not 0 <= min_quota_ratio <= 1:
            raise ValueError("min_quota_ratio must be in [0, 1]")
        self.subdomain_bounds = subdomain_bounds
        self.min_quota_ratio = min_quota_ratio

    def sample(self, model, problem, step, num_points, rng):
        if step < self.warmup_steps or self.min_quota_ratio == 0:
            return super().sample(model, problem, step, num_points, rng)

        bounds = self.subdomain_bounds
        if bounds is None:
            bounds = model.get_subdomain_bounds()
        reserved = math.ceil(num_points * self.min_quota_ratio)
        per_domain, extra = divmod(reserved, len(bounds))
        quotas = np.full(len(bounds), per_domain, dtype=np.int64)
        if extra:  # Avoid always giving the leftover points to the leftmost domains.
            quotas[rng.choice(len(bounds), extra, replace=False)] += 1
        parts = [
            uniform_points(model, interval, count, rng)
            for interval, count in zip(bounds, quotas)
            if count
        ]
        if reserved < num_points:
            rad, _ = super().sample(model, problem, step, num_points - reserved, rng)
            parts.append(rad)
        return torch.cat(parts), {"adaptive": reserved < num_points, "quota_counts": quotas}
