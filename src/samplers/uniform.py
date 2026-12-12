from .base import BaseSampler, uniform_points


class UniformSampler(BaseSampler):
    def sample(self, model, problem, step, num_points, rng):
        return uniform_points(model, problem.domain, num_points, rng), {"adaptive": False}
