import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path=None):
    """Merge a partial YAML file or replay a run's complete config.json."""
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG:
        path = Path(path)
        source = path.read_text(encoding="utf-8-sig")
        overrides = json.loads(source) if path.suffix == ".json" else yaml.safe_load(source)
        if "run_id" in overrides:
            # Discard the previous run's timings, versions, ID and status.
            return {key: overrides[key] for key in config}
        _merge_config(config, overrides)
    # PyYAML interprets scientific notation such as 1e-3 as a string.
    config["training"]["lr"] = float(config["training"]["lr"])
    return config


def _merge_config(config, overrides):
    for key, value in overrides.items():
        if key not in config:
            raise ValueError(f"Unknown config key: {key}")
        if isinstance(config[key], dict):
            unknown = value.keys() - config[key].keys()
            if unknown:
                raise ValueError(f"Unknown keys in {key}: {sorted(unknown)}")
            config[key].update(value)
        else:
            config[key] = value


def seed_everything(seed, num_threads=1):
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def derivative(y, x):
    # Each output depends only on its own row of x.
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def solution_and_residual(model, problem, points):
    """Use a fresh leaf on each call, including repeated L-BFGS closures."""
    x = points.detach().requires_grad_(True)
    u = problem.solution(model, x)
    u_x = derivative(u, x)
    u_xx = derivative(u_x, x)
    return u, u_x, problem.pde_residual(x, u, u_x, u_xx)


def interval_masks(x, bounds):
    """Count overlaps in both supports. Each shared bin edge goes to the right."""
    x = np.asarray(x).reshape(-1, 1)
    left, right = np.asarray(bounds).T
    return (x >= left) & ((x < right) | ((x == right) & (right == right.max())))
