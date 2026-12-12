import csv
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..models import build_model
from ..problems import build_problem
from ..samplers import build_sampler
from .utils import ROOT, count_parameters, interval_masks, seed_everything, solution_and_residual


def loss_terms(model, problem, points):
    _, _, residual = solution_and_residual(model, problem, points)
    pde_loss = residual.square().mean()
    bc_loss = points.new_zeros(())
    if problem.bc_mode == "soft":
        ends = points.new_tensor(problem.domain).reshape(2, 1)
        target = points.new_tensor(problem.boundary_values()).reshape(2, 1)
        bc_loss = (model(ends) - target).square().mean()
    return pde_loss, bc_loss


def evaluate(model, problem, points, grid, center_fraction):
    """Training losses and independent errors, all at the same parameter state."""
    model.eval()
    pde, bc = loss_terms(model, problem, points)
    pred, _, residual = solution_and_residual(model, problem, grid)
    exact = problem.exact_solution(grid)
    error = (pred.detach() - exact).abs()
    # Use grid indices to include both center endpoints despite roundoff in x.
    middle = (len(grid) - 1) / 2
    center = (torch.arange(len(grid), dtype=grid.dtype) - middle).abs() <= middle * center_fraction
    metrics = {
        "pde_loss": pde.item(),
        "bc_loss": bc.item(),
        "val_pde_loss": residual.detach().square().mean().item(),
        "rel_l2": (error.norm() / exact.norm()).item(),
        "max_err": error.max().item(),
        "center_max_err": error[center].max().item(),
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError(f"Non-finite evaluation: {metrics}")
    arrays = {
        "x": grid.numpy().ravel(),
        "u_exact": exact.numpy().ravel(),
        "u_pred": pred.detach().numpy().ravel(),
        "residual": residual.detach().numpy().ravel(),
        "abs_error": error.numpy().ravel(),
    }
    model.train()
    return metrics, arrays


def sample_record(step, points, info, bounds, duration):
    x = points.detach().numpy().ravel()
    counts = interval_masks(x, bounds).sum(axis=0)
    return {
        "steps": step,
        "x_colloc": x,
        "adaptive": info.get("adaptive", False),
        "quota_counts": info.get("quota_counts", np.zeros_like(counts)),
        "counts": counts,
        "min_max_ratio": counts.min() / counts.max(),
        "min_fraction": counts.min() / len(x),
        "sampling_time_sec": duration,
    }


def save_results(directory, arrays, model, grid, bounds, history):
    masks = interval_masks(arrays["x"], bounds)
    errors = [arrays["abs_error"][mask] for mask in masks.T]
    np.savez(
        directory / "final_eval.npz",
        **arrays,
        subdomain_bounds=bounds,
        window_weights=model.get_window_weights(grid).detach().numpy(),
        local_max_err=[e.max() for e in errors],
        local_l2=[np.linalg.norm(e) for e in errors],
    )
    columns = {key: np.stack([row[key] for row in history]) for key in history[0]}
    # Truncated outer supports receive fewer points even under perfectly uniform sampling.
    a, b = model.domain
    expected = columns["x_colloc"].shape[1] * (bounds[:, 1] - bounds[:, 0]) / (b - a)
    np.savez(
        directory / "sampling_history.npz",
        subdomain_bounds=bounds,
        uniform_expected_counts=expected,
        **columns,
    )


def train(config, runs_dir=ROOT / "runs"):
    """Run one seed on CPU in float64 and return its artifact directory."""
    t = config["training"]
    group, seed = config["exp_group"], config["seed"]
    if not group or Path(group).name != group or group == "..":
        raise ValueError("exp_group must be a single directory name")
    if t["adam_steps"] < 1 or t["lbfgs_steps"] < 0 or min(t["num_points"], t["eval_every"]) < 1:
        raise ValueError(
            "Need positive adam_steps, num_points, eval_every and nonnegative lbfgs_steps"
        )
    if not 0 < t["center_fraction"] <= 1 or t["bc_weight"] < 0 or t["lr"] <= 0:
        raise ValueError("Check center_fraction, bc_weight and lr")

    rng = seed_everything(seed, t["num_threads"])
    problem = build_problem(config["problem"])
    model = build_model(config["model"], problem.domain).double()
    grid = problem.validation_grid()
    bounds = np.asarray(model.get_subdomain_bounds())
    if not interval_masks(grid.numpy(), bounds).any(axis=0).all():
        raise ValueError("A subdomain has no validation points on the fixed 1001-point grid")
    sampler = build_sampler(config["sampler"], bounds)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_seed{seed}"
    directory = Path(runs_dir) / group / run_id
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        **config,
        "run_id": run_id,
        "num_parameters": count_parameters(model),
        "device": "cpu",
        "dtype": "float64",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "status": "running",
    }

    def write_config():
        temp = directory / "config.tmp"
        temp.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        temp.replace(directory / "config.json")

    write_config()
    print(f"Run {directory} | parameters={metadata['num_parameters']}", flush=True)
    try:
        elapsed, sampling_time = _fit(directory, model, problem, sampler, grid, bounds, rng, t)
    except (Exception, KeyboardInterrupt):
        metadata["status"] = "failed"
        write_config()
        raise
    metadata.update(
        status="completed",
        total_wall_time_sec=elapsed,
        total_sampling_time_sec=sampling_time,
        sampling_time_ratio=sampling_time / elapsed,
    )
    write_config()
    return directory


def _fit(directory, model, problem, sampler, grid, bounds, rng, t):
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])

    def closure():
        optimizer.zero_grad(set_to_none=True)
        pde, bc = loss_terms(model, problem, points)
        loss = pde + t["bc_weight"] * bc
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        return loss

    history = []
    sampling_time = 0.0
    total_steps = t["adam_steps"] + t["lbfgs_steps"]
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        # Start before the first draw. Exclude optimizer setup and final serialization.
        start = perf_counter()
        for step in range(total_steps + 1):
            if step < t["adam_steps"] and sampler.should_resample(step):
                draw_start = perf_counter()
                points, info = sampler.sample(model, problem, step, t["num_points"], rng)
                duration = perf_counter() - draw_start
                sampling_time += duration
                history.append(sample_record(step, points, info, bounds, duration))

            if step % t["eval_every"] == 0 or step in (t["adam_steps"], total_steps):
                metrics, arrays = evaluate(model, problem, points, grid, t["center_fraction"])
                metrics["loss"] = metrics["pde_loss"] + t["bc_weight"] * metrics["bc_loss"]
                elapsed = perf_counter() - start
                row = dict(
                    step=step, wall_time_sec=elapsed, **metrics, sampling_time_sec=sampling_time
                )
                if step == 0:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(
                    f"step={step:5d} pde={metrics['pde_loss']:.3e} bc={metrics['bc_loss']:.3e} "
                    f"rel_l2={metrics['rel_l2']:.3e} wall={elapsed:.3f}s sample={sampling_time:.3f}s",
                    flush=True,
                )

            if step == total_steps:
                break
            if step == t["adam_steps"]:
                optimizer = torch.optim.LBFGS(
                    model.parameters(), max_iter=1, line_search_fn="strong_wolfe"
                )
            optimizer.step(closure)

    save_results(directory, arrays, model, grid, bounds, history)
    return elapsed, sampling_time
