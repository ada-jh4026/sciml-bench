import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.engine.trainer import train
from src.engine.utils import derivative, load_config, seed_everything
from src.models import FBPINN, SinglePINN
from src.problems import Burgers1D, Multiscale1D, Poisson1D
from src.samplers import GlobalRADSampler, SubdomainQuotaRADSampler


@pytest.mark.parametrize(
    "problem",
    [
        Poisson1D(),
        Multiscale1D(),
        Multiscale1D(2 * math.pi, 12 * math.pi),
        *[Burgers1D(nu) for nu in (0.1, 0.05, 0.03, 0.02, 0.01)],
    ],
)
def test_exact_residual_and_boundaries(problem):
    x = problem.validation_grid().requires_grad_()
    assert x.shape == (1001, 1)
    u = problem.exact_solution(x)
    u_x = derivative(u, x)
    residual = problem.pde_residual(x, u, u_x, derivative(u_x, x))
    assert residual.abs().max().item() < 1e-4
    ends = x[[0, -1]]
    expected = x.new_tensor(problem.boundary_values()).reshape(2, 1)
    torch.testing.assert_close(u[[0, -1]], expected, rtol=0, atol=1e-12)
    hard = problem.hard_bc_ansatz(ends, torch.full_like(ends, 3.5))
    torch.testing.assert_close(hard, expected, rtol=0, atol=0)


@pytest.mark.parametrize("n", [2, 4, 8])
def test_windows_and_second_order_backprop(n):
    seed_everything(11)
    model = FBPINN(num_subdomains=n).double()
    problem = Burgers1D()
    x = problem.validation_grid().requires_grad_()
    w = model.get_window_weights(x)
    assert w.shape == (1001, n)
    assert (w >= 0).all()
    assert (w.sum(dim=1) - 1).abs().max().item() < 1e-6
    for j, (lo, hi) in enumerate(model.get_subdomain_bounds()):
        # Differentiating the sum over windows would only test a constant.
        value = w[:, j : j + 1]
        first = derivative(value, x)
        second = derivative(first, x)
        outside = (x < lo) | (x > hi)
        for field in (value, first, second):
            assert torch.isfinite(field).all()
            assert torch.all(field[outside] == 0)

    u = problem.solution(model, x)
    u_xx = derivative(derivative(u, x), x)
    u_xx.square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert (param.grad != 0).all(), name


def test_rad_distribution_and_detachment():
    rng = seed_everything(7)
    model = SinglePINN(domain=(0, 1)).double()
    sampler = GlobalRADSampler(warmup_steps=0, k=2, c=0.25, grad_alpha=0.5)
    s = np.array([0.0, 2.0, 3.0])
    weights = s**2 / np.mean(s**2) + 0.25
    np.testing.assert_allclose(sampler.probabilities(s), weights / weights.sum())
    np.testing.assert_allclose(sampler.probabilities(s * 0), np.full(3, 1 / 3))
    x, info = sampler.sample(model, Poisson1D(), 0, 16, rng)
    assert info["adaptive"] and x.shape == (16, 1)
    assert not x.requires_grad and x.grad_fn is None
    assert all(p.grad is None for p in model.parameters())


def test_rad_uses_physical_gradient():
    # Identity raw output and hard Poisson ansatz give u = x^2(1-x).
    sampler = GlobalRADSampler(grad_alpha=0.3)
    x = torch.linspace(0, 1, 11, dtype=torch.float64).reshape(-1, 1)
    scores = sampler._scores(torch.nn.Identity(), Poisson1D(), x)
    residual = 6 * x - 2 - math.pi**2 * torch.sin(math.pi * x)
    expected = residual.abs() + 0.3 * (2 * x - 3 * x.square()).abs()
    np.testing.assert_allclose(scores, expected.numpy().ravel(), atol=1e-12)


@pytest.mark.parametrize("ratio", [0.0, 0.4, 1.0])
def test_quota_in_equal_bins(ratio):
    rng = seed_everything(5)
    model = SinglePINN(num_subdomains=4).double()
    sampler = SubdomainQuotaRADSampler(min_quota_ratio=ratio, warmup_steps=0)
    x, info = sampler.sample(model, Burgers1D(), 0, 37, rng)
    assert x.shape == (37, 1)
    counts, _ = np.histogram(x.numpy(), bins=4, range=(-1, 1))
    quotas = info.get("quota_counts", np.zeros(4))
    assert quotas.sum() == math.ceil(37 * ratio)
    assert np.ptp(quotas) <= 1
    assert np.all(counts >= quotas)


@pytest.mark.parametrize(
    "problem, model, sampler",
    [
        ("poisson_1d", "single_pinn", "uniform"),
        ("multiscale_1d", "fbpinn", "global_rad"),
        ("burgers_1d", "fbpinn", "subdomain_quota_rad"),
    ],
)
def test_train_30_steps(tmp_path, problem, model, sampler):
    config = load_config()
    config["problem"]["name"] = problem
    config["model"].update(name=model, hidden_dim=8, num_subdomains=4)
    config["sampler"].update(
        name=sampler, warmup_steps=5, resample_every=5, candidate_pool_size=128, min_quota_ratio=0.4
    )
    config["training"].update(adam_steps=30, eval_every=10, num_points=40)
    directory = train(config, runs_dir=tmp_path)
    assert directory.parent == tmp_path / config["exp_group"]
    assert {p.name for p in directory.iterdir()} == {
        "config.json",
        "metrics.csv",
        "final_eval.npz",
        "sampling_history.npz",
    }
    meta = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and meta["num_parameters"] > 0
    assert 0 < meta["total_sampling_time_sec"] <= meta["total_wall_time_sec"]
    assert 0 < meta["sampling_time_ratio"] <= 1
    metrics = pd.read_csv(directory / "metrics.csv")
    assert {
        "step",
        "wall_time_sec",
        "pde_loss",
        "bc_loss",
        "rel_l2",
        "max_err",
        "center_max_err",
    } <= set(metrics)
    assert list(metrics.step) == [0, 10, 20, 30]
    assert np.isfinite(metrics.to_numpy()).all()
    assert metrics.wall_time_sec.is_monotonic_increasing
    assert (metrics.bc_loss == 0).all()
    assert metrics.wall_time_sec.iloc[-1] == pytest.approx(meta["total_wall_time_sec"])

    with np.load(directory / "final_eval.npz") as final:
        assert all(np.isfinite(final[key]).all() for key in final.files)
        a = 0 if problem == "poisson_1d" else -1
        np.testing.assert_allclose(final["x"], np.linspace(a, 1, 1001), atol=1e-14)
        err = np.abs(final["u_pred"] - final["u_exact"])
        np.testing.assert_allclose(final["abs_error"], err)
        assert metrics.rel_l2.iloc[-1] == pytest.approx(
            np.linalg.norm(err) / np.linalg.norm(final["u_exact"])
        )
        assert metrics.center_max_err.iloc[-1] == pytest.approx(err[400:601].max())
        assert metrics.max_err.iloc[-1] == pytest.approx(err.max())
        assert metrics.val_pde_loss.iloc[-1] == pytest.approx(np.mean(final["residual"] ** 2))
        assert final["local_max_err"].shape == final["local_l2"].shape == (4,)
        np.testing.assert_allclose(final["window_weights"].sum(axis=1), 1, atol=1e-6)

    with np.load(directory / "sampling_history.npz") as history:
        assert all(np.isfinite(history[key]).all() for key in history.files)
        np.testing.assert_array_equal(history["steps"], np.arange(0, 30, 5))
        assert not history["adaptive"][0]
        assert np.all(history["adaptive"][1:] == (sampler != "uniform"))
        x = history["x_colloc"]
        assert x.shape == (6, 40)
        assert ((a <= x) & (x <= 1)).all()
        counts = history["counts"]
        for j, (lo, hi) in enumerate(history["subdomain_bounds"]):
            np.testing.assert_array_equal(counts[:, j], ((lo <= x) & (x < hi)).sum(axis=1))
            assert history["uniform_expected_counts"][j] == pytest.approx(40 * (hi - lo) / (1 - a))
        np.testing.assert_allclose(history["min_max_ratio"], counts.min(1) / counts.max(1))
        np.testing.assert_allclose(history["min_fraction"], counts.min(1) / x.shape[1])
        assert history["sampling_time_sec"].sum() == pytest.approx(meta["total_sampling_time_sec"])
        if sampler == "subdomain_quota_rad":
            assert np.all(history["quota_counts"][1:] == 4)
            assert np.all(counts >= history["quota_counts"])


def test_soft_bc_lbfgs_and_seed_replay(tmp_path):
    config = load_config()
    config["problem"].update(name="poisson_1d", bc_mode="soft")
    config["model"].update(name="single_pinn", activation="SiLU")
    config["sampler"].update(warmup_steps=2, resample_every=3, candidate_pool_size=80)
    config["training"].update(adam_steps=4, lbfgs_steps=3, eval_every=2, num_points=24)
    first = train(config, tmp_path)
    saved = load_config(first / "config.json")
    assert saved == config
    second = train(saved, tmp_path)
    assert first != second
    metrics = pd.read_csv(first / "metrics.csv")
    assert metrics.step.iloc[-1] == 7 and metrics.bc_loss.iloc[0] > 0
    with np.load(first / "sampling_history.npz") as hist, np.load(
        second / "sampling_history.npz"
    ) as other:
        np.testing.assert_array_equal(hist["steps"], [0, 2])
        np.testing.assert_array_equal(hist["x_colloc"], other["x_colloc"])
    with np.load(first / "final_eval.npz") as final, np.load(second / "final_eval.npz") as other:
        np.testing.assert_array_equal(final["u_pred"], other["u_pred"])
        assert metrics.bc_loss.iloc[-1] == pytest.approx(np.mean(final["u_pred"][[0, -1]] ** 2))
