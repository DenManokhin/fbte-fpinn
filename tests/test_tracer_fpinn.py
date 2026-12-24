import importlib
from math import gamma

import numpy as np
import pytest
import torch

from src.tracer import csf_curve, solve_tracer, space_operator
from src.tracer_fpinn import SCALE, TracerFPINN, half_slab_operator, train, trapezoid_weights


@pytest.fixture(autouse=True)
def float64():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


class Given(TracerFPINN):
    """The model with a given field on the grid instead of the network."""

    def forward(self, tx):
        return self.field


def test_half_slab_operator_matches_the_full_slab():
    S, e = space_operator(1.6, 0.5, 79)
    H, f = half_slab_operator(torch.tensor(1.6), 40, 0.5)
    v = np.random.default_rng(0).random(40)
    whole = S @ np.concatenate([v, v[:-1][::-1]])
    assert np.allclose(whole[:40], H.numpy() @ v, atol=1e-12)
    assert np.allclose(e[:40], f.numpy(), atol=1e-12)


@pytest.mark.parametrize("alpha", [0.6, 1.0])
def test_trapezoid_weights_integrate_a_linear_function(alpha):
    t = 0.5 * np.arange(21)
    W = trapezoid_weights(torch.tensor(alpha), 21, 0.5).numpy()
    assert np.allclose(W @ t, t ** (1 + alpha) / gamma(2 + alpha), atol=1e-12)


@pytest.mark.parametrize("csf", ["curve", "network"])
def test_finite_difference_solution_has_zero_residual(csf):
    p = dict(alpha=0.8, beta=1.6, D=0.5, r=0.004, peak=1.0, decay=20.0, rise=3.0)
    c = solve_tracer(0.8, 1.6, 0.5, 0.004, csf=(1.0, 20.0, 3.0), dx=0.5, dt=1.0, times=np.arange(1.0, 71.0),
                     extrapolate=False)
    model = Given(csf=csf, initial=p)
    model.field = torch.tensor(np.vstack([np.zeros(41), c])).reshape(-1)
    pde, surface = model.residuals()
    assert pde.abs().max() < 1e-12 and surface.abs().max() < 1e-12
    wrong = Given(csf=csf, initial={**p, "beta": 1.7})
    wrong.field = model.field
    assert wrong.residuals()[0].abs().max() > 1e-3


def test_csf_curve_matches_numpy():
    model = TracerFPINN(initial=dict(peak=1.2, decay=18.0, rise=2.5))
    t = np.linspace(0, 70, 15)
    ours = model.csf(torch.tensor(t), model.parameters_physical()).detach().numpy()
    assert np.allclose(ours, csf_curve(t, 1.2, 18.0, 2.5), atol=1e-12)


def test_gradients_of_the_orders():
    """Automatic differentiation against finite differences for alpha and beta."""
    torch.manual_seed(0)
    model = TracerFPINN(dx=1.0, dt=2.0)
    def loss():
        pde, surface = model.residuals()
        return (pde ** 2).mean() + (surface ** 2).mean()
    loss().backward()
    for k in ("alpha", "beta", "D", "r"):
        q = model.raw[k]
        with torch.no_grad():
            q += 1e-5
            up = loss()
            q -= 2e-5
            down = loss()
            q += 1e-5
        assert float(q.grad) == pytest.approx(float((up - down) / 2e-5), rel=1e-5)


def test_training_reduces_the_loss_below_the_level_where_lbfgs_stalled():
    """The scaled loss lets L-BFGS go on when the loss itself is small (see SCALE)."""
    assert SCALE >= 1e4
    torch.manual_seed(0)
    times, depths = [10.0, 30.0], np.linspace(0, 20, 11)
    data = solve_tracer(1.0, 1.8, 0.6, 0.0, dx=1.0, dt=1.0, times=times)[:, ::2]
    model = TracerFPINN(dx=2.0, dt=5.0, width=16, depth=2, T=30.0)
    first = train(model, times, depths, data, stage1=200, lbfgs=0)
    last = train(model, times, depths, data, stage1=0, lbfgs=600)
    assert last["data"] + last["pde"] < 1e-2 * (first["data"] + first["pde"])


@pytest.mark.parametrize("method", ["LS", "LS, free g"])
def test_least_squares_recovers_the_truth_without_noise(method):
    script = importlib.import_module("18_tracer_fpinn")
    p = (1.0, 1.7, 0.41, 0.004)
    clean = script.step1.observe(solve_tracer(*p, **script.step1.DATA_GRID), script.step1.DATA_GRID["dx"])
    row = script.run(("fractional", "1.0/1.7", clean, solve_tracer(*p, **script.FIELD), 0.0, 1, method, 1.0, 0))
    assert row["beta"] == pytest.approx(1.7, abs=0.02) and row["alpha"] == pytest.approx(1.0, abs=0.01)
    assert row["field_error"] < 0.02
