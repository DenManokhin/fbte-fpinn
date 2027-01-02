"""Checks of the tracer model of src/tracer.py.  Run: python -m pytest tests"""
import numpy as np
import pytest
from scipy.special import gamma

from src.tracer import CSF, IMAGE_TIMES, csf_curve, solve_classical, solve_tracer, space_operator


def inverse_laplace(F, t, n=32):
    """Fixed Talbot method."""
    r = 2 * n / (5 * t)
    th = np.arange(1, n) * np.pi / n
    s = r * th * (1 / np.tan(th) + 1j)
    ds = 1 + 1j * th * (1 + (1 / np.tan(th)) ** 2) - 1j / np.tan(th)
    return r / n * (0.5 * np.exp(r * t) * F(r + 0j).real + np.sum((np.exp(s * t) * F(s) * ds).real))


def test_csf_curve():
    t = np.linspace(0, 70, 7001)
    g = csf_curve(t, *CSF)
    assert g[0] == 0 and g.max() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("reservoir", [None, 3.0])
@pytest.mark.parametrize("beta", [1.3, 1.7, 2.0])
def test_operator_vanishes_on_a_constant(beta, reservoir):
    S, e = space_operator(beta, 0.5, 79, reservoir)
    assert np.allclose(S, S.T) and np.linalg.eigvalsh(S).max() < 0
    assert np.abs(S.sum(1) + e).max() < 1e-10 * np.abs(S).max()


@pytest.mark.parametrize("beta", [1.4, 1.8, 2.0])
def test_operator_against_the_exit_time_of_a_stable_process(beta):
    n, R = 799, 20.0
    dx = 2 * R / (n + 1)
    x = dx * np.arange(1, n + 1) - R
    u = np.linalg.solve(space_operator(beta, dx, n)[0], -np.ones(n))
    exact = (R ** 2 - x ** 2) ** (beta / 2) / gamma(beta + 1)            # Getoor 1961
    assert np.abs(u / exact - 1)[100:-100].max() < 5e-3


def test_normal_diffusion_agrees_with_finite_volumes():
    a = solve_tracer(1.0, 2.0, 0.6, 0.01, dx=0.25, dt=0.125)
    b = solve_classical(0.6, 0.01, dx=0.125, dt=0.125)[:, ::2]
    assert np.abs(a - b).max() < 3e-4


@pytest.mark.parametrize("alpha", [0.7, 0.9])
def test_order_in_time_against_the_laplace_transform(alpha):
    D, r, (peak, decay, rise) = 0.6, 0.02, CSF
    norm = csf_curve(1.0, *CSF) / (np.exp(-1 / decay) - np.exp(-1 / rise))
    c = solve_tracer(alpha, 2.0, D, r, L=40.0, dx=0.5, dt=0.125)
    for i, t in enumerate(IMAGE_TIMES):
        for x in (1.0, 4.0, 10.0):                   # half-space; the clearance shifts s to s + r
            F = lambda s: norm * (1 / (s + 1 / decay) - 1 / (s + 1 / rise)) * np.exp(-x * np.sqrt((s + r) ** alpha / D))
            assert c[i, int(x / 0.5)] == pytest.approx(inverse_laplace(F, t), abs=5e-4)


def test_extrapolation_removes_the_first_order_error():
    ref = solve_tracer(0.8, 1.6, 0.6, dx=0.125)[:, ::4]
    plain = np.abs(solve_tracer(0.8, 1.6, 0.6, dx=0.5, extrapolate=False) - ref).max()
    better = np.abs(solve_tracer(0.8, 1.6, 0.6, dx=0.5) - ref).max()
    assert better < 2e-3 and better < 0.1 * plain


def test_fast_transport_follows_the_csf():
    c = solve_tracer(1.0, 1.5, 1e4)
    assert np.abs(c - c[:, :1]).max() < 5e-3
