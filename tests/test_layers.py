import numpy as np
import pytest
from scipy.linalg import expm

from src.cdmd import DELTA, DELTAS, Q, exact_signal, expected
from src.layers import fit_layers, layer_curve, layer_signal


def test_equal_layers_are_a_homogeneous_voxel():
    for d in DELTAS:
        assert np.allclose(layer_signal(d, 0.8, 0.8, 20.0, 0.85), exact_signal(d, 0.8, 0.85, 2.0), atol=1e-5)


@pytest.mark.parametrize("alpha", [1.0, 0.8])
def test_memory_before_or_after_the_operator_gives_the_same_echo(alpha):
    a, b = (layer_signal(19.0, 2.0, 0.1, 20.0, alpha, dt=0.125, extrapolate=False, form=f) for f in ("inside", "ctrw"))
    assert np.abs(a - b).max() < 6e-5


def test_limits_of_the_period():
    thin = layer_signal(49.0, 1.7, 0.3, 1.0, 1.0)
    assert np.allclose(thin, exact_signal(49.0, 2 / (1 / 1.7 + 1 / 0.3), 1.0, 2.0), atol=2e-3)
    thick = layer_signal(19.0, 1.7, 0.3, 400.0, 1.0, count=150)
    assert np.allclose(thick, (exact_signal(19.0, 1.7, 1.0, 2.0) + exact_signal(19.0, 0.3, 1.0, 2.0)) / 2, atol=5e-3)


def test_finite_volumes_for_normal_diffusion():
    """An independent solution: cells of 0.1 um, fluxes with the mean resistance, matrix exponentials in time."""
    n, h, step, Delta = 200, 0.1, 0.25, 19.0
    x = (np.arange(n) + 0.5) * h
    D = np.where((x < 5) | (x > 15), 2.0, 0.1)
    face = 2 / (1 / D + 1 / np.roll(D, -1)) / h ** 2
    i = np.arange(n)

    def generator(q):
        A = np.diag(-(face + np.roll(face, 1)).astype(complex))
        A[i, (i + 1) % n] += face * np.exp(-1j * q * h)
        A[(i + 1) % n, i] += face * np.exp(1j * q * h)
        return A

    for q_max in (Q[Delta][3], Q[Delta][7]):
        m = np.ones(n, complex)
        ramp = [expm(generator(q_max * (k + 0.5) * step / DELTA) * step) for k in range(int(DELTA / step))]
        for E in ramp:
            m = E @ m
        m = expm(generator(q_max) * (Delta - DELTA)) @ m
        for E in ramp[::-1]:
            m = E @ m
        assert abs(m.mean()) == pytest.approx(layer_signal(Delta, 2.0, 0.1, 20.0, 1.0, q=[q_max], count=12)[0], abs=5e-4)


def test_fit_recovers_the_layers():
    r = fit_layers(expected(layer_curve(2.0, 0.1, 20.0, 0.9), 23.0)[0], 23.0, starts=((1.5, 0.2, 15.0, 0.95),))
    assert (r["D1"], r["D2"], r["P"], r["alpha"]) == pytest.approx((2.0, 0.1, 20.0, 0.9), rel=1e-3)
