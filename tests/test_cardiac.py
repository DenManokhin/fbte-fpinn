"""Tests of src/cardiac.py and of the fits in 21_heart_identifiability.py."""
import importlib

import numpy as np
import pytest

from src.cardiac import FreeCurrentWave, activation_times, blur, solve_cable, solve_slab, velocity

step = importlib.import_module("21_heart_identifiability")
COARSE = dict(L=30.0, T=70.0, dx=0.1, dt=0.02)


def speed(beta, D, **options):
    x, t, v = solve_cable(beta, D, **{**COARSE, **options})
    return velocity(x, activation_times(t, v), 8, 22)


@pytest.mark.parametrize("model,D,expected,tolerance", [("fk", 0.1, 0.445, 0.02), ("minimal", 0.1171, 0.75, 0.05)])
def test_velocity_agrees_with_the_literature(model, D, expected, tolerance):
    """1 cm2/s: 44-45 cm/s for the Beeler-Reuter kinetics (Cusimano et al.); about 70-80 cm/s for the minimal model."""
    assert abs(speed(2.0, D, model=model) - expected) < tolerance


@pytest.mark.parametrize("beta", [2.0, 1.5])
def test_velocity_scales_with_D(beta):
    """x -> x / D^(1/beta) removes D from the equation."""
    long = dict(L=60.0, T=70.0)                     # far from the ends, the fractional operator feels them
    x, t, v = solve_cable(beta, 0.1, **{**COARSE, **long})
    x2, t2, v2 = solve_cable(beta, 0.1 * 1.2 ** beta, **{**COARSE, "L": 72.0, "dx": 0.12}, stimulus=(1.2, 2.0, 0.5))
    assert np.allclose(v, v2, atol=1e-9)


def test_variable_D_reduces_to_constant_D():
    assert abs(speed(2.0, lambda x: 0.17 + 0 * x, dx=0.05, dt=0.01) / speed(2.0, 0.17, dx=0.05, dt=0.01) - 1) < 0.02


def test_batch_equals_single_runs():
    options = {**COARSE, "T": 20.0}
    together = solve_cable(np.array([2.0, 1.6]), np.array([0.17, 0.2]), parameters=dict(tau_d=np.array([0.25, 0.3])), **options)[2]
    for i, (beta, D, tau_d) in enumerate(((2.0, 0.17, 0.25), (1.6, 0.2, 0.3))):
        assert np.allclose(together[:, i], solve_cable(beta, D, parameters=dict(tau_d=tau_d), **options)[2], atol=1e-12)


def test_foot_is_exponential_only_for_normal_diffusion():
    """Ahead of the front V falls faster than any power for beta = 2 and roughly as 1 / distance^beta below it."""
    ratio = {}
    for beta in (2.0, 1.5):
        x, t, v = solve_cable(beta, 0.18, **COARSE)
        i = np.argmin(abs(t - np.interp(10.0, x, activation_times(t, v))))
        ratio[beta] = np.interp(16.0, x, v[i]) / np.interp(13.0, x, v[i])
    assert ratio[2.0] < 1e-3 and 0.2 < ratio[1.5] < 0.7


def test_slab_without_bath_is_a_cable_with_half_the_diffusivity():
    x, t, v, mean = solve_slab(0.18, 0.5, bath=0.0, T=60.0, dx=0.1, dt=0.02)
    single = solve_cable(2.0, 0.09, L=30.0, T=60.0, dx=0.1, dt=0.02)[2]
    assert np.allclose(v, single, atol=1e-6) and np.allclose(mean, single, atol=1e-6)


def test_thin_sheet_in_a_perfect_conductor_is_a_cable():
    x, t, v, _ = solve_slab(0.18, 0.1, bath=1e10, across=(0.1, 1e8), T=60.0, dx=0.1, dt=0.02)
    assert np.allclose(v, solve_cable(2.0, 0.18, L=30.0, T=60.0, dx=0.1, dt=0.02)[2], atol=1e-4)


def test_bath_slows_the_foot():
    """Roth 2000: the bath makes the foot of the action potential at the surface slower."""
    feet = []
    for bath in (0.0, 10.0):
        x, t, v, _ = solve_slab(0.18, 0.5, bath=bath, T=60.0, dx=0.1, dt=0.02)
        i = np.argmin(abs(x - 14))
        feet.append(np.interp(activation_times(t, v)[i] - 2, t, v[:, i]))
    assert feet[1] > 3 * feet[0]


@pytest.mark.parametrize("kernel", ["exponential", "gaussian"])
def test_blur_has_unit_area_and_the_given_variance(kernel):
    x = 0.05 * (np.arange(800) + 0.5)
    v = np.zeros((1, 800))
    v[0, 400] = 1.0
    out = blur(v, 40.0, 1.0, kernel)[0]
    assert abs(out.sum() - 1) < 1e-9
    assert abs((out * (x - x[400]) ** 2).sum() - 2.0) < 0.01


def test_free_current_wave_is_linear_response():
    """A constant current switched on along the whole tissue at once: V = a tau (1 - exp(-t / tau)) for any beta."""
    wave = FreeCurrentWave(lambda x: 0 * x, [10.0, 15.0], 1e-9, 1.0, 0.0, 20)
    signals = wave.basis([(1.7, 0.2, 8.0, 0.5), (2.0, 0.2, 8.0, 0.0)])
    hats = np.ones(signals.shape[1])
    hats[0] = 0.5 * 0.15 / 0.15 + 0.5              # the first hat rises from 0 at the onset
    t = np.arange(20) + 0.5
    exact = 8 * (1 - np.exp(-t / 8) * np.sinh(1 / 16) * 16)
    assert np.allclose(np.tensordot(hats, signals, (0, 1)), exact, atol=0.12)


@pytest.fixture(scope="module")
def truths():
    return {beta: step.truth(("none", beta)) for beta in (2.0, 1.75)}


def test_velocity_is_matched(truths):
    for beta in (2.0, 1.75):
        assert abs(speed(beta, step.matched_D(beta), dx=0.05, dt=0.01) - step.SPEED) < 2e-3


@pytest.mark.parametrize("beta", [2.0, 1.75])
def test_fits_recover_the_order_from_electrodes(truths, beta):
    true = truths[beta]["electrodes"]
    form, free = step.fit(("electrodes", true, 11, None)), step.fit_free(("electrodes", true, 11, None, 0.1))
    assert abs(form["beta"] - beta) < 0.03 and abs(form["chi2"] / form["n"] - 1) < 0.1
    assert abs(free["beta"] - beta) < 0.1 and abs(free["chi2"] / free["n"] - 1) < 0.1
