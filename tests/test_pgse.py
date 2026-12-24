"""Checks of the PGSE forms of src/pgse.py.  Run: python -m pytest tests"""
import numpy as np
import pytest
from scipy.special import gamma

from src.pgse import FORMS, GAMMA, PGSE, integral_weights, signal_ctrw, signal_homogeneous, signal_pde, solve_pgse

FAST = dict(dt=0.2, dx=1.0, half_width=40.0)


def mittag_leffler(alpha, z, terms=120):
    k = np.arange(terms)
    return float(np.sum(z ** k / gamma(alpha * k + 1)))


def test_sequence_refocuses():
    for seq in (PGSE(142.0), PGSE(142.0, 16.0, 19.0, 4.0)):
        assert seq.q(0) == 0 and abs(seq.q(seq.TE)) < 1e-12
        assert seq.q(seq.delta) == pytest.approx(GAMMA * 142 * seq.delta)
    with pytest.raises(ValueError):
        PGSE(142.0).grid(0.3)


def test_integral_weights_are_exact_for_linear_functions():
    alpha, dt, n = 0.7, 0.1, 25
    t = dt * np.arange(n + 1)
    w = integral_weights(n, alpha, dt)
    assert w @ np.ones(n + 1) == pytest.approx(t[-1] ** alpha / gamma(alpha + 1))
    assert w @ t == pytest.approx(t[-1] ** (alpha + 1) / gamma(alpha + 2))


@pytest.mark.parametrize("form", FORMS)
def test_spins_at_rest_keep_the_signal_unless_memory_is_on_precession(form):
    _, M = solve_pgse(form, PGSE(142.0), 0.0, 0.8, 1.6, **FAST)
    if form == "full":
        assert np.abs(M).min() < 0.5
    else:
        assert np.allclose(M, 1.0, atol=1e-10)


@pytest.mark.parametrize("form", ["transport", "inside", "ctrw"])
def test_forms_coincide_with_the_classical_equation(form):
    seq = PGSE(68.0)
    ref = np.exp(-seq.q_max ** 2 * (19 - 8 / 3))
    assert signal_pde(form, seq, 1.0, 1.0, 2.0, dt=0.1, dx=0.5, half_width=60.0) == pytest.approx(ref, abs=2e-3)


@pytest.mark.parametrize("form", ["inside", "ctrw"])
def test_narrow_pulses_give_the_formula_of_ingo(form):
    q, w = 0.3, 0.005
    s = signal_homogeneous(form, PGSE(q / GAMMA / w, w, 19.0), 1.0, 0.8, 1.6, dt=0.0025)
    assert s == pytest.approx(mittag_leffler(0.8, -q ** 1.6 * 19 ** 0.8), abs=1e-3)


def test_only_forms_with_phase_in_the_kernel_ignore_the_origin():
    for form in FORMS:
        a, b = (signal_pde(form, PGSE(142.0), 1.0, 0.8, 1.6, x0=x0, **FAST) for x0 in (0.0, 100.0))
        assert (abs(a - b) < 1e-10) == (form in ("inside", "ctrw")), form


def test_forms_differ_only_for_unequal_pulses():
    s = {f: signal_homogeneous(f, PGSE(142.0), 1.0, 0.8, 1.6, dt=0.1) for f in ("inside", "ctrw")}
    assert s["inside"] == pytest.approx(s["ctrw"], abs=1e-4)
    seq = PGSE(142.0, 16.0, 19.0, 4.0)
    s = {f: signal_homogeneous(f, seq, 1.0, 0.8, 1.6, dt=0.1) for f in ("inside", "ctrw")}
    assert s["ctrw"] - s["inside"] > 0.05


def test_pde_agrees_with_the_scalar_equation():
    seq = PGSE(142.0, 16.0, 19.0, 4.0)
    for form in ("inside", "ctrw"):
        pde = signal_pde(form, seq, 1.0, 0.8, 1.9, dt=0.1, dx=0.5, half_width=80.0)
        assert pde == pytest.approx(signal_homogeneous(form, seq, 1.0, 0.8, 1.9, dt=0.1), abs=3e-3), form


def test_random_walk_selects_the_ctrw_form():
    seqs = [PGSE(G, 16.0, 19.0, 4.0) for G in (68.0, 142.0)]
    m, e = signal_ctrw(seqs, 1.0, 0.8, 1.6, n_walkers=20_000, tau=0.05, seed=1)
    for i, s in enumerate(seqs):
        assert abs(m[i] - signal_homogeneous("ctrw", s, 1.0, 0.8, 1.6, tau=0.05)) < 4 * e[i]
        assert abs(m[i] - signal_homogeneous("inside", s, 1.0, 0.8, 1.6, tau=0.05)) > 8 * e[i]
