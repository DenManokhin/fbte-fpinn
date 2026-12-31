"""Checks of the CDMD signal model (src/cdmd.py) and of the fits of scripts 22-23.  Run: python -m pytest tests"""
import importlib

import numpy as np
import pytest
from scipy.special import erfcx

from src.cdmd import (BVALS, DELTA, DELTAS, FORMULAS, Q, effective_time, exact_signal, formula_signal, mittag_leffler, rate,
                      rician_moments)
from src.pgse import GAMMA, PGSE, signal_ctrw, signal_homogeneous

study = importlib.import_module("23_identifiability_cdmd")


def test_mittag_leffler_matches_closed_forms():
    z = np.array([0.0, 0.1, 1.0, 5.0, 30.0])
    assert np.allclose(mittag_leffler(z, 1.0), np.exp(-z), atol=1e-11)
    assert np.allclose(mittag_leffler(z, 0.5), erfcx(z), atol=1e-11)


@pytest.mark.parametrize("Delta", DELTAS)
def test_normal_diffusion_depends_on_b_only(Delta):
    assert np.allclose(exact_signal(Delta, 0.8, 1.0, 2.0), np.exp(-0.8 * BVALS[Delta]), atol=1e-4)
    assert np.allclose(formula_signal("delta/3", Delta, 0.8, 1.0, 2.0), np.exp(-0.8 * BVALS[Delta]), atol=1e-11)


@pytest.mark.parametrize("Delta", DELTAS)
def test_exact_signal_agrees_with_the_solver_of_experiment_5(Delta):
    D, alpha, beta = 0.83, 0.8, 1.7
    i = 4
    q = Q[Delta][i]
    K = rate(Delta, D, alpha, beta)[i] / q ** beta
    ref = signal_homogeneous("ctrw", PGSE(q / GAMMA / DELTA, DELTA, Delta), K, alpha, beta, dt=0.02)
    assert exact_signal(Delta, D, alpha, beta)[i] == pytest.approx(ref, abs=2e-4)


def test_exact_signal_agrees_with_random_walks():
    Delta, D, alpha, beta = 19.0, 0.83, 0.8, 1.7
    use = [2, 4, 6]
    K = rate(Delta, D, alpha, beta) / Q[Delta] ** beta
    mean, error = signal_ctrw([PGSE(Q[Delta][i] / GAMMA / DELTA, DELTA, Delta) for i in use], K[0], alpha, beta,
                              n_walkers=40_000, tau=0.01)
    exact = exact_signal(Delta, D, alpha, beta)[use]
    assert np.all(np.abs(mean - exact) < 4 * error + 0.005)
    # the formula with Delta - delta/3 is further away than the walks allow
    assert np.max(np.abs(formula_signal("delta/3", Delta, D, alpha, beta)[use] - mean) - 4 * error) > 0.02


def test_formulas_in_the_cases_where_they_are_exact():
    for Delta in DELTAS:
        exact = exact_signal(Delta, 0.8, 1.0, 1.6)
        for kind in ("beta", "integral"):
            assert np.allclose(formula_signal(kind, Delta, 0.8, 1.0, 1.6), exact, atol=1e-4), kind
        weak = np.array([0.01])
        loss = 1 - exact_signal(Delta, 0.8, 0.8, 1.6, q=weak)
        assert 1 - formula_signal("integral", Delta, 0.8, 0.8, 1.6, q=weak) == pytest.approx(loss, rel=3e-3)
        for kind in FORMULAS:
            assert effective_time(kind, Delta, 1.0, 2.0) == pytest.approx(Delta - DELTA / 3, rel=1e-6), kind


def test_narrow_pulses_make_all_formulas_exact():
    q = np.array([0.2, 0.4])
    exact = exact_signal(19.0, 0.8, 0.8, 1.6, q=q, dt=0.02, delta=0.04)
    lam = rate(19.0, 0.8, 0.8, 1.6, q)
    assert np.allclose(mittag_leffler(lam * 19.0 ** 0.8, 0.8), exact, atol=3e-3)


def test_rician_moments():
    rng = np.random.default_rng(1)
    noise = 0.05 * (rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000))
    for S in (0.0, 0.05, 0.3):
        mean, var = rician_moments(S, 0.05)
        sample = np.abs(S + noise)
        assert sample.mean() == pytest.approx(mean, abs=3e-4)
        assert sample.var() == pytest.approx(var, rel=0.02)
    assert rician_moments(0.0, 1.0)[0] == pytest.approx(np.sqrt(np.pi / 2))


def test_parameters_are_recovered_from_data_without_scatter():
    data = study.expected(study.curve("exact", DELTAS, 0.83, 0.87, 1.86), study.SNR)[0]
    r = study.fit(data, study.SNR)
    assert (r["D"], r["alpha"], r["beta"]) == pytest.approx((0.83, 0.87, 1.86), abs=1e-3)
    no_floor = study.fit(data, study.SNR, floor=False)
    assert no_floor["alpha"] < 0.85                            # the noise floor looks like memory


def test_scatter_of_the_fits_agrees_with_the_cramer_rao_bound():
    rng = np.random.default_rng(3)
    v = np.array([[r["alpha"], r["beta"]] for r in (study.fit(study.simulate(study.TRUTHS["brain"], study.SNR, rng), study.SNR)
                                                   for _ in range(40))])
    bound = study.cramer_rao(("brain", study.SNR, "both"))
    ratio = v.std(0, ddof=1) / (bound["sd_alpha"], bound["sd_beta"])
    assert np.all((0.7 < ratio) & (ratio < 1.35)), ratio


def test_anisotropic_normal_diffusion_imitates_fractional_orders():
    assert study.powder(0.8, 0.8, floor=False)[1:] == pytest.approx(np.exp(-0.8 * np.concatenate([BVALS[d] for d in DELTAS])))
    r = study.anisotropic((1.7, 0.3))
    assert r["alpha"] < 0.95 and r["beta"] < 1.95 and r["chi2"] < 13
