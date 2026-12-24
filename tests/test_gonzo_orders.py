import csv
import importlib

import numpy as np
import pytest

from src.tracer import solve_tracer

script = importlib.import_module("20_gonzo_orders")
CSF = (1.0, 40.0, 9.0)


def region(depths=(1.5, 2.5, 3.5, 4.5, 5.5), count=(100, 80, 50, 20, 10)):
    depth = np.array(depths)
    n = len(depth)
    return dict(depth=depth, count=np.array(count, float), grey=np.array([0.8, 0.3, 0.0, 0.0, 0.0])[:n], rho=0.5,
                error=np.full((4, n), 0.005), data=np.zeros((4, n)), csf=np.ones(4), csf_all=np.ones(4))


def parameters(**kw):
    return {"alpha": 1.0, "beta": 2.0, "D": 0.4, "r": 0.002, "f_cortex": 0.4, "f_white": 0.5, **kw}


def test_slabs_follow_the_voxel_counts():
    parts = script.slabs(np.array([100.0, 80, 85, 20]), np.array([1.5, 2.5, 3.5, 4.5]))
    assert sum(w for _, w in parts) == pytest.approx(1.0)
    assert dict(parts) == pytest.approx({2.0: 0.2, 4.0: 0.6, 5.0: 0.2})


def test_forward_is_the_mean_over_the_slabs():
    r = region(depths=(1.5, 2.5), count=(4, 1))
    c, g = script.forward(parameters(beta=1.7), CSF, r)
    kw = dict(csf=CSF, dx=0.5, dt=0.5, times=script.TIMES)
    thin, thick = (solve_tracer(1.0, 1.7, 0.4, 0.002, L=L, **kw) for L in (2.0, 3.0))
    share = 0.4 * r["grey"] + 0.5 * (1 - r["grey"])
    assert np.allclose(c[:, 0], (0.75 * thin[:, 3] + 0.25 * thick[:, 3]) * share[0])
    assert np.allclose(c[:, 1], thick[:, 5] * share[1])
    assert np.allclose(g, thin[:, 0])


@pytest.mark.parametrize("beta", [2.0, 1.7])
def test_fit_recovers_beta_without_noise(beta):
    r = region()
    r["data"], r["csf"] = script.forward(parameters(beta=beta), CSF, r)
    e = script.fit(r, "space")
    assert e["beta"] == pytest.approx(beta, abs=0.01) and e["D"] == pytest.approx(0.4, rel=0.03)
    assert e["chi2"] < 0.05
    if beta < 2:
        assert script.fit(r, "normal")["chi2"] > 1.0


def test_load_reads_the_output_of_script_19(tmp_path):
    n, sessions = 6, 5
    mean = np.tile(np.array([0.1, 0.08, 0.06, 0.04, np.nan, np.nan]), (sessions, 1))
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cov = np.kron(np.eye(sessions), 0.01 ** 2 * 0.6 ** lag)
    np.savez(tmp_path / "covariance.npz", edges=np.arange(n + 1.0), **{
        "all/mean": mean, "all/covariance": cov, "all/count": np.array([9, 8, 7, 6, 1, 0]),
        "all/csf": np.array([0, 0.1, 0.25, 0.1, 0.1]), "all/csf_near": np.array([0, 0.1, 0.2, 0.1, 0.1])})
    with open(tmp_path / "profiles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "session", "depth_mm", "cortex_fraction"])
        w.writerows([["all", s, d + 0.5, 1 - d / 4] for s in (1, 2) for d in range(4)] + [["frontal", 1, 0.5, 0.0]])
    r = script.load(tmp_path, "all")
    assert r["depth"].tolist() == [1.5, 2.5, 3.5] and r["grey"].tolist() == [0.75, 0.5, 0.25]
    assert np.allclose(r["data"], np.tile([0.4, 0.3, 0.2], (4, 1))) and np.allclose(r["error"], 0.05)
    assert r["rho"] == pytest.approx(0.6) and r["count"].tolist() == [8, 7, 6] and r["csf"].max() == 1.0
