"""A voxel with two diffusivities and the CDMD protocol: when is the equation in (x, t) needed? (plan, experiment 8b)

Two alternating layers of equal thickness (src/layers.py), D1 and D2, period P along the gradient, common order alpha in
time, beta = 2, free exchange of spins.

1. Memory before or after the space operator (forms "inside" and "ctrw" of src/pgse.py): the same echo for equal pulses.
2. Check against a random walk of spins that wait, jump and collect phase; no equation is used.
3. Limits that need no equation in x: layers without exchange (sum of two homogeneous signals) and a homogenised voxel.
4. Which D, alpha, beta does a homogeneous fractional model find in such a voxel? Data: expected values with the noise
   floor, SNR 23, no scatter.
5. Cramer-Rao SD of the fitted parameters, with a known and with an unknown fraction of the layers.

NumPy on the CPU in float64. Usage: python 25_layered_voxel.py [--jobs 5] [--walkers 400000]
Writes results/25_layered_voxel/{summary.md, apparent.csv, layers.png} (--results-dir to change).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")        # the jobs below run in parallel processes
import argparse
import csv
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from src.cdmd import BVALS, DELTA, DELTAS, Q, SNR, T_REF, exact_signal, expected, fit, images
from src.layers import layer_curve, layer_signal
from src.pgse import PGSE, GAMMA, mittag_leffler_times

PAIRS = ((1.7, 0.3), (2.0, 0.1))                     # D1, D2, um^2/ms
PERIODS = np.array([2.0, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 113, 160])        # um
ALPHAS = (1.0, 0.85)
WALK = dict(D1=2.0, D2=0.1, period=20.0)
SPACING, REPEATS = 0.25, 10                          # lattice of the walk, um; independent batches


def count(period):
    """Modes that keep the error below 1e-4."""
    return int(max(6, np.ceil(0.6 * period)))


def walk(job):
    """Signals of spins on a lattice: waiting times of the Mittag-Leffler law, hops over a face with the mean resistance."""
    Delta, alpha, walkers, seed = job
    rng = np.random.default_rng([25, seed])
    n = int(round(WALK["period"] / SPACING))
    x = (np.arange(n) + 0.5) * SPACING
    D = np.where((x < WALK["period"] / 4) | (x > 3 * WALK["period"] / 4), WALK["D1"], WALK["D2"]) * T_REF ** (1 - alpha)
    face = 2 / (1 / D + 1 / np.roll(D, -1))          # between the cells j and j + 1
    tau_alpha = SPACING ** 2 / (2 * face.max())
    right = face * tau_alpha / SPACING ** 2
    left = np.roll(right, 1)
    tau, seq = tau_alpha ** (1 / alpha), PGSE(1.0, DELTA, Delta)
    t, phase, position = np.zeros(walkers), np.zeros(walkers), rng.integers(0, n, walkers)
    done = []
    while len(t):
        t_new = np.minimum(t + mittag_leffler_times(rng, alpha, tau, len(t)), seq.TE)
        phase += (position + 0.5) * SPACING * (seq.q(t_new) - seq.q(t))
        alive = t_new < seq.TE
        if not alive.all():
            done.append(phase[~alive])
        t, phase, position = t_new[alive], phase[alive], position[alive]
        u, cell = rng.random(len(t)), position % n
        position = position + (u < right[cell]).astype(int) - (u > 1 - left[cell]).astype(int)
    G = Q[Delta] / (GAMMA * DELTA)
    return np.cos(np.concatenate(done)[:, None] * G).mean(0)


def apparent(job):
    """Homogeneous fractional fit to the layered voxel, and the distance from the two limits."""
    D1, D2, period, alpha = job
    c = layer_curve(D1, D2, period, alpha, count=count(period))
    r = fit(expected(c, SNR)[0], SNR)
    both = lambda f: np.concatenate([[1.0]] + [f(d) for d in DELTAS])
    apart = both(lambda d: (exact_signal(d, D1, alpha, 2.0) + exact_signal(d, D2, alpha, 2.0)) / 2)
    mixed = both(lambda d: exact_signal(d, 2 / (1 / D1 + 1 / D2), alpha, 2.0))
    return dict(D1=D1, D2=D2, period=period, alpha=alpha, no_exchange=np.abs(c - apart).max(), homogenised=np.abs(c - mixed).max(),
                D_fit=r["D"], alpha_fit=r["alpha"], beta_fit=r["beta"], chi2=r["chi2"])


def cramer_rao(job):
    """SD of ln D1, ln D2, ln P, alpha, S0 and, if it is free, of the fraction."""
    D1, D2, period, alpha, free = job
    p = np.array([np.log(D1), np.log(D2), np.log(period), alpha, 1.0, 0.5][:6 if free else 5])
    f = lambda v: expected(v[4] * layer_curve(*np.exp(v[:3]), v[3], v[5] if free else 0.5, count=count(period)), SNR)[0]
    J = []
    for i in range(len(p)):
        up, down = p.copy(), p.copy()
        up[i] += 0 if i == 3 and alpha == 1 else 1e-3            # alpha <= 1: one-sided there
        down[i] -= 1e-3
        J.append((f(up) - f(down)) / (up[i] - down[i]))
    sd = expected(layer_curve(D1, D2, period, alpha, count=count(period)), SNR)[1] / np.sqrt(images(DELTAS))
    J = np.array(J).T / sd[:, None]
    return np.sqrt(np.diag(np.linalg.inv(J.T @ J)))


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--walkers", type=int, default=400_000)
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "25_layered_voxel")
    os.makedirs(out, exist_ok=True)
    start = time.time()

    # 1. the two forms
    forms, p = [], (WALK["D1"], WALK["D2"], WALK["period"])
    for alpha in (1.0, 0.85, 0.7):
        for d in DELTAS:
            e = [np.abs(layer_signal(d, *p, alpha, count=12, dt=dt, extrapolate=False, form="inside")
                        - layer_signal(d, *p, alpha, count=12, dt=dt, extrapolate=False, form="ctrw")).max() for dt in (0.5, 0.25, 0.125)]
            forms.append([f"{alpha:g}", f"{d:g}"] + [f"{v:.1e}" for v in e])

    grid = [(*pair, P, alpha) for alpha in ALPHAS for pair in PAIRS for P in PERIODS]
    bounds = [(*pair, P, alpha, free) for pair in PAIRS for alpha in ALPHAS for P in (10.0, 20.0, 40.0) for free in (False, True)]
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = [(d, alpha, a.walkers // REPEATS, 100 * i + 10 * j + r) for i, d in enumerate(DELTAS)
                for j, alpha in enumerate(ALPHAS) for r in range(REPEATS)]
        walks = pool.map(walk, jobs)
        fits = list(pool.map(apparent, grid))
        sds = list(pool.map(cramer_rao, bounds))
        walks = np.array(list(walks)).reshape(len(DELTAS), len(ALPHAS), REPEATS, -1)

    checks = []
    for i, d in enumerate(DELTAS):
        for j, alpha in enumerate(ALPHAS):
            mean, error = walks[i, j].mean(0), walks[i, j].std(0, ddof=1) / np.sqrt(REPEATS)
            diff = mean - layer_signal(d, *p, alpha, count=12)
            checks.append([f"{alpha:g}", f"{d:g}", f"{np.abs(diff).max():.4f}", f"{error.max():.4f}", f"{np.abs(diff / error).max():.1f}"])
    with open(os.path.join(out, "apparent.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fits[0])
        w.writerows([f"{v:.5g}" for v in r.values()] for r in fits)

    noise = 1 / SNR / 8
    md = ["# A voxel with two alternating layers, CDMD protocol\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, CPU, float64; {a.jobs} processes, {time.time() - start:.0f} s.\n",
          "D1, D2 in um^2/ms, period P in um, Delta in ms. beta = 2, equal thickness of the layers.\n",
          "## 1. Memory before or after the space operator\n",
          f"D1 = {p[0]:g}, D2 = {p[1]:g}, P = {p[2]:g}. Largest difference of S/S0 between the two forms for three time steps, no "
          "extrapolation:\n", table(forms, ["alpha", "Delta", "dt = 0.5 ms", "0.25 ms", "0.125 ms"]), "",
          "## 2. Random walk\n",
          f"The same voxel, {a.walkers} spins, lattice {SPACING:g} um. Largest over the 8 gradients:\n",
          table(checks, ["alpha", "Delta", "difference of S/S0", "standard error of the walk", "difference / error"]), "",
          "## 3-4. Limits without an equation in x, and the homogeneous fractional fit\n",
          f"Largest difference of S/S0 from two layers without exchange and from a homogenised voxel; the noise of one point is {noise:.4f} "
          "(64 directions). Then the fit with free D, alpha, beta: chi2 of the expected values, 13 degrees of freedom would add 13.\n",
          table([[f"{r['alpha']:g}", f"{r['D1']:g} / {r['D2']:g}", f"{r['period']:g}", f"{r['no_exchange']:.3f}", f"{r['homogenised']:.3f}",
                  f"{r['D_fit']:.2f}", f"{r['alpha_fit']:.3f}", f"{r['beta_fit']:.2f}", f"{r['chi2']:.0f}"] for r in fits],
                ["true alpha", "D1 / D2", "P", "from no exchange", "from homogenised", "D fitted", "alpha fitted", "beta fitted", "chi2"]), "",
          "## 5. Cramer-Rao SD\n",
          f"SNR {SNR:g}, {len(BVALS)} Delta. D1, D2 and P in per cent.\n",
          table([[f"{b[0]:g} / {b[1]:g}", f"{b[3]:g}", f"{b[2]:g}", "free" if b[4] else "known"] + [f"{100 * v:.0f}" for v in s[:3]]
                 + [f"{s[3]:.3f}", f"{s[5]:.2f}" if b[4] else "-"] for b, s in zip(bounds, sds)],
                ["D1 / D2", "alpha", "P", "fraction", "SD D1, %", "SD D2, %", "SD P, %", "SD alpha", "SD fraction"]), ""]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = {PAIRS[0]: "#257de0", PAIRS[1]: "#f47230"}
    for pair in PAIRS:
        s = [r for r in fits if (r["D1"], r["D2"], r["alpha"]) == (*pair, 1.0)]
        label = f"$D_1$ = {pair[0]:g}, $D_2$ = {pair[1]:g}"
        axes[0].plot(PERIODS, [r["no_exchange"] for r in s], "-", color=colors[pair], lw=2, label=f"{label}: no exchange")
        axes[0].plot(PERIODS, [r["homogenised"] for r in s], "--", color=colors[pair], lw=2, label=f"{label}: homogenised")
        axes[1].plot(PERIODS, [r["alpha_fit"] for r in s], "o-", color=colors[pair], lw=2, ms=7, mec="white", label=label)
    axes[0].axhline(noise, color="#555555", lw=1)
    axes[0].annotate("noise of one point", (PERIODS[0], noise), xytext=(0, 4), textcoords="offset points", fontsize=9)
    axes[0].set_yscale("log")
    axes[0].set_ylim(3e-4, None)
    axes[0].set_ylabel("Largest error of the signal, parts of $S_0$")
    axes[1].axhline(1, color="#555555", lw=1)
    axes[1].annotate("true $\\alpha$", (PERIODS[0], 1), xytext=(0, 4), textcoords="offset points", fontsize=9)
    axes[1].set_ylabel("$\\alpha$ of the homogeneous fractional fit")
    axes[1].set_ylim(None, 1.04)
    for ax, title in zip(axes, ("Simple limits against the equation in $x$, $t$", "Normal diffusion in layers looks fractional")):
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 40, 80, 160], ["2", "5", "10", "20", "40", "80", "160"])
        ax.minorticks_off()
        ax.set_xlabel("Period of the layers, µm")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "layers.png"), dpi=200)


if __name__ == "__main__":
    main()
