"""fPINN against least squares with a finite-difference solver on the synthetic CSF tracer data of script 17.

The data are the same four images (the surface and 19 depths, 4.5 ... 70 h). Methods, all fit alpha, beta, D and r:
  LS             script 17: nonlinear least squares, solver of the second order in time, Richardson extrapolation
  LS, same grid  the same without the extrapolation: the scheme that the fPINN residual uses in space
  LS, free g     LS, but the CSF curve is a cubic spline through free values at KNOTS
  fPINN          src/tracer_fpinn.py, the CSF curve is a difference of two exponentials as in LS
  fPINN, free g  the CSF curve is the network at the surface, no shape is assumed

Parts: 1 fractional truths with noise 0, 1, 2, 5 % of the CSF peak; 2 normal diffusion with a CSF curve outside the
two-exponential family, where LS found a false beta < 2 in script 17. Seed s sets both the noise and the initial
network, so all methods see the same data.

The weight of the equation was chosen on other seeds (101-103, noise 2 %, 8000 L-BFGS iterations). RMS error of beta
for the weights 1 / 10 / 100: fPINN 0.033 / 0.031 / 0.099, fPINN with a free g 0.116 / 0.034 / 0.019. With 1 the network
leaves the equation to follow the noise, with 100 the parameters have not converged.

PyTorch on the CPU in float64. Usage: python 18_tracer_fpinn.py [--jobs 5] [--seeds 1 2 3 4 5] [--weight 10]
Writes results/18_tracer_fpinn/{summary.md, fits.csv, fpinn_vs_ls.png} (--results-dir to change).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")        # the runs below are parallel processes
import argparse
import csv
import importlib
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from src.tracer import IMAGE_TIMES, solve_classical, solve_tracer
from src.tracer_fpinn import TracerFPINN, train

step1 = importlib.import_module("17_tracer_identifiability")

TRUTHS = [(1.0, 1.7), (0.9, 1.8), (0.8, 1.6)]
NOISE = [0.0, 1.0, 2.0, 5.0]
METHODS = ["LS", "LS, same grid", "LS, free g", "fPINN", "fPINN, free g"]
KNOTS = np.array([4.5, 10.0, 25.0, 49.0, 70.0])      # h; the four images and one more near the peak
DEPTHS = np.append(0.0, step1.DEPTHS)
FIELD = dict(times=np.arange(2.0, 71.0, 2.0), dx=0.5, dt=0.25)      # points where the whole field is compared


def make_data(clean, noise, seed):
    return clean + noise / 100 * np.random.default_rng([18, seed]).standard_normal(clean.shape)


def least_squares_fit(data, noise, extrapolate):
    """The better of two starts, as in script 17."""
    sigma = max(noise, 0.1) / 100
    grid = {**step1.FIT_GRID, "extrapolate": extrapolate}
    starts = (None, {"alpha": 0.7, "beta": 1.4, "D": np.log(0.7)})
    e = min((step1.fit(data, sigma, "full", s, grid) for s in starts), key=lambda e: e["chi2"])
    field = solve_tracer(e["alpha"], e["beta"], e["D"], e["r"], csf=e["csf"], **FIELD)
    return e, field, np.sqrt(e["chi2"] / data.size) * sigma


def least_squares_free_csf(data, noise):
    """LS with alpha, beta, ln D, r and ln g at KNOTS (g = 0 at t = 0, cubic spline in ln(1 + t))."""
    sigma = max(noise, 0.1) / 100
    names = step1.MODELS["full"]

    def unpack(th):
        curve = CubicSpline(np.log1p(np.append(0.0, KNOTS)), np.append(0.0, np.exp(th[4:])))
        return dict(alpha=th[0], beta=th[1], D=np.exp(th[2]), r=th[3], csf=lambda t: curve(np.log1p(t)))

    def residual(th):
        model = step1.observe(solve_tracer(**unpack(th), **step1.FIT_GRID), step1.FIT_GRID["dx"])
        return ((model - data) / sigma).ravel()

    surface = np.interp(KNOTS, IMAGE_TIMES, np.maximum(data[:, 0], 0.05))
    lower = [step1.LOWER[k] for k in names] + [-6.0] * len(KNOTS)
    upper = [step1.UPPER[k] for k in names] + [3.0] * len(KNOTS)
    best = min((least_squares(residual, [*x, *np.log(surface)], bounds=(lower, upper), diff_step=1e-4, xtol=1e-6,
                              ftol=1e-6, x_scale=[step1.SCALE[k] for k in names] + [0.1] * len(KNOTS))
                for x in ((0.9, 1.8, np.log(0.5), 0.005), (0.7, 1.4, np.log(0.7), 0.005))), key=lambda s: s.cost)
    e = unpack(best.x)
    return e, solve_tracer(**e, **FIELD), np.sqrt(2 * best.cost / data.size) * sigma


def fpinn_fit(data, seed, weight, free, iterations):
    torch.manual_seed(seed)
    model = TracerFPINN(csf="network" if free else "curve")
    train(model, IMAGE_TIMES, DEPTHS, data, w_pde=weight, lbfgs=iterations)
    with torch.no_grad():
        e = {k: float(v) for k, v in model.parameters_physical().items()}
        x = torch.arange(model.nx) * model.dx
        field = model.at(FIELD["times"], x)
        misfit = np.sqrt(np.mean((model.at(IMAGE_TIMES, DEPTHS) - data) ** 2))
    return e, field, misfit


def run(task):
    kind, case, clean, field, noise, seed, method, weight, iterations = task
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    data = make_data(clean, noise, seed)
    start = time.perf_counter()
    if method == "LS, free g":
        e, c, misfit = least_squares_free_csf(data, noise)
    elif method.startswith("LS"):
        e, c, misfit = least_squares_fit(data, noise, method == "LS")
    else:
        e, c, misfit = fpinn_fit(data, seed, weight, method != "fPINN", iterations)
    seconds = time.perf_counter() - start
    error = np.linalg.norm(c - field) / np.linalg.norm(field)
    return dict(kind=kind, case=case, noise=noise, seed=seed, method=method, alpha=e["alpha"], beta=e["beta"], D=e["D"],
                r=e["r"], misfit=misfit, field_error=error, seconds=seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--noise", type=float, nargs="+", default=NOISE)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--weight", type=float, default=10.0, help="weight of the equation in the fPINN loss")
    parser.add_argument("--iterations", type=int, default=8000, help="L-BFGS iterations")
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "18_tracer_fpinn")
    os.makedirs(out, exist_ok=True)
    start = time.time()

    truth = {ab: step1.matched_D(*ab) for ab in TRUTHS}
    cases = []
    for ab in TRUTHS:
        p = (*ab, truth[ab], step1.R0)
        cases.append(("fractional", f"{ab[0]}/{ab[1]}", step1.observe(solve_tracer(*p, **step1.DATA_GRID), 0.25),
                      solve_tracer(*p, **FIELD), a.noise))
    curve = dict(csf=step1.gamma_curve, dx=0.25, dt=0.125)
    cases.append(("CSF curve", "1.0/2.0", step1.observe(solve_classical(step1.D0, step1.R0, **curve), 0.25),
                  solve_classical(step1.D0, step1.R0, times=FIELD["times"], **curve)[:, ::2],
                  [n for n in a.noise if n in (0.0, 2.0)]))
    tasks = [(kind, case, clean, field, noise, seed, method, a.weight, a.iterations)
             for kind, case, clean, field, levels in cases
             for noise in levels for seed in a.seeds for method in a.methods
             if noise > 0 or method.startswith("fPINN") or seed == a.seeds[0]]      # LS has no random start
    tasks.sort(key=lambda t: t[6].startswith("LS"))                                 # the slow runs first
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(run, tasks))
    true = {case: (*map(float, case.split("/")), truth.get(tuple(map(float, case.split("/"))), step1.D0))
            for _, case, *_ in cases}

    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rows[0])
        w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in r.values()] for r in rows)
    write_summary(rows, true, a, time.time() - start, os.path.join(out, "summary.md"))
    plot(rows, true, a, os.path.join(out, "fpinn_vs_ls.png"))


def select(rows, kind, case, noise, method):
    return sorted((r for r in rows if (r["kind"], r["case"], r["noise"], r["method"]) == (kind, case, noise, method)),
                  key=lambda r: r["seed"])


def write_summary(rows, true, a, seconds, path):
    def spread(values, digits=3):
        s = f"{np.mean(values):.{digits}f}"
        return s + (f" ± {np.std(values, ddof=1):.{digits}f}" if len(values) > 1 else "")

    md = ["# fPINN and least squares on the synthetic CSF tracer data\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, torch "
          f"{torch.__version__}, CPU, float64; {a.jobs} processes, {seconds:.0f} s. Seeds {', '.join(map(str, a.seeds))}; "
          f"weight of the equation {a.weight:g}, {a.iterations} L-BFGS iterations.\n",
          "Mean ± SD over the seeds. `misfit`: RMS difference from the data, percent of the CSF peak. `field error`: "
          "relative L2 error of c(x, t) for all depths and 2 ... 70 h, percent.\n"]
    for kind, title in (("fractional", "## 1. Fractional diffusion"),
                        ("CSF curve", "## 2. Normal diffusion, CSF curve outside the two-exponential family")):
        table = []
        for case in dict.fromkeys(r["case"] for r in rows if r["kind"] == kind):
            for noise in a.noise:
                for method in a.methods:
                    s = select(rows, kind, case, noise, method)
                    if s:
                        table.append([case.replace("/", ", "), f"{true[case][2]:.3f}", f"{noise:g} %", method]
                                     + [spread([r[k] for r in s]) for k in ("alpha", "beta", "D")]
                                     + [spread([100 * r[k] for r in s], 2) for k in ("misfit", "field_error")]
                                     + [f"{np.median([r['seconds'] for r in s]):.1f}"])
        if table:
            md += [title + "\n", step1.table(table, ["alpha, beta", "D", "noise", "method", "alpha fitted", "beta fitted",
                                                     "D fitted", "misfit, %", "field error, %", "time, s"]), ""]

    table = []
    for noise in a.noise:
        for method in a.methods:
            s = [r for r in rows if (r["kind"], r["noise"], r["method"]) == ("fractional", noise, method)]
            if s:
                e = np.array([[r["alpha"] - true[r["case"]][0], r["beta"] - true[r["case"]][1],
                               np.log(r["D"] / true[r["case"]][2])] for r in s])
                rms = np.sqrt((e ** 2).mean(0))
                table.append([f"{noise:g} %", method, len(s), f"{rms[0]:.3f}", f"{rms[1]:.3f}", f"{100 * rms[2]:.0f}",
                              f"{e[:, 0].mean():+.3f}", f"{e[:, 1].mean():+.3f}",
                              f"{100 * np.mean([r['field_error'] for r in s]):.2f}"])
    md += ["## 3. Errors over all fractional cases\n",
           step1.table(table, ["noise", "method", "fits", "RMS error alpha", "RMS error beta", "RMS error D, %",
                               "mean error alpha", "mean error beta", "field error, %"]), ""]
    with open(path, "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def plot(rows, true, a, path):
    """Error of beta for each seed: fPINN next to LS on the same data."""
    levels = [n for n in a.noise if n > 0]
    if not levels:
        return
    colors = {"LS": "#555555", "LS, free g": "#a3a3a3", "fPINN": "#257de0", "fPINN, free g": "#f47230"}
    fig, axes = plt.subplots(1, len(levels), figsize=(4.6 * len(levels), 4.4), sharey=True, squeeze=False)
    cases = [c for c in true if any(r["case"] == c and r["kind"] == "fractional" for r in rows)]
    methods = [m for m in a.methods if m in colors]
    for ax, noise in zip(axes[0], levels):
        for i, case in enumerate(cases):
            for j, m in enumerate(methods):
                e = [r["beta"] - true[case][1] for r in select(rows, "fractional", case, noise, m)]
                x = i + 0.2 * (j - (len(methods) - 1) / 2) + np.linspace(-0.04, 0.04, len(e))
                ax.plot(x, e, "o", ms=7, color=colors[m], mec="white", mew=1, label=m if i == 0 else None)
        ax.axhline(0, color="#222222", lw=1)
        ax.set_xticks(range(len(cases)), ["$\\alpha$ = {}, $\\beta$ = {}".format(*c.split("/")) for c in cases])
        ax.set_title(f"Noise {noise:g} % of the CSF peak")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Fitted $\\beta$ minus true $\\beta$")
    axes[0, -1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
