"""Can alpha, beta and D be recovered from a few images of a CSF tracer in the brain? (synthetic data)

The model is src/tracer.py: 1D space-time fractional diffusion from the brain surface inwards. The data imitate
the Gonzo data set (doi 10.5281/zenodo.14266867): the mean concentration at 1.5, 2.5, ..., 19.5 mm depth and at the
surface, 4.5, 25, 49 and 70 h after the injection, with Gaussian noise given in percent of the CSF peak.
The CSF curve is not known between the images, so its three parameters are fitted together with the model.

Parts:
  1  accuracy of the solver
  2  Cramer-Rao bound for alpha, beta, D and least squares over noise realisations
  3  choice between normal diffusion with clearance and the fractional model (BIC)
  4  normal diffusion with effects that the 1D model leaves out: does the fractional model win falsely?
  5  the same choice when normal diffusion with separate D in the cortex and in the white matter also competes

NumPy on the CPU in float64. Usage: python 17_tracer_identifiability.py [--jobs 5] [--realisations 100] [--seed 0]
Writes results/17_tracer_identifiability/{summary.md, fits.csv, identifiability.png} (--results-dir to change).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")        # the fits below run in parallel processes
import argparse
import csv
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from src.tracer import CSF, IMAGE_TIMES, csf_curve, solve_classical, solve_tracer

DEPTHS = np.arange(1.5, 20.0, 1.0)                   # mm; the first mm is left out (partial volume with the CSF)
NOISE = [1.0, 2.0, 5.0]                              # percent of the CSF peak
D0, R0 = 0.6, 0.004                                  # mm^2/h and 1/h: gadobutrol in white matter
TRUTHS = [(1.0, 2.0), (1.0, 1.9), (1.0, 1.7), (0.9, 1.8), (0.8, 1.6), (0.8, 2.0)]
FIT_GRID = dict(dx=0.5, dt=0.5)
DATA_GRID = dict(dx=0.25, dt=0.125)

# Fitted parameters of the models; the CSF parameters (log peak, decay, rise) are appended to each
START = {"alpha": 0.9, "beta": 1.8, "D": np.log(0.5), "r": 0.005, "D_cortex": np.log(0.5)}
LOWER = {"alpha": 0.3, "beta": 1.05, "D": np.log(0.02), "r": 0.0, "D_cortex": np.log(0.02)}
UPPER = {"alpha": 1.0, "beta": 1.999, "D": np.log(20.0), "r": 0.1, "D_cortex": np.log(20.0)}
SCALE = {"alpha": 0.1, "beta": 0.1, "D": 0.3, "r": 0.005, "D_cortex": 0.3}
MODELS = {"diffusion": ("D",), "diffusion + r": ("D", "r"), "space": ("beta", "D", "r"),
          "time": ("alpha", "D", "r"), "full": ("alpha", "beta", "D", "r"),
          "layers": ("D", "r", "D_cortex")}         # normal diffusion, D_cortex above CORTEX mm, D below
CORTEX = 3.0                                         # mm


def observe(profile, dx):
    """Values at the surface and at DEPTHS (linear interpolation between the nodes)."""
    x = dx * np.arange(profile.shape[1])
    return np.array([np.interp(np.append(0.0, DEPTHS), x, row) for row in profile])


def predict(theta, names, grid=FIT_GRID, **kw):
    par = {"alpha": 1.0, "beta": 2.0, "r": 0.0, **dict(zip(names, theta))}
    csf = np.exp(theta[len(names):])
    if "D_cortex" in par:
        layers = lambda x: np.where(x < CORTEX, np.exp(par["D_cortex"]), np.exp(par["D"]))
        return observe(solve_classical(layers, par["r"], csf=csf, **grid), grid["dx"])
    c = solve_tracer(par["alpha"], par["beta"], np.exp(par["D"]), par["r"], csf=csf, **grid, **kw)
    return observe(c, grid["dx"])


def fit(data, sigma, model, start=None, grid=FIT_GRID):
    """Least squares; returns the estimates, chi2 and BIC."""
    names = MODELS[model]
    x0 = [(start or {}).get(k, START[k]) for k in names] + list(np.log([max(data[:, 0].max(), 0.1), 20.0, 3.0]))
    lower = [LOWER[k] for k in names] + list(np.log([0.05, 3.0, 0.2]))
    upper = [UPPER[k] for k in names] + list(np.log([20.0, 200.0, 20.0]))
    x0 = np.clip(x0, np.array(lower) + 1e-6, np.array(upper) - 1e-6)
    sol = least_squares(lambda th: ((predict(th, names, grid) - data) / sigma).ravel(), x0, bounds=(lower, upper),
                        x_scale=[SCALE[k] for k in names] + [0.1, 0.2, 0.3], diff_step=1e-4, xtol=1e-6, ftol=1e-6)
    est = {"alpha": 1.0, "beta": 2.0, "r": 0.0, **dict(zip(names, sol.x))}
    est["D"] = np.exp(est["D"])
    est["csf"] = tuple(np.exp(sol.x[len(names):]))
    chi2 = 2 * sol.cost
    return {**est, "chi2": chi2, "bic": chi2 + len(sol.x) * np.log(data.size)}


def matched_D(alpha, beta):
    """D for which the profiles are closest to normal diffusion with D0: the hardest case to tell apart."""
    ref = observe(solve_tracer(1.0, 2.0, D0, R0, **FIT_GRID), FIT_GRID["dx"])
    def distance(log_d):
        return np.sum((observe(solve_tracer(alpha, beta, np.exp(log_d), R0, **FIT_GRID), FIT_GRID["dx"]) - ref) ** 2)
    return float(np.exp(minimize_scalar(distance, bounds=(np.log(0.05), np.log(5.0)), method="bounded").x))


def cramer_rao(alpha, beta, D, sigma, csf_known=False, r_known=False):
    """Lower bounds of the SDs of alpha, beta, ln D (, r) and the correlation matrix, noise SD sigma."""
    names = ["alpha", "beta", "D"] + ([] if r_known else ["r"])
    theta = [alpha, min(beta, 1.95), np.log(D)] + ([] if r_known else [R0]) + list(np.log(CSF))
    n_free = len(names) if csf_known else len(theta)
    fixed_r = R0 if r_known else None
    def value(th):
        if fixed_r is None:
            return predict(th, names).ravel()
        return predict(np.insert(th, 3, fixed_r), names + ["r"]).ravel()
    J = []
    for i in range(n_free):
        h = 1e-3 if i != 3 or r_known else 1e-4
        up, down = np.array(theta, float), np.array(theta, float)
        up[i] += 0.0 if (i == 0 and alpha >= 1.0) else h
        down[i] -= h
        J.append((value(up) - value(down)) / (up[i] - down[i]))
    cov = np.linalg.inv(np.array(J) @ np.array(J).T) * sigma ** 2
    sd = np.sqrt(np.diag(cov))
    return sd[:3], cov[:3, :3] / np.outer(sd[:3], sd[:3])


def gamma_curve(t):
    """Another plausible CSF curve, outside the fitted family (same peak time)."""
    s = np.asarray(t, float) / 6.7
    return s ** 1.5 * np.exp(1.5 * (1 - s)) * 0.9 + 0.1 * (1 - np.exp(-np.asarray(t, float) / 6.7)) * np.exp(-np.asarray(t, float) / 60)


def folded(half_widths=(3.0, 6.0, 12.0, 20.0), weights=(0.3, 0.3, 0.2, 0.2)):
    """Mean over tissue sheets of different thickness (gyri), each averaged at the depths it contains."""
    total, norm = 0.0, 0.0
    dx = 0.25
    for L, w in zip(half_widths, weights):
        c = solve_classical(D0, R0, L=L, dx=dx)
        full = np.zeros((len(IMAGE_TIMES), int(20 / dx) + 1))
        full[:, :c.shape[1]] = c
        inside = (np.arange(full.shape[1]) < c.shape[1]) * w
        total, norm = total + full * inside, norm + inside
    return total / norm


CONFOUNDERS = {
    "none": lambda: solve_classical(D0, R0),
    "cortex 3 mm, D = 0.5, white matter D = 0.7": lambda: two_layers(0.5),
    "cortex 3 mm, D = 0.35, white matter D = 0.7": lambda: two_layers(0.35),
    "ball of radius 60 mm": lambda: solve_classical(D0, R0, radius=60.0),
    "ball of radius 25 mm": lambda: solve_classical(D0, R0, radius=25.0),
    "gyri: sheets 6 to 40 mm thick": folded,
    "inflow 0.03 mm/h": lambda: solve_classical(D0, R0, velocity=0.03),
    "inflow 0.1 mm/h": lambda: solve_classical(D0, R0, velocity=0.1),
    "CSF curve outside the fitted family": lambda: solve_classical(D0, R0, csf=gamma_curve),
}


def two_layers(D_cortex, D_white=0.7):
    return solve_classical(lambda x: np.where(x < CORTEX, D_cortex, D_white), R0)


def realisation(task):
    kind, case, clean, noise, seed, models = task
    sigma = noise / 100
    data = clean if seed is None else clean + sigma * np.random.default_rng(seed).standard_normal(clean.shape)
    rows = []
    for m in models:
        best = fit(data, sigma, m)
        if m == "full":                              # a second start against local minima
            other = fit(data, sigma, m, {"alpha": 0.7, "beta": 1.4, "D": np.log(0.7)})
            best = min(best, other, key=lambda e: e["chi2"])
        rows.append((kind, case, noise, -1 if seed is None else seed[-1], m, best))
    return rows


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--realisations", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    out = os.path.join(a.results_dir, "17_tracer_identifiability")
    os.makedirs(out, exist_ok=True)
    start = time.time()

    truth = {ab: matched_D(*ab) if ab != (1.0, 2.0) else D0 for ab in TRUTHS}
    clean = {ab: observe(solve_tracer(*ab, truth[ab], R0, **DATA_GRID), DATA_GRID["dx"]) for ab in TRUTHS}
    solver_error = {ab: np.abs(observe(solve_tracer(*ab, truth[ab], R0, **FIT_GRID), FIT_GRID["dx"]) - clean[ab]).max()
                    for ab in TRUTHS}
    confounded = {k: observe(f(), 0.25) for k, f in CONFOUNDERS.items()}

    tasks = []
    for i, ab in enumerate(TRUTHS):
        for j, noise in enumerate(NOISE):
            tasks += [("fractional", ab, clean[ab], noise, [a.seed, 0, i, j, k], ("diffusion + r", "space", "time", "full"))
                      for k in range(a.realisations)]
    for i, (name, c) in enumerate(confounded.items()):
        tasks.append(("confounder", name, c, 1.0, None, ("diffusion + r", "full")))
        tasks += [("confounder", name, c, 2.0, [a.seed, 1, i, 0, k], ("diffusion + r", "full"))
                  for k in range(a.realisations)]
    thin_csf = {ab: observe(solve_tracer(*ab, truth[ab], R0, reservoir=3.0, **DATA_GRID), DATA_GRID["dx"])
                for ab in [(1.0, 1.9), (1.0, 1.7), (0.8, 1.6)]}
    for ab, c in thin_csf.items():
        tasks.append(("CSF 3 mm", ab, c, 1.0, None, ("full",)))
    choice = {"normal, D = 0.5 / 0.7": two_layers(0.5), "normal, D = 0.35 / 0.7": two_layers(0.35)}
    choice = {**{k: observe(c, 0.25) for k, c in choice.items()},
              **{f"fractional, {ab[0]}, {ab[1]}": clean[ab] for ab in TRUTHS[1:]}}
    for i, (name, c) in enumerate(choice.items()):
        for j, noise in enumerate((1.0, 2.0)):
            tasks += [("layers", name, c, noise, [a.seed, 2, i, j, k], ("layers", "space", "time", "full"))
                      for k in range(a.realisations)]
    with ProcessPoolExecutor(a.jobs) as pool:
        fits = [row for rows in pool.map(realisation, tasks, chunksize=4) for row in rows]
    F = {}
    for kind, case, noise, k, m, e in fits:
        F.setdefault((kind, case, noise, k >= 0, m), []).append(e)
    def get(kind, case, noise, m, key, noisy=True):
        return np.array([e[key] for e in F[kind, case, noise, noisy, m]])

    md = ["# Fractional diffusion of a CSF tracer: what can be recovered from four images\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, "
          f"numpy {np.__version__}, CPU, float64; {a.jobs} processes, {time.time() - start:.0f} s. "
          f"{a.realisations} noise realisations per case, seed {a.seed}.\n",
          f"Synthetic data: {len(DEPTHS)} depths and the surface at t = {', '.join(f'{t:g}' for t in IMAGE_TIMES)} h; "
          f"clearance r = {R0} 1/h; CSF curve with the peak 1 at 6.7 h. For each (alpha, beta) D is the value whose "
          f"profiles are closest to normal diffusion with D = {D0} mm^2/h. Fitted: the listed parameters, D, r and "
          "the three parameters of the CSF curve. Noise in percent of the CSF peak.\n"]
    md += ["## 1. Solver: max error on the grid of the fits (dx = 0.5 mm, dt = 0.5 h), CSF peak = 1\n",
           table([[f"{ab[0]}, {ab[1]}", f"{truth[ab]:.3f}", f"{solver_error[ab]:.1e}"] for ab in TRUTHS],
                 ["alpha, beta", "D", "max error"])]

    rows = []
    for ab in TRUTHS:
        for cond, kw in {"CSF curve and r fitted": {}, "CSF curve known": dict(csf_known=True),
                         "CSF curve and r known": dict(csf_known=True, r_known=True)}.items():
            sd, corr = cramer_rao(*ab, truth[ab], 0.02, **kw)
            rows.append([f"{ab[0]}, {ab[1]}", cond] + [f"{s:.3f}" for s in sd]
                        + [f"{corr[0, 1]:+.2f}", f"{corr[0, 2]:+.2f}", f"{corr[1, 2]:+.2f}"])
    md += ["\n## 2a. Cramer-Rao bound, noise 2 % (scales with the noise; beta = 2 is evaluated at 1.95)\n",
           table(rows, ["alpha, beta", "condition", "SD alpha", "SD beta", "SD ln D", "corr(alpha, beta)",
                        "corr(alpha, ln D)", "corr(beta, ln D)"])]
    rows = []
    for ab in TRUTHS:
        for noise in NOISE:
            v = {k: get("fractional", ab, noise, "full", k) for k in ("alpha", "beta", "D")}
            rows.append([f"{ab[0]}, {ab[1]}", f"{noise:g} %"]
                        + [f"{v[k].mean():.3f} ± {v[k].std(ddof=1):.3f}" for k in ("alpha", "beta")]
                        + [f"{truth[ab]:.3f}", f"{v['D'].mean():.3f} ± {v['D'].std(ddof=1):.3f}"])
    md += ["\n## 2b. Least squares, model `full` (alpha, beta, D, r), mean ± SD\n",
           table(rows, ["alpha, beta", "noise", "alpha fitted", "beta fitted", "D true", "D fitted"])]

    rows = []
    for ab in TRUTHS:
        for noise in NOISE:
            b = {m: get("fractional", ab, noise, m, "bic") for m in ("diffusion + r", "space", "time", "full")}
            best = np.array(list(b.values())).argmin(0)
            frac = np.minimum(np.minimum(b["space"], b["time"]), b["full"])
            rows.append([f"{ab[0]}, {ab[1]}", f"{noise:g} %"] + [f"{100 * np.mean(best == i):.0f}" for i in range(4)]
                        + [f"{np.median(b['diffusion + r'] - frac):+.1f}"])
    md += ["\n## 3. Model with the lowest BIC, percent of the realisations\n",
           "`diffusion + r`: D, r; `space`: beta, D, r; `time`: alpha, D, r; `full`: alpha, beta, D, r. "
           "Delta BIC = BIC(diffusion + r) - lowest BIC of the fractional models, > 6 is strong evidence.\n",
           table(rows, ["alpha, beta", "noise", "diffusion + r", "space", "time", "full", "median Delta BIC"])]

    rows = []
    for name in CONFOUNDERS:
        e = F["confounder", name, 1.0, False, "full"][0]
        c = F["confounder", name, 1.0, False, "diffusion + r"][0]
        v = {k: get("confounder", name, 2.0, "full", k) for k in ("alpha", "beta")}
        d = get("confounder", name, 2.0, "diffusion + r", "bic") - get("confounder", name, 2.0, "full", "bic")
        rows.append([name, f"{np.sqrt(c['chi2'] / confounded[name].size):.2f}", f"{e['alpha']:.3f}", f"{e['beta']:.3f}",
                     f"{v['alpha'].mean():.3f} ± {v['alpha'].std(ddof=1):.3f}",
                     f"{v['beta'].mean():.3f} ± {v['beta'].std(ddof=1):.3f}", f"{100 * np.mean(d > 0):.0f}",
                     f"{np.median(d):+.1f}"])
    md += ["\n## 4. Normal diffusion with effects outside the 1D model, fitted with the fractional model\n",
           "The truth is alpha = 1, beta = 2 in every row. `misfit` is the RMS residual of the normal-diffusion fit without "
           "noise, percent of the CSF peak. The last two columns: noise 2 %, how often BIC prefers `full` to "
           "`diffusion + r` (a false detection).\n",
           table(rows, ["effect", "misfit, %", "alpha, no noise", "beta, no noise", "alpha, 2 % noise",
                        "beta, 2 % noise", "false detections, %", "median Delta BIC"])]
    rows = [[f"{ab[0]}, {ab[1]}"] + [f"{F['CSF 3 mm', ab, 1.0, False, 'full'][0][k]:.3f}" for k in ("alpha", "beta")]
            for ab in thin_csf]
    md += ["\nFractional diffusion with a CSF layer of 3 mm, fitted with an infinite layer, no noise:\n",
           table(rows, ["alpha, beta", "alpha fitted", "beta fitted"])]

    rows = []
    for name in choice:
        for noise in (1.0, 2.0):
            b = {m: get("layers", name, noise, m, "bic") for m in ("layers", "space", "time", "full")}
            best = np.array(list(b.values())).argmin(0)
            frac = np.minimum(np.minimum(b["space"], b["time"]), b["full"])
            rows.append([name, f"{noise:g} %"] + [f"{100 * np.mean(best == i):.0f}" for i in range(4)]
                        + [f"{np.median(b['layers'] - frac):+.1f}"])
    md += [f"\n## 5. Model with the lowest BIC when D may differ between the cortex ({CORTEX:g} mm) and the white matter\n",
           "`layers`: normal diffusion with D_cortex, D, r. Percent of the realisations; Delta BIC = BIC(layers) - lowest BIC "
           "of the fractional models, so it should be negative for normal diffusion and positive for the others.\n",
           table(rows, ["truth", "noise", "layers", "space", "time", "full", "median Delta BIC"]), ""]
    plot(truth, clean, get, os.path.join(out, "identifiability.png"))
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "case", "noise_percent", "realisation", "model", "alpha", "beta", "D", "r", "chi2", "bic"])
        for kind, case, noise, k, m, e in fits:
            w.writerow([kind, case if isinstance(case, str) else f"{case[0]}/{case[1]}", noise, k, m]
                       + [f"{e[q]:.6g}" for q in ("alpha", "beta", "D", "r", "chi2", "bic")])
    print("\n".join(md))


def plot(truth, clean, get, path):
    """Left: profiles of normal and fractional diffusion with the closest D. Right: fitted beta, noise 2 %."""
    ab = (1.0, 1.7)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1, 1.05]))
    depth = np.linspace(0, 20, 41)
    shades = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    normal, frac = (solve_tracer(*p, truth[p], R0, dx=0.5, dt=0.5) for p in ((1.0, 2.0), ab))
    for i, t in enumerate(IMAGE_TIMES):
        left.plot(depth, normal[i], color=shades[i], lw=2, ls="--")
        left.plot(depth, frac[i], color=shades[i], lw=2, label=f"{t:g} h")
    left.plot([], [], color="#555555", lw=2, label="fractional, $\\beta$ = 1.7")
    left.plot([], [], color="#555555", lw=2, ls="--", label="normal, $\\beta$ = 2")
    left.set(xlabel="Depth under the surface, mm", ylabel="Concentration / CSF peak", xlim=(0, 20), ylim=(0, 1),
             title="Tracer profiles at the times of the images")
    left.legend(frameon=False)
    left.grid(alpha=0.25)

    names = [("fractional", p, f"$\\alpha$ = {p[0]:g}, $\\beta$ = {p[1]:g}", p[1]) for p in TRUTHS]
    names += [("confounder", k, k, 2.0) for k in CONFOUNDERS if k != "none"]
    for i, (kind, case, label, true) in enumerate(names):
        b = get(kind, case, 2.0, "full", "beta")
        color = "#257de0" if kind == "fractional" else "#f47230"
        lo, hi = np.percentile(b, [2.5, 97.5])
        right.plot([lo, hi], [i, i], color=color, lw=2)
        right.plot(np.median(b), i, "o", color=color, ms=8, mec="white", mew=1.5,
                   label={0: "1D model is correct", len(TRUTHS): "normal diffusion with an ignored effect"}.get(i))
        right.plot(true, i, "|", color="#222222", ms=16, mew=2, label="true value" if i == 0 else None)
    right.set_yticks(range(len(names)), [n[2] for n in names])
    right.invert_yaxis()
    right.set(xlabel="Fitted $\\beta$: median and 95 % interval, noise 2 %", xlim=(1.2, 2.03),
              title="Order in space recovered from four images")
    right.grid(axis="x", alpha=0.25)
    right.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
