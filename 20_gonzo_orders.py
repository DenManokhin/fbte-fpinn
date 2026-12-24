"""Does the spread of the tracer in the Gonzo data set need a fractional order in space?

The profiles of script 19 (mean concentration by depth, four images) are fitted with the model of src/tracer.py.
Three things differ from the synthetic data of script 17:
  geometry   The cortex is folded and the tissue between two CSF surfaces has different thickness. The number of voxels
             in the layers gives the distribution of the half-thickness, and the model is the mean over such slabs.
  tissue     The tracer fills only the extracellular space, so the tissue shows a fraction of the CSF concentration.
             It is fitted separately for the cortex and the white matter; their shares in the layers are known.
  noise      Standard errors from blocks of 20 mm, correlated between neighbouring layers, and an unknown shift of the
             zero in every image (SD SHIFT). The CSF means have an uncertainty of CSF_ERROR.

Parts: 1 models compared by BIC in the whole cortex and in the lobes; 2 chi^2 for fixed beta, also with other
assumptions; 3 synthetic data with the same depths, geometry and noise: which orders would be found.

NumPy and SciPy on the CPU in float64. Usage: python 20_gonzo_orders.py [--profiles results/19_gonzo_profiles]
Writes results/20_gonzo_orders/{summary.md, fits.csv, orders.png} (--results-dir to change).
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
from scipy.optimize import least_squares

from src.tracer import solve_classical, solve_tracer

TIMES = np.array([4.5, 24.0, 48.0, 70.0])            # h; Look-Locker images at 4.4, 23.9, 47.9 and 69.9 h
CORTEX = 2.5                                         # mm, for the model with two diffusion coefficients
SHIFT, CSF_ERROR = 0.02, 0.05                        # fraction of the CSF peak; relative
# name: start, lower and upper bound, scale; D and the tissue fractions f are fitted as logarithms
PARAMETERS = {"alpha": (0.9, 0.3, 1.0, 0.1), "beta": (1.8, 1.05, 1.999, 0.1), "D": (-1.2, -6.0, 3.0, 0.3),
              "D_cortex": (-1.2, -6.0, 3.0, 0.3), "r": (0.005, 0.0, 0.1, 0.005), "f_cortex": (-1.2, -3.0, 1.0, 0.1),
              "f_white": (-1.2, -3.0, 1.0, 0.1)}
COMMON = ("D", "r", "f_cortex", "f_white")
MODELS = {"normal": COMMON, "normal, 2 D": COMMON + ("D_cortex",), "space": COMMON + ("beta",),
          "time": COMMON + ("alpha",), "full": COMMON + ("alpha", "beta")}


def load(folder, region, first=1.0):
    """Layers deeper than `first` mm as fractions of the CSF peak: dict with the data, their errors and the geometry."""
    z = np.load(os.path.join(folder, "covariance.npz"))
    grey = {}
    with open(os.path.join(folder, "profiles.csv")) as fh:
        for row in csv.DictReader(fh):
            if row["region"] == region:
                grey[float(row["depth_mm"])] = float(row["cortex_fraction"])
    mean = z[f"{region}/mean"]
    depth = z["edges"][:-1] + 0.5
    used = np.isfinite(mean).all(0) & (depth > first)
    n, peak = mean.shape[1], z[f"{region}/csf_near"].max()
    cov = z[f"{region}/covariance"]
    errors, lag1 = [], []
    for s in range(1, len(mean)):
        c = cov[s * n:(s + 1) * n, s * n:(s + 1) * n][np.ix_(used, used)]
        errors.append(np.sqrt(np.diag(c)))
        lag1.append(np.mean(np.diag(c, 1) / errors[-1][1:] / errors[-1][:-1]))
    return dict(data=mean[1:, used] / peak, error=np.array(errors) / peak, rho=float(np.clip(np.mean(lag1), 0, 0.95)),
                csf=z[f"{region}/csf_near"][1:] / peak, csf_all=z[f"{region}/csf"][1:] / peak, depth=depth[used],
                count=z[f"{region}/count"][used].astype(float), grey=np.array([grey[d] for d in depth[used]]))


def slabs(count, depth):
    """Half-thickness of the slabs (mm) and their weights: the area with tissue at a depth falls as the voxel count."""
    count = np.minimum.accumulate(count)
    weights = -np.diff(np.append(count, 0.0)) / count[0]
    return [(d + 0.5, w) for d, w in zip(depth, weights) if w > 0]


def forward(p, csf, region, one_slab=False):
    """Layer means (rows: images) and the CSF at the image times."""
    depth, grid = region["depth"], dict(dx=0.5, dt=0.5, times=TIMES)
    total, norm = np.zeros((len(TIMES), len(depth))), np.zeros(len(depth))
    for L, w in [(20.0, 1.0)] if one_slab else slabs(region["count"], depth):
        if "D_cortex" in p:
            c = solve_classical(lambda x: np.where(x < CORTEX, p["D_cortex"], p["D"]), p["r"], csf=csf, L=L, **grid)
        else:
            c = solve_tracer(p["alpha"], p["beta"], p["D"], p["r"], csf=csf, L=L, **grid)
        inside = depth < L
        total[:, inside] += w * c[:, np.rint(depth[inside] / 0.5).astype(int)]
        norm += w * inside
    share = p["f_cortex"] * region["grey"] + p["f_white"] * (1 - region["grey"])
    return total / norm * share, c[:, 0]


def cholesky(region, shift):
    lag = np.abs(np.subtract.outer(region["depth"], region["depth"]))
    return [np.linalg.cholesky(np.outer(e, e) * region["rho"] ** lag + shift ** 2) for e in region["error"]]


def unpack(names, theta, fixed):
    logs = ("D", "D_cortex", "f_cortex", "f_white")
    p = {"alpha": 1.0, "beta": 2.0, **fixed}
    p.update({k: float(np.exp(v)) if k in logs else float(v) for k, v in zip(names, theta)})
    return p, np.exp(theta[len(names):])


def fit(region, model, shift=SHIFT, one_slab=False, **fixed):
    """Least squares from two starts; `fixed`: values of alpha or beta that are not fitted."""
    names = [k for k in MODELS[model] if k not in fixed]
    factors = cholesky(region, shift)

    def residual(theta):
        c, g = forward(*unpack(names, theta, fixed), region, one_slab)
        return np.concatenate([np.linalg.solve(F, m - d) for F, m, d in zip(factors, c, region["data"])]
                              + [(g - region["csf"]) / (CSF_ERROR * region["csf"])])

    start, lower, upper, scale = (np.array(v) for v in zip(*(PARAMETERS[k] for k in names)))
    best = None
    for shifted in (0.0, 1.0):
        x0 = start - shifted * np.array([{"alpha": 0.3, "beta": 0.3, "D": 1.0, "D_cortex": 1.0}.get(k, 0) for k in names])
        s = least_squares(residual, [*x0, 0.0, 3.4, 2.3], diff_step=1e-4, xtol=1e-6, ftol=1e-6, max_nfev=60,
                          bounds=([*lower, -2.0, 1.5, -1.6], [*upper, 3.0, 5.3, 4.5]), x_scale=[*scale, 0.1, 0.2, 0.3])
        best = s if best is None or s.cost < best.cost else best
    p, csf = unpack(names, best.x, fixed)
    n = best.fun.size
    return {**p, "csf": csf, "chi2": 2 * best.cost, "bic": 2 * best.cost + len(best.x) * np.log(n), "n": n,
            "k": len(best.x)}


def simulate(region, truth, seed, shift=SHIFT):
    """The region with synthetic data: the parameters `truth` and one realisation of the noise."""
    rng = np.random.default_rng(seed)
    c, g = forward({k: v for k, v in truth.items() if k in PARAMETERS}, truth["csf"], region)
    noise = [F @ rng.standard_normal(len(F)) for F in cholesky(region, shift)]
    return {**region, "data": c + noise, "csf": g * (1 + CSF_ERROR * rng.standard_normal(len(g)))}


def run(task):
    label, region, model, options = task
    return label, model, fit(region, model, **options)


def table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--realisations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profiles", default=os.path.join("results", "19_gonzo_profiles"))
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "20_gonzo_orders")
    os.makedirs(out, exist_ok=True)
    start = time.time()
    names = ["all", "frontal", "parietal", "temporal", "occipital", "cingulate", "insula"]
    regions = {r: load(a.profiles, r) for r in names}
    whole = regions["all"]
    betas = [2.0, 1.95, 1.9, 1.8, 1.7, 1.6]
    variants = {"as in part 1": (whole, {}), "zero shift 1 %": (whole, dict(shift=0.01)),
                "zero shift 3 %": (whole, dict(shift=0.03)),
                "zero shift of every image free": (whole, dict(shift=0.3)),
                "no correlation between the layers": ({**whole, "rho": 0.0}, {}),
                "CSF: mean of all voxels": ({**whole, "csf": whole["csf_all"]}, {}),
                "without the layer at 1.5 mm": (load(a.profiles, "all", first=2.0), {}),
                "one slab, no folds": (whole, dict(one_slab=True))}

    with ProcessPoolExecutor(a.jobs) as pool:
        tasks = [(("region", r), regions[r], m, {}) for r in names for m in MODELS]
        tasks += [(("beta", v, b), region, "normal", {**options, "beta": b})
                  for v, (region, options) in variants.items() for b in betas]
        done = {(*label, m): e for label, m, e in pool.map(run, tasks)}
        base = done["region", "all", "normal"]
        truths = {}
        for orders in ((1.0, 2.0), (1.0, 1.9), (1.0, 1.7), (0.8, 1.6)):         # the other parameters: best fit to the data
            fixed = dict(alpha=orders[0], beta=orders[1])
            truths[orders] = base if orders == (1.0, 2.0) else fit(whole, "normal", **fixed)
        tasks = [(("simulated", *orders, k), simulate(whole, t, [a.seed, i, k]), m, {})
                 for i, (orders, t) in enumerate(truths.items()) for k in range(a.realisations) for m in ("normal", "full")]
        done.update({(*label, m): e for label, m, e in pool.map(run, tasks, chunksize=2)})

    md = ["# Gonzo data set: orders of the diffusion equation\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, numpy "
          f"{np.__version__}, CPU, float64; {a.jobs} processes, {time.time() - start:.0f} s.\n",
          f"Layers from 1 mm down to the last one of script 19, four images. Zero shift {100 * SHIFT:g} % of the CSF peak, "
          f"error of the CSF means {100 * CSF_ERROR:g} %. D in mm^beta / h^alpha, r in 1/h; f is the concentration in the tissue "
          "relative to the CSF.\n", "## 1. Models\n",
          "`normal`: D, r, f of both tissues; `2 D`: another D in the cortex; `space`: + beta; `time`: + alpha; `full`: + both. "
          "Three more parameters describe the CSF curve. Delta BIC is relative to `normal`: negative is better than `normal`.\n"]
    rows = []
    for r in names:
        e = {m: done["region", r, m] for m in MODELS}
        n, f = e["normal"], e["full"]
        rows.append([r, len(regions[r]["depth"]), f"{n['chi2']:.0f} / {n['n'] - n['k']}", f"{n['D']:.2f}", f"{n['r']:.4f}",
                     f"{n['f_cortex']:.2f}", f"{n['f_white']:.2f}", f"{e['space']['beta']:.2f}", f"{e['time']['alpha']:.2f}",
                     f"{f['alpha']:.2f}, {f['beta']:.2f}"]
                    + [f"{e[m]['bic'] - n['bic']:+.1f}" for m in list(MODELS)[1:]])
    md += [table(rows, ["region", "layers", "chi^2 / degrees of freedom, normal", "D", "r", "f cortex", "f white",
                        "beta (space)", "alpha (time)", "alpha, beta (full)"]
                 + [f"Delta BIC, {m}" for m in list(MODELS)[1:]]), "",
           "## 2. chi^2 minus its value at beta = 2, whole cortex, alpha = 1\n",
           "Above 4, 9, 16 the value of beta is 2, 3, 4 SD away. The last row shows what neglecting the folds would do.\n",
           table([[v, f"{done['beta', v, 2.0, 'normal']['chi2']:.0f}"]
                  + [f"{done['beta', v, b, 'normal']['chi2'] - done['beta', v, 2.0, 'normal']['chi2']:+.1f}" for b in betas[1:]]
                  for v in variants], ["assumptions", "chi^2, beta = 2"] + [f"beta = {b:g}" for b in betas[1:]]), "",
           "## 3. Synthetic data with the depths, folds and noise of the whole cortex\n",
           f"{a.realisations} realisations; the parameters other than the orders are those fitted to the real data. The last "
           "column: how often BIC prefers `full` to `normal`.\n"]
    rows = []
    for orders in truths:
        full = [done["simulated", *orders, k, "full"] for k in range(a.realisations)]
        normal = [done["simulated", *orders, k, "normal"] for k in range(a.realisations)]
        v = {q: np.array([e[q] for e in full]) for q in ("alpha", "beta", "D")}
        rows.append([f"{orders[0]}, {orders[1]}"]
                    + [f"{v[q].mean():.2f} ± {v[q].std(ddof=1):.2f}" for q in ("alpha", "beta")]
                    + [f"{truths[orders]['D']:.2f}", f"{v['D'].mean():.2f} ± {v['D'].std(ddof=1):.2f}",
                       f"{100 * np.mean([f['bic'] < n['bic'] for f, n in zip(full, normal)]):.0f} %"])
    md += [table(rows, ["alpha, beta", "alpha fitted", "beta fitted", "D", "D fitted", "fractional chosen"]), ""]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    keys = ["alpha", "beta", "D", "D_cortex", "r", "f_cortex", "f_white", "chi2", "bic"]
    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "model"] + keys + ["csf_peak", "csf_decay", "csf_rise"])
        for label, e in done.items():
            w.writerow(["/".join(map(str, label[:-1])), label[-1]] + [f"{e[q]:.6g}" if q in e else "" for q in keys]
                       + [f"{v:.6g}" for v in e["csf"]])
    plot(whole, base, truths[1.0, 1.7], os.path.join(out, "orders.png"))


def plot(region, normal, fractional, path):
    """Measured profiles with the best normal and the best beta = 1.7 fit, both with the fitted shift of the zero."""
    factors = cholesky(region, SHIFT)
    fig, axes = plt.subplots(1, len(TIMES), figsize=(14, 4), sharey=True)
    curves = [(normal, "normal diffusion", "#257de0", "-"), (fractional, "$\\beta$ = 1.7", "#f47230", "--")]
    for i, ax in enumerate(axes):
        error = 2 * region["error"][i]
        ax.errorbar(region["depth"], 100 * region["data"][i], 100 * error, fmt="o", ms=6, color="#222222", lw=1.2,
                    mec="white", label="data ± 2 SE" if i == 0 else None)
        for p, label, color, style in curves:
            c, _ = forward({k: v for k, v in p.items() if k in PARAMETERS}, p["csf"], region)
            weights = np.linalg.solve(factors[i].T, np.linalg.solve(factors[i], np.full(len(c[i]), SHIFT ** 2)))
            shift = weights @ (region["data"][i] - c[i])
            ax.plot(region["depth"], 100 * (c[i] + shift), style, color=color, lw=2, label=label if i == 0 else None)
        ax.axhline(0, color="#999999", lw=1)
        ax.set(xlabel="Depth, mm", title=f"{TIMES[i]:g} h after the injection")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean concentration, % of the CSF peak")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
