"""fPINN that is trained on the echo signals of the CDMD protocol, against least squares (plan, experiment 8).

One voxel gives 16 signals S(TE) (8 gradients, two Delta) and b = 0; means of 32 or 64 Rician images with SNR 23. The
network never gets the magnetisation inside the voxel. Two levels (src/signal_fpinn.py):
  homogeneous   unknown D, alpha, beta, S0; the network gives S(t). Starting values: fit with the formula Delta - delta/3.
  layers        unknown D1, D2, P, alpha, S0; the network gives m(x, t) in one period. Two starts, P = 10 and 35 um; the
                better one is kept.
Methods:
  LS                least squares with the exact signal (src/cdmd.py, src/layers.py)
  formula           homogeneous only: least squares with Delta - delta/3 and no noise floor
  fPINN, network    one loss for data and equation, the signal is the network at t = TE
  fPINN, integral   one loss, the signal is the integral of the equation up to TE
  fPINN, steps      the network is trained on the equation and its sensitivities only, the parameters move by Gauss-Newton
                    steps (train_gauss_newton)
All data sets are made with the exact signal, another time step than in the fPINN. Seed 0: expected values without scatter;
seed s sets both the noise and the initial network. chi2 is the misfit of the method itself; `true chi2` is that of the
exact signal with the parameters it found, so a method that follows the noise has a small chi2 and a large true chi2.

PyTorch on the CPU in float64. Usage: python 26_signal_fpinn.py [--jobs 5] [--seeds 0 1 2 3 4 5] [--levels ...]
Writes results/26_signal_fpinn/{summary.md, fits.csv, fpinn_vs_ls.png} (--results-dir to change).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")        # the runs below are parallel processes
import argparse
import csv
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.cdmd import DELTAS, SNR, curve, expected, fit, images
from src.layers import LAYER_STARTS, fit_layers, layer_curve
from src.signal_fpinn import HomogeneousFPINN, LayerFPINN, data_error, train_gauss_newton, train_joint

TRUTHS = {"homogeneous": {"normal": (0.8, 1.0, 2.0), "weak memory": (0.8, 0.95, 1.95), "sub_005": (0.83, 0.87, 1.86),
                          "strong memory": (0.7, 0.8, 1.6), "free water": (3.0, 1.0, 2.0)},
          "layers": {"normal, 20 um": (2.0, 0.1, 20.0, 1.0), "memory, 20 um": (2.0, 0.1, 20.0, 0.85),
                     "memory, 40 um": (2.0, 0.1, 40.0, 0.85)}}
NAMES = {"homogeneous": ("D", "alpha", "beta"), "layers": ("D1", "D2", "P", "alpha")}
METHODS = {"homogeneous": ("LS", "formula", "fPINN, network", "fPINN, integral", "fPINN, steps"),
           "layers": ("LS", "fPINN, integral", "fPINN, steps")}
DT = {"homogeneous": 0.5, "layers": 1.0}             # time step of the fPINN, ms
COLORS = {"LS": "#555555", "formula": "#a3a3a3", "fPINN, network": "#1baf7a", "fPINN, integral": "#f47230", "fPINN, steps": "#257de0"}


def exact(level, p):
    return curve("exact", DELTAS, *p) if level == "homogeneous" else layer_curve(*p, count=12)


def make_data(level, truth, seed):
    S, n = exact(level, TRUTHS[level][truth]), images(DELTAS)
    if seed == 0:
        return expected(S, SNR)[0]
    rng = np.random.default_rng([26, seed])
    return np.array([np.abs(s + (rng.standard_normal(k) + 1j * rng.standard_normal(k)) / SNR).mean() for s, k in zip(S, n)])


def run(task):
    level, truth, seed, method, start, a = task
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    data, began = make_data(level, truth, seed), time.perf_counter()
    if method == "LS":
        r = fit(data, SNR) if level == "homogeneous" else fit_layers(data, SNR)
    else:
        f = fit(data, SNR, "delta/3", "ignored") if level == "homogeneous" else None
        if method == "formula":
            r = f
        else:
            torch.manual_seed(seed)
            steps = method == "fPINN, steps"
            if level == "homogeneous":
                begin, kind = (np.log(f["D"]), f["alpha"], f["beta"], f["S0"]), HomogeneousFPINN
            else:
                begin, kind = (*np.log(LAYER_STARTS[start][:3]), LAYER_STARTS[start][3], data[0]), LayerFPINN
            model = kind(begin, dt=DT[level], sensitivities=steps, observe="network" if method == "fPINN, network" else "integral")
            if steps:
                count, inner = a[level + "_steps"]
                r = train_gauss_newton(model, data, SNR, inner=inner, steps=count, growth=a["growth"])
            else:
                r = train_joint(model, data, SNR, weight=a[level + "_weight"], iterations=a["iterations"])
    seconds = time.perf_counter() - began
    S = exact(level, [r[k] for k in NAMES[level]])
    true = np.sum(((expected(r["S0"] * S, SNR)[0] - data) / data_error(data, SNR)) ** 2)
    loss = r["chi2"] + (a[level + "_weight"] * r["residual"] ** 2 if "fPINN" in method and method != "fPINN, steps" else 0)
    return dict(level=level, truth=truth, seed=seed, method=method, start=start, **{k: r[k] for k in NAMES[level]}, S0=r["S0"],
                chi2=r["chi2"], true_chi2=float(true), residual=r.get("residual", float("nan")), loss=loss, seconds=seconds)


def errors(row):
    """Alpha and beta: difference from the truth, the others: relative error in per cent."""
    p = TRUTHS[row["level"]][row["truth"]]
    return [row[k] - t if k in ("alpha", "beta") else 100 * (row[k] / t - 1) for k, t in zip(NAMES[row["level"]], p)]


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--levels", nargs="+", default=list(TRUTHS), choices=list(TRUTHS))
    parser.add_argument("--truths", nargs="+", help="names of the voxels, default: all")
    parser.add_argument("--methods", nargs="+", help="default: all")
    parser.add_argument("--iterations", type=int, default=5000, help="L-BFGS iterations with one loss")
    parser.add_argument("--homogeneous-weight", type=float, default=1e7, help="weight of the equation with one loss")
    parser.add_argument("--layers-weight", type=float, default=1e8)
    parser.add_argument("--homogeneous-steps", type=int, nargs=2, default=(5, 300), help="Gauss-Newton steps, iterations after the first one")
    parser.add_argument("--layers-steps", type=int, nargs=2, default=(12, 300))
    parser.add_argument("--growth", type=float, default=1.25, help="growth of the iterations from step to step")
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "26_signal_fpinn")
    os.makedirs(out, exist_ok=True)
    began = time.time()

    tasks = [(level, truth, seed, m, start, vars(a)) for level in a.levels
             for truth in TRUTHS[level] if not a.truths or truth in a.truths
             for seed in a.seeds for m in METHODS[level] if not a.methods or m in a.methods
             for start in (range(len(LAYER_STARTS)) if level == "layers" and m != "LS" else (0,))]
    tasks.sort(key=lambda t: (t[0] == "homogeneous", "fPINN" not in t[3]))          # the slow runs first
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for job in as_completed([pool.submit(run, t) for t in tasks]):
            rows.append(job.result())
            r = rows[-1]
            print(f"[{len(rows)}/{len(tasks)}, {time.time() - began:.0f} s] {r['level']}, {r['truth']}, seed {r['seed']}, {r['method']}, start "
                  f"{r['start']}: " + ", ".join(f"{k} {r[k]:.4g}" for k in NAMES[r["level"]]) + f", chi2 {r['chi2']:.1f}, true chi2 "
                  f"{r['true_chi2']:.1f}, {r['seconds']:.0f} s", flush=True)
    fields = ["level", "truth", "seed", "method", "start", "D", "alpha", "beta", "D1", "D2", "P", "S0", "chi2", "true_chi2", "residual", "loss", "seconds"]
    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fields, restval="")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

    best = {}
    for r in rows:
        key = r["level"], r["truth"], r["seed"], r["method"]
        seconds = r["seconds"] + (best[key]["seconds"] if key in best else 0)       # both starts count
        best[key] = {**(r if key not in best or r["loss"] < best[key]["loss"] else best[key]), "seconds": seconds}
    write_summary(best, a, time.time() - began, os.path.join(out, "summary.md"))
    plot(best, a, os.path.join(out, "fpinn_vs_ls.png"))


def write_summary(best, a, seconds, path):
    noisy = [s for s in a.seeds if s]
    md = ["# fPINN on the signals of the CDMD protocol, synthetic voxels\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, torch {torch.__version__}, CPU, "
          f"float64; {a.jobs} processes, {seconds:.0f} s. SNR {SNR:g}, seeds {', '.join(map(str, noisy))}.\n",
          "D in um^2/ms, P in um. Bias and SD over the seeds: differences for alpha and beta, per cent for the others. `to LS`: RMS distance "
          "from least squares on the same data. `chi2`: misfit of the method itself, `true chi2`: of the exact signal with the same "
          "parameters (17 data).\n"]
    for level in a.levels:
        names, head = NAMES[level], []
        md.append({"homogeneous": "## Homogeneous voxel\n", "layers": "## Two layers\n"}[level])
        if level == "homogeneous":
            md.append(f"Weight {a.homogeneous_weight:g}, {a.iterations} iterations with one loss; {a.homogeneous_steps[0]} steps with "
                      f"{a.homogeneous_steps[1]} iterations after the first one, {a.growth:g} times more after every next one.\n")
        else:
            md.append(f"Weight {a.layers_weight:g}, {a.iterations} iterations with one loss; {a.layers_steps[0]} steps with "
                      f"{a.layers_steps[1]} iterations after the first one, {a.growth:g} times more after every next one. Time of both starts "
                      "together.\n")
        for title, seeds in (("Data without scatter", [0] if 0 in a.seeds else []), (f"Noise, {len(noisy)} seeds", noisy)):
            if not seeds:
                continue
            lines, unit = [], lambda k: k if k in ("alpha", "beta") else f"{k}, %"
            for truth, p in TRUTHS[level].items():
                for m in METHODS[level]:
                    s = [best[k] for k in ((level, truth, seed, m) for seed in seeds) if k in best]
                    if not s:
                        continue
                    e = np.array([errors(r) for r in s])
                    digits = [3 if k in ("alpha", "beta") else 1 for k in names]
                    row = [truth, " / ".join(f"{v:g}" for v in p), m]
                    if len(seeds) == 1:
                        row += [f"{v:+.{d}f}" for v, d in zip(e[0], digits)]
                    else:
                        row += [f"{v:+.{d}f} ± {u:.{d}f}" for v, u, d in zip(e.mean(0), e.std(0, ddof=1), digits)]
                        ls = [best.get((level, truth, r["seed"], "LS")) for r in s]
                        row += [f"{np.sqrt(np.mean([(r['alpha'] - q['alpha']) ** 2 for r, q in zip(s, ls)])):.3f}" if all(ls) else "-"]
                    row += [f"{np.mean([r['chi2'] for r in s]):.1f}", f"{np.mean([r['true_chi2'] for r in s]):.1f}",
                            f"{np.median([r['seconds'] for r in s]):.1f}"]
                    lines.append(row)
            head = ["voxel", " / ".join(names), "method"] + [unit(k) for k in names] + ([] if len(seeds) == 1 else ["alpha to LS"]) \
                + ["chi2", "true chi2", "time, s"]
            md += [f"### {title}\n", table(lines, head), ""]
    with open(path, "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def plot(best, a, path):
    """Error of alpha for every seed and method."""
    fig, axes = plt.subplots(1, len(a.levels), figsize=(6.4 * len(a.levels), 4.6), squeeze=False)
    for ax, level in zip(axes[0], a.levels):
        truths = [t for t in TRUTHS[level] if any(k[:2] == (level, t) for k in best)]
        methods = [m for m in METHODS[level] if any(k[0] == level and k[3] == m for k in best)]
        for i, truth in enumerate(truths):
            for j, m in enumerate(methods):
                e = [r["alpha"] - TRUTHS[level][truth][NAMES[level].index("alpha")]
                     for k, r in sorted(best.items(), key=lambda v: v[0][2]) if (k[0], k[1], k[3]) == (level, truth, m) and k[2]]
                x = i + 0.15 * (j - (len(methods) - 1) / 2) + np.linspace(-0.03, 0.03, len(e))
                ax.plot(x, e, "o", ms=7, color=COLORS[m], mec="white", mew=1, label=m if i == 0 else None)
        ax.axhline(0, color="#222222", lw=1)
        ax.set_xticks(range(len(truths)), [t.replace("um", "µm").replace(", ", ",\n") for t in truths])
        ax.set_title({"homogeneous": "Homogeneous voxel", "layers": "Two layers"}[level])
        ax.set_ylabel("Fitted $\\alpha$ minus true $\\alpha$")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
