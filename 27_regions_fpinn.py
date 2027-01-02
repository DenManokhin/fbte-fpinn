"""fPINN on real signals: means over regions of the brain, CDMD (plan, experiment 10).

Every region gives the 17 numbers of script 26: mean magnitude at b = 0 and at the 16 combinations of G and Delta, mean
over the directions and over the voxels of the region in the whole brain (labels aparc+aseg). The homogeneous model with
D, alpha, beta, S0 is fitted
  LS             by least squares with the exact signal and the noise floor (src/cdmd.py)
  fPINN, steps   by the fPINN of script 26 that is trained on the equation and its sensitivities, with Gauss-Newton steps for
                 the parameters; the same data and weights, several initial networks
Two controls by least squares: the real-valued images of the same scan, which have no noise floor, and normal diffusion
along and across fibres (`powder`, 3 parameters instead of 4).

The noise of a mean over a region is negligible, so chi2 measures how well the model describes the signal. It is given in
units of the noise of one voxel: 17 or less would be invisible in one voxel. The noise level comes from the mean magnitude
and the mean real-valued signal at the largest b. `true chi2` is that of the exact signal with the fitted parameters.

Data: Tian et al. 2022, Sci. Data 9:7; `--data-dir` is the folder with the subjects, each with dwi/ and dwi_real/.
PyTorch on the CPU in float64. Writes results/27_regions_fpinn/{summary.md, fits.csv, signals.csv, fpinn_vs_ls.png}.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")        # the runs below are parallel processes
import argparse
import csv
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.cdmd import BVALS, DELTAS, curve, expected, fit, fit_powder
from src.cdmd_data import REGIONS, load_regions, sigma_from_pair
from src.signal_fpinn import HomogeneousFPINN, data_error, train_gauss_newton

KEYS = ("D", "alpha", "beta")
COLORS = {"LS": "#555555", "fPINN, steps": "#257de0"}


def run(task):
    subject, region, signals, method, seed, a = task
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    images = signals["dwi_real" if method == "LS, real-valued" else "dwi"]
    data, snr = images / images[0], signals["dwi"][0] / sigma_from_pair(signals["dwi"], signals["dwi_real"])
    began = time.perf_counter()
    if method == "fPINN, steps":
        torch.manual_seed(seed)
        f = fit(data, snr, "delta/3", "ignored")
        model = HomogeneousFPINN((np.log(f["D"]), f["alpha"], f["beta"], f["S0"]), sensitivities=True)
        r = train_gauss_newton(model, data, snr, inner=a["inner"], steps=a["steps"], growth=a["growth"])
    elif method == "powder":
        r = fit_powder(data, snr)
    else:
        r = fit(data, snr, noise="gaussian" if method == "LS, real-valued" else "rician")
    seconds, true = time.perf_counter() - began, np.nan
    if method in COLORS:
        S = expected(r["S0"] * curve("exact", DELTAS, *(r[k] for k in KEYS)), snr)[0]
        true = float(np.sum(((S - data) / data_error(data, snr)) ** 2))
    return dict(subject=subject, region=region, method=method, seed=seed, voxels=signals["voxels"], snr=float(snr),
                **{k: r.get(k, np.nan) for k in (*KEYS, "along", "across", "S0", "chi2", "residual")}, true_chi2=true, seconds=seconds)


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def spread(values, digits):
    values = np.asarray(values, float)
    if np.isnan(values).any():
        return "-"
    return f"{values.mean():.{digits}f}" + (f" ± {values.std(ddof=1):.{digits}f}" if len(values) > 1 else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--subjects", nargs="+", default=["sub_001", "sub_002", "sub_003", "sub_005"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="initial networks")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5, help="Gauss-Newton steps")
    parser.add_argument("--inner", type=int, default=300, help="iterations after the first step")
    parser.add_argument("--growth", type=float, default=1.25, help="growth of the iterations from step to step")
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "27_regions_fpinn")
    os.makedirs(out, exist_ok=True)
    began = time.time()

    with ProcessPoolExecutor(min(a.jobs, len(a.subjects))) as pool:
        regions = dict(zip(a.subjects, pool.map(load_regions, [a.data_dir] * len(a.subjects), a.subjects)))
    print(f"signals of the regions: {time.time() - began:.0f} s", flush=True)
    shells = [(0.0, 0.0)] + [(d, b) for d in DELTAS for b in BVALS[d]]
    with open(os.path.join(out, "signals.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "region", "voxels", "Delta_ms", "b_ms_per_um2", "magnitude", "real_valued"])
        w.writerows([s, name, r["voxels"], d, b, f"{m:.6g}", f"{x:.6g}"] for s in a.subjects for name, r in regions[s].items()
                    for (d, b), m, x in zip(shells, r["dwi"], r["dwi_real"]))

    tasks = [(s, name, r, m, seed, vars(a)) for s in a.subjects for name, r in regions[s].items()
             for m in ("fPINN, steps", "LS", "LS, real-valued", "powder") for seed in (a.seeds if m == "fPINN, steps" else (0,))]
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(run, tasks):
            rows.append(r)
            if r["method"] == "fPINN, steps":
                print(f"[{len(rows)}/{len(tasks)}, {time.time() - began:.0f} s] {r['subject']}, {r['region']}, seed {r['seed']}: "
                      + ", ".join(f"{k} {r[k]:.4g}" for k in KEYS) + f", chi2 {r['chi2']:.1f}, {r['seconds']:.0f} s", flush=True)
    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    write_summary(rows, a, time.time() - began, os.path.join(out, "summary.md"))
    plot(rows, a, os.path.join(out, "fpinn_vs_ls.png"))


def select(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def write_summary(rows, a, seconds, path):
    names = [n for n in REGIONS if select(rows, region=n)]
    md = ["# fPINN on the mean signals of brain regions, CDMD\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, torch {torch.__version__}, CPU, "
          f"float64; {a.jobs} processes, {seconds:.0f} s. Subjects: {', '.join(a.subjects)}. fPINN: {a.steps} steps, {a.inner} "
          f"iterations after the first one, {a.growth:g} times more after every next one, initial networks {', '.join(map(str, a.seeds))}.\n",
          "D in um^2/ms. chi2 in units of the noise of one voxel (17 data).\n"]
    lines = []
    for name in names:
        for m in ("LS", "fPINN, steps", "LS, real-valued"):
            s = [[np.mean([r[k] for r in select(rows, region=name, method=m, subject=sub)]) for k in (*KEYS, "chi2", "true_chi2")]
                 for sub in a.subjects if select(rows, region=name, method=m, subject=sub)]
            lines.append([name, m] + [spread(v, d) for v, d in zip(np.transpose(s), (3, 3, 3, 1, 1))])
    md += ["## Mean ± SD over the subjects\n", table(lines, ["region", "method", "D", "alpha", "beta", "chi2", "true chi2"]), ""]

    lines = []
    for name in names:
        f, d, sd = select(rows, region=name, method="fPINN, steps"), [], []
        for r in f:
            ls = select(rows, region=name, method="LS", subject=r["subject"])[0]
            d.append([100 * (r["D"] / ls["D"] - 1), r["alpha"] - ls["alpha"], r["beta"] - ls["beta"], r["true_chi2"] - ls["true_chi2"]])
        for sub in a.subjects:
            s = select(f, subject=sub)
            if len(s) > 1:
                sd.append([np.std([r[k] for r in s], ddof=1) for k in ("alpha", "beta")])
        largest = np.abs(d).max(0)
        lines.append([name, f"{largest[0]:.2f}", *(f"{v:.4f}" for v in largest[1:3]), f"{max(v[3] for v in d):+.2f}",
                      *((f"{v:.4f}" for v in np.max(sd, 0)) if sd else ("-", "-")), f"{max(r['residual'] for r in f):.1e}",
                      f"{np.median([r['seconds'] for r in f]):.1f}",
                      f"{np.median([r['seconds'] for r in select(rows, region=name, method='LS')]):.2f}"])
    md += ["## fPINN against LS: largest difference over the subjects and the initial networks\n",
           "`SD`: largest SD over the initial networks. `residual`: RMS of the residual of the equation. Time of one fit.\n",
           table(lines, ["region", "D, %", "alpha", "beta", "true chi2 minus LS", "SD alpha", "SD beta", "residual", "fPINN, s", "LS, s"]), ""]

    lines = []
    for name in names:
        p, f = select(rows, region=name, method="powder"), select(rows, region=name, method="LS")
        lines.append([name, spread([r["voxels"] for r in f], 0), spread([r["snr"] for r in f], 1), spread([r["along"] for r in p], 2),
                      spread([r["across"] for r in p], 3), spread([r["chi2"] for r in p], 1), spread([r["chi2"] for r in f], 1)])
    md += ["## Normal diffusion along and across fibres\n",
           table(lines, ["region", "voxels", "SNR of one image", "D along", "D across", "chi2, 3 parameters", "chi2 of the fractional model, 4 parameters"]), ""]
    with open(path, "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def plot(rows, a, path):
    """alpha and beta of every subject: least squares and fPINN side by side."""
    names = [n for n in REGIONS if select(rows, region=n)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, k in zip(axes, ("alpha", "beta")):
        for i, name in enumerate(names):
            for j, sub in enumerate(a.subjects):
                y = i + 0.16 * (j - (len(a.subjects) - 1) / 2)
                for m, style in (("LS", dict(marker="o", ms=10, mfc="none", mew=1.6)), ("fPINN, steps", dict(marker="o", ms=5, mec="none"))):
                    x = [r[k] for r in select(rows, region=name, method=m, subject=sub)]
                    ax.plot(x, [y] * len(x), ls="", color=COLORS[m], label=m if i == j == 0 else None, **style)
        ax.set_xlabel({"alpha": "$\\alpha$ (1: no memory)", "beta": "$\\beta$ (2: normal)"}[k])
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
