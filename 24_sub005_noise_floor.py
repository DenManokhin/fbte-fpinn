"""Do the noise floor and the pulse formula explain the orders found in CDMD sub_005? (plan, experiments 7 and 9)

dwi-research-private fits the formula with Delta - delta/3 to magnitude images and finds different alpha and D at the
two Delta. The data set also has real-valued images of the same scan, which have no noise floor. So the same fits are
made to both kinds of images; if the difference between the Delta comes from the noise floor, it must be absent in the
real-valued images, and the magnitude images fitted with the floor in the model must give the same orders as them.

Data: Tian et al. 2022, Sci. Data 9:7; `--data-dir` is the folder that contains sub_005.
"""
import argparse
import csv
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from src.cdmd import DELTAS, fit, fit_powder
from src.cdmd_data import TISSUES, load, sigma_from_floor, sigma_from_pair

# images, signal, noise in the model, noise level ("slice": one sigma from air, "voxel": from the two kinds of images)
METHODS = {"magnitude, delta/3, floor ignored": ("dwi", "delta/3", "ignored", "slice"),
           "real, delta/3": ("dwi_real", "delta/3", "ignored", "slice"),
           "magnitude, exact, floor (sigma of air)": ("dwi", "exact", "rician", "slice"),
           "magnitude, exact, floor (sigma of the voxel)": ("dwi", "exact", "rician", "voxel"),
           "real, exact": ("dwi_real", "exact", "gaussian", "slice")}
KEYS = ("D", "alpha", "beta", "alpha_change", "D_change")


def one_voxel(job):
    voxel, tissue, images, sigma = job
    rows = []
    for method, (kind, formula, noise, level) in METHODS.items():
        s0 = images[kind][0]
        data, snr = images[kind] / s0, s0 / sigma[level]
        if not np.isfinite(snr):
            continue
        r = fit(data, snr, formula, noise)
        one, two = (fit(np.append(data[0], data[1 + 8 * k:9 + 8 * k]), snr, formula, noise, shells=(d,), beta=r["beta"])
                    for k, d in enumerate(DELTAS))
        r.update(alpha_change=two["alpha"] - one["alpha"], D_change=two["D"] / one["D"] - 1)
        r.update(chi2_split=one["chi2"] + two["chi2"], along=np.nan, across=np.nan, bic_powder=np.nan)
        if noise != "ignored":
            p = fit_powder(data, snr, noise)
            r.update(along=p["along"], across=p["across"], bic_powder=p["bic"])
        rows.append(dict(voxel=voxel, tissue=tissue, method=method, snr=snr, **r))
    return rows


def noise_levels(data):
    """Median signal of CSF voxels and of air at the largest b, and sigma of every voxel from the pair of images.

    CSF is reported only: its voxels contain some tissue, whose signal remains at the largest b.
    """
    m, r, keep = data["dwi"], data["dwi_real"], data["keep"]
    s0 = np.median(m[keep][:, 0])
    fast = keep & (data["tissue"] == "CSF") & (r[..., 10] < 0.15 * r[..., 0])                  # Delta 49, b 950: free water
    air = ~keep & (m[..., 0] > 0) & (m[..., 0] < 0.15 * s0)
    sigma = np.full(keep.shape, np.nan)
    for v in np.argwhere(keep):
        sigma[tuple(v)] = sigma_from_pair(m[tuple(v)], r[tuple(v)])
    return dict(s0=s0, csf=np.median(m[fast][:, -3:].mean(-1)) if fast.any() else np.nan, csf_voxels=int(fast.sum()),
                csf_real=np.median(r[fast][:, -3:].mean(-1)) if fast.any() else np.nan,
                air_real=np.median(r[air][:, -3:].mean(-1)) if air.any() else np.nan,
                air=np.median(m[air][:, -3:].mean(-1)) if air.any() else np.nan, air_voxels=int(air.sum()), sigma=sigma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--subject", default="sub_005")
    parser.add_argument("--slice", type=int, default=54)
    parser.add_argument("--voxels", type=int, default=1000, help="random voxels of the brain mask")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, f"24_{a.subject.replace('_', '')}_noise_floor")
    os.makedirs(out, exist_ok=True)
    start = time.time()
    data = load(a.data_dir, a.subject, a.slice)
    noise = noise_levels(data)
    if noise["air_voxels"] < 10:
        raise SystemExit("too few voxels with air in this slice for the noise level")
    sigma = sigma_from_floor(noise["air"])
    where = np.argwhere(data["keep"])
    chosen = where[np.sort(np.random.default_rng(0).choice(len(where), min(a.voxels, len(where)), replace=False))]
    jobs = [(f"{x}-{y}", data["tissue"][x, y], {k: data[k][x, y] for k in ("dwi", "dwi_real")},
             {"slice": sigma, "voxel": noise["sigma"][x, y]}) for x, y in chosen]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for voxel in pool.map(one_voxel, jobs, chunksize=8) for r in voxel]
    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rows[0])
        w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in r.values()] for r in rows)
    write_summary(data, noise, sigma, rows, len(chosen), a, time.time() - start, os.path.join(out, "summary.md"))
    plot(data, rows, os.path.join(out, "noise_floor.png"))


def write_summary(data, noise, sigma, rows, count, a, seconds, path):
    line = lambda cells: "| " + " | ".join(cells) + " |"
    keep = data["keep"]
    column = lambda use, key: np.array([r[key] for r in use], float)
    quart = lambda v, f: "{0} [{1}, {2}]".format(*(format(q, f) for q in np.nanquantile(v, (0.5, 0.25, 0.75))))
    md = [f"# Noise floor and pulse formula in CDMD {a.subject}, slice {a.slice}\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, CPU, float64; {a.jobs} processes, {seconds:.0f} s. {count} random voxels out of {keep.sum()}.\n",
          "## 1. Noise\n", line(["quantity", "value"]), line(["---"] * 2),
          line(["median S(b = 0), brain", f"{noise['s0']:.1f}"]),
          line([f"magnitude at the three largest b, CSF ({noise['csf_voxels']} voxels)", f"{noise['csf']:.2f}"]),
          line(["the same voxels, real-valued images", f"{noise['csf_real']:.2f}"]),
          line([f"magnitude at the three largest b, air ({noise['air_voxels']} voxels)", f"{noise['air']:.2f}"]),
          line(["the same voxels, real-valued images", f"{noise['air_real']:.2f}"]),
          line(["sigma from air; SNR = median S(b = 0) / sigma", f"{sigma:.2f}; {noise['s0'] / sigma:.1f}"]),
          line(["sigma from both kinds of images, brain voxels, median [IQR]", quart(noise["sigma"][keep], ".2f")]),
          line(["S(b = 0) / SD over the 50 images, median", f"{np.median(data['dwi'][keep][:, 0] / data['dwi_sd0'][keep]):.1f}"]),
          "\n## 2. Fits: median [IQR]\n",
          line(["voxels", "fit", "D, um^2/ms", "alpha", "beta", "alpha(49) - alpha(19)", "D(49)/D(19) - 1, %", "beta = 2, %"]),
          line(["---"] * 8)]
    groups = {"all": rows, **{t: [r for r in rows if r["tissue"] == t] for t in TISSUES}}
    for group, members in groups.items():
        for method in METHODS:
            use = [r for r in members if r["method"] == method]
            if len(use) >= 5:
                md.append(line([f"{group} ({len(use)})", method, quart(column(use, "D"), ".3f"), quart(column(use, "alpha"), ".3f"),
                                quart(column(use, "beta"), ".3f"), quart(column(use, "alpha_change"), "+.3f"),
                                quart(100 * column(use, "D_change"), "+.0f"), f"{100 * np.mean(column(use, 'beta') > 1.995):.0f}"]))
    reference = {r["voxel"]: r for r in rows if r["method"] == "real, exact"}
    md += ["\n## 3. Difference from the fit to the real-valued images in the same voxel (exact signal), median [IQR]\n",
           line(["fit", "alpha", "beta", "D, %"]), line(["---"] * 4)]
    for method in list(METHODS)[:-1]:
        pairs = [(r, reference[r["voxel"]]) for r in rows if r["method"] == method and r["voxel"] in reference]
        diff = lambda key: np.array([r[key] - q[key] for r, q in pairs])
        md.append(line([method, quart(diff("alpha"), "+.3f"), quart(diff("beta"), "+.3f"),
                        quart(np.array([100 * (r["D"] / q["D"] - 1) for r, q in pairs]), "+.0f")]))
    md += ["\n## 4. Fractional isotropic (4 parameters) or normal anisotropic diffusion (3 parameters)?\n",
           line(["voxels", "fit", "chi2 / 13, fractional", "D along", "D across", "BIC prefers the fractional model, %"]), line(["---"] * 6)]
    for group, members in groups.items():
        for method in list(METHODS)[2:]:
            use = [r for r in members if r["method"] == method]
            if len(use) >= 5:
                md.append(line([f"{group} ({len(use)})", method, quart(column(use, "chi2") / 13, ".1f"), quart(column(use, "along"), ".2f"),
                                quart(column(use, "across"), ".2f"),
                                f"{100 * np.mean(column(use, 'bic') < column(use, 'bic_powder')):.0f}"]))
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")


def plot(data, rows, path):
    from src.cdmd import BVALS
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    ax = axes[0]
    use = data["keep"] & (data["tissue"] == "white matter")
    for kind, style, name in (("dwi", "-", "magnitude"), ("dwi_real", "--", "real-valued")):
        mean = np.median(data[kind][use] / data[kind][use][:, :1], 0)
        for k, (d, color) in enumerate(zip(DELTAS, ("#257de0", "#f47230"))):
            ax.plot(BVALS[d], mean[1 + 8 * k:9 + 8 * k], style, color=color, lw=2, marker="o", ms=4, label=f"{name}, $\\Delta$ = {d:.0f} ms")
    ax.set(xlabel="b, ms/µm²", ylabel="S / S$_0$, median", yscale="log", title="White matter, mean over the directions")
    ax.legend(frameon=False)
    ax = axes[1]
    colors = ("#f47230", "#257de0", "#1a9e77")
    shown = ("magnitude, delta/3, floor ignored", "real, delta/3", "magnitude, exact, floor (sigma of air)")
    for method, color, style in zip(shown, colors, ("-", "--", ":")):
        v = np.sort([r["alpha_change"] for r in rows if r["method"] == method])
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), style, color=color, lw=2, label=method.replace("delta/3", "$\\Delta - \\delta/3$"))
    ax.axvline(0, color="#999999", lw=1)
    ax.axhline(0.5, color="#dddddd", lw=1, zorder=0)
    ax.set(xlim=(-0.4, 0.4), ylim=(0, 1), xlabel="$\\alpha$(49 ms) − $\\alpha$(19 ms)", ylabel="share of voxels below",
           title="Does $\\alpha$ change with $\\Delta$?")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
