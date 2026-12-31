"""Can alpha, beta and D be recovered from the 16 numbers of the CDMD protocol? (plan, experiment 7)

Signal: exact echo signal of a homogeneous voxel with finite pulses (src/cdmd.py), S0 unknown. Noise: every image is
a magnitude image with Rician noise, SNR = S0 / sigma, sigma known; the data are means over 50 images with b = 0 and
over 32 or 64 directions, as in dwi-research-private.

1. Cramer-Rao SD for one and for two Delta.
2. Fits to simulated voxels: exact signal with the noise floor in the model, exact signal without it, and the current
   pipeline (formula with Delta - delta/3, no noise floor).
3. Simpler models: beta = 2 and beta = 2 alpha (quasi-diffusion) against the full one, chosen by BIC.
4. alpha different at the two Delta while the fit assumes one value.
5. Which tissue parameters would the current pipeline report as the medians of CDMD sub_005?
6. Normal but anisotropic diffusion, averaged over the directions: does it look fractional, and the other way round?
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
from scipy.optimize import least_squares

from src.cdmd import B0_IMAGES, BVALS, DELTAS, DIRECTIONS, SNR, exact_signal, rician_moments, signal

TRUTHS = {"normal": (0.8, 1.0, 2.0), "weak": (0.8, 0.95, 1.95), "brain": (0.83, 0.87, 1.86), "strong": (0.7, 0.8, 1.6)}
SHELLS = {"19 ms": (19.0,), "49 ms": (49.0,), "both": DELTAS}
METHODS = {"exact, noise floor": ("exact", True), "exact, no noise floor": ("exact", False),
           "delta/3, no noise floor": ("delta/3", False)}
MODELS = {"full": lambda p: p, "beta = 2": lambda p: (p[0], p[1], 2.0), "beta = 2 alpha": lambda p: (p[0], p[1], 2 * p[1])}
LOW, HIGH = (np.log(0.02), 0.3, 1.0), (np.log(10.0), 1.0, 2.0)
SUB005 = dict(D=0.73, alpha=0.823, beta=1.76, alpha_change=-0.07, D_change=0.15)      # dwi-research-private PR #2


def images(shells):
    return np.concatenate([[B0_IMAGES]] + [DIRECTIONS[d] for d in shells])


def curve(kind, shells, D, alpha, beta):
    """b = 0 first, then the shells."""
    return np.concatenate([[1.0]] + [signal(kind, d, D, alpha, beta) for d in shells])


def expected(S, snr):
    """Mean and SD of the averaged magnitude signal for S0 = 1."""
    mean, var = rician_moments(S, 1 / snr)
    return mean, np.sqrt(var)


def cramer_rao(job):
    name, snr, shells = job
    p = np.array(TRUTHS[name])
    use, n = SHELLS[shells], images(SHELLS[shells])
    f = lambda v: expected(v[3] * curve("exact", use, *v[:3]), snr)[0]
    v, h, J = np.append(p, 1.0), 1e-4, []
    for i in range(4):
        up, down = v.copy(), v.copy()
        up[i] += h if i != 1 or p[1] < 1 else 0            # alpha <= 1 and beta <= 2: one-sided there
        up[i] -= h if i == 2 and p[2] == 2 else 0
        down[i] -= h
        J.append((f(up) - f(down)) / (up[i] - down[i]))
    J = np.array(J).T / (expected(curve("exact", use, *p), snr)[1] / np.sqrt(n))[:, None]
    cov = np.linalg.inv(J.T @ J)
    sd = np.sqrt(np.diag(cov))
    ratio = np.array([0, -p[2] / p[1] ** 2, 1 / p[1], 0])
    return dict(tissue=name, snr=snr, shells=shells, sd_D=sd[0] / p[0], sd_alpha=sd[1], sd_beta=sd[2],
                corr=cov[1, 2] / sd[1] / sd[2], sd_ratio=np.sqrt(ratio @ cov @ ratio) / (p[2] / p[1]))


def simulate(p, snr, rng, shells=DELTAS, alphas=None):
    """Averaged magnitude data; `alphas` gives every Delta its own alpha."""
    S = np.concatenate([[1.0]] + [exact_signal(d, p[0], p[1] if alphas is None else alphas[i], p[2]) for i, d in enumerate(shells)])
    return np.array([np.abs(s + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / snr).mean()
                     for s, n in zip(S, images(shells))])


def fit(data, snr, kind="exact", floor=True, model="full", shells=DELTAS, beta=None):
    """Weighted least squares for (ln D, alpha, beta, S0); without the floor all points have the same weight."""
    n = images(shells)
    full = (lambda p: (p[0], p[1], beta)) if beta is not None else MODELS[model]
    low, high = np.array(LOW), np.array(HIGH)
    if model == "beta = 2 alpha":
        low[1] = 0.5
    if model != "full" or beta is not None:
        low, high = low[:2], high[:2]
    low, high = np.append(low, 0.5), np.append(high, 1.5)

    def predict(v):
        lnD, alpha, b = full(v[:-1])
        return v[-1] * curve(kind, shells, np.exp(lnD), alpha, b)

    def residual(v):
        S = predict(v)
        if not floor:
            return (S - data) * snr * 8
        mean, sd = expected(S, snr)
        return (mean - data) / (sd_fixed / np.sqrt(n))

    sd_fixed = expected(data, snr)[1]
    best = None
    for a0 in (0.7, 0.95):
        start = np.clip(np.append([np.log(0.8), a0, 1.8][:len(low) - 1], data[0]), low + 1e-6, high - 1e-6)
        s = least_squares(residual, start, bounds=(low, high), x_scale=np.append([0.3, 0.1, 0.1][:len(low) - 1], 0.01),
                          diff_step=1e-4, xtol=1e-8, ftol=1e-8)
        if best is None or s.cost < best.cost:
            best = s
    lnD, alpha, b = full(best.x[:-1])
    return dict(D=float(np.exp(lnD)), alpha=float(alpha), beta=float(b), S0=float(best.x[-1]), chi2=float(2 * best.cost),
                bic=float(2 * best.cost + len(best.x) * np.log(len(data))))


def voxels(job):
    """One batch of simulated voxels: every row is one fit."""
    part, name, setting, seed, count = job
    rng = np.random.default_rng(seed)
    p, rows = TRUTHS.get(name, name), []
    for i in range(count):
        common = dict(part=part, tissue=str(name), setting=setting, voxel=f"{seed}-{i}")
        if part == "methods":
            data = simulate(p, SNR, rng)
            for method, (kind, floor) in METHODS.items():
                r = fit(data, SNR, kind, floor)
                single = [fit(np.append(data[0], data[1 + 8 * k:9 + 8 * k]), SNR, kind, floor, shells=(d,), beta=r["beta"])
                          for k, d in enumerate(DELTAS)]
                rows.append({**common, "fit": method, **r, "alpha_change": single[1]["alpha"] - single[0]["alpha"],
                             "D_change": single[1]["D"] / single[0]["D"] - 1})
        elif part == "models":
            data = simulate(p, SNR, rng)
            rows += [{**common, "fit": m, **fit(data, SNR, model=m), "alpha_change": 0.0, "D_change": 0.0} for m in MODELS]
        else:                                                     # alpha changes by `setting` between the two Delta
            data = simulate(p, SNR, rng, alphas=(p[1], p[1] + setting))
            r = fit(data, SNR)
            single = [fit(np.append(data[0], data[1 + 8 * k:9 + 8 * k]), SNR, shells=(d,), beta=r["beta"])
                      for k, d in enumerate(DELTAS)]
            rows.append({**common, "fit": "one alpha", **r, "alpha_change": single[1]["alpha"] - single[0]["alpha"],
                         "D_change": single[1]["D"] / single[0]["D"] - 1})
    return rows


def profile(job):
    """chi2 of the best fit at a fixed alpha for data without scatter."""
    name, shells, alphas = job
    p, use = TRUTHS[name], SHELLS[shells]
    n = images(use)
    mean, sd = expected(curve("exact", use, *p), SNR)
    out = []
    for alpha in alphas:
        r = lambda v: (expected(v[2] * curve("exact", use, np.exp(v[0]), alpha, v[1]), SNR)[0] - mean) / (sd / np.sqrt(n))
        out.append(min(2 * least_squares(r, (np.log(p[0]), b, 1.0), bounds=((-4, 1.0, 0.5), (2.5, 2.0, 1.5)),
                                         x_scale=(0.3, 0.1, 0.01)).cost for b in (1.3, 1.9)))
    return out


def behind_the_medians(snr):
    """Parameters whose expected data the current pipeline fits with the joint medians of sub_005."""
    def pipeline(v):
        S = curve("exact", DELTAS, np.exp(v[0]), v[1], v[2])
        data = S if snr is None else expected(S, snr)[0]
        data = data / data[0]
        fit_ = lambda use, beta=None: fit_formula({d: data[1 + 8 * DELTAS.index(d):9 + 8 * DELTAS.index(d)] for d in use}, use, beta)
        joint = fit_(DELTAS)
        return joint, fit_

    target = np.array([np.log(SUB005["D"]), SUB005["alpha"], SUB005["beta"]])
    s = least_squares(lambda v: pipeline(v)[0] - target, (np.log(0.85), 0.9, 1.9), bounds=((-3, 0.5, 1.2), (1.5, 1.0, 2.0)),
                      x_scale=(0.3, 0.1, 0.1), diff_step=1e-3)
    joint, fit_ = pipeline(s.x)
    one, two = fit_((19.0,), joint[2]), fit_((49.0,), joint[2])
    return dict(snr="no noise" if snr is None else f"{snr:g}", D=float(np.exp(s.x[0])), alpha=float(s.x[1]), beta=float(s.x[2]),
                D_fit=float(np.exp(joint[0])), alpha_fit=float(joint[1]), beta_fit=float(joint[2]),
                alpha_change=float(two[1] - one[1]), D_change=float(np.exp(two[0] - one[0]) - 1))


def fit_formula(data, shells, beta=None):
    n = 3 if beta is None else 2
    r = lambda p: np.concatenate([signal("delta/3", d, np.exp(p[0]), p[1], p[2] if beta is None else beta) - data[d] for d in shells])
    return least_squares(r, (np.log(0.73), 0.82, 1.76)[:n], bounds=((-4, 0.1, 1.0)[:n], (2.5, 1.0, 2.0)[:n]),
                         x_scale=(0.3, 0.1, 0.1)[:n], diff_step=1e-5, xtol=1e-12, ftol=1e-12).x


def powder(along, across, floor=True):
    """b = 0, then the shells: normal diffusion with one fibre direction, mean over directions uniform on the sphere."""
    u, w = np.polynomial.legendre.leggauss(60)                    # cosine to the fibre
    b = np.concatenate([[0.0]] + [BVALS[d] for d in DELTAS])[:, None]
    S = np.exp(-b * (across + (along - across) * u ** 2))
    return (expected(S, SNR)[0] if floor else S) @ w / 2


def anisotropic(tensor):
    """Orders found in normal, anisotropic diffusion."""
    data = powder(*tensor)
    r = fit(data, SNR)
    one, two = (fit(np.append(data[0], data[1 + 8 * k:9 + 8 * k]), SNR, shells=(d,), beta=r["beta"]) for k, d in enumerate(DELTAS))
    return dict(true=f"normal, along {tensor[0]:g}, across {tensor[1]:g}", fitted="fractional, isotropic", D=r["D"], alpha=r["alpha"],
                beta=r["beta"], alpha_change=two["alpha"] - one["alpha"], along=np.nan, across=np.nan, chi2=r["chi2"])


def as_tensor(name):
    """The other way round: normal, anisotropic diffusion fitted to a fractional, isotropic tissue."""
    mean, sd = expected(curve("exact", DELTAS, *TRUTHS[name]), SNR)
    n = np.sqrt(images(DELTAS))
    s = min((least_squares(lambda v: (v[2] * powder(np.exp(v[0]), np.exp(v[1])) - mean) / (sd / n), (np.log(a), np.log(c), 1.0),
                           x_scale=(0.3, 0.3, 0.01)) for a, c in ((1.5, 0.3), (0.9, 0.7))), key=lambda s: s.cost)
    return dict(true=f"fractional, `{name}`", fitted="normal, anisotropic", D=np.nan, alpha=np.nan, beta=np.nan, alpha_change=np.nan,
                along=float(np.exp(s.x[0])), across=float(np.exp(s.x[1])), chi2=float(2 * s.cost))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--voxels", type=int, default=100)
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "23_identifiability_cdmd")
    os.makedirs(out, exist_ok=True)
    start = time.time()
    size = 20
    batches = [(part, name, setting, 100 * k + i, size) for k, (part, name, setting) in enumerate(
        [("methods", name, 0.0) for name in TRUTHS]
        + [("models", p, 0.0) for p in ("brain", (0.83, 0.87, 2.0), (0.83, 0.87, 1.74))]
        + [("change", "brain", c) for c in (-0.1, -0.05, 0.05, 0.1)]) for i in range(max(1, a.voxels // size))]
    alphas = np.linspace(0.75, 1.0, 26)
    with ProcessPoolExecutor(a.jobs) as pool:
        bound = pool.map(cramer_rao, [(t, s, d) for t in TRUTHS for s in (15.0, SNR, 40.0) for d in SHELLS])
        profiles = pool.map(profile, [(t, d, alphas) for t in ("brain",) for d in SHELLS])
        medians = pool.map(behind_the_medians, (None, 40.0, SNR, 20.0, 15.0))
        tensors = pool.map(anisotropic, [(1.0, 0.7), (1.3, 0.5), (1.7, 0.3), (1.7, 0.2)])
        tissues = pool.map(as_tensor, list(TRUTHS)[1:])
        rows = [r for batch in pool.map(voxels, batches) for r in batch]
        bound, profiles, medians, tensors = list(bound), list(profiles), list(medians), list(tensors) + list(tissues)
    for name, table in (("cramer_rao", bound), ("fits", rows), ("sub_005", medians), ("anisotropic", tensors)):
        with open(os.path.join(out, name + ".csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(table[0])
            w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in r.values()] for r in table)
    write_summary(bound, rows, medians, tensors, a, time.time() - start, os.path.join(out, "summary.md"))
    plot(profiles, alphas, rows, os.path.join(out, "identifiability.png"))


def write_summary(bound, rows, medians, tensors, a, seconds, path):
    line = lambda cells: "| " + " | ".join(cells) + " |"
    md = ["# Identifiability of alpha, beta and D, CDMD protocol\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, NumPy "
          f"{np.__version__}, SciPy {scipy.__version__}, CPU, float64; {a.jobs} processes, {seconds:.0f} s. "
          f"{a.voxels} simulated voxels per case, SNR {SNR:g} unless given.\n",
          "Tissues (D, alpha, beta): " + "; ".join(f"{k} {v}" for k, v in TRUTHS.items()) + ".\n",
          "## 1. Cramer-Rao SD\n",
          line(["tissue", "SNR", "Delta", "alpha", "beta", "D, %", "correlation of alpha and beta", "beta/alpha, %"]), line(["---"] * 8)]
    md += [line([r["tissue"], f"{r['snr']:g}", r["shells"], f"{r['sd_alpha']:.3f}", f"{r['sd_beta']:.3f}", f"{100 * r['sd_D']:.1f}",
                 f"{r['corr']:+.2f}", f"{100 * r['sd_ratio']:.1f}"]) for r in bound]

    def cell(use, key, truth):
        v = np.array([r[key] for r in use])
        return f"{np.mean(v) - truth:+.3f} ± {np.std(v, ddof=1):.3f}"

    md += ["\n## 2. Fits to simulated voxels: error, mean ± SD\n",
           line(["tissue", "fit", "alpha", "beta", "D, %", "alpha(49) - alpha(19)", "D(49)/D(19) - 1, %"]), line(["---"] * 7)]
    part = lambda name: [r for r in rows if r["part"] == name]
    for name, p in TRUTHS.items():
        for method in METHODS:
            use = [r for r in part("methods") if (r["tissue"], r["fit"]) == (name, method)]
            D = 100 * (np.array([r["D"] for r in use]) / p[0] - 1)
            md.append(line([name, method, cell(use, "alpha", p[1]), cell(use, "beta", p[2]), f"{D.mean():+.0f} ± {D.std(ddof=1):.0f}",
                            cell(use, "alpha_change", 0), f"{100 * np.mean([r['D_change'] for r in use]):+.0f}"]))
    md += ["\n## 3. Simpler models (exact signal, noise floor in the model)\n",
           line(["true (D, alpha, beta)", "fit", "alpha error", "chosen by BIC"]), line(["---"] * 4)]
    for name in dict.fromkeys(r["tissue"] for r in part("models")):
        use = [r for r in part("models") if r["tissue"] == name]
        p = TRUTHS.get(name) or tuple(float(v) for v in name.strip("()").split(","))
        bic = np.array([[r["bic"] for r in use if r["fit"] == m] for m in MODELS])
        for i, m in enumerate(MODELS):
            md.append(line([str(p), m, cell([r for r in use if r["fit"] == m], "alpha", p[1]),
                            f"{100 * np.mean(bic.argmin(0) == i):.0f} %"]))
    md += ["\n## 4. alpha changes between Delta = 19 and 49 ms (tissue `brain`), the joint fit assumes one value\n",
           line(["true change", "alpha of the joint fit minus alpha(19)", "beta error", "change found by the fits per Delta",
                 "chi2 per degree of freedom"]), line(["---"] * 5)]
    for c in sorted({r["setting"] for r in part("change")}):
        use = [r for r in part("change") if r["setting"] == c]
        p = TRUTHS["brain"]
        md.append(line([f"{c:+.2f}", cell(use, "alpha", p[1]), cell(use, "beta", p[2]), cell(use, "alpha_change", 0),
                        f"{np.mean([r['chi2'] for r in use]) / 13:.1f}"]))
    md += ["\n## 5. Tissue whose expected data the current pipeline (delta/3, no noise floor) fits with the medians of sub_005\n",
           f"Medians: D = {SUB005['D']}, alpha = {SUB005['alpha']}, beta = {SUB005['beta']}; per Delta alpha(49) - alpha(19) = "
           f"{SUB005['alpha_change']}, D(49)/D(19) - 1 = {100 * SUB005['D_change']:+.0f} %. The last two are not used in the search.\n",
           line(["SNR", "D", "alpha", "beta", "pipeline: D, alpha, beta", "alpha(49) - alpha(19)", "D(49)/D(19) - 1, %"]), line(["---"] * 7)]
    md += [line([r["snr"], f"{r['D']:.3f}", f"{r['alpha']:.3f}", f"{r['beta']:.3f}",
                 f"{r['D_fit']:.3f}, {r['alpha_fit']:.3f}, {r['beta_fit']:.3f}", f"{r['alpha_change']:+.3f}",
                 f"{100 * r['D_change']:+.0f}"]) for r in medians]
    md += ["\n## 6. Fractional isotropic or normal anisotropic diffusion? Expected data, noise floor in the model\n",
           "chi2 of a correct model is about 12 to 13 because of the scatter; the chi2 below is what the wrong model adds to it.\n",
           line(["true", "fitted model", "D or D along, across", "alpha", "beta", "alpha(49) - alpha(19)", "added chi2"]), line(["---"] * 7)]
    md += [line([r["true"], r["fitted"], f"{r['D']:.3f}" if np.isnan(r["along"]) else f"{r['along']:.2f}, {r['across']:.2f}",
                 *(("-",) * 3 if np.isnan(r["alpha"]) else (f"{r['alpha']:.3f}", f"{r['beta']:.3f}", f"{r['alpha_change']:+.3f}")),
                 f"{r['chi2']:.1f}"]) for r in tensors]
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")


def plot(profiles, alphas, rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    ax = axes[0]
    for values, (label, color) in zip(profiles, (("$\\Delta$ = 19 ms only", "#257de0"), ("$\\Delta$ = 49 ms only", "#1a9e77"),
                                                     ("both $\\Delta$", "#f47230"))):
        ax.plot(alphas, values, color=color, lw=2, label=label)
    ax.axhline(3.84, color="#999999", lw=1)
    ax.text(0.753, 4.2, "95 % interval", color="#555555")
    ax.axvline(TRUTHS["brain"][1], color="#222222", lw=1, ls=":")
    ax.set(xlabel="$\\alpha$", ylabel="$\\Delta\\chi^2$ of the best fit at this $\\alpha$", ylim=(0, 25),
           title=f"Profile of $\\alpha$, tissue 'brain', SNR {SNR:g}")
    ax.legend(frameon=False)
    ax = axes[1]
    colors = {"exact, noise floor": "#257de0", "exact, no noise floor": "#1a9e77", "delta/3, no noise floor": "#f47230"}
    for (method, color), marker in zip(colors.items(), "osD"):
        use = [r for r in rows if r["part"] == "methods" and r["fit"] == method]
        for name in TRUTHS:
            v = np.array([(r["beta"], r["alpha"]) for r in use if r["tissue"] == name])
            ax.plot((TRUTHS[name][2], v[:, 0].mean()), (TRUTHS[name][1], v[:, 1].mean()), color=color, lw=1, alpha=0.5)
            ax.errorbar(*v.mean(0), xerr=v[:, 0].std(), yerr=v[:, 1].std(), fmt=marker, color=color, ms=7, lw=1.5, capsize=3,
                        zorder=4, label=method.replace("delta/3", "$\\Delta - \\delta/3$") if name == "brain" else None)
    for name, p in TRUTHS.items():
        ax.plot(p[2], p[1], "x", color="#222222", ms=9, mew=2, label="truth" if name == "brain" else None, zorder=5)
        ax.annotate(name, (p[2], p[1]), xytext=(6, 8), textcoords="offset points", color="#222222")
    ax.set(xlabel="$\\beta$", ylabel="$\\alpha$", title="Estimates, mean ± SD over the voxels", ylim=(0.7, 1.04))
    ax.legend(frameon=False, loc="upper left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
