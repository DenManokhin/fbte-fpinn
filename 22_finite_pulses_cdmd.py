"""Closed formulas for finite gradient pulses against the exact signal of the model (plan, experiment 6).

For the CDMD protocol (delta = 8 ms, Delta = 19 and 49 ms, 8 gradients each) the exact echo signal of a homogeneous
voxel (src/cdmd.py) is compared with four formulas S = E_alpha(-lambda T^alpha) that differ in the effective time T:
Delta - delta/3, Delta - delta (beta-1)/(beta+1), and two of Lin 2016. No noise.

1. Largest difference of the signals over the 16 points.
2. Error of D, alpha, beta if the formula is fitted to the exact signal (least squares, S0 known), for both Delta
   together, and the false change of alpha and D between Delta = 19 and 49 ms with beta fixed to the joint estimate.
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

from src.cdmd import BVALS, DELTAS, DIRECTIONS, FORMULAS, SNR, exact_signal, formula_signal, signal

ALPHA, BETA, D = (0.6, 0.7, 0.8, 0.9, 1.0), (1.2, 1.4, 1.6, 1.8, 2.0), (0.4, 0.7, 1.0)
REAL = dict(D=0.73, alpha=0.823, beta=1.76)      # medians of sub_005, dwi-research-private PR #2, formula delta/3
LOW, HIGH = (np.log(0.02), 0.1, 1.0), (np.log(10.0), 1.0, 2.0)
STARTS = ((np.log(0.7), 0.65, 1.7), (np.log(0.7), 0.92, 1.85))


def fit(data, kind, shells=DELTAS, beta=None):
    """Least squares fit of (D, alpha, beta), or (D, alpha) at a given beta; returns the estimate and the RMS residual."""
    n = 3 if beta is None else 2

    def residual(p):
        b = p[2] if beta is None else beta
        return np.concatenate([signal(kind, d, np.exp(p[0]), p[1], b) - data[d] for d in shells])

    best = min((least_squares(residual, s[:n], bounds=(LOW[:n], HIGH[:n]), x_scale=(0.3, 0.1, 0.1)[:n], diff_step=1e-4,
                              xtol=1e-10, ftol=1e-10) for s in STARTS), key=lambda r: r.cost)
    return dict(D=float(np.exp(best.x[0])), alpha=float(best.x[1]), beta=float(best.x[2]) if beta is None else beta,
                rms=float(np.sqrt(np.mean(best.fun ** 2))))


def study(task):
    kind, d0, alpha, beta = task
    exact = {d: exact_signal(d, d0, alpha, beta) for d in DELTAS}
    row = dict(formula=kind, D=d0, alpha=alpha, beta=beta)
    for d in DELTAS:
        row[f"error_{d:g}"] = float(np.abs(formula_signal(kind, d, d0, alpha, beta) - exact[d]).max())
    joint = fit(exact, kind)
    row.update({f"{k}_fit": v for k, v in joint.items()})
    single = {d: fit(exact, kind, (d,), joint["beta"]) for d in DELTAS}
    row["alpha_change"] = single[49.0]["alpha"] - single[19.0]["alpha"]
    row["D_change"] = single[49.0]["D"] / single[19.0]["D"] - 1
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "22_finite_pulses_cdmd")
    os.makedirs(out, exist_ok=True)
    start = time.time()
    tasks = [(kind, d, al, be) for kind in FORMULAS for d in D for al in ALPHA for be in BETA]
    brain = [(kind, REAL["D"], REAL["alpha"], REAL["beta"]) for kind in FORMULAS]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(study, tasks + brain, chunksize=5))
    rows, brain = rows[:len(tasks)], rows[len(tasks):]
    # which parameters of the exact model give the signal that the formula describes with the published estimates
    back = fit({d: formula_signal("delta/3", d, **REAL) for d in DELTAS}, "exact")
    with open(os.path.join(out, "fits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rows[0])
        w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in r.values()] for r in rows + brain)
    write_summary(rows, brain, back, a, time.time() - start, os.path.join(out, "summary.md"))
    plot(rows, os.path.join(out, "finite_pulses.png"))


def write_summary(rows, brain, back, a, seconds, path):
    line = lambda cells: "| " + " | ".join(cells) + " |"
    noise = 1 / SNR / np.sqrt(64)
    md = ["# Closed formulas for finite pulses, CDMD protocol\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, NumPy "
          f"{np.__version__}, SciPy {scipy.__version__}, CPU, float64; {a.jobs} processes, {seconds:.0f} s.\n",
          f"Grid: alpha {ALPHA}, beta {BETA}, D {D} um^2/ms ({len(rows) // len(FORMULAS)} cases). No noise. For comparison: "
          f"the SD of a signal averaged over 64 directions at SNR {SNR:g} is {noise:.4f} S0.\n",
          "## 1. Largest |formula - exact| over the 8 gradients, in units of S0 (median and maximum over the grid)\n",
          line(["formula", "Delta = 19 ms", "Delta = 49 ms", "alpha = 1 only, both Delta"]), line(["---"] * 4)]
    pick = lambda kind, key, use=rows: np.array([r[key] for r in use if r["formula"] == kind])
    for kind in FORMULAS:
        e19, e49, al = pick(kind, "error_19"), pick(kind, "error_49"), pick(kind, "alpha")
        md.append(line([kind, *(f"{np.median(e):.4f}, {e.max():.4f}" for e in (e19, e49)),
                        f"{max(e19[al == 1].max(), e49[al == 1].max()):.4f}"]))
    md += ["\n## 2. Formula fitted to the exact signal: estimate minus truth (median, then the range over the grid)\n",
           line(["formula", "alpha", "beta", "D, %", "RMS residual", "alpha(49) - alpha(19)", "D(49)/D(19) - 1, %"]),
           line(["---"] * 7)]
    span = lambda v, digits: f"{np.median(v):+.{digits}f} [{v.min():+.{digits}f}, {v.max():+.{digits}f}]"
    for kind in FORMULAS:
        md.append(line([kind, span(pick(kind, "alpha_fit") - pick(kind, "alpha"), 3),
                        span(pick(kind, "beta_fit") - pick(kind, "beta"), 3),
                        span(100 * (pick(kind, "D_fit") / pick(kind, "D") - 1), 0), f"{np.median(pick(kind, 'rms_fit')):.4f}",
                        span(pick(kind, "alpha_change"), 3), span(100 * pick(kind, "D_change"), 0)]))
    md += [f"\n## 3. Brain values: D = {REAL['D']}, alpha = {REAL['alpha']}, beta = {REAL['beta']}\n",
           line(["formula", "max error 19 ms", "max error 49 ms", "D fitted", "alpha fitted", "beta fitted", "alpha(49) - alpha(19)",
                 "D(49)/D(19) - 1, %"]), line(["---"] * 8)]
    for r in brain:
        md.append(line([r["formula"], f"{r['error_19']:.4f}", f"{r['error_49']:.4f}", f"{r['D_fit']:.3f}", f"{r['alpha_fit']:.3f}",
                        f"{r['beta_fit']:.3f}", f"{r['alpha_change']:+.3f}", f"{100 * r['D_change']:+.0f}"]))
    md += ["\nThe other way round: these values are medians of CDMD sub_005 fitted with the formula delta/3. The closest signal of "
           f"the exact model (RMS difference {back['rms']:.4f}) has D = {back['D']:.3f}, alpha = {back['alpha']:.3f}, "
           f"beta = {back['beta']:.3f}."]
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")


def plot(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    ax = axes[0]
    fine = np.linspace(0.001, 1, 60)
    for d, color in zip(DELTAS, ("#257de0", "#f47230")):
        b, q = fine * BVALS[d][-1], np.sqrt(fine * BVALS[d][-1] / (d - 8 / 3))
        ax.semilogy(b, exact_signal(d, **REAL, q=q), color=color, lw=2, label=f"exact, $\\Delta$ = {d:g} ms")
        ax.semilogy(b, formula_signal("delta/3", d, **REAL, q=q), "--", color=color, lw=2,
                    label=f"formula with $\\Delta - \\delta/3$, {d:g} ms")
    ax.set(xlabel="b, ms/µm²", ylabel="S / S$_0$", title="Signal for D = 0.73 µm²/ms, $\\alpha$ = 0.823, $\\beta$ = 1.76")
    ax.legend(frameon=False)
    ax = axes[1]
    for r in rows:
        if r["formula"] == "delta/3" and r["D"] == 0.7:
            if np.hypot(r["beta_fit"] - r["beta"], r["alpha_fit"] - r["alpha"]) > 0.02:
                ax.annotate("", (r["beta_fit"], r["alpha_fit"]), (r["beta"], r["alpha"]),
                            arrowprops=dict(arrowstyle="-|>", color="#f47230", lw=1.6, shrinkA=3, shrinkB=0))
            ax.plot(r["beta"], r["alpha"], "o", color="#222222", ms=6)
    ax.plot([], [], "o", color="#222222", label="true orders")
    ax.plot([], [], "-", color="#f47230", lw=1.6, label="arrow to the orders fitted with $\\Delta - \\delta/3$")
    ax.set(xlabel="$\\beta$", ylabel="$\\alpha$", xlim=(0.95, 2.05), ylim=(0.5, 1.08), title="Bias of the formula, D = 0.7 µm²/ms, no noise")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
