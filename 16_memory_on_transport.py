"""Where does the memory of the fractional Bloch-Torrey equation act? (experiment 5 of the plan)

Compares four forms of the equation (src/pgse.py) for the PGSE sequence with a Monte Carlo CTRW, in
which spins wait, jump and collect phase all the time, so no equation is assumed:
  full       Caputo derivative of the whole equation (src/fdm_solver.py)
  transport  memory on the transport term only, no phase in the kernel
  inside     phase factor in the kernel, space operator under the memory (Hanyga & Seredynska, Lin)
  ctrw       phase factor in the kernel, space operator applied last (fractional Feynman-Kac equation)

Checks: D = 0 gives S/S0 = 1; alpha = 1 gives the classical formulas; narrow pulses give Ingo's
E_alpha(-D |q|^beta Delta^alpha); the signal does not depend on the origin of x; convergence in time
step, space step and box size; agreement with the CTRW for the CDMD protocol and for a sequence with
unequal pulses.

NumPy on the CPU in float64. Usage: python 16_memory_on_transport.py [--jobs 5] [--walkers 1000000] [--seed 0]
Writes results/16_memory_on_transport/{summary.md, *.csv, signal.png} (--results-dir to change).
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
from scipy.special import gammaln

from src.pgse import FORMS, GAMMA, PGSE, signal_ctrw, signal_homogeneous, signal_pde

# Median joint fits of sub_005, slice 54 (dwi-research-private PR #2): D in um^2/ms at the reference
# scales q_ref, t_ref, converted to the generalized D in um^beta / ms^alpha.
Q_REF, T_REF = 0.2765, 27.51                         # rad/um, ms
def generalized(D, alpha, beta):
    return D * Q_REF ** (2 - beta) * T_REF ** (1 - alpha)

TISSUES = {"white matter": (generalized(0.67, 0.724, 1.65), 0.724, 1.65),
           "cortex": (generalized(0.76, 0.883, 1.85), 0.883, 1.85),
           "test": (1.0, 0.8, 1.6)}
GS = [31.0, 68.0, 105.0, 142.0, 179.0, 216.0, 253.0, 290.0]    # CDMD, mT/m
SEQUENCES = {"CDMD, Delta = 19": dict(delta=8.0, Delta=19.0),
             "CDMD, Delta = 49": dict(delta=8.0, Delta=49.0),
             "unequal, 4 / 16 ms": dict(delta=4.0, Delta=8.0, delta2=16.0),
             "unequal, 16 / 4 ms": dict(delta=16.0, Delta=19.0, delta2=4.0)}
TAU = 0.01                                           # waiting time scale of the walk, ms
REPEATS = 5
BOX = dict(dt=0.05, dx=0.5, half_width=160.0)


def job(spec):
    kind, args, kw = spec
    if kind == "mc":
        return signal_ctrw(*args, **kw)
    return {"scalar": signal_homogeneous, "pde": signal_pde}[kind](*args, **kw)


def ingo(D, alpha, beta, q, Delta):
    """Series of E_alpha(-z); z = D q^beta Delta^alpha is about 1.6 here, so there is no cancellation."""
    z, k = D * q ** beta * Delta ** alpha, np.arange(200)
    return float(np.sum((-1.0) ** k * np.exp(k * np.log(z) - gammaln(alpha * k + 1))))


def orders(errors):
    return ["-"] + [f"{np.log2(a / b):.2f}" if a > 0 and b > 0 else "-" for a, b in zip(errors, errors[1:])]


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--walkers", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    out = os.path.join(a.results_dir, "16_memory_on_transport")
    os.makedirs(out, exist_ok=True)
    start = time.time()

    D, al, be = TISSUES["test"]
    s142 = PGSE(142.0)
    jobs = {}
    # 1. D = 0
    for f in FORMS:
        for alpha in (0.9, 0.7):
            jobs["D0", f, alpha] = ("pde", (f, s142, 0.0, alpha, be), dict(dt=0.05, dx=0.5, half_width=40.0))
    # 2. alpha = 1
    for f in FORMS:
        for beta in (2.0, 1.6):
            for G in (68.0, 142.0):
                jobs["a1", f, beta, G] = ("pde", (f, PGSE(G), 1.0, 1.0, beta), BOX)
    # 3. narrow pulses, q as for G = 142 mT/m and 8 ms
    q0 = s142.q_max
    for w in (2.0, 0.5, 0.1, 0.02, 0.005):
        dt = min(w / 2, 0.02)
        for f in ("inside", "ctrw"):
            jobs["narrow", f, w] = ("scalar", (f, PGSE(q0 / GAMMA / w, w, 19.0), D, al, be), dict(dt=dt))
    for f in ("full", "transport"):
        for w in (2.0, 0.5, 0.1):
            jobs["narrow", f, w] = ("pde", (f, PGSE(q0 / GAMMA / w, w, 19.0), D, al, be),
                                    dict(dt=min(w / 2, 0.05), dx=0.5, half_width=80.0))
    # 4. origin of x
    for f in FORMS:
        for x0 in (0.0, 20.0, 100.0, 1000.0):
            jobs["x0", f, x0] = ("pde", (f, s142, D, al, be), dict(dt=0.05, dx=0.5, half_width=80.0, x0=x0))
    # 5. convergence
    asym = PGSE(142.0, **SEQUENCES["unequal, 16 / 4 ms"])
    dts, dxs, boxes = (0.2, 0.1, 0.05, 0.025, 0.003125), (2.0, 1.0, 0.5, 0.25, 0.125), (40.0, 80.0, 160.0, 320.0)
    for dt in dts:
        for f in ("inside", "ctrw"):
            jobs["dt", f, dt] = ("scalar", (f, asym, D, al, be), dict(dt=dt))
    for dx in dxs:
        jobs["dx", dx] = ("pde", ("ctrw", PGSE(290.0), D, al, be), dict(dt=0.2, dx=dx, half_width=40.0))
    for h in boxes:
        jobs["box", h] = ("pde", ("ctrw", s142, D, al, be), dict(dt=0.1, dx=0.5, half_width=h))
    jobs["box", "inf"] = ("scalar", ("ctrw", s142, D, al, be), {})
    # 6. against the CTRW
    for i, (tissue, par) in enumerate(TISSUES.items()):
        for k, (name, seq) in enumerate(SEQUENCES.items()):
            seqs = [PGSE(G, **seq) for G in GS]
            for r in range(REPEATS):                 # independent walks, so their spread checks the error bars
                jobs["mc", tissue, name, r] = ("mc", (seqs, *par), dict(n_walkers=a.walkers // REPEATS, tau=TAU,
                                                                         seed=[a.seed, i, k, r]))
            for s in seqs:
                for f in ("inside", "ctrw"):
                    jobs["cmp_tau", tissue, name, f, s.G] = ("scalar", (f, s, *par), dict(tau=TAU))
                    jobs["cmp", tissue, name, f, s.G] = ("scalar", (f, s, *par), {})
                for f in ("full", "transport"):
                    jobs["cmp", tissue, name, f, s.G] = ("pde", (f, s, *par), dict(dt=0.1, dx=0.5, half_width=80.0))

    # Monte Carlo first: these are the longest jobs
    keys = sorted(jobs, key=lambda k: k[0] != "mc")
    with ProcessPoolExecutor(a.jobs) as pool:
        R = dict(zip(keys, pool.map(job, [jobs[k] for k in keys])))
    for tissue in TISSUES:
        for name in SEQUENCES:
            means, errs = (np.array(v) for v in zip(*(R["mc", tissue, name, r] for r in range(REPEATS))))
            R["mc", tissue, name] = means.mean(0), np.sqrt((errs ** 2).sum(0)) / REPEATS
            R["spread", tissue, name] = np.sqrt((((means - means.mean(0)) / errs) ** 2).sum(0).mean() / (REPEATS - 1))

    md = ["# Where the memory of the fractional Bloch-Torrey equation acts\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, "
          f"numpy {np.__version__}, CPU, float64; {a.jobs} processes, {time.time() - start:.0f} s in total. "
          f"CTRW: {a.walkers} walkers, waiting time scale {TAU} ms, seed {a.seed}.\n",
          "Test parameters unless stated otherwise: D = 1 um^1.6/ms^0.8, alpha = 0.8, beta = 1.6, G = 142 mT/m, "
          "delta / Delta = 8 / 19 ms. `full` and `transport` are averaged over |x - x0| <= 20 um.\n"]
    md += ["## 1. Spins that do not move (D = 0), exact S/S0 = 1\n",
           table([[f"{alpha}"] + [f"{R['D0', f, alpha]:.6f}" for f in FORMS] for alpha in (0.9, 0.7)],
                 ["alpha", *FORMS])]
    rows = []
    for beta in (2.0, 1.6):
        for G in (68.0, 142.0):
            q = PGSE(G).q_max
            ref = np.exp(-q ** beta * (19 - (beta - 1) / (beta + 1) * 8))
            rows.append([beta, G, f"{ref:.4f}"] + [f"{R['a1', f, beta, G]:.4f}" for f in FORMS])
    md += ["\n## 2. alpha = 1, exact exp(-D q^beta (Delta - (beta-1)/(beta+1) delta))\n",
           table(rows, ["beta", "G, mT/m", "exact", *FORMS])]
    ref = ingo(D, al, be, q0, 19.0)
    md += [f"\n## 3. Narrow pulses, q = {q0:.3f} rad/um: Ingo's formula gives {ref:.5f}\n",
           table([[w] + [f"{R['narrow', f, w]:.5f}" if ("narrow", f, w) in R else "-" for f in FORMS]
                  for w in (2.0, 0.5, 0.1, 0.02, 0.005)], ["delta, ms", *FORMS])]
    md += ["\n## 4. Origin of x (position of the voxel): the signal must not depend on it\n",
           table([[x0] + [f"{R['x0', f, x0]:.4f}" for f in FORMS] for x0 in (0.0, 20.0, 100.0, 1000.0)],
                 ["x0, um", *FORMS])]
    rows = []
    err = {f: [abs(R["dt", f, dt] - R["dt", f, dts[-1]]) for dt in dts[:-1]] for f in ("inside", "ctrw")}
    for i, dt in enumerate(dts[:-1]):
        rows.append([dt] + [c for f in ("inside", "ctrw") for c in (f"{err[f][i]:.2e}", orders(err[f])[i])])
    md += ["\n## 5. Convergence\n", f"Time step, pulses 16 / 4 ms, error against dt = {dts[-1]} ms:\n",
           table(rows, ["dt, ms", "inside", "order", "ctrw", "order"])]
    diff = [abs(R["dx", x] - R["dx", y]) for x, y in zip(dxs, dxs[1:])]
    md += ["\nSpace step, `ctrw`, G = 290 mT/m, box +-40 um, difference between successive steps:\n",
           table([[f"{x} -> {y}", f"{e:.2e}", o] for x, y, e, o in zip(dxs, dxs[1:], diff, orders(diff))],
                 ["dx, um", "difference", "order"])]
    md += ["\nBox size, `ctrw`, against the infinite medium:\n",
           table([[h, f"{R['box', h]:.5f}", f"{R['box', h] - R['box', 'inf']:+.5f}"] for h in boxes],
                 ["half-width, um", "S/S0", "error"])]

    md += ["\n## 6. Against the CTRW\n",
           f"z = (CTRW - model) / standard error, the model with the finite tau of the walk, max over {len(GS)} "
           "gradients (they share the same walks, so their z are correlated). `spread` is the scatter of the "
           f"{REPEATS} independent runs over their standard error, expected value 1. "
           "The last four columns are max abs(S_model - S_CTRW).\n"]
    rows, data = [], []
    for tissue, par in TISSUES.items():
        for name, seq in SEQUENCES.items():
            m, e = R["mc", tissue, name]
            z = {f: (m - [R["cmp_tau", tissue, name, f, G] for G in GS]) / e for f in ("inside", "ctrw")}
            worst = [max(abs(R["cmp", tissue, name, f, G] - m[i]) for i, G in enumerate(GS)) for f in FORMS]
            rows.append([tissue, name, f"{R['spread', tissue, name]:.2f}"] + [f"{np.abs(z[f]).max():.1f}" for f in ("inside", "ctrw")]
                        + [f"{w:.4f}" for w in worst])
            for i, G in enumerate(GS):
                data.append([tissue, *(f"{p:.5g}" for p in par), name, G, f"{PGSE(G, **seq).q_max:.5f}",
                             f"{m[i]:.6f}", f"{e[i]:.6f}"]
                            + [f"{R['cmp', tissue, name, f, G]:.6f}" for f in FORMS]
                            + [f"{R['cmp_tau', tissue, name, 'ctrw', G]:.6f}"])
    md += [table(rows, ["tissue", "sequence", "spread", "max abs z, inside", "max abs z, ctrw", *FORMS]), ""]
    with open(os.path.join(out, "signals.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tissue", "D", "alpha", "beta", "sequence", "G_mT_m", "q_rad_um", "ctrw_mc", "ctrw_mc_se",
                    *FORMS, "ctrw_finite_tau"])
        w.writerows(data)
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    plot(R, os.path.join(out, "signal.png"))
    print("\n".join(md))


def plot(R, path):
    style = {"full": ("#257de0", "-", "memory on the whole equation"),
             "transport": ("#f47230", "-", "memory on transport, no phase in the kernel"),
             "inside": ("#00b894", "-", "phase in the kernel, L under the memory"),
             "ctrw": ("#f2a600", (0, (4, 2)), "phase in the kernel, L applied last")}
    names = ["CDMD, Delta = 19", "unequal, 16 / 4 ms"]
    titles = ["CDMD sequence: 8 and 8 ms, $\\Delta$ = 19 ms", "Unequal pulses: 16 and 4 ms, $\\Delta$ = 19 ms"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, name, title in zip(axes, names, titles):
        for f, (color, ls, label) in style.items():
            ax.plot([0] + GS, [1] + [R["cmp", "white matter", name, f, G] for G in GS], color=color, ls=ls, lw=2,
                    label=label)
        m, e = R["mc", "white matter", name]
        ax.errorbar(GS, m, yerr=2 * e, fmt="o", ms=6, color="#222222", mfc="white", mew=1.5, zorder=5,
                    label="CTRW, Monte Carlo ($\\pm$2 SE)")
        ax.set_title(title)
        ax.set_xlabel("G of the first pulse, mT/m")
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("S / S$_0$")
    axes[0].legend(frameon=False)
    fig.suptitle("White matter parameters: $\\alpha$ = 0.724, $\\beta$ = 1.65")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
