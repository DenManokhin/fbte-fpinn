"""Figures of the noise-robustness study for the paper.

English labels and the style of the other figures of the paper (default matplotlib style, figsize
(14, 5) for two panels, subplot titles, "Value" / "Epochs (x1000)" axis labels, legend inside the axes).

Uses the results of script 05 (paper setting and --w-data 1 --lbfgs 5000) and fits FDM + least
squares to the same data. Writes into results/paper_figs/:
  fig_residual_landscape.png -- PDE residual evaluated on the (noisy) data as a function of (alpha, beta)
  fig_trajectories_balanced.png -- alpha, beta during training with balanced weights + L-BFGS (mean ± std over seeds)
  fig_snr_comparison.png -- recovered alpha, beta vs SNR: fPINN (paper setting), fPINN (balanced + L-BFGS), FDM-LS
and prints the numbers used in the tables.

Usage: python fig_noise_paper.py [--paper-results DIR] (default: results) [--no-fdm]
(--no-fdm: Fig. 15 without the FDM + least-squares series, written as fig_snr_comparison_nofdm.png)
"""
import builtins
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.fdm_solver import FDMSolver
from src.matrices import torch_l1_matrix, torch_riesz_matrix
from src.physics import PARAMS, INVERSE_GRID, fbte_residual, interior_mask
from src.utils import add_complex_gaussian_noise, RESULTS_DIR

PAPER_DIR = sys.argv[sys.argv.index("--paper-results") + 1] if "--paper-results" in sys.argv else RESULTS_DIR
OUT = f"{RESULTS_DIR}/paper_figs"
os.makedirs(OUT, exist_ok=True)
P = {**PARAMS, **INVERSE_GRID}
TRUE = (P["ALPHA"], P["BETA"])
SNRS = [50, 20, 10, 5]
LABEL = {50: "SNR=50", 20: "SNR=20", 10: "SNR=10", 5: "SNR=5", np.inf: "clean data"}
COLORS = {50: "#1f77b4", 20: "#ff7f0e", 10: "#2ca02c", 5: "#d62728", np.inf: "#9467bd"}

_print = builtins.print
builtins.print = lambda *a, **k: None if (a and str(a[0]).startswith("[FDM]")) else _print(*a, **k)


def simulate(alpha, beta):
    _, _, u, v = FDMSolver({**P, "ALPHA": alpha, "BETA": beta}).solve()
    return u, v


def residual_norm(alpha, beta, u, v, x2d):
    dt = (P["T_RANGE"][1] - P["T_RANGE"][0]) / (P["N_TIME"] - 1)
    M_t = torch_l1_matrix(P["N_TIME"], alpha, dt, "cpu", dtype=torch.float64)
    M_s = torch_riesz_matrix(P["N_SPACE"], beta, P["X_RANGE"][1] - P["X_RANGE"][0], "cpu", dtype=torch.float64)
    ru, rv = fbte_residual(torch.tensor(u), torch.tensor(v), x2d, M_t, M_s, P)
    m = interior_mask(ru)
    return float(((ru * m) ** 2).mean() + ((rv * m) ** 2).mean())


def fdm_ls(u_data, v_data):
    from scipy.optimize import least_squares

    def res(th):
        u, v = simulate(*th)
        return np.concatenate([(u - u_data).ravel(), (v - v_data).ravel()])
    return least_squares(res, [0.5, 1.5], bounds=([1e-3, 1 + 1e-3], [1 - 1e-3, 2 - 1e-3]), x_scale=[0.1, 0.1]).x


def ms(z):
    z = np.asarray(z)
    return z.mean(), (z.std(ddof=1) if len(z) > 1 else 0.0)


# 1. Residual landscape on the data itself (seed 42, the noise of script 05)
x_g = np.linspace(*P["X_RANGE"], P["N_SPACE"])
x2d = torch.tensor(np.meshgrid(x_g, np.linspace(*P["T_RANGE"], P["N_TIME"]))[0])
u0, v0 = simulate(*TRUE)
np.random.seed(42)
noisy = {s: add_complex_gaussian_noise(u0, v0, s) for s in SNRS}
noisy[np.inf] = (u0, v0)
A = np.linspace(0.02, 0.98, 49)
B = np.linspace(1.02, 1.98, 49)
cases = [np.inf, 20, 5]
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, s in zip(axs, cases):
    u, v = noisy[s]
    R = np.array([[residual_norm(a, b, u, v, x2d) for a in A] for b in B])
    # a floor of 1e-4 keeps the clean-data panel readable (the residual is ~0 at the true values)
    cs = ax.contourf(A, B, np.log10(R + 1e-4), levels=20, cmap="viridis")
    j, i = np.unravel_index(np.argmin(R), R.shape)
    ax.plot(*TRUE, "w*", ms=14, mec="k", label="True (Alpha, Beta)")
    ax.plot(A[i], B[j], "rX", ms=12, mec="k", clip_on=False, zorder=5, label="Residual minimum")
    ax.set_title(f"PDE Residual on Data ({LABEL[s]})")
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Beta")
    fig.colorbar(cs, ax=ax, format="%.1f").set_label("log10(L_PDE + 1e-4)")
    _print(f"residual minimum, {LABEL[s]}: alpha={A[i]:.2f}, beta={B[j]:.2f}")
axs[0].legend(loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_residual_landscape.png", dpi=300, bbox_inches="tight")
plt.close()

# 2. Trajectories with balanced weights + L-BFGS (mean ± std over seeds 1-5)
files = sorted(glob.glob(f"{RESULTS_DIR}/05_inverse_noise_wd1_lbfgs_seed*.npz"))
runs = [np.load(f) for f in files]
snr_order = list(runs[0]["snrs"])
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
n_adam = runs[0]["alpha"].shape[1] - 1  # Adam records every 1000 epochs; the last entry is the L-BFGS result
for ax, key, true, name, tcol in [(axs[0], "alpha", TRUE[0], "Alpha", "k"), (axs[1], "beta", TRUE[1], "Beta", "r")]:
    for s in [50, 20, 10, 5, np.inf]:
        i = snr_order.index(s)
        adam = np.array([r[key][i][:n_adam] for r in runs])                 # (seeds, 20)
        lb = np.array([r[f"{key}_lbfgs"][i] for r in runs])                  # (seeds, 50), every 100 iterations
        it = runs[0]["lbfgs_iter"][i]
        x = np.concatenate([np.arange(1, n_adam + 1), n_adam + it / 1000])
        h = np.concatenate([adam, lb], axis=1)
        m, sd = np.nanmean(h, 0), np.nanstd(h, 0, ddof=1)
        ax.plot(x, m, color=COLORS[s], label=f"{name} ({LABEL[s]})")
        ax.fill_between(x, m - sd, m + sd, color=COLORS[s], alpha=0.15, lw=0)
    ax.axhline(true, color=tcol, linestyle="--", label=f"True {name}")
    ax.axvline(n_adam, color="grey", linestyle="-.", label="Adam → L-BFGS")
    ax.set_title(f"{name} Convergence (w_Data = 1, Adam + L-BFGS)")
    ax.set_xlabel("Iterations (x1000): Adam epochs, then L-BFGS iterations")
    ax.set_ylabel("Value")
    ax.legend(loc="lower right" if key == "alpha" else "upper left")
    ax.grid(True)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_trajectories_balanced.png", dpi=300, bbox_inches="tight")
plt.close()

# 3. Recovered alpha, beta vs SNR, with FDM-LS on the same data
paper = [np.load(f) for f in sorted(glob.glob(f"{PAPER_DIR}/05_inverse_noise_seed*.npz"))]
table = {}
for s in [np.inf] + SNRS:
    pa = [d["alpha"][list(d["snrs"]).index(s), -1] for d in paper]
    pb = [d["beta"][list(d["snrs"]).index(s), -1] for d in paper]
    i = snr_order.index(s)
    ba = [r["alpha_final"][i] for r in runs]
    bb = [r["beta_final"][i] for r in runs]
    ls = np.array([fdm_ls(r["u_data"][i], r["v_data"][i]) for r in runs])
    table[s] = dict(paper=(ms(pa), ms(pb)), balanced=(ms(ba), ms(bb)), fdm=(ms(ls[:, 0]), ms(ls[:, 1])),
                    n_paper=len(paper), n=len(runs))
_print(f"\nseeds: paper setting {len(paper)}, balanced + L-BFGS {len(runs)}")
for s, t in table.items():
    _print(LABEL[s], " | ".join(f"{k}: {a[0]:.3f}±{a[1]:.3f}, {b[0]:.3f}±{b[1]:.3f}"
                                for k, (a, b) in ((k, t[k]) for k in ("paper", "balanced", "fdm"))))

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
xs = np.arange(len(SNRS))
series = [("paper", "fPINN, w_Data = 100 (original setting)", "s", "#7f7f7f", -0.15),
          ("balanced", "fPINN, w_Data = 1 + L-BFGS", "o", "#1f77b4", 0.0),
          ("fdm", "FDM + nonlinear least squares", "^", "#2ca02c", 0.15)]
NO_FDM = "--no-fdm" in sys.argv  # Fig. 15 without the FDM + least-squares baseline
if NO_FDM:
    series = [(k, lab, mk, col, dx + 0.075) for k, lab, mk, col, dx in series if k != "fdm"]
for j, (ax, true, name, tcol) in enumerate([(axs[0], TRUE[0], "Alpha", "k"), (axs[1], TRUE[1], "Beta", "r")]):
    for key, lab, mk, col, dx in series:
        m = [table[s][key][j][0] for s in SNRS]
        e = [table[s][key][j][1] for s in SNRS]
        ax.errorbar(xs + dx, m, yerr=e, marker=mk, color=col, ls="none", capsize=4, ms=7, label=lab)
    ax.axhline(true, color=tcol, linestyle="--", label=f"True {name}")
    ax.set_xticks(xs, [f"SNR={s}" for s in SNRS])
    ax.set_title(f"Recovered {name} vs Noise Level")
    ax.set_xlabel("Noise level")
    ax.set_ylabel("Value")
    ax.legend(loc="lower left")
    ax.grid(True)
axs[0].set_ylim(-0.05, 1.0)
axs[1].set_ylim(0.95, 2.0)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_snr_comparison{'_nofdm' if NO_FDM else ''}.png", dpi=300, bbox_inches="tight")
plt.close()
_print(f"\nfigures written to {OUT}/")
