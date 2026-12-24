"""Inverse problem with a spatially varying time order alpha(x): fPINN vs FDM + least squares.

The paper's inverse problem has two unknown numbers (alpha, beta). There FDM + least squares
(script 11) is more accurate and much faster than the fPINN. This script asks whether that changes
when alpha is a field alpha(x) (two tissues, --profile step, or a lesion, --profile bump) and beta
is an unknown number.

Data: the implicit FDM scheme with alpha(x) on the same grid (default 32 x 50), noise as in eq. (28).
The same noisy data, for a given (SNR, seed), go to every method:

  fpinn       network for (u, v) plus a small network for alpha(x) (sigmoid output), beta = 1 + sigmoid;
              loss = w_data * data + w_pde * residual; Adam (data only), Adam (both), then L-BFGS.
              Uses neither the initial nor the boundary condition.
  ls_nodal    FDM + least squares, alpha at every interior node + beta, no regularisation, exact IC.
  ls_tikh     the same with a first-difference (smoothness) penalty on alpha; the weight lambda is
              chosen by generalised cross-validation (GCV) from the data alone, exact IC.
  ls_oracle   the same with the lambda that gives the smallest alpha error (needs the true alpha,
              so it is an upper bound for the regularised baseline, not a usable method).
  ls_tikh_ic  ls_tikh, but the initial condition is not known and is taken from the noisy first frame,
              as the fPINN does implicitly.
  ls_tikh_icfit  ls_tikh with the initial condition (u0, v0 at the interior nodes) as extra unknowns,
              started from the noisy first frame.
  ls_param    least squares on the true model family (a smooth step: 4 numbers + beta), exact IC.
              Shows what least squares gives when the shape of alpha(x) is known.

Usage (from the repository root):
    python 13_inverse_alpha_field.py --method ls --seeds 1 2 3 4 5
    python 13_inverse_alpha_field.py --method fpinn --seeds 1 2 3 --snrs inf 50 20 10
    python 13_inverse_alpha_field.py --report            # table and figure from the saved runs

Results: results/13_alpha_field/{method}_{profile}_g{grid}_snr{SNR}_seed{N}.npz,
results/13_alpha_field_{profile}_g{grid}.md and .png.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

from src.physics import PARAMS, gaussian_ic, interior_mask
from src.variable_order import solve_fdm_field
from src.utils import RESULTS_DIR

OUT = os.path.join(RESULTS_DIR, "13_alpha_field")

# Two profiles of alpha(x); --profile selects one.
#   step: two tissues, alpha = 0.6 for x << 0.2 and 0.9 for x >> 0.2, smooth interface of width ~0.1.
#         This is a scaled sigmoid, i.e. exactly one tanh neuron, which favours the alpha network.
#   bump: a lesion, alpha = 0.85 with a Gaussian dip to 0.6 at x = 0.1 (std 0.15), not a single neuron.
PROFILES = {
    "step": dict(family=lambda x, a, b, c, w: a + (b - a) / (1 + np.exp(-(x - c) / w)),
                 true=(0.6, 0.9, 0.2, 0.1), lb=(0.01, 0.01, -1, 0.01), ub=(0.99, 0.99, 1, 1),
                 text="0.6 + 0.3 * sigmoid((x - 0.2) / 0.1)"),
    "bump": dict(family=lambda x, a, b, c, w: a - (a - b) * np.exp(-(x - c) ** 2 / (2 * w ** 2)),
                 true=(0.85, 0.6, 0.1, 0.15), lb=(0.01, 0.01, -1, 0.02), ub=(0.99, 0.99, 1, 1),
                 text="0.85 - 0.25 * exp(-(x - 0.1)^2 / (2 * 0.15^2))"),
}
PROFILE = "step"
BETA_TRUE = PARAMS["BETA"]
EVAL_HALF_WIDTH = 0.5  # alpha is scored on |x| <= 0.5, where the signal carries information on it


def alpha_true(x):
    pr = PROFILES[PROFILE]
    return pr["family"](x, *pr["true"])


def setup(n_space, n_time):
    p = {**PARAMS, "N_SPACE": n_space, "N_TIME": n_time}
    x = np.linspace(*p["X_RANGE"], n_space)
    t = np.linspace(*p["T_RANGE"], n_time)
    return p, x, t


def make_data(p, x, snr, seed):
    """Clean solution and noisy data; the noise depends only on (seed, SNR), so all methods see the same data."""
    u, v = solve_fdm_field(alpha_true(x), BETA_TRUE, p, gaussian_ic(x))
    if not np.isfinite(snr):
        return u, v, u.copy(), v.copy(), 0.0
    sigma = np.max(np.hypot(u, v)) / snr  # eq. (28)
    rng = np.random.default_rng([seed, int(snr)])
    return u, v, u + rng.normal(0, sigma, u.shape), v + rng.normal(0, sigma, v.shape), sigma


def alpha_scores(x, alpha_est, beta_est):
    sel = np.abs(x) <= EVAL_HALF_WIDTH
    err = alpha_est[sel] - alpha_true(x[sel])
    return {"alpha_rmse": float(np.sqrt(np.mean(err ** 2))), "alpha_maxerr": float(np.max(np.abs(err))),
            "beta_err": float(beta_est - BETA_TRUE)}


# ----------------------------------------------------------------------------------------------
# FDM + least squares
# ----------------------------------------------------------------------------------------------

def run_ls(p, x, snr, seed):
    u_true, v_true, ud, vd, sigma = make_data(p, x, snr, seed)
    n_s = p["N_SPACE"]
    data = np.concatenate([ud.ravel(), vd.ravel()])
    n_int = n_s - 2  # alpha at the Dirichlet nodes has no effect on the solution
    u0_exact = gaussian_ic(x)

    def solve(alpha_int, beta, ic):
        a = np.concatenate([[alpha_int[0]], alpha_int, [alpha_int[-1]]])
        u0, v0 = ic
        u, v = solve_fdm_field(a, beta, p, u0, v0)
        return np.concatenate([u.ravel(), v.ravel()]), a

    D1 = np.diff(np.eye(n_int), axis=0)  # first differences of alpha

    def unpack(z, ic):
        """z = [alpha (interior), beta] or, with the IC unknown, [alpha, beta, u0 (interior), v0 (interior)]."""
        if ic is not None:
            return z[:n_int], z[n_int], ic
        zero = np.zeros(1)
        u0 = np.concatenate([zero, z[n_int + 1: 2 * n_int + 1], zero])
        v0 = np.concatenate([zero, z[2 * n_int + 1:], zero])
        return z[:n_int], z[n_int], (u0, v0)

    def fit(lam, ic, z0):
        """ic = (u0, v0) fixed, or None to estimate the initial condition together with alpha and beta."""
        sq = np.sqrt(lam)
        n_z = len(z0)

        def resid(z):
            pred, _ = solve(*unpack(z, ic))
            r = pred - data
            return np.concatenate([r, sq * (D1 @ z[:n_int])]) if lam > 0 else r

        lb = np.r_[np.full(n_int, 0.01), 1.01, np.full(n_z - n_int - 1, -2.0)]
        ub = np.r_[np.full(n_int, 0.99), 1.99, np.full(n_z - n_int - 1, 2.0)]
        sol = least_squares(resid, np.clip(z0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), x_scale="jac",
                            xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200)
        pred, a = solve(*unpack(sol.x, ic))
        r = pred - data
        chi2 = float(np.mean(r ** 2) / sigma ** 2) if sigma > 0 else float("nan")
        # Generalised cross-validation: GCV = N |r|^2 / (N - tr A)^2, A = J (J'J + lam L'L)^-1 J'
        J = sol.jac[: len(data)]
        L = np.hstack([D1, np.zeros((n_int - 1, n_z - n_int))])
        JtJ = J.T @ J
        tr_a = np.trace(np.linalg.solve(JtJ + lam * L.T @ L + 1e-12 * np.eye(n_z), JtJ))
        gcv = len(data) * float(r @ r) / (len(data) - tr_a) ** 2
        return sol.x, a, chi2, gcv, sol.nfev

    z_init = np.r_[np.full(n_int, 0.5), 1.5]  # same start as the fPINN: alpha = 0.5, beta = 1.5
    ic_exact = (u0_exact, None)
    ic_data = (ud[0].copy(), vd[0].copy())
    results = {}

    t0 = time.time()
    z, a, chi2, _, nfev = fit(0.0, ic_exact, z_init)
    results["ls_nodal"] = dict(alpha=a, beta=z[n_int], chi2=chi2, nfev=nfev, time=time.time() - t0)

    if sigma > 0:
        lams = np.logspace(2, -5, 15)  # from strong to weak smoothing, warm-started
        # IC unknown and fitted: starts from the noisy first frame
        z_init_ic = np.r_[z_init, ud[0, 1:-1], vd[0, 1:-1]]
        for name, ic, z_start in (("ls_tikh", ic_exact, z_init), ("ls_tikh_ic", ic_data, z_init),
                                  ("ls_tikh_icfit", None, z_init_ic)):
            t0 = time.time()
            path, z_prev, nfev_tot = [], z_start, 0
            for lam in lams:
                z, a, chi2, gcv, nfev = fit(lam, ic, z_prev)
                z_prev, nfev_tot = z, nfev_tot + nfev
                path.append((lam, a, z[n_int], chi2, gcv))
            el = time.time() - t0
            # lambda by generalised cross-validation (uses the data only). The discrepancy principle does not
            # work here: the data misfit changes by less than its own noise (~sqrt(2/N)) over the whole path.
            lam, a, b, chi2, gcv = min(path, key=lambda q: q[4])
            results[name] = dict(alpha=a, beta=b, chi2=chi2, lam=lam, nfev=nfev_tot, time=el,
                                 path_lam=np.array([q[0] for q in path]), path_gcv=np.array([q[4] for q in path]),
                                 path_rmse=np.array([alpha_scores(x, q[1], q[2])["alpha_rmse"] for q in path]))
            if name == "ls_tikh":
                best = min(path, key=lambda q: alpha_scores(x, q[1], q[2])["alpha_rmse"])
                results["ls_oracle"] = dict(alpha=best[1], beta=best[2], chi2=best[3], lam=best[0],
                                            nfev=nfev_tot, time=el)

    # The true parametric family of the profile (4 numbers) + beta
    pr = PROFILES[PROFILE]

    def resid_param(q):
        u, v = solve_fdm_field(pr["family"](x, *q[:4]), q[4], p, u0_exact)
        return np.concatenate([u.ravel(), v.ravel()]) - data

    # Several starts (the family is degenerate at the common start alpha = 0.5 everywhere); keep the best fit
    t0 = time.time()
    starts = [(a, b, c, 0.2, 1.5) for (a, b) in ((0.7, 0.5), (0.5, 0.7)) for c in (-0.3, 0.0, 0.3)]
    fits = [least_squares(resid_param, z, bounds=([*pr["lb"], 1.01], [*pr["ub"], 1.99]), x_scale="jac",
                          max_nfev=500) for z in starts]
    sol = min(fits, key=lambda f: f.cost)
    results["ls_param"] = dict(alpha=pr["family"](x, *sol.x[:4]), beta=sol.x[4], nfev=sol.nfev,
                               time=time.time() - t0)
    return results


# ----------------------------------------------------------------------------------------------
# fPINN
# ----------------------------------------------------------------------------------------------

def run_fpinn(p, x, t, snr, seed, cfg):
    import torch
    from src.matrices import torch_riesz_matrix
    from src.variable_order import torch_l1_matrix_field, fbte_residual_field

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    _, _, ud, vd, sigma = make_data(p, x, snr, seed)
    n_s, n_t = p["N_SPACE"], p["N_TIME"]
    dt = (p["T_RANGE"][1] - p["T_RANGE"][0]) / (n_t - 1)

    XX, TT = np.meshgrid(x, t)
    inp = torch.tensor(np.stack([XX.ravel(), TT.ravel()], 1))
    y = torch.tensor(np.stack([ud.ravel(), vd.ravel()], 1))
    x2d = torch.tensor(XX)
    x_col = torch.tensor(x[:, None])
    M_s = torch_riesz_matrix(n_s, BETA_TRUE, 2.0, torch.device("cpu"))  # rebuilt with the learned beta below
    mask = interior_mask(torch.zeros(n_t, n_s))

    def mlp(sizes):
        layers = []
        for i in range(len(sizes) - 1):
            lin = torch.nn.Linear(sizes[i], sizes[i + 1])
            torch.nn.init.xavier_normal_(lin.weight)
            torch.nn.init.zeros_(lin.bias)
            layers += [lin, torch.nn.Tanh()]
        return torch.nn.Sequential(*layers[:-1])

    net = mlp([2] + [cfg.width] * cfg.depth + [2])
    net_a = mlp([1] + [cfg.alpha_width] * cfg.alpha_depth + [1])
    torch.nn.init.zeros_(net_a[-1].weight)  # alpha(x) = sigmoid(0) = 0.5 at the start, as in least squares
    beta_raw = torch.zeros(1, requires_grad=True)  # beta = 1.5 at the start

    def alpha_nodes():
        return torch.sigmoid(net_a(x_col)).squeeze(1)

    def losses():
        out = net(inp)
        l_data = torch.mean((out - y) ** 2)
        beta = 1.0 + torch.sigmoid(beta_raw)
        M_s = torch_riesz_matrix(n_s, beta.squeeze(), 2.0, torch.device("cpu"))
        M_t = torch_l1_matrix_field(n_t, alpha_nodes(), dt)
        u = out[:, 0].view(n_t, n_s)
        v = out[:, 1].view(n_t, n_s)
        ru, rv = fbte_residual_field(u, v, x2d, M_t, M_s, p)
        l_pde = torch.mean((ru * mask) ** 2) + torch.mean((rv * mask) ** 2)
        return l_data, l_pde

    params = list(net.parameters()) + list(net_a.parameters()) + [beta_raw]
    hist = []

    def record(it, stage):
        with torch.no_grad():
            a = alpha_nodes().numpy().copy()
            b = 1.0 + torch.sigmoid(beta_raw).item()
            ld, lp = losses()
        hist.append((it, stage, ld.item(), lp.item(), b, alpha_scores(x, a, b)["alpha_rmse"]))

    t0 = time.time()
    it = 0
    for stage, (n_it, w_pde) in enumerate([(cfg.stage1, 0.0), (cfg.stage2, cfg.w_pde)], start=1):
        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(n_it):
            opt.zero_grad()
            ld, lp = losses()
            loss = cfg.w_data * ld + w_pde * lp
            loss.backward()
            opt.step()
            it += 1
            if it % 1000 == 0:
                record(it, stage)

    if cfg.lbfgs > 0:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=100, max_eval=125, history_size=50,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=0.0)

        def closure():
            opt.zero_grad()
            ld, lp = losses()
            loss = cfg.w_data * ld + cfg.w_pde * lp
            loss.backward()
            return loss

        done, short = 0, 0
        while done < cfg.lbfgs and short < 3:
            before = opt.state[opt._params[0]].get("n_iter", 0)
            opt.step(closure)
            n = opt.state[opt._params[0]].get("n_iter", 0) - before
            done += n
            short = short + 1 if n < 100 else 0
            if short:  # stopped early (line search): restart with an empty history
                opt = torch.optim.LBFGS(params, lr=1.0, max_iter=100, max_eval=125, history_size=50,
                                        line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=0.0)
            record(it + done, 3)

    with torch.no_grad():
        a = alpha_nodes().numpy().copy()
        b = 1.0 + torch.sigmoid(beta_raw).item()
        ld, lp = losses()
        out = net(inp).numpy()
    chi2 = float(np.mean((out - np.stack([ud.ravel(), vd.ravel()], 1)) ** 2) / sigma ** 2) if sigma > 0 else float("nan")
    return {"fpinn": dict(alpha=a, beta=b, chi2=chi2, time=time.time() - t0, loss_data=ld.item(),
                          loss_pde=lp.item(), history=np.array(hist))}


# ----------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------

METHODS = ["fpinn", "ls_nodal", "ls_tikh", "ls_tikh_ic", "ls_tikh_icfit", "ls_oracle", "ls_param"]
LABELS = {
    "fpinn": "fPINN (α-network)",
    "ls_nodal": "FDM + LS, α per node",
    "ls_tikh": "FDM + LS, α per node + smoothing (λ by GCV)",
    "ls_tikh_ic": "same, IC = noisy first frame",
    "ls_tikh_icfit": "same, IC fitted as extra unknowns",
    "ls_oracle": "FDM + LS, smoothing with the best λ (oracle)",
    "ls_param": "FDM + LS, true family of α(x) (4 numbers + β)",
}


def report(n_space, n_time, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, x, _ = setup(n_space, n_time)
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, f"*_{PROFILE}_g{n_space}x{n_time}_snr*_seed*.npz"))):
        d = np.load(f, allow_pickle=True)
        if int(d["seed"]) not in seeds:
            continue
        for m, r in d["results"].item().items():
            runs.setdefault((m, float(d["snr"])), []).append((int(d["seed"]), r))
    if not runs:
        raise SystemExit(f"No runs in {OUT}")
    snrs = sorted({s for _, s in runs}, key=lambda s: -s)

    def fmt(vals, nd=3):
        vals = np.asarray(vals)
        return f"{vals.mean():.{nd}f} ± {vals.std(ddof=1):.{nd}f}" if len(vals) > 1 else f"{vals.mean():.{nd}f}"

    lines = [f"# Inverse problem with alpha(x), grid {n_space} x {n_time}", "",
             f"Profile {PROFILE}: alpha(x) = {PROFILES[PROFILE]['text']}, "
             f"beta = {BETA_TRUE} (unknown number). Errors are mean ± std over seeds; alpha is scored on "
             f"|x| <= {EVAL_HALF_WIDTH}.", "",
             "| SNR | method | seeds | RMSE α(x) | max error α(x) | β − β_true | time, s |",
             "|---|---|---|---|---|---|---|"]
    for s in snrs:
        for m in METHODS:
            rs = runs.get((m, s))
            if not rs:
                continue
            sc = [alpha_scores(x, r["alpha"], r["beta"]) for _, r in rs]
            lines.append(f"| {'clean' if not np.isfinite(s) else int(s)} | {LABELS[m]} | {len(rs)} | "
                         f"{fmt([c['alpha_rmse'] for c in sc])} | {fmt([c['alpha_maxerr'] for c in sc])} | "
                         f"{fmt([c['beta_err'] for c in sc])} | {fmt([r['time'] for _, r in rs], 1)} |")
    path = f"{RESULTS_DIR}/13_alpha_field_{PROFILE}_g{n_space}x{n_time}.md"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Figure: alpha(x) recovered by each method, one panel per SNR (first seed; grey: not scored)
    show = ["fpinn", "ls_nodal", "ls_tikh", "ls_tikh_ic"]
    colors = {"fpinn": "C3", "ls_nodal": "C7", "ls_tikh": "C0", "ls_tikh_ic": "C2"}
    fig, axs = plt.subplots(1, len(snrs), figsize=(4.2 * len(snrs), 3.8), sharey=True)
    axs = np.atleast_1d(axs)
    xf = np.linspace(-1, 1, 400)
    for ax, s in zip(axs, snrs):
        ax.plot(xf, alpha_true(xf), "k-", lw=2, label="true α(x)")
        for m in show:
            rs = runs.get((m, s))
            if not rs:
                continue
            seed, r = sorted(rs, key=lambda q: q[0])[0]
            ax.plot(x, r["alpha"], "o-" if m != "fpinn" else "s-", ms=3, lw=1.2, color=colors[m], label=LABELS[m])
        ax.axvspan(-1, -EVAL_HALF_WIDTH, color="0.9")
        ax.axvspan(EVAL_HALF_WIDTH, 1, color="0.9")
        ax.set_title("clean data" if not np.isfinite(s) else f"SNR = {int(s)}")
        ax.set_xlabel("x")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("α(x)")
    handles = {}
    for ax in axs:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{RESULTS_DIR}/13_alpha_field_{PROFILE}_g{n_space}x{n_time}.png", dpi=200, bbox_inches="tight")
    print(f"Saved {path} and the figure")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["fpinn", "ls"], default="ls")
    ap.add_argument("--snrs", nargs="+", type=float, default=[np.inf, 50, 20, 10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                    help="noise seeds (with --report: the seeds to include)")
    ap.add_argument("--grid", default="32x50", help="N_SPACE x N_TIME (default 32x50)")
    ap.add_argument("--profile", choices=list(PROFILES), default="step")
    ap.add_argument("--report", action="store_true", help="only build the table and figure from saved runs")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0: default)")
    ap.add_argument("--device", choices=["cpu"], default="cpu", help="the script runs on the CPU only")
    ap.add_argument("--dtype", choices=["float64"], default="float64", help="the script runs in float64 only")
    ap.add_argument("--results-dir", default=None, help="output directory (default: results)")
    # fPINN training (defaults: equal weights + L-BFGS, the setting that is robust to noise for constant orders)
    ap.add_argument("--w-data", type=float, default=1.0)
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--stage1", type=int, default=5000)
    ap.add_argument("--stage2", type=int, default=5000)
    ap.add_argument("--lbfgs", type=int, default=20000)
    ap.add_argument("--width", type=int, default=40)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--alpha-width", type=int, default=20)
    ap.add_argument("--alpha-depth", type=int, default=2)
    ap.add_argument("--tag", default="", help="suffix for the fPINN result files (non-default settings)")
    cfg = ap.parse_args()

    global PROFILE
    PROFILE = cfg.profile
    n_space, n_time = map(int, cfg.grid.lower().split("x"))
    if cfg.report:
        report(n_space, n_time, cfg.seeds)
        return
    if cfg.threads:
        import torch
        torch.set_num_threads(cfg.threads)

    os.makedirs(OUT, exist_ok=True)
    p, x, t = setup(n_space, n_time)
    for seed in cfg.seeds:
        for snr in cfg.snrs:
            if cfg.method == "ls":
                res = run_ls(p, x, snr, seed)
            else:
                res = run_fpinn(p, x, t, snr, seed, cfg)
                if cfg.tag:
                    res = {f"fpinn_{cfg.tag}": res["fpinn"]}
            name = cfg.method + (f"_{cfg.tag}" if cfg.tag and cfg.method == "fpinn" else "")
            snr_s = "inf" if not np.isfinite(snr) else str(int(snr))
            np.savez(os.path.join(OUT, f"{name}_{PROFILE}_g{n_space}x{n_time}_snr{snr_s}_seed{seed}.npz"),
                     results=np.array(res, dtype=object), snr=snr, seed=seed, x=x, args=str(vars(cfg)))
            for m, r in res.items():
                sc = alpha_scores(x, r["alpha"], r["beta"])
                extra = f" lam={r['lam']:.1e}" if "lam" in r else ""
                print(f"seed {seed} SNR {snr_s:>3} {m:11s} alpha RMSE {sc['alpha_rmse']:.4f} max {sc['alpha_maxerr']:.4f} "
                      f"beta {r['beta']:.4f} chi2 {r.get('chi2', float('nan')):.3f}{extra} time {r['time']:.1f}s",
                      flush=True)


if __name__ == "__main__":
    sys.exit(main())
