"""Inverse problem without the inverse crime: data from the dense-grid reference, inverted on 16 x 25.

Scripts 04, 05 and 11 generate the data with the same 16 x 25 FDM scheme whose operators the fPINN residual
(and the least-squares fit) then uses, so the discretisation error of the coarse scheme does not enter the
estimates ("inverse crime"). Here the data come from the dense reference of PR #4: the same FDM scheme on
the 505 x 3169 grid (the 64 x 100 grid refined 8 times in x and 32 times in t, src/reference.py). Its time
nodes contain those of the 16 x 25 grid (3168 = 24 * 132); in x the 16 nodes are taken by cubic-spline
interpolation of the 505 dense nodes (spacing 0.004, interpolation error far below the noise). Noise as in
eq. (28), drawn from a generator keyed by (pair, SNR, seed), so every method sees the same data.

Methods, on the same data:
  fpinn   fPINN as in script 05 with --w-data 1 --lbfgs 5000: network 40 x 3 (tanh, Glorot normal),
          Adam 5000 iterations on the data only, Adam 15000 iterations on data + PDE (weights 1:1), then up
          to 5000 L-BFGS iterations (strong Wolfe, restarted when it stops early). alpha = sigmoid,
          beta = 1 + sigmoid, D = exp (start alpha 0.5, beta 1.5, D 1). Implemented in plain PyTorch.
  ls      FDM on 16 x 25 + nonlinear least squares as in script 11 (PR #3): same start and bounds,
          D in [1e-3, 10] when it is estimated.
With --unknown-d the diffusion coefficient D (true 0.5) is estimated as well, otherwise it is known.

Usage (from the repository root):
    python 14_inverse_dense_reference.py --method ls --seeds 1 2 3 4 5
    python 14_inverse_dense_reference.py --method fpinn --seed 1 --pairs 0.8,1.6 --snrs 20
    python 14_inverse_dense_reference.py --method fpinn --unknown-d --snrs inf 20
    python 14_inverse_dense_reference.py --report
Runs: results/14_dense_reference/{method}_{D known|Dfit}_a{alpha}_b{beta}_snr{SNR}_seed{N}.json;
report: results/14_dense_reference.md and .csv. --device cpu|mps, --dtype float64|float32 (default cpu,
float64), --threads N (torch threads).
"""
import argparse
import builtins
import glob
import json
import os
import time

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from src.fdm_solver import FDMSolver
from src.matrices import torch_l1_matrix, torch_riesz_matrix
from src.physics import PARAMS, INVERSE_GRID, fbte_residual, interior_mask
from src.reference import REFINE_T, REFINE_X, refined_params
from src.utils import RESULTS_DIR

P16 = {**PARAMS, **INVERSE_GRID}
PAIRS = [(0.6, 1.3), (0.8, 1.6), (0.9, 1.9), (0.7, 1.8)]
D_TRUE = PARAMS["DIFFUSION"]
OUT = os.path.join(RESULTS_DIR, "14_dense_reference")
LBFGS_CHUNK = 100


def snr_name(snr):
    return "inf" if not np.isfinite(snr) else f"{snr:g}"


def quiet_fdm():
    """FDMSolver.solve prints a line on every call; the least-squares fit calls it hundreds of times."""
    original = builtins.print
    builtins.print = lambda *a, **k: None if (a and str(a[0]).startswith("[FDM]")) else original(*a, **k)


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------

def dense_data(alpha, beta):
    """Clean data on the 16 x 25 grid from the dense 505 x 3169 reference (cached)."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"data_a{alpha:g}_b{beta:g}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["u"], d["v"]
    p = refined_params({**PARAMS, "ALPHA": alpha, "BETA": beta}, REFINE_X, REFINE_T)
    t0 = time.perf_counter()
    x_f, t_f, u_f, v_f = FDMSolver(p).solve()
    secs = time.perf_counter() - t0
    x_c = np.linspace(*P16["X_RANGE"], P16["N_SPACE"])
    t_c = np.linspace(*P16["T_RANGE"], P16["N_TIME"])
    stride = (len(t_f) - 1) // (P16["N_TIME"] - 1)
    assert stride * (P16["N_TIME"] - 1) == len(t_f) - 1 and np.allclose(t_f[::stride], t_c)
    u = CubicSpline(x_f, u_f[::stride], axis=1)(x_c)
    v = CubicSpline(x_f, v_f[::stride], axis=1)(x_c)
    u[:, [0, -1]] = 0.0  # Dirichlet nodes (the spline already gives 0 there up to rounding)
    v[:, [0, -1]] = 0.0
    np.savez(path, u=u, v=v, dense_shape=np.array(u_f.shape), solve_time_s=secs)
    print(f"[dense data] alpha={alpha:g} beta={beta:g}: FDM on {u_f.shape[1]} x {u_f.shape[0]} in {secs:.1f} s")
    return u, v


def noisy_data(pair_idx, alpha, beta, snr, seed):
    u, v = dense_data(alpha, beta)
    if not np.isfinite(snr):
        return u, v, u.copy(), v.copy(), 0.0
    sigma = np.max(np.hypot(u, v)) / snr  # eq. (28)
    rng = np.random.default_rng([seed, int(snr), pair_idx, 14])
    return u, v, u + rng.normal(0, sigma, u.shape), v + rng.normal(0, sigma, v.shape), float(sigma)


# ----------------------------------------------------------------------------------------------
# FDM + least squares (script 11)
# ----------------------------------------------------------------------------------------------

def run_ls(ud, vd, unknown_d):
    def residual(theta):
        D = theta[2] if unknown_d else D_TRUE
        _, _, u, v = FDMSolver({**P16, "ALPHA": theta[0], "BETA": theta[1], "DIFFUSION": D}).solve()
        return np.concatenate([(u - ud).ravel(), (v - vd).ravel()])
    x0, lb, ub, scale = [0.5, 1.5], [1e-3, 1.0 + 1e-3], [1.0 - 1e-3, 2.0 - 1e-3], [0.1, 0.1]
    if unknown_d:
        x0, lb, ub, scale = x0 + [1.0], lb + [1e-3], ub + [10.0], scale + [0.1]
    t0 = time.perf_counter()
    sol = least_squares(residual, x0, bounds=(lb, ub), x_scale=scale)
    out = dict(alpha=float(sol.x[0]), beta=float(sol.x[1]), D=float(sol.x[2]) if unknown_d else D_TRUE,
               time_s=time.perf_counter() - t0, nfev=int(sol.nfev), loss_data=float(np.mean(sol.fun ** 2)))
    return out


# ----------------------------------------------------------------------------------------------
# fPINN (script 05 with --w-data 1 --lbfgs 5000)
# ----------------------------------------------------------------------------------------------

def make_net(width, depth, dev, dtype):
    layers, n_in = [], 2
    for _ in range(depth):
        lin = torch.nn.Linear(n_in, width)
        layers += [lin, torch.nn.Tanh()]
        n_in = width
    layers.append(torch.nn.Linear(n_in, 2))
    net = torch.nn.Sequential(*layers).to(dev, dtype)
    for m in net:
        if isinstance(m, torch.nn.Linear):  # as DeepXDE's "Glorot normal": Xavier normal weights, zero biases
            torch.nn.init.xavier_normal_(m.weight)
            torch.nn.init.zeros_(m.bias)
    return net


def run_fpinn(ud, vd, unknown_d, seed, cfg, dev, dtype):
    torch.manual_seed(seed)
    n_t, n_s = P16["N_TIME"], P16["N_SPACE"]
    x = np.linspace(*P16["X_RANGE"], n_s)
    t = np.linspace(*P16["T_RANGE"], n_t)
    XX, TT = np.meshgrid(x, t)
    X = torch.as_tensor(np.stack([XX.ravel(), TT.ravel()], 1), device=dev, dtype=dtype)
    Y = torch.as_tensor(np.stack([ud.ravel(), vd.ravel()], 1), device=dev, dtype=dtype)
    x_loc = X[:, 0].view(n_t, n_s)
    dt = (P16["T_RANGE"][1] - P16["T_RANGE"][0]) / (n_t - 1)
    L = P16["X_RANGE"][1] - P16["X_RANGE"][0]
    mask = interior_mask(x_loc)

    net = make_net(cfg.width, cfg.depth, dev, dtype)
    a_raw = torch.zeros((), device=dev, dtype=dtype, requires_grad=True)
    b_raw = torch.zeros((), device=dev, dtype=dtype, requires_grad=True)
    d_raw = torch.zeros((), device=dev, dtype=dtype, requires_grad=unknown_d)  # D = exp(d_raw), start 1
    variables = [a_raw, b_raw] + ([d_raw] if unknown_d else [])
    params = list(net.parameters()) + variables

    def values():
        a = torch.sigmoid(a_raw)
        b = 1.0 + torch.sigmoid(b_raw)
        D = torch.exp(d_raw) if unknown_d else torch.as_tensor(D_TRUE, device=dev, dtype=dtype)
        return a, b, D

    def losses(with_pde=True):
        out = net(X)
        l_data = torch.mean((out - Y) ** 2)
        if not with_pde:
            return l_data, torch.zeros((), device=dev, dtype=dtype)
        a, b, D = values()
        M_t = torch_l1_matrix(n_t, a, dt, dev, dtype=dtype)
        M_s = torch_riesz_matrix(n_s, b, L, dev, dtype=dtype)
        u = out[:, 0].view(n_t, n_s)
        v = out[:, 1].view(n_t, n_s)
        r_u, r_v = fbte_residual(u, v, x_loc, M_t, M_s, {**P16, "DIFFUSION": D})
        l_pde = torch.mean(torch.cat([(r_u * mask).view(-1), (r_v * mask).view(-1)]) ** 2)
        return l_data, l_pde

    t0 = time.perf_counter()
    # stage 1: data only (the orders get no gradient); stage 2: data + PDE; a fresh Adam per stage as in DeepXDE
    for n_iter, with_pde in [(cfg.stage1, False), (cfg.stage2, True)]:
        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(n_iter):
            opt.zero_grad()
            l_data, l_pde = losses(with_pde)
            loss = cfg.w_data * l_data + (cfg.w_pde * l_pde if with_pde else 0.0)
            loss.backward()
            opt.step()
    a, b, D = values()
    after_adam = dict(alpha=a.item(), beta=b.item(), D=D.item())

    # L-BFGS (strong Wolfe) in chunks, restarted with an empty history when it stops early, until cfg.lbfgs
    # iterations or 3 short attempts in a row, as in script 05
    total, short, attempts, n_bad, opt = 0, 0, 0, 0, None
    while total < cfg.lbfgs and short < 3:
        chunk = min(LBFGS_CHUNK, cfg.lbfgs - total)
        if opt is None:
            opt = torch.optim.LBFGS(params, lr=1.0, max_iter=chunk, history_size=50, line_search_fn="strong_wolfe",
                                    tolerance_grad=1e-9, tolerance_change=0.0)
            attempts += 1
        opt.param_groups[0].update(max_iter=chunk, max_eval=chunk * 5 // 4)

        def closure():
            nonlocal n_bad
            opt.zero_grad()
            l_data, l_pde = losses()
            loss = cfg.w_data * l_data + cfg.w_pde * l_pde
            loss.backward()
            if not torch.isfinite(loss):
                n_bad += 1
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
                return torch.tensor(1e10, device=dev, dtype=dtype)
            for p in params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    n_bad += 1
                    p.grad.nan_to_num_(0.0, 0.0, 0.0)
            return loss

        state = opt.state_dict()["state"]
        before = state[0]["n_iter"] if state else 0
        opt.step(closure)
        n = opt.state_dict()["state"][0]["n_iter"] - before
        total += n
        if n < chunk:
            short = short + 1 if n < 10 else 0
            opt = None
        else:
            short = 0

    with torch.no_grad():
        l_data, l_pde = losses()
        a, b, D = values()
        out = net(X).cpu().numpy()
    return dict(alpha=a.item(), beta=b.item(), D=D.item(), time_s=time.perf_counter() - t0,
                loss_data=l_data.item(), loss_pde=l_pde.item(), lbfgs_iters=total, lbfgs_attempts=attempts,
                lbfgs_nonfinite=n_bad, after_adam=after_adam, u_pred=out[:, 0].tolist(), v_pred=out[:, 1].tolist())


# ----------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------

def report():
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*_seed*.json")))]
    if not rows:
        raise SystemExit(f"No runs in {OUT}")
    groups = {}
    for r in rows:
        key = (r["d_mode"], r["alpha_true"], r["beta_true"], r["snr"], r["method"])
        groups.setdefault(key, []).append(r)

    def snr_key(s):
        return -np.inf if s == "inf" else -float(s)

    csv_lines = ["d_mode,alpha_true,beta_true,snr,method,n,alpha_bias,alpha_sd,beta_bias,beta_sd,D_bias,D_sd,"
                 "corr_alpha_beta,data_over_sigma2,time_s_median"]
    md = ["# Inverse problem without the inverse crime (script 14)", "",
          "Data: dense FDM reference 505 x 3169, reduced to the 16 x 25 grid; inverted with the 16 x 25 operators.",
          "Bias = mean - true, SD over seeds (ddof = 1), corr = Pearson correlation of the alpha and beta",
          "estimates over the seeds. fPINN: weights 1:1 + L-BFGS; LS: FDM 16 x 25 + least squares.", ""]
    for d_mode in ["Dknown", "Dfit"]:
        keys = sorted([k for k in groups if k[0] == d_mode], key=lambda k: (k[1], k[2], snr_key(k[3]), k[4]))
        if not keys:
            continue
        md += [f"## D {'known' if d_mode == 'Dknown' else 'estimated'}", "",
               "| alpha, beta | SNR | method | n | alpha bias ± SD | beta bias ± SD | "
               + ("D bias ± SD | " if d_mode == "Dfit" else "") + "corr(alpha, beta) | L_data/σ² | time/run, s |",
               "|---|---|---|---|---|---|" + ("---|" if d_mode == "Dfit" else "") + "---|---|---|"]
        for k in keys:
            g = groups[k]
            a = np.array([r["alpha"] for r in g]) - k[1]
            b = np.array([r["beta"] for r in g]) - k[2]
            D = np.array([r["D"] for r in g]) - D_TRUE
            sd = (lambda z: float(np.std(z, ddof=1))) if len(g) > 1 else (lambda z: 0.0)
            corr = float(np.corrcoef(a, b)[0, 1]) if len(g) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan
            sig = [r["sigma"] for r in g]
            ratio = float(np.mean([r["loss_data"] / s ** 2 for r, s in zip(g, sig)])) if sig[0] > 0 else np.nan
            tmed = float(np.median([r["time_s"] for r in g]))
            csv_lines.append(f"{d_mode},{k[1]},{k[2]},{k[3]},{k[4]},{len(g)},{a.mean():.6g},{sd(a):.6g},"
                             f"{b.mean():.6g},{sd(b):.6g},{D.mean():.6g},{sd(D):.6g},{corr:.4g},{ratio:.4g},{tmed:.4g}")
            md.append(f"| {k[1]:g}, {k[2]:g} | {k[3]} | {k[4]} | {len(g)} | {a.mean():+.4f} ± {sd(a):.4f} | "
                      f"{b.mean():+.4f} ± {sd(b):.4f} | "
                      + (f"{D.mean():+.4f} ± {sd(D):.4f} | " if d_mode == "Dfit" else "")
                      + f"{corr:+.2f} | {ratio:.3f} | {tmed:.3g} |")
        # pooled correlation: deviations from each pair's mean, pooled over the pairs (n = 4 x seeds)
        md += ["", "Pooled corr(alpha, beta): deviations of the estimates from the mean of their (alpha, beta, SNR) "
               "group, pooled over the four pairs:", "", "| SNR | method | n | pooled corr(alpha, beta) |",
               "|---|---|---|---|"]
        for snr in sorted({k[3] for k in keys}, key=snr_key):
            for method in ["fpinn", "ls"]:
                da, db = [], []
                for k in keys:
                    if k[3] == snr and k[4] == method:
                        a = np.array([r["alpha"] for r in groups[k]])
                        b = np.array([r["beta"] for r in groups[k]])
                        da += list(a - a.mean())
                        db += list(b - b.mean())
                if len(da) > 2 and np.std(da) > 1e-12 and np.std(db) > 1e-12:
                    c = float(np.corrcoef(da, db)[0, 1])
                    md.append(f"| {snr} | {method} | {len(da)} | {c:+.2f} |")
                    csv_lines.append(f"{d_mode},pooled,pooled,{snr},{method},{len(da)},,,,,,,{c:.4g},,")
        md.append("")
    env = rows[0].get("env", {})
    md.append(f"Environment: {env}")
    with open(os.path.join(RESULTS_DIR, "14_dense_reference.csv"), "w") as f:
        f.write("\n".join(csv_lines) + "\n")
    with open(os.path.join(RESULTS_DIR, "14_dense_reference.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


# ----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["fpinn", "ls"], default="ls")
    ap.add_argument("--pairs", nargs="+", default=[f"{a},{b}" for a, b in PAIRS], help="alpha,beta pairs")
    ap.add_argument("--snrs", nargs="+", type=float, default=[np.inf, 50, 20, 10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--seed", type=int, default=None, help="a single seed (overrides --seeds)")
    ap.add_argument("--unknown-d", action="store_true", help="estimate D as well")
    ap.add_argument("--report", action="store_true", help="only build the table from the saved runs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0: torch default)")
    ap.add_argument("--results-dir", default=None, help="output directory (default: results)")
    ap.add_argument("--data-only", action="store_true", help="only build (and time) the dense-reference data")
    # fPINN training (script 05 with --w-data 1 --lbfgs 5000)
    ap.add_argument("--w-data", type=float, default=1.0)
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--stage1", type=int, default=5000)
    ap.add_argument("--stage2", type=int, default=15000)
    ap.add_argument("--lbfgs", type=int, default=5000)
    ap.add_argument("--width", type=int, default=40)
    ap.add_argument("--depth", type=int, default=3)
    cfg = ap.parse_args()
    if cfg.report:
        report()
        return
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    dev, dtype = torch.device(cfg.device), getattr(torch, cfg.dtype)
    if dev.type == "mps" and dtype == torch.float64:
        raise SystemExit("MPS does not support float64")
    seeds = [cfg.seed] if cfg.seed is not None else cfg.seeds
    pairs = [tuple(map(float, s.split(","))) for s in cfg.pairs]
    quiet_fdm()
    os.makedirs(OUT, exist_ok=True)
    env = dict(device=str(dev), dtype=cfg.dtype, torch=torch.__version__, numpy=np.__version__,
               threads=torch.get_num_threads())
    print(f"Script 14: {cfg.method}, D {'estimated' if cfg.unknown_d else 'known'}, {env}", flush=True)
    d_mode = "Dfit" if cfg.unknown_d else "Dknown"
    for alpha, beta in pairs:
        pair_idx = next((i for i, pr in enumerate(PAIRS) if np.allclose(pr, (alpha, beta))), 99)
        if cfg.data_only:
            dense_data(alpha, beta)
            continue
        for snr in cfg.snrs:
            for seed in seeds:
                path = os.path.join(OUT, f"{cfg.method}_{d_mode}_a{alpha:g}_b{beta:g}_snr{snr_name(snr)}_seed{seed}.json")
                if os.path.exists(path):
                    continue
                u, v, ud, vd, sigma = noisy_data(pair_idx, alpha, beta, snr, seed)
                if cfg.method == "ls":
                    res = run_ls(ud, vd, cfg.unknown_d)
                else:
                    res = run_fpinn(ud, vd, cfg.unknown_d, seed, cfg, dev, dtype)
                    pred_u = np.array(res["u_pred"]).reshape(u.shape)
                    pred_v = np.array(res["v_pred"]).reshape(v.shape)
                    res["rel_l2_u"] = float(np.linalg.norm(pred_u - u) / np.linalg.norm(u))
                    res["rel_l2_v"] = float(np.linalg.norm(pred_v - v) / np.linalg.norm(v))
                    del res["u_pred"], res["v_pred"]
                res.update(method=cfg.method, d_mode=d_mode, alpha_true=alpha, beta_true=beta, D_true=D_TRUE,
                           snr=snr_name(snr), seed=seed, sigma=sigma, env=env,
                           config={k: getattr(cfg, k) for k in ("w_data", "w_pde", "stage1", "stage2", "lbfgs",
                                                                 "width", "depth")})
                with open(path, "w") as f:
                    json.dump(res, f, indent=1)
                print(f"{cfg.method} {d_mode} a={alpha:g} b={beta:g} SNR {snr_name(snr):>3} seed {seed}: "
                      f"alpha {res['alpha']:.4f} beta {res['beta']:.4f} D {res['D']:.4f} "
                      f"time {res['time_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
