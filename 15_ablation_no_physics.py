"""Ablation: what does the physics add? Networks without the PDE loss on the noisy 16 x 25 data of script 05.

Data: the noisy data of script 05 for the seed (alpha = 0.8, beta = 1.6, D = 0.5, SNR 50, 20, 10, 5; the noise
drawn as in script 05, so they are the data of the fPINN runs of experiment 1). The clean solution is the
16 x 25 FDM solution the data were made from.

(a) Plain network: the fPINN's network (40 x 3, tanh, Glorot normal) fitted to the noisy data only, with the
    same optimisation budget as the fPINN (Adam 5000 + 15000 iterations, then up to 5000 L-BFGS iterations).
    Its relative L2 error against the clean solution is recorded after Adam 5000 (= the fPINN's stage 1),
    after Adam 20000 and after L-BFGS, and compared with
      * the fPINN field, w_data 1 + L-BFGS (script 05 --w-data 1 --lbfgs 5000; rel_l2_u/v in its result file),
      * the FDM solution at the FDM + least-squares estimates (PR #3) on the same data.
(b) Two stages: the network of (a) is frozen and alpha, beta are chosen to minimise the PDE residual
    evaluated on its output (the same residual and mask as the fPINN). Minimisation: a 39 x 39 grid search
    over (alpha, beta) in [0.025, 0.975] x [1.025, 1.975], then L-BFGS from the best grid point. Done for each of the three
    checkpoints of (a). The estimates are compared with those of the fPINN (joint training).

Usage (from the repository root):
    python 15_ablation_no_physics.py --seed 1            # one seed, all SNRs
    python 15_ablation_no_physics.py --report            # table from the saved runs
Results: results/15_ablation/seed{N}.json, results/15_ablation.md and .csv.
--fpinn-dir is the directory with the script-05 results of the fPINN (default: the results directory);
--device cpu|mps, --dtype float64|float32 (default cpu, float64).
"""
import argparse
import builtins
import glob
import json
import os
import time

import numpy as np
import torch
from scipy.optimize import least_squares

from src.fdm_solver import FDMSolver
from src.matrices import torch_l1_matrix, torch_riesz_matrix
from src.physics import PARAMS, INVERSE_GRID, fbte_residual, interior_mask
from src.utils import RESULTS_DIR, add_complex_gaussian_noise

P = {**PARAMS, **INVERSE_GRID}
ALL_SNRS = [50, 20, 10, 5]  # the order in which script 05 draws the noise
OUT = os.path.join(RESULTS_DIR, "15_ablation")
CHECKPOINTS = ["adam5k", "adam20k", "lbfgs"]


def quiet_fdm():
    original = builtins.print
    builtins.print = lambda *a, **k: None if (a and str(a[0]).startswith("[FDM]")) else original(*a, **k)


def data_of_script05(seed):
    """Clean FDM solution and the noisy data of script 05 for this seed (same generator calls)."""
    np.random.seed(seed)
    _, _, u, v = FDMSolver(P).solve()
    noisy = {snr: add_complex_gaussian_noise(u, v, snr) for snr in ALL_SNRS}
    return u, v, noisy


def make_net(width, depth, dev, dtype):
    layers, n_in = [], 2
    for _ in range(depth):
        layers += [torch.nn.Linear(n_in, width), torch.nn.Tanh()]
        n_in = width
    layers.append(torch.nn.Linear(n_in, 2))
    net = torch.nn.Sequential(*layers).to(dev, dtype)
    for m in net:
        if isinstance(m, torch.nn.Linear):  # DeepXDE's "Glorot normal"
            torch.nn.init.xavier_normal_(m.weight)
            torch.nn.init.zeros_(m.bias)
    return net


def rel_l2(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


class Problem:
    def __init__(self, dev, dtype):
        self.dev, self.dtype = dev, dtype
        n_t, n_s = P["N_TIME"], P["N_SPACE"]
        x = np.linspace(*P["X_RANGE"], n_s)
        t = np.linspace(*P["T_RANGE"], n_t)
        XX, TT = np.meshgrid(x, t)
        self.X = torch.as_tensor(np.stack([XX.ravel(), TT.ravel()], 1), device=dev, dtype=dtype)
        self.x_loc = self.X[:, 0].view(n_t, n_s)
        self.mask = interior_mask(self.x_loc)
        self.dt = (P["T_RANGE"][1] - P["T_RANGE"][0]) / (n_t - 1)
        self.L = P["X_RANGE"][1] - P["X_RANGE"][0]

    def pde_loss(self, out, alpha, beta):
        n_t, n_s = P["N_TIME"], P["N_SPACE"]
        M_t = torch_l1_matrix(n_t, alpha, self.dt, self.dev, dtype=self.dtype)
        M_s = torch_riesz_matrix(n_s, beta, self.L, self.dev, dtype=self.dtype)
        r_u, r_v = fbte_residual(out[:, 0].view(n_t, n_s), out[:, 1].view(n_t, n_s), self.x_loc, M_t, M_s, P)
        return torch.mean(torch.cat([(r_u * self.mask).view(-1), (r_v * self.mask).view(-1)]) ** 2)


def lbfgs(params, loss_fn, max_iter, chunk=100):
    """Strong-Wolfe L-BFGS in chunks, restarted when it stops early (as in script 05)."""
    total, short, opt = 0, 0, None
    while total < max_iter and short < 3:
        n_chunk = min(chunk, max_iter - total)
        if opt is None:
            opt = torch.optim.LBFGS(params, lr=1.0, max_iter=n_chunk, history_size=50, line_search_fn="strong_wolfe",
                                    tolerance_grad=1e-9, tolerance_change=0.0)
        opt.param_groups[0].update(max_iter=n_chunk, max_eval=n_chunk * 5 // 4)

        def closure():
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            if not torch.isfinite(loss):
                for p in params:
                    p.grad.zero_()
                return torch.tensor(1e10, dtype=loss.dtype)
            for p in params:
                p.grad.nan_to_num_(0.0, 0.0, 0.0)
            return loss

        state = opt.state_dict()["state"]
        before = state[0]["n_iter"] if state else 0
        opt.step(closure)
        n = opt.state_dict()["state"][0]["n_iter"] - before
        total += n
        if n < n_chunk:
            short = short + 1 if n < 10 else 0
            opt = None
        else:
            short = 0
    return total


def fit_orders(prob, out):
    """alpha, beta minimising the PDE residual on a frozen network output: grid search, then L-BFGS."""
    out = out.detach()
    grid_a = np.linspace(0.025, 0.975, 39)
    grid_b = np.linspace(1.025, 1.975, 39)
    best = (np.inf, None, None)
    surface = np.zeros((len(grid_a), len(grid_b)))
    with torch.no_grad():
        for i, a in enumerate(grid_a):
            for j, b in enumerate(grid_b):
                val = prob.pde_loss(out, torch.tensor(a, dtype=prob.dtype), torch.tensor(b, dtype=prob.dtype)).item()
                surface[i, j] = val
                if val < best[0]:
                    best = (val, a, b)
    a_raw = torch.tensor(np.log(best[1] / (1 - best[1])), dtype=prob.dtype, device=prob.dev, requires_grad=True)
    b_raw = torch.tensor(np.log((best[2] - 1) / (2 - best[2])), dtype=prob.dtype, device=prob.dev, requires_grad=True)
    lbfgs([a_raw, b_raw], lambda: prob.pde_loss(out, torch.sigmoid(a_raw), 1 + torch.sigmoid(b_raw)), 500)
    a, b = torch.sigmoid(a_raw).item(), 1 + torch.sigmoid(b_raw).item()
    with torch.no_grad():
        val = prob.pde_loss(out, torch.sigmoid(a_raw), 1 + torch.sigmoid(b_raw)).item()
    return dict(alpha=a, beta=b, pde_loss=val, grid_best=(float(best[1]), float(best[2])),
                at_bound=bool(a < 0.03 or a > 0.97 or b < 1.03 or b > 1.97))


def fdm_ls(ud, vd):
    """FDM + least squares on 16 x 25 (script 11, PR #3)."""
    def residual(theta):
        _, _, u, v = FDMSolver({**P, "ALPHA": theta[0], "BETA": theta[1]}).solve()
        return np.concatenate([(u - ud).ravel(), (v - vd).ravel()])
    sol = least_squares(residual, [0.5, 1.5], bounds=([1e-3, 1.0 + 1e-3], [1.0 - 1e-3, 2.0 - 1e-3]), x_scale=[0.1, 0.1])
    _, _, u, v = FDMSolver({**P, "ALPHA": sol.x[0], "BETA": sol.x[1]}).solve()
    return float(sol.x[0]), float(sol.x[1]), u, v


def run_seed(seed, cfg, dev, dtype):
    quiet_fdm()
    u, v, noisy = data_of_script05(seed)
    prob = Problem(dev, dtype)
    # the fPINN of experiment 1 on the same data, if available
    fpinn = None
    fpath = os.path.join(cfg.fpinn_dir, f"05_inverse_noise_{cfg.fpinn_tag}_seed{seed}.npz")
    if os.path.exists(fpath):
        d = np.load(fpath)
        fpinn = {float(s): i for i, s in enumerate(d["snrs"])}
        for snr in ALL_SNRS:  # the data must be the same
            i = fpinn[float(snr)]
            assert np.allclose(d["u_data"][i], noisy[snr][0]) and np.allclose(d["v_data"][i], noisy[snr][1])
    res = dict(seed=seed, snrs={}, env=dict(device=str(dev), dtype=str(dtype).replace("torch.", ""),
                                            torch=torch.__version__, numpy=np.__version__,
                                            threads=torch.get_num_threads()),
               config=dict(stage1=cfg.stage1, stage2=cfg.stage2, lbfgs=cfg.lbfgs, width=cfg.width, depth=cfg.depth))
    for snr in cfg.snrs:
        t0 = time.perf_counter()
        ud, vd = noisy[snr]
        sigma = float(np.max(np.hypot(u, v)) / snr)
        Y = torch.as_tensor(np.stack([ud.ravel(), vd.ravel()], 1), device=dev, dtype=dtype)
        torch.manual_seed(seed)
        net = make_net(cfg.width, cfg.depth, dev, dtype)
        params = list(net.parameters())
        r = dict(sigma=sigma, network={})

        def data_loss():
            return torch.mean((net(prob.X) - Y) ** 2)

        def checkpoint(name):
            with torch.no_grad():
                out = net(prob.X)
                arr = out.cpu().numpy()
                ld = torch.mean((out - Y) ** 2).item()
            r["network"][name] = dict(rel_l2_u=rel_l2(arr[:, 0].reshape(u.shape), u),
                                      rel_l2_v=rel_l2(arr[:, 1].reshape(v.shape), v),
                                      data_over_sigma2=ld / sigma ** 2, two_stage=fit_orders(prob, out))

        # (a) same budget as the fPINN: Adam (fresh per stage, as DeepXDE does), then L-BFGS, data loss only
        for n_iter, name in [(cfg.stage1, "adam5k"), (cfg.stage2, "adam20k")]:
            opt = torch.optim.Adam(params, lr=1e-3)
            for _ in range(n_iter):
                opt.zero_grad()
                loss = data_loss()
                loss.backward()
                opt.step()
            checkpoint(name)
        r["lbfgs_iters"] = lbfgs(params, data_loss, cfg.lbfgs)
        checkpoint("lbfgs")

        a_ls, b_ls, u_ls, v_ls = fdm_ls(ud, vd)
        r["fdm_ls"] = dict(alpha=a_ls, beta=b_ls, rel_l2_u=rel_l2(u_ls, u), rel_l2_v=rel_l2(v_ls, v))
        if fpinn is not None:
            i = fpinn[float(snr)]
            r["fpinn"] = dict(alpha=float(d["alpha_final"][i]), beta=float(d["beta_final"][i]),
                              rel_l2_u=float(d["rel_l2_u"][i]), rel_l2_v=float(d["rel_l2_v"][i]),
                              data_over_sigma2=float(d["data_over_sigma2"][i]))
        r["time_s"] = time.perf_counter() - t0
        res["snrs"][str(snr)] = r
        n = r["network"]
        print(f"seed {seed} SNR {snr:>2}: rel L2 u plain net {n['adam5k']['rel_l2_u']:.4f} / {n['adam20k']['rel_l2_u']:.4f} / "
              f"{n['lbfgs']['rel_l2_u']:.4f}, FDM-LS {r['fdm_ls']['rel_l2_u']:.4f}"
              + (f", fPINN {r['fpinn']['rel_l2_u']:.4f}" if "fpinn" in r else "")
              + "; two-stage alpha, beta " + ", ".join(f"{k}: {n[k]['two_stage']['alpha']:.3f} {n[k]['two_stage']['beta']:.3f}"
                                                       for k in CHECKPOINTS)
              + f"; {r['time_s']:.0f} s", flush=True)
    return res


def report():
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "seed*.json")))]
    if not runs:
        raise SystemExit(f"No runs in {OUT}")
    snrs = list(runs[0]["snrs"])

    def ms(z, fmt="{:.4f}"):
        z = np.asarray(z, float)
        return f"{fmt.format(z.mean())} ± {fmt.format(z.std(ddof=1) if len(z) > 1 else 0.0)}"

    def bias_sd(z, true):
        z = np.asarray(z, float) - true
        return f"{z.mean():+.3f} ± {z.std(ddof=1) if len(z) > 1 else 0.0:.3f}"

    md = ["# Experiment 4: ablation without physics (script 15)", "",
          f"Seeds: {', '.join(str(r['seed']) for r in runs)}; environment: {runs[0]['env']}.",
          "Data: the noisy 16 × 25 data of script 05 (α = 0.8, β = 1.6). Plain network = the fPINN network trained on "
          "the data only (checkpoints: Adam 5k = fPINN stage 1, Adam 20k, + L-BFGS 5000).", "",
          "## (a) Relative L2 error of the field against the clean solution (u / v), mean ± SD over seeds", "",
          "| SNR | plain net, Adam 5k | plain net, Adam 20k | plain net, + L-BFGS | fPINN (w 1:1 + L-BFGS) | FDM at LS estimates |",
          "|---|---|---|---|---|---|"]
    csv_lines = ["snr,field,rel_l2_u_mean,rel_l2_u_sd,rel_l2_v_mean,rel_l2_v_sd,data_over_sigma2_mean"]
    for snr in snrs:
        cells = []
        for key in CHECKPOINTS + ["fpinn", "fdm_ls"]:
            if key in CHECKPOINTS:
                g = [r["snrs"][snr]["network"][key] for r in runs]
            else:
                g = [r["snrs"][snr][key] for r in runs if key in r["snrs"][snr]]
            if not g:
                cells.append("–")
                continue
            ru, rv = [x["rel_l2_u"] for x in g], [x["rel_l2_v"] for x in g]
            ratio = np.mean([x["data_over_sigma2"] for x in g]) if "data_over_sigma2" in g[0] else np.nan
            cells.append(f"{ms(ru)} / {ms(rv)}")
            csv_lines.append(f"{snr},{key},{np.mean(ru):.6g},{np.std(ru, ddof=1):.6g},{np.mean(rv):.6g},"
                             f"{np.std(rv, ddof=1):.6g},{ratio:.4g}")
        md.append(f"| {snr} | " + " | ".join(cells) + " |")
    md += ["", "L_data/σ² of the plain network (≈ 1: fits the signal, < 1: fits the noise):", "",
           "| SNR | Adam 5k | Adam 20k | + L-BFGS | fPINN |", "|---|---|---|---|---|"]
    for snr in snrs:
        cells = [ms([r["snrs"][snr]["network"][k]["data_over_sigma2"] for r in runs], "{:.3f}") for k in CHECKPOINTS]
        fp = [r["snrs"][snr]["fpinn"]["data_over_sigma2"] for r in runs if "fpinn" in r["snrs"][snr]]
        md.append(f"| {snr} | " + " | ".join(cells) + f" | {ms(fp, '{:.3f}') if fp else '–'} |")
    md += ["", "## (b) Two-stage estimates (frozen network, then min of the PDE residual) vs joint fPINN and FDM-LS", "",
           "Bias = mean − true (α = 0.8, β = 1.6) ± SD over seeds; in brackets: runs with an estimate at the bound "
           "of the grid search.", "",
           "| SNR | quantity | two-stage, Adam 5k | two-stage, Adam 20k | two-stage, + L-BFGS | fPINN joint | FDM-LS |",
           "|---|---|---|---|---|---|---|"]
    csv_lines.append("")
    csv_lines.append("snr,method,alpha_bias,alpha_sd,beta_bias,beta_sd,n_at_bound")
    for snr in snrs:
        for q, true in [("alpha", PARAMS["ALPHA"]), ("beta", PARAMS["BETA"])]:
            cells = []
            for k in CHECKPOINTS:
                ts = [r["snrs"][snr]["network"][k]["two_stage"] for r in runs]
                nb = sum(x["at_bound"] for x in ts)
                cells.append(bias_sd([x[q] for x in ts], true) + (f" ({nb})" if nb else ""))
            for key in ["fpinn", "fdm_ls"]:
                g = [r["snrs"][snr][key][q] for r in runs if key in r["snrs"][snr]]
                cells.append(bias_sd(g, true) if g else "–")
            md.append(f"| {snr} | {q} | " + " | ".join(cells) + " |")
        for k in CHECKPOINTS + ["fpinn", "fdm_ls"]:
            if k in CHECKPOINTS:
                g = [r["snrs"][snr]["network"][k]["two_stage"] for r in runs]
                name = f"two_stage_{k}"
            else:
                g = [r["snrs"][snr][k] for r in runs if k in r["snrs"][snr]]
                name = k
            if not g:
                continue
            a = np.array([x["alpha"] for x in g]) - PARAMS["ALPHA"]
            b = np.array([x["beta"] for x in g]) - PARAMS["BETA"]
            nb = sum(x.get("at_bound", False) for x in g)
            csv_lines.append(f"{snr},{name},{a.mean():.6g},{a.std(ddof=1):.6g},{b.mean():.6g},{b.std(ddof=1):.6g},{nb}")
    md += ["", f"Time per seed (4 SNRs, incl. FDM-LS): {np.median([sum(s['time_s'] for s in r['snrs'].values()) for r in runs]):.0f} s (median)."]
    with open(os.path.join(RESULTS_DIR, "15_ablation.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(RESULTS_DIR, "15_ablation.csv"), "w") as f:
        f.write("\n".join(csv_lines) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--snrs", nargs="+", type=int, default=ALL_SNRS)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--results-dir", default=None, help="output directory (default: results)")
    ap.add_argument("--fpinn-dir", default=RESULTS_DIR, help="directory with the script-05 fPINN results")
    ap.add_argument("--fpinn-tag", default="wd1_lbfgs", help="tag of the script-05 fPINN results")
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
    os.makedirs(OUT, exist_ok=True)
    res = run_seed(cfg.seed, cfg, dev, dtype)
    with open(os.path.join(OUT, f"seed{cfg.seed}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
