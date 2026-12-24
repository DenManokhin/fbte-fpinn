"""Tables of the CPU float64 recomputation (results/cpu64) and their differences from the old MPS float32 runs.

Usage (from the repository root):
    python summarize_cpu64.py exp1 [--old results] [--old-noise ../bloch_torrey_fpinn-noise/results]
    python summarize_cpu64.py exp2 [--old-noise ...]

--old is the directory with the old MPS float32 results of the paper's runs (scripts 02, 04, 05: seed 42 for
02, seeds 42 and 1-4 for 04, 05), --old-noise the one with the MPS runs of the noise study (PR #5; Adam on
MPS in float32, L-BFGS on the CPU in float64). Writes results/cpu64/exp1_summary.md, exp1_*.csv and
exp2_summary.md, exp2_table3.csv.
"""
import argparse
import csv
import glob
import json
import os
import platform
import re
import subprocess

import numpy as np

OUT = "results/cpu64"
SEEDS = [1, 2, 3, 4, 5]
LABEL = "Mac M2, CPU, float64"


def ms(z, fmt="{:.4f}"):
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) == 0:
        return "–"
    sd = z.std(ddof=1) if len(z) > 1 else 0.0
    return f"{fmt.format(z.mean())} ± {fmt.format(sd)}"


def snr_label(s):
    return "clean" if not np.isfinite(s) else f"SNR {s:g}"


def read_metrics(path):
    with open(path) as f:
        rows = {r["Component"]: r for r in csv.DictReader(f)}
    return {k: (float(rows["u (Real)"][k]), float(rows["v (Imaginary)"][k])) for k in ("RelL2", "MSE", "MAE", "MaxAbs")}


def environment():
    import torch
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return (f"{cpu or platform.processor()}, macOS {platform.mac_ver()[0]}, Python {platform.python_version()}, "
            f"torch {torch.__version__}, numpy {np.__version__}; device cpu, dtype float64, "
            f"1 torch thread per run (OMP_NUM_THREADS=1), several runs in parallel")


def log_time(name):
    """Wall time of a run from the runner log (results/cpu64/logs/run_exp*.log)."""
    for f in glob.glob(f"{OUT}/logs/run_exp*.log"):
        for line in open(f):
            m = re.search(rf"\] {re.escape(name)}\s+ok in (\d+) s", line)
            if m:
                return float(m.group(1))
    return np.nan


# ----------------------------------------------------------------------------------------------

def table2(old):
    lines = [f"## Table 2: forward problem, fPINN (script 02), seeds 1–5, {LABEL}", ""]
    csv_rows = []
    for key, title in [("forward_vs_fdm", "fPINN vs FDM 64 × 100"), ("forward_vs_reference", "fPINN vs dense reference"),
                       ("fdm_vs_reference", "FDM 64 × 100 vs dense reference")]:
        files = [f"{OUT}/metrics_02_{key}_seed{s}.csv" for s in SEEDS if os.path.exists(f"{OUT}/metrics_02_{key}_seed{s}.csv")]
        if not files:
            continue
        m = [read_metrics(f) for f in files]
        old_path = f"{old}/metrics_02_{key}.csv"
        o = read_metrics(old_path) if os.path.exists(old_path) else None
        lines += [f"### {title} ({len(files)} seeds)", "",
                  "| Metric | u, CPU float64 | v, CPU float64 | u, MPS float32 (seed 42) | v, MPS float32 (seed 42) |",
                  "|---|---|---|---|---|"]
        for k in ("RelL2", "MSE", "MAE", "MaxAbs"):
            u = [x[k][0] for x in m]
            v = [x[k][1] for x in m]
            ou, ov = (o[k] if o else (np.nan, np.nan))
            lines.append(f"| {k} | {ms(u, '{:.3e}')} | {ms(v, '{:.3e}')} | {ou:.3e} | {ov:.3e} |")
            csv_rows.append([key, k, np.mean(u), np.std(u, ddof=1), np.mean(v), np.std(v, ddof=1), ou, ov])
        lines.append("")
    times = [log_time(f"02_seed{s}") for s in SEEDS]
    lines.append(f"Time per run (15000 Adam iterations, 64 × 100): {np.nanmedian(times):.0f} s (median).")
    lines.append("")
    with open(f"{OUT}/exp1_table2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "metric", "u_mean", "u_sd", "v_mean", "v_sd", "u_mps_f32_seed42", "v_mps_f32_seed42"])
        w.writerows(csv_rows)
    return lines


def old_table_inverse(old):
    path = f"{old}/table_inverse.csv"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def table3(old):
    oldt = old_table_inverse(old)
    lines = [f"## Table 3: inverse problem, clean data (script 04), seeds 1–5, {LABEL}", "",
             "| Training | α, CPU float64 | β, CPU float64 | α, MPS float32 | β, MPS float32 | Δα (means) | Δβ (means) | "
             "time/run, s |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for stage in ["single", "multi"]:
        d = [np.load(f"{OUT}/04_inverse_{stage}_seed{s}.npz") for s in SEEDS if os.path.exists(f"{OUT}/04_inverse_{stage}_seed{s}.npz")]
        if not d:
            continue
        a = [x["alpha"][-1] for x in d]
        b = [x["beta"][-1] for x in d]
        t = [float(x["time_s"]) for x in d]
        o = oldt.get(f"no noise, {stage}-stage")
        oa = f"{float(o['alpha_mean']):.4f} ± {float(o['alpha_std']):.4f}" if o else "–"
        ob = f"{float(o['beta_mean']):.4f} ± {float(o['beta_std']):.4f}" if o else "–"
        da = np.mean(a) - float(o["alpha_mean"]) if o else np.nan
        db = np.mean(b) - float(o["beta_mean"]) if o else np.nan
        lines.append(f"| {stage}-stage ({len(d)} seeds) | {ms(a)} | {ms(b)} | {oa} | {ob} | {da:+.4f} | {db:+.4f} | "
                     f"{np.median(t):.0f} |")
        rows.append([stage, len(d), np.mean(a), np.std(a, ddof=1), np.mean(b), np.std(b, ddof=1), da, db, np.median(t)])
    lines += ["", "MPS float32: seeds 42, 1–4 (results/table_inverse.csv of the paper's runs). True α = 0.8, β = 1.6.", ""]
    with open(f"{OUT}/exp1_table3.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["training", "seeds", "alpha_mean", "alpha_sd", "beta_mean", "beta_sd", "dalpha_vs_mps", "dbeta_vs_mps",
                    "time_s_median"])
        w.writerows(rows)
    return lines


def load05(directory, tag, seeds):
    suffix = f"_{tag}" if tag else ""
    out = {}
    for s in seeds:
        p = f"{directory}/05_inverse_noise{suffix}_seed{s}.npz"
        if os.path.exists(p):
            out[s] = np.load(p)
    return out


def final(d):
    a = d["alpha_final"] if "alpha_final" in d else d["alpha"][:, -1]
    b = d["beta_final"] if "beta_final" in d else d["beta"][:, -1]
    return {float(s): (float(x), float(y)) for s, x, y in zip(d["snrs"], a, b)}


def table4(old, old_noise):
    lines = [f"## Table 4: inverse problem with noise (script 05), seeds 1–5, {LABEL}", ""]
    csv_rows = []
    diff_lines = ["### Differences from the old MPS float32 runs, same seeds and same noisy data", "",
                  "Δ = CPU float64 − MPS float32 for the same seed (the noise for a seed is the same in both). "
                  "Mean and max |Δ| over the common seeds.", "",
                  "| Setting | Case | common seeds | mean Δα | max abs Δα | mean Δβ | max abs Δβ |", "|---|---|---|---|---|---|---|"]
    for tag, title, old_dir in [("", "paper setting (w_data 100, w_PDE 1, Adam)", old),
                                ("wd1_lbfgs", "w_data 1 + L-BFGS 5000 (PR #5)", old_noise)]:
        new = load05(OUT, tag, SEEDS)
        if not new:
            continue
        olds = load05(old_dir, tag, SEEDS + [42]) if old_dir else {}
        fin = {s: final(d) for s, d in new.items()}
        snrs = [float(s) for s in next(iter(new.values()))["snrs"]]
        lines += [f"### {title} ({len(new)} seeds)", "",
                  "| Case | α | β | rel. L2 u | rel. L2 v | L_data/σ² | time/SNR, s | α, MPS float32 | β, MPS float32 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for i, snr in enumerate(snrs):
            a = [fin[s][snr][0] for s in new]
            b = [fin[s][snr][1] for s in new]
            ru = [d["rel_l2_u"][i] for d in new.values()]
            rv = [d["rel_l2_v"][i] for d in new.values()]
            ratio = [d["data_over_sigma2"][i] for d in new.values()]
            t = [d["time_s"][i] for d in new.values()]
            oa = [final(d)[snr][0] for d in olds.values() if snr in final(d)]
            ob = [final(d)[snr][1] for d in olds.values() if snr in final(d)]
            old_seeds = ", ".join(str(s) for s in olds)
            lines.append(f"| {snr_label(snr)} | {ms(a)} | {ms(b)} | {ms(ru, '{:.4f}')} | {ms(rv, '{:.4f}')} | "
                         f"{ms(ratio, '{:.3f}') if np.isfinite(snr) else '–'} | {np.median(t):.0f} | {ms(oa)} | {ms(ob)} |")
            csv_rows.append([tag or "paper", snr, len(a), np.mean(a), np.std(a, ddof=1), np.mean(b), np.std(b, ddof=1),
                             np.mean(ru), np.mean(rv), np.nanmean(ratio) if np.isfinite(snr) else np.nan, np.median(t),
                             np.mean(oa) if oa else np.nan, np.std(oa, ddof=1) if len(oa) > 1 else np.nan,
                             np.mean(ob) if ob else np.nan, np.std(ob, ddof=1) if len(ob) > 1 else np.nan])
            common = [s for s in new if s in olds and snr in final(olds[s])]
            if common:
                da = np.array([fin[s][snr][0] - final(olds[s])[snr][0] for s in common])
                db = np.array([fin[s][snr][1] - final(olds[s])[snr][1] for s in common])
                diff_lines.append(f"| {tag or 'paper'} | {snr_label(snr)} | {', '.join(map(str, common))} | {da.mean():+.4f} | "
                                  f"{np.abs(da).max():.4f} | {db.mean():+.4f} | {np.abs(db).max():.4f} |")
        same = [s for s in new if s in olds and "u_data" in olds[s]]
        same_data = all(np.allclose(new[s]["u_data"], olds[s]["u_data"]) for s in same) if same else None
        lines += ["", f"MPS float32 columns: seeds {old_seeds}." +
                  (f" Noisy data identical to the old runs for seeds {', '.join(map(str, same))}: {same_data}."
                   if same else ""), ""]
    with open(f"{OUT}/exp1_table4.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "snr", "seeds", "alpha_mean", "alpha_sd", "beta_mean", "beta_sd", "rel_l2_u", "rel_l2_v",
                    "data_over_sigma2", "time_s_median", "alpha_mps_mean", "alpha_mps_sd", "beta_mps_mean", "beta_mps_sd"])
        w.writerows(csv_rows)
    return lines + diff_lines + [""]


# Script 13 cloud results (PR #6, CPU float64, seeds 1-5), RMSE of alpha(x): mean, std
CLOUD13 = {("step", "fpinn"): {"inf": (0.029, 0.011), "50": (0.028, 0.009), "20": (0.023, 0.007), "10": (0.037, 0.013)},
           ("step", "ls_tikh"): {"50": (0.013, 0.003), "20": (0.046, 0.044), "10": (0.035, 0.016)},
           ("bump", "fpinn"): {"inf": (0.053, 0.015), "50": (0.063, 0.021), "20": (0.061, 0.016), "10": (0.074, 0.014)},
           ("bump", "ls_tikh"): {"50": (0.020, 0.004), "20": (0.045, 0.017), "10": (0.054, 0.012)}}


def control13():
    import importlib
    m13 = importlib.import_module("13_inverse_alpha_field")
    lines = ["## Control: script 13 (α(x) field), seed 1, Mac CPU float64 vs the cloud runs of PR #6 (CPU float64, seeds 1–5)", "",
             "| Profile | Method | SNR | RMSE α, Mac seed 1 | RMSE α, cloud mean ± SD | (Mac − cloud mean)/SD | β, Mac | time, s |",
             "|---|---|---|---|---|---|---|---|"]
    for profile in ["step", "bump"]:
        m13.PROFILE = profile
        for snr in ["inf", "50", "20", "10"]:
            for method, fname in [("fpinn", "fpinn"), ("ls_tikh", "ls")]:
                p = f"{OUT}/13_alpha_field/{fname}_{profile}_g32x50_snr{snr}_seed1.npz"
                if not os.path.exists(p):
                    continue
                d = np.load(p, allow_pickle=True)
                res = d["results"].item()
                if method not in res:
                    continue
                r = res[method]
                sc = m13.alpha_scores(d["x"], r["alpha"], r["beta"])
                c = CLOUD13.get((profile, method), {}).get(snr)
                z = (sc["alpha_rmse"] - c[0]) / c[1] if c else np.nan
                ctext = f"{c[0]:.3f} ± {c[1]:.3f}" if c else "–"
                lines.append(f"| {profile} | {method} | {snr} | {sc['alpha_rmse']:.3f} | {ctext} | {z:+.2f} | "
                             f"{r['beta']:.4f} | {r['time']:.0f} |")
    return lines + ["", "Cloud values: README of PR #6 (per-seed values of the cloud runs are not in the repository).", ""]


def exp1(args):
    lines = [f"# Experiment 1: recomputation of the fPINN results of the paper on {LABEL}", "",
             f"Environment: {environment()}.", ""]
    lines += table2(args.old) + table3(args.old) + table4(args.old, args.old_noise) + control13()
    with open(f"{OUT}/exp1_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------------------------

EXP2 = [("paper", "", "paper setting"), ("wdata1", "wdata1", "w_data 1 (Adam only)"),
        ("lbfgs_only", "lbfgs_only", "L-BFGS 5000 (w_data 100)"), ("wd1_lbfgs", "wd1_lbfgs", "w_data 1 + L-BFGS 5000"),
        ("ramp1to100", "ramp1to100", "w_PDE ramp 1 → 100"), ("l2e-4", "l2e-4", "L2 1e-4"), ("l2e-3", "l2e-3", "L2 1e-3"),
        ("small20x2", "small20x2", "network 20 × 2"), ("stage1_20k", "stage1_20k", "warm-up 20k"),
        ("val20", "val20", "early stopping, 20 % held out"), ("icbc100", "icbc100", "IC/BC loss, weight 100")]


def exp2(args):
    lines = [f"# Experiment 2: modifications of the training (Table 3 of the plan), seeds 1–5, {LABEL}", "",
             f"Environment: {environment()}.", "",
             "Script 05, one change from the paper's setting each (values from PR #5). True α = 0.8, β = 1.6.",
             "L_data/σ²: final data MSE of the network on all 400 grid points over the noise variance per component "
             "(≈ 1: fits the signal, ≪ 1: fits the noise). Paper setting and w_data 1 + L-BFGS from experiment 1.", "",
             "| Modification | SNR | α | β | L_data/σ² | rel. L2 u | time/SNR, s | α, MPS (seeds) | β, MPS |",
             "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for name, tag, title in EXP2:
        new = load05(OUT, tag, SEEDS)
        olds = load05(args.old_noise, tag, SEEDS + [42]) if tag else load05(args.old, "", SEEDS + [42])
        if not olds and tag:  # the tuning runs of PR #5, seed 42 only
            olds = load05(f"{args.old_noise}/tuning_seed42", tag, [42])
        for snr in [10.0, 5.0]:
            sel = {s: d for s, d in new.items() if snr in [float(x) for x in d["snrs"]]}
            if not sel:
                continue
            idx = {s: [float(x) for x in d["snrs"]].index(snr) for s, d in sel.items()}
            a = [final(d)[snr][0] for d in sel.values()]
            b = [final(d)[snr][1] for d in sel.values()]
            ratio = [d["data_over_sigma2"][idx[s]] for s, d in sel.items()]
            ru = [d["rel_l2_u"][idx[s]] for s, d in sel.items()]
            t = [d["time_s"][idx[s]] for s, d in sel.items()]
            oa = [final(d)[snr][0] for d in olds.values() if snr in final(d)]
            ob = [final(d)[snr][1] for d in olds.values() if snr in final(d)]
            oseeds = ",".join(str(s) for s, d in olds.items() if snr in final(d))
            lines.append(f"| {title} | {snr:g} | {ms(a)} | {ms(b)} | {ms(ratio, '{:.3f}')} | {ms(ru, '{:.3f}')} | "
                         f"{np.median(t):.0f} | {ms(oa) if oa else '–'} ({oseeds or '–'}) | {ms(ob) if ob else '–'} |")
            rows.append([name, snr, len(a), np.mean(a), np.std(a, ddof=1), np.mean(b), np.std(b, ddof=1),
                         np.mean(ratio), np.std(ratio, ddof=1), np.mean(ru), np.median(t)])
    with open(f"{OUT}/exp2_table3.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modification", "snr", "seeds", "alpha_mean", "alpha_sd", "beta_mean", "beta_sd",
                    "data_over_sigma2_mean", "data_over_sigma2_sd", "rel_l2_u_mean", "time_s_median"])
        w.writerows(rows)
    lines += ["", "MPS columns: old runs of the noise study (Adam on MPS float32, L-BFGS on the CPU in float64; seeds in "
              "brackets). The other modifications were only run on seed 42 on MPS (tuning runs of PR #5), a seed "
              "not among 1–5, so that value is a single run for orientation, not a same-seed comparison.", ""]
    with open(f"{OUT}/exp2_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["exp1", "exp2"])
    ap.add_argument("--old", default="results")
    ap.add_argument("--old-noise", default="../bloch_torrey_fpinn-noise/results")
    args = ap.parse_args()
    {"exp1": exp1, "exp2": exp2}[args.experiment](args)
