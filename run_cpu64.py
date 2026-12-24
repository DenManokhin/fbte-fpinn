"""Runs the CPU float64 recomputation (experiment plan, priority 1) as parallel single-thread jobs.

Usage (from the repository root):
    python run_cpu64.py exp1 [--jobs 4]     # scripts 02, 04, 05 (paper setting and --w-data 1 --lbfgs 5000), 13
    python run_cpu64.py exp2 [--jobs 4]     # script 05 modifications at SNR 10 and 5, seeds 1-5
    python run_cpu64.py exp3 [--jobs 4]     # script 14: dense-reference data, fPINN and FDM + LS
    python run_cpu64.py exp4 [--jobs 4]     # script 15: networks without physics (ablation)
    python run_cpu64.py exp1 --dry-run      # list the jobs

Every job runs on the CPU in float64 with one torch thread (OMP_NUM_THREADS=1: the 16 x 25 problem is too
small to gain from more threads, so several runs in parallel are faster) and writes into results/cpu64
(--results-dir). Logs go to results/cpu64/logs. A job whose output file exists is skipped, so an
interrupted run can be restarted.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

SEEDS = [1, 2, 3, 4, 5]
COMMON = ["--device", "cpu", "--dtype", "float64"]

# Modifications of the training from the noise study of PR #5 (one change from the paper's setting each),
# with the values used there on seed 42
EXP2_CONFIGS = {
    "wdata1": "--w-data 1",
    "lbfgs_only": "--lbfgs 5000",
    "ramp1to100": "--w-pde-start 1 --w-pde 100",
    "l2e-4": "--l2 1e-4",
    "l2e-3": "--l2 1e-3",
    "small20x2": "--width 20 --depth 2",
    "stage1_20k": "--stage1 20000",
    "val20": "--val-frac 0.2",
    "icbc100": "--ic-bc 100",
}


def jobs_exp1(out):
    jobs = []
    for s in SEEDS:
        jobs.append((f"02_seed{s}", ["02_fig4_forward_vs_fdm.py", "--seed", str(s)],
                     f"{out}/metrics_02_forward_vs_reference_seed{s}.csv"))
        jobs.append((f"04_seed{s}", ["04_fig6_7_inverse.py", "--seed", str(s)], f"{out}/04_inverse_multi_seed{s}.npz"))
        jobs.append((f"05_seed{s}", ["05_fig8_9_inverse_noise.py", "--seed", str(s)], f"{out}/05_inverse_noise_seed{s}.npz"))
        jobs.append((f"05_wd1_lbfgs_seed{s}", ["05_fig8_9_inverse_noise.py", "--seed", str(s), "--w-data", "1",
                                               "--lbfgs", "5000", "--tag", "wd1_lbfgs"],
                     f"{out}/05_inverse_noise_wd1_lbfgs_seed{s}.npz"))
    # control: one seed of script 13 (both profiles; fPINN and the least-squares variants)
    for profile in ["step", "bump"]:
        for method in ["fpinn", "ls"]:
            jobs.append((f"13_{method}_{profile}_seed1",
                         ["13_inverse_alpha_field.py", "--method", method, "--profile", profile, "--seeds", "1"],
                         f"{out}/13_alpha_field/{method}_{profile}_g32x50_snr10_seed1.npz"))
    # longest jobs first
    order = {"13": 0, "02": 1, "05": 2, "04": 3}
    return sorted(jobs, key=lambda j: (order[j[0][:2]], "wd1" not in j[0]))


def jobs_exp2(out):
    jobs = []
    for name, opts in EXP2_CONFIGS.items():
        for s in SEEDS:
            jobs.append((f"05_{name}_seed{s}", ["05_fig8_9_inverse_noise.py", "--seed", str(s), *opts.split(),
                                                "--tag", name, "--snrs", "10", "5"],
                         f"{out}/05_inverse_noise_{name}_seed{s}.npz"))
    return jobs


EXP3_PAIRS = ["0.6,1.3", "0.8,1.6", "0.9,1.9", "0.7,1.8"]


def jobs_exp3(out):
    d = f"{out}/14_dense_reference"
    jobs = [("14_data", ["14_inverse_dense_reference.py", "--data-only"], f"{d}/data_a0.7_b1.8.npz")]
    for d_mode, snrs in [("Dknown", ["inf", "50", "20", "10"]), ("Dfit", ["inf", "20"])]:
        flag = ["--unknown-d"] if d_mode == "Dfit" else []
        for pair in EXP3_PAIRS:
            a, b = (float(z) for z in pair.split(","))
            for snr in snrs:
                for s in SEEDS:
                    jobs.append((f"14_fpinn_{d_mode}_a{a:g}_b{b:g}_snr{snr}_seed{s}",
                                 ["14_inverse_dense_reference.py", "--method", "fpinn", "--pairs", pair, "--snrs", snr,
                                  "--seed", str(s), *flag],
                                 f"{d}/fpinn_{d_mode}_a{a:g}_b{b:g}_snr{snr}_seed{s}.json"))
        jobs.append((f"14_ls_{d_mode}", ["14_inverse_dense_reference.py", "--method", "ls", "--snrs", *snrs, *flag],
                     f"{d}/ls_{d_mode}_a0.7_b1.8_snr{snrs[-1]}_seed5.json"))
    return jobs[:1] + sorted(jobs[1:], key=lambda j: "Dfit" not in j[0])  # Dfit (slower) first


def jobs_exp4(out):
    return [(f"15_seed{s}", ["15_ablation_no_physics.py", "--seed", str(s)], f"{out}/15_ablation/seed{s}.json")
            for s in SEEDS]


def run(job, out):
    name, cmd, target = job
    if os.path.exists(target):
        return name, "skipped (output exists)", 0.0
    env = {**os.environ, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "FPINN_RESULTS_DIR": out}
    t0 = time.time()
    with open(f"{out}/logs/{name}.log", "w") as log:
        code = subprocess.run([sys.executable, *cmd, *COMMON, "--results-dir", out],
                              stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    status = "ok" if code == 0 and os.path.exists(target) else f"FAILED (exit {code})"
    return name, status, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["exp1", "exp2", "exp3", "exp4"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--results-dir", default="results/cpu64")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = args.results_dir
    os.makedirs(f"{out}/logs", exist_ok=True)
    jobs = {"exp1": jobs_exp1, "exp2": jobs_exp2, "exp3": jobs_exp3, "exp4": jobs_exp4}[args.experiment](out)
    if args.dry_run:
        for name, cmd, target in jobs:
            print(f"{name:28s} {' '.join(cmd)} -> {target}")
        return
    t0 = time.time()
    # jobs that build shared data run first, alone, so the parallel runs do not build (and write) it at once
    for job in [j for j in jobs if j[0].endswith("_data")]:
        name, status, secs = run(job, out)
        print(f"[setup] {name:28s} {status} in {secs:.0f} s", flush=True)
    jobs = [j for j in jobs if not j[0].endswith("_data")]
    with ThreadPoolExecutor(args.jobs) as ex:
        for i, (name, status, secs) in enumerate(ex.map(lambda j: run(j, out), jobs), 1):
            print(f"[{i}/{len(jobs)}] {name:28s} {status} in {secs:.0f} s (elapsed {time.time() - t0:.0f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
