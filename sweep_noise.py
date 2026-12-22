"""Runs script 05 with several training settings and prints alpha, beta per SNR.

Usage:
    python sweep_noise.py --jobs 3 --seeds 42 --snrs 10 5 --config w_pde10="--w-pde 10" l2="--l2 1e-4"
Each setting writes results/05_inverse_noise_<name>_seed{N}.npz and a log in results/logs/.
Settings that already have their result file are not run again.
"""
import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.utils import RESULTS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=3)
ap.add_argument("--seeds", nargs="+", type=int, default=[42])
ap.add_argument("--snrs", nargs="+", default=["10", "5"])
ap.add_argument("--config", nargs="+", required=True, help='name="options for script 05"')
ap.add_argument("--device", default="cpu", help="passed on to script 05 (default: cpu)")
ap.add_argument("--dtype", default=None, help="passed on to script 05 (default: float64 on the CPU)")
ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0: torch default)")
ap.add_argument("--results-dir", default=None, help="output directory (default: results)")
args = ap.parse_args()
os.environ["FPINN_RESULTS_DIR"] = RESULTS_DIR  # the runs of script 05 write here as well

configs = dict(c.split("=", 1) for c in args.config)
os.makedirs(f"{RESULTS_DIR}/logs", exist_ok=True)


def run(name, opts, seed):
    out = f"{RESULTS_DIR}/05_inverse_noise_{name}_seed{seed}.npz"
    if not os.path.exists(out):
        cmd = [sys.executable, "05_fig8_9_inverse_noise.py", *shlex.split(opts), "--tag", name,
               "--seed", str(seed), "--snrs", *args.snrs, "--device", args.device]
        if args.dtype:
            cmd += ["--dtype", args.dtype]
        env = {**os.environ, "MPLBACKEND": "Agg"}
        if args.threads:
            env.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
        with open(f"{RESULTS_DIR}/logs/05_{name}_seed{seed}.log", "w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return name, seed, out


jobs = [(n, o, s) for n, o in configs.items() for s in args.seeds]
with ThreadPoolExecutor(args.jobs) as ex:
    for name, seed, out in ex.map(lambda j: run(*j), jobs):
        if not os.path.exists(out):
            print(f"{name:20s} seed {seed}: FAILED (see log)")
            continue
        d = np.load(out)
        cells = "  ".join(f"SNR {s:g}: a={a:.3f} b={b:.3f}" for s, a, b in zip(d["snrs"], d["alpha_final"], d["beta_final"]))
        print(f"{name:20s} seed {seed}: {cells}", flush=True)
