import os
import sys
import numpy as np
import torch

def _option(name, env, default):
    """Value of a command-line option `name VALUE`, else of the environment variable `env`, else `default`."""
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return os.environ.get(env) or default


# Output directory of all scripts: --results-dir DIR or FPINN_RESULTS_DIR (default: results)
RESULTS_DIR = _option("--results-dir", "FPINN_RESULTS_DIR", "results")

def ensure_results_dir():
    """Creates the results directory (it is git-ignored, so a fresh clone does not have it)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR

def add_complex_gaussian_noise(u, v, snr):
    """Adds zero-mean Gaussian noise to both components with SNR as defined in eq. (28).

    SNR = max(sqrt(u^2 + v^2)) / sigma, with the same sigma for the real and imaginary parts.
    """
    sigma = np.max(np.sqrt(u ** 2 + v ** 2)) / snr
    u_noisy = u + np.random.normal(0, sigma, u.shape)
    v_noisy = v + np.random.normal(0, sigma, v.shape)
    return u_noisy, v_noisy

def parse_seed(default=42):
    """Reads --seed N from the command line, so experiments can be repeated over several seeds."""
    if "--seed" in sys.argv:
        return int(sys.argv[sys.argv.index("--seed") + 1])
    return default

def select_device():
    """Selects the compute device: --device cpu|mps|cuda|auto (or FPINN_DEVICE), default cpu.

    "auto" picks CUDA, then MPS, then the CPU. --cpu (or FORCE_CPU=1) always selects the CPU.
    """
    name = _option("--device", "FPINN_DEVICE", "cpu")
    if "--cpu" in sys.argv or os.environ.get("FORCE_CPU", "").lower() in ("1", "true", "yes"):
        name = "cpu"
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cpu" and hasattr(torch, "set_default_device"):
        torch.set_default_device("cpu")
    return torch.device(name)

def configure_precision(device):
    """Sets the precision of PyTorch and DeepXDE: --dtype float64|float32 (or FPINN_DTYPE), default float64.

    MPS does not support float64, so on MPS the default is float32 and float64 is refused.
    """
    import deepxde as dde
    name = _option("--dtype", "FPINN_DTYPE", "float32" if device.type == "mps" else "float64")
    if name not in ("float32", "float64"):
        raise SystemExit(f"--dtype must be float32 or float64, not {name}")
    if device.type == "mps" and name == "float64":
        raise SystemExit("MPS does not support float64: use --device cpu or --dtype float32")
    dde.config.set_default_float(name)
    torch.set_default_dtype(getattr(torch, name))
    print(f"Device {device}, precision {name}, torch threads {torch.get_num_threads()}.")

def set_reproducible(seed=42):
    """Sets all random seeds for reproducibility (Python, NumPy, PyTorch, DeepXDE)."""
    import random
    import numpy as np
    import torch
    import deepxde as dde

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    dde.config.set_random_seed(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_metrics(u_true, u_pred):
    """
    Calculates standard evaluation metrics for PDE solvers and PINNs.

    Args:
        u_true: Ground truth / analytical solution array
        u_pred: Predicted solution array

    Returns:
        Dictionary containing RelL2, MSE, MAE, MaxAbs, and PSNR.
    """
    u_true = np.asarray(u_true)
    u_pred = np.asarray(u_pred)

    metrics = {}

    # 1. Relative L2 Error
    norm_true = np.linalg.norm(u_true)
    if norm_true > 1e-12:
        metrics["RelL2"] = np.linalg.norm(u_pred - u_true) / norm_true
    else:
        metrics["RelL2"] = np.nan # Undefined if true solution is mostly zero

    # 2. Mean Squared Error (MSE)
    mse = np.mean((u_pred - u_true)**2)
    metrics["MSE"] = mse

    # 3. Mean Absolute Error (MAE / L1)
    metrics["MAE"] = np.mean(np.abs(u_pred - u_true))

    # 4. Maximum Absolute Error (L_inf)
    metrics["MaxAbs"] = np.max(np.abs(u_pred - u_true))

    # 5. Peak Signal-to-Noise Ratio (PSNR)
    max_val = np.max(np.abs(u_true))
    if mse > 1e-12 and max_val > 1e-12:
        metrics["PSNR"] = 10 * np.log10((max_val**2) / mse)
    else:
        metrics["PSNR"] = float('inf') if max_val > 1e-12 else np.nan

    return metrics

def save_metrics_to_csv(u_metrics, v_metrics, filename):
    import csv
    import os
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
    with open(filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Component", "RelL2", "MSE", "MAE", "MaxAbs", "PSNR"])
        writer.writerow(["u (Real)", u_metrics.get("RelL2"), u_metrics.get("MSE"), u_metrics.get("MAE"), u_metrics.get("MaxAbs"), u_metrics.get("PSNR")])
        writer.writerow(["v (Imaginary)", v_metrics.get("RelL2"), v_metrics.get("MSE"), v_metrics.get("MAE"), v_metrics.get("MaxAbs"), v_metrics.get("PSNR")])


