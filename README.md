# fPINN for the fractional Bloch–Torrey equation

Code for the paper on solving the 1D fractional Bloch–Torrey equation (FBTE) with a fractional
physics-informed neural network (fPINN): the forward problem, the inverse problem of recovering the
fractional orders α and β, and the computational cost experiments.

## Setup

The pinned versions in `requirements.txt` need Python 3.9–3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch is installed from PyPI. For a CUDA build, install `torch` from the PyTorch index first
(see https://pytorch.org/get-started/locally/) and then the rest of the requirements.

## Running the experiments

To run all experiments of the paper and collect the tables:

```bash
python run_all.py                  # seeds 42 1 2 3 4 for the inverse problem
python run_all.py --only 04 05     # selected scripts
python run_all.py --tables-only    # rebuild the tables from existing results
```

Logs go to `results/logs/`, Tables 1–2 and the mean ± std of the recovered α and β to
`results/tables.md` and `results/table_inverse.csv`. See `python run_all.py --help` for all options.

Every script is run from the repository root and writes its figures and tables into `results/`
(created on the first run).

| Script | Paper | What it does |
|---|---|---|
| `01_fig3_manufactured.py` | Table 1, Fig. 7 | Forward problem against a manufactured solution |
| `02_fig4_forward_vs_fdm.py` | Table 2, Fig. 8 | Forward problem against the implicit FDM solution |
| `03_fig5_grid_density.py` | Fig. 9 | fPINN error when the collocation grid is coarsened by k |
| `04_fig6_7_inverse.py` | Figs. 10–11 | Recovery of α and β, single-stage and multi-stage training |
| `05_fig8_9_inverse_noise.py` | Figs. 12–13 | Noisy data example and recovery of α and β from noisy data, SNR = 50, 20, 10, 5 |
| `06_complexity_grid.py` | Figs. 3–4 | Training time (CPU and GPU) and GPU memory vs grid size |
| `07_complexity_architecture.py` | Fig. 5 | Training time and memory vs network size |
| `08_complexity_optimizer.py` | – | Adam vs Adam + L-BFGS |
| `09_complexity_hardware.py` | – | CPU vs GPU training and inference time |
| `10_complexity_fdm_compare.py` | Fig. 6 | FDM vs fPINN computation time |
| `11_inverse_fdm_baseline.py` | – | Baseline for the inverse problem: FDM + nonlinear least squares, on the data of script 05 (`--fpinn TAG` for a non-default setting) and over 50 noise realisations per SNR (`--realisations N`) |
| `12_fdm_convergence.py` | – | Convergence of the FDM baseline in t and x, error of the 64 × 100 FDM solution against the dense reference, check against the exact solution for G = 0 |
| `sweep_noise.py` | – | Runs script 05 with several training settings and seeds in parallel |
| `13_inverse_alpha_field.py` | – | Inverse problem with a spatially varying order α(x): fPINN vs FDM + least squares (see below) |
| `16_memory_on_transport.py` | – | PGSE signal of four forms of the fractional Bloch–Torrey equation against a Monte Carlo CTRW: which terms carry the memory (`src/pgse.py`; NumPy, CPU float64) |
| `17_tracer_identifiability.py` | – | Synthetic test for a CSF tracer in the brain (1D fractional diffusion from the surface, `src/tracer.py`): recovery of α, β, D from four images, and effects that imitate β < 2 (NumPy, CPU float64) |
| `18_tracer_fpinn.py` | – | fPINN (`src/tracer_fpinn.py`) against least squares on the same synthetic tracer data: α, β, D from four images with noise, with a parametric and with a free CSF curve (PyTorch, CPU float64) |
| `19_gonzo_profiles.py` | – | Real data for the same model: mean concentration by depth under the brain surface in the Gonzo data set (doi 10.5281/zenodo.14266867, CC BY 4.0) and the noise of these profiles; downloads the needed files only (`src/gonzo.py`; `--data-dir` is required) |
| `20_gonzo_orders.py` | – | Fits of normal and fractional diffusion to the profiles of script 19, with the folds of the cortex and the measured noise: does the tracer need β < 2? (NumPy, CPU float64) |
| `21_heart_identifiability.py` | – | Another place for β < 2 in space: the excitation wave of the heart (space-fractional monodomain equation, `src/cardiac.py`). Which recordings show β, with a known and with a free membrane current, and which classical effects imitate β < 2 (NumPy, CPU float64, synthetic data) |
| `22_finite_pulses_cdmd.py` | – | Protocol of the CDMD data set (16 combinations of G and Δ, δ = 8 ms): error of four closed formulas S = E_α(−λT^α) for finite pulses against the exact signal of a homogeneous voxel, and the bias of α, β, D (`src/cdmd.py`; NumPy, CPU float64) |
| `23_identifiability_cdmd.py` | – | Can α, β and D be recovered from these 16 numbers? Cramér–Rao bound, simulated voxels with Rician noise, simpler models, α that changes with Δ, and normal anisotropic diffusion that imitates α, β (NumPy, CPU float64) |
| `24_sub005_noise_floor.py` | – | Real data, one slice of CDMD sub_005: the fit with Δ − δ/3 against the exact signal with the noise floor, on magnitude and on real-valued images of the same scan (`src/cdmd_data.py`; `--data-dir` is required; NumPy, CPU float64) |
| `25_layered_voxel.py` | – | Voxel of two alternating layers with different D (`src/layers.py`, β = 2): check against a random walk, when the equation in (x, t) is needed at all, and which α, β a homogeneous fractional model finds there although the diffusion is normal (NumPy, CPU float64) |
| `26_signal_fpinn.py` | – | fPINN (`src/signal_fpinn.py`) that gets only the 16 echo signals of the CDMD protocol with Rician noise, against least squares: homogeneous voxel (D, α, β) and two layers (D1, D2, period, α). Training with one loss for data and equation, and training on the equation alone with Gauss–Newton steps for the parameters (PyTorch, CPU float64) |
| `27_regions_fpinn.py` | – | Real data: the fPINN of script 26 on the mean signals of six brain regions of CDMD subjects, against least squares on the same numbers, real-valued images and normal diffusion across fibres as controls (`src/cdmd_data.py`; `--data-dir` is required; PyTorch, CPU float64) |

Command line options:

* `--cpu` (or `FORCE_CPU=1`) runs on the CPU even when a GPU is available.
* `--seed N` (scripts 04 and 05) sets the random seed, default 42. The parameter histories are saved
  to `results/04_inverse_{single,multi}_seed{N}.npz` and `results/05_inverse_noise_seed{N}.npz`,
  so results over several seeds can be aggregated, e.g.
  `for s in 1 2 3 4 5; do python 05_fig8_9_inverse_noise.py --seed $s; done`.

On Apple Silicon (MPS) the scripts run in float32, elsewhere in float64.

### Noise robustness of the inverse problem (script 05 options)

With no options script 05 runs the paper's setting. The options below change the training to study
why the fPINN fails at SNR 10 and 5 (`python 05_fig8_9_inverse_noise.py --help` lists them all):
`--w-data`, `--w-pde`, `--w-pde-start` (PDE weight ramp), `--stage1`, `--stage2`, `--lbfgs N`
(L-BFGS after stage 2), `--width`, `--depth`, `--l2`, `--ic-bc` (loss on the known IC/BC),
`--val-frac` (early stopping on held-out points) and `--snrs`. A non-default setting writes to
`results/05_inverse_noise_<tag>_seed{N}.npz` (`--tag`, or a tag built from the options), so the
paper's files are not overwritten. The noise is the same as in the paper's runs for the same seed.

`sweep_noise.py` runs several settings in parallel, and `11_inverse_fdm_baseline.py --fpinn <tag>`
fits FDM + least squares to the same data and writes the comparison to `results/11_same_data_<tag>.md`:

```bash
python sweep_noise.py --jobs 3 --seeds 1 2 3 4 5 --snrs 50 20 10 5 inf --config wd1_lbfgs="--w-data 1 --lbfgs 5000"
python 11_inverse_fdm_baseline.py --fpinn wd1_lbfgs
```

Why the paper's setting fails at low SNR: when the network reproduces the noise, the PDE residual
evaluated on it is smallest for the lowest orders (alpha -> 0, beta -> 1, the bounds of the sigmoid),
because they amplify the noise least. With data weight 100 and PDE weight 1 the network does fit the
noise. With equal weights (`--w-data 1`) the PDE keeps the fit smooth, but Adam then converges slowly
(beta about 1.49 on clean data after 15000 iterations), which an L-BFGS stage fixes (`--lbfgs 5000`;
it runs on the CPU in float64, because in float32 the line search stalls).

Recovered alpha, beta (mean ± std over seeds 1–5, on the 16 × 25 grid, true alpha = 0.8, beta = 1.6);
FDM-LS is fitted to the same noisy data as the fPINN:

| Case | fPINN, paper setting¹ | fPINN `--w-data 1 --lbfgs 5000` | FDM + least squares |
|---|---|---|---|
| clean data | 0.798 ± 0.001, 1.591 ± 0.004 | 0.799 ± 0.001, 1.598 ± 0.002 | 0.800, 1.600 |
| SNR 50 | 0.795 ± 0.012, 1.584 ± 0.015 | 0.800 ± 0.007, 1.596 ± 0.017 | 0.802 ± 0.006, 1.594 ± 0.012 |
| SNR 20 | 0.777 ± 0.022, 1.521 ± 0.056 | 0.805 ± 0.023, 1.604 ± 0.038 | 0.810 ± 0.015, 1.611 ± 0.021 |
| SNR 10 | 0.008 ± 0.008, 1.001 ± 0.000 | 0.803 ± 0.056, 1.630 ± 0.125 | 0.808 ± 0.046, 1.642 ± 0.102 |
| SNR 5 | 0.001 ± 0.000, 1.001 ± 0.000 | 0.755 ± 0.098, 1.501 ± 0.135 | 0.792 ± 0.071, 1.587 ± 0.096 |

¹ seeds 42, 1–4 (`results/table_inverse.csv`); the noise for a seed is the same in all settings.

### Spatially varying order α(x) (script 13)

For two unknown numbers (α, β), FDM + least squares (script 11) is more accurate and faster than the fPINN.
Script 13 checks whether this changes when α is a field α(x) and β an unknown number, on a 32 × 50 grid
(30 unknown values of α for least squares), with the same noisy data for every method:

```bash
python 13_inverse_alpha_field.py --method ls    --profile step --seeds 1 2 3 4 5   # ~5 min on one core
python 13_inverse_alpha_field.py --method fpinn --profile step --seeds 1 2 3 4 5   # ~4 min per run and SNR
python 13_inverse_alpha_field.py --report       --profile step                     # table + figure
```

`--profile step` is two tissues, α = 0.6 → 0.9 with a smooth interface at x = 0.2 (one tanh neuron, so it
suits the α network); `--profile bump` is a lesion, α = 0.85 with a Gaussian dip to 0.6 at x = 0.1.
The fPINN does not use the initial or boundary conditions. FDM + least squares has variants with α per node
(no regularisation; first-difference smoothing with λ chosen by GCV; the same with the initial condition
taken from the noisy first frame or fitted as extra unknowns), the λ with the smallest α error (oracle) and
the true 4-parameter family of α(x).

RMSE of α(x) on |x| ≤ 0.5, mean ± std over seeds 1–5 (fPINN: Adam 5000 + 5000 iterations, then L-BFGS):

| Profile | SNR | fPINN | LS per node | LS + smoothing (GCV) | same, IC fitted | LS oracle λ | LS true family |
|---|---|---|---|---|---|---|---|
| step | clean | 0.029 ± 0.011 | 0.000 | – | – | – | 0.000 |
| step | 50 | 0.028 ± 0.009 | 0.073 ± 0.023 | **0.013 ± 0.003** | 0.016 ± 0.004 | 0.012 | 0.009 |
| step | 20 | **0.023 ± 0.007** | 0.175 ± 0.048 | 0.046 ± 0.044 | 0.047 ± 0.048 | 0.022 | 0.017 |
| step | 10 | 0.037 ± 0.013 | 0.178 ± 0.029 | **0.035 ± 0.016** | 0.061 ± 0.040 | 0.032 | 0.051 |
| bump | clean | 0.053 ± 0.015 | 0.000 | – | – | – | 0.000 |
| bump | 50 | 0.063 ± 0.021 | 0.072 ± 0.014 | **0.020 ± 0.004** | 0.026 ± 0.009 | 0.015 | 0.012 |
| bump | 20 | 0.061 ± 0.016 | 0.156 ± 0.027 | **0.045 ± 0.017** | 0.053 ± 0.035 | 0.036 | 0.027 |
| bump | 10 | 0.074 ± 0.014 | 0.176 ± 0.030 | **0.054 ± 0.012** | 0.068 ± 0.036 | 0.045 | 0.075 |

β is recovered to about ±0.01–0.02 by all methods. One fPINN run takes about 4 min on one CPU thread,
a least-squares fit 1–5 s and the whole λ path with GCV 10–40 s.

What this shows: without regularisation, least squares with α per node fails under noise, and the fPINN does
not. With a smoothness penalty and λ from GCV, least squares is as accurate as the fPINN or more accurate,
and the fPINN is clearly ahead only for the step at SNR 20, where GCV picked a too small λ for 2 of 5 seeds.
The fPINN has an error floor of 0.03–0.05 even on clean data, because the optimisation does not converge
to the exact discrete solution. In this 1D setting the fPINN therefore has no accuracy advantage.
Its remaining advantages are structural: no λ to choose, no initial condition needed, and a training cost
that does not depend on the number of unknown values of α (least squares with a finite-difference Jacobian
needs one FDM solve per unknown per iteration, which matters for α per voxel in 2D/3D unless an adjoint
gradient is used). These were not tested here.

## Conventions

* The equation is eq. (2) of the paper, split into real and imaginary parts (C = γG, R = 1/T₂):

  ```
  D_t^α u =  C x v − R u + D ∂^β u/∂|x|^β
  D_t^α v = −C x u − R v + D ∂^β v/∂|x|^β
  ```

  The residual of this system is implemented once, in `src/physics.py::fbte_residual`, and used by
  the PINN models, the manufactured-solution test and the inverse problem. The FDM solver
  (`src/fdm_solver.py`) discretizes the same system.
* `get_riesz_matrix_np` and `torch_riesz_matrix` return the matrix of the Riesz derivative itself,
  eq. (13), which is negative definite: for β = 2 it is the usual `[1, −2, 1]/h²` Laplacian.
* The PDE residual is not enforced at t = 0 and at the Dirichlet nodes x = ±1, where the solution is
  fixed by the initial and boundary conditions (`src/physics.py::interior_mask`).
* The inverse problem (scripts 04, 05) uses the 16 × 25 grid described in the paper
  (`INVERSE_GRID` in `src/physics.py`); the forward problem uses 64 × 100.
* The FDM solution on 64 × 100 is not converged: its own relative L2 error is ≈1.7 % (u) and ≈2.2 % (v),
  almost all of it from the time step. Script 02 therefore also compares the fPINN and the 64 × 100 FDM
  solution with a reference from the same scheme on a nested grid 8× finer in x and 32× finer in t
  (`src/reference.py`, cached in `results/reference_*.npz`; tables `metrics_02_forward_vs_reference.csv`
  and `metrics_02_fdm_vs_reference.csv`). The reference's own error is ≈30× smaller (script 12).
* Noise is added as in eq. (28): SNR = max|M| / σ, with the same σ for the real and imaginary parts.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The tests check the L1 and Riesz matrices against known derivatives, the agreement of the NumPy and
PyTorch operators, and that the FDM solution has zero PINN residual at the interior nodes.
