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
| `13_inverse_alpha_field.py` | – | Inverse problem with a spatially varying order α(x): fPINN vs FDM + least squares (see below) |

Command line options:

* `--cpu` (or `FORCE_CPU=1`) runs on the CPU even when a GPU is available.
* `--seed N` (scripts 04 and 05) sets the random seed, default 42. The parameter histories are saved
  to `results/04_inverse_{single,multi}_seed{N}.npz` and `results/05_inverse_noise_seed{N}.npz`,
  so results over several seeds can be aggregated, e.g.
  `for s in 1 2 3 4 5; do python 05_fig8_9_inverse_noise.py --seed $s; done`.

On Apple Silicon (MPS) the scripts run in float32, elsewhere in float64.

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
* Noise is added as in eq. (28): SNR = max|M| / σ, with the same σ for the real and imaginary parts.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The tests check the L1 and Riesz matrices against known derivatives, the agreement of the NumPy and
PyTorch operators, and that the FDM solution has zero PINN residual at the interior nodes.
