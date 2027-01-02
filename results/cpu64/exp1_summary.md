# Experiment 1: recomputation of the fPINN results of the paper on Mac M2, CPU, float64

Environment: Apple M2, macOS 14.6.1, Python 3.12.13, torch 2.8.0, numpy 2.0.2; device cpu, dtype float64, 1 torch thread per run (OMP_NUM_THREADS=1), several runs in parallel.

## Table 2: forward problem, fPINN (script 02), seeds 1–5, Mac M2, CPU, float64

### fPINN vs FDM 64 × 100 (5 seeds)

| Metric | u, CPU float64 | v, CPU float64 | u, MPS float32 (seed 42) | v, MPS float32 (seed 42) |
|---|---|---|---|---|
| RelL2 | 9.137e-03 ± 8.090e-04 | 2.451e-02 ± 1.170e-03 | 1.048e-02 | 2.746e-02 |
| MSE | 2.253e-06 ± 3.918e-07 | 1.897e-06 ± 1.807e-07 | 2.945e-06 | 2.376e-06 |
| MAE | 1.148e-03 ± 1.299e-04 | 9.805e-04 ± 5.419e-05 | 1.286e-03 | 1.059e-03 |
| MaxAbs | 4.914e-03 ± 3.520e-04 | 5.020e-03 ± 4.778e-04 | 5.939e-03 | 5.164e-03 |

### fPINN vs dense reference (5 seeds)

| Metric | u, CPU float64 | v, CPU float64 | u, MPS float32 (seed 42) | v, MPS float32 (seed 42) |
|---|---|---|---|---|
| RelL2 | 1.899e-02 ± 3.592e-04 | 3.543e-02 ± 1.008e-03 | 1.916e-02 | 3.765e-02 |
| MSE | 9.410e-06 ± 3.581e-07 | 4.001e-06 ± 2.261e-07 | 9.585e-06 | 4.515e-06 |
| MAE | 2.133e-03 ± 7.613e-05 | 1.437e-03 ± 5.211e-05 | 2.168e-03 | 1.445e-03 |
| MaxAbs | 2.376e-02 ± 1.144e-03 | 7.544e-03 ± 6.753e-04 | 2.254e-02 | 9.237e-03 |

### FDM 64 × 100 vs dense reference (5 seeds)

| Metric | u, CPU float64 | v, CPU float64 | u, MPS float32 (seed 42) | v, MPS float32 (seed 42) |
|---|---|---|---|---|
| RelL2 | 1.736e-02 ± 0.000e+00 | 2.244e-02 ± 0.000e+00 | 1.736e-02 | 2.244e-02 |
| MSE | 7.864e-06 ± 0.000e+00 | 1.605e-06 ± 2.368e-22 | 7.864e-06 | 1.605e-06 |
| MAE | 1.623e-03 ± 0.000e+00 | 8.126e-04 ± 0.000e+00 | 1.623e-03 | 8.126e-04 |
| MaxAbs | 2.137e-02 ± 0.000e+00 | 5.547e-03 ± 0.000e+00 | 2.137e-02 | 5.547e-03 |

Time per run (15000 Adam iterations, 64 × 100): 433 s (median).

## Table 3: inverse problem, clean data (script 04), seeds 1–5, Mac M2, CPU, float64

| Training | α, CPU float64 | β, CPU float64 | α, MPS float32 | β, MPS float32 | Δα (means) | Δβ (means) | time/run, s |
|---|---|---|---|---|---|---|---|
| single-stage (5 seeds) | 0.7985 ± 0.0009 | 1.5942 ± 0.0021 | 0.7982 ± 0.0005 | 1.5939 ± 0.0018 | +0.0003 | +0.0002 | 50 |
| multi-stage (5 seeds) | 0.7989 ± 0.0006 | 1.5943 ± 0.0013 | 0.7984 ± 0.0008 | 1.5932 ± 0.0022 | +0.0005 | +0.0011 | 47 |

MPS float32: seeds 42, 1–4 (results/table_inverse.csv of the paper's runs). True α = 0.8, β = 1.6.

## Table 4: inverse problem with noise (script 05), seeds 1–5, Mac M2, CPU, float64

### paper setting (w_data 100, w_PDE 1, Adam) (5 seeds)

| Case | α | β | rel. L2 u | rel. L2 v | L_data/σ² | time/SNR, s | α, MPS float32 | β, MPS float32 |
|---|---|---|---|---|---|---|---|---|
| SNR 50 | 0.7998 ± 0.0111 | 1.5827 ± 0.0189 | 0.0257 ± 0.0034 | 0.0770 ± 0.0041 | 0.910 ± 0.033 | 52 | 0.7945 ± 0.0119 | 1.5835 ± 0.0152 |
| SNR 20 | 0.7767 ± 0.0166 | 1.5007 ± 0.0649 | 0.0711 ± 0.0105 | 0.2020 ± 0.0215 | 0.877 ± 0.029 | 53 | 0.7773 ± 0.0215 | 1.5212 ± 0.0563 |
| SNR 10 | 0.1022 ± 0.1327 | 1.0008 ± 0.0004 | 0.2730 ± 0.0303 | 0.8462 ± 0.1145 | 0.589 ± 0.115 | 53 | 0.0078 ± 0.0076 | 1.0005 ± 0.0002 |
| SNR 5 | 0.0004 ± 0.0002 | 1.0006 ± 0.0002 | 0.7133 ± 0.0241 | 2.4013 ± 0.1828 | 0.236 ± 0.036 | 53 | 0.0007 ± 0.0003 | 1.0007 ± 0.0002 |
| clean | 0.7985 ± 0.0012 | 1.5930 ± 0.0035 | 0.0087 ± 0.0030 | 0.0280 ± 0.0061 | – | 51 | 0.7977 ± 0.0012 | 1.5911 ± 0.0040 |

MPS float32 columns: seeds 1, 2, 3, 4, 42.

### w_data 1 + L-BFGS 5000 (PR #5) (5 seeds)

| Case | α | β | rel. L2 u | rel. L2 v | L_data/σ² | time/SNR, s | α, MPS float32 | β, MPS float32 |
|---|---|---|---|---|---|---|---|---|
| SNR 50 | 0.7993 ± 0.0075 | 1.5962 ± 0.0149 | 0.0184 ± 0.0032 | 0.0594 ± 0.0081 | 0.960 ± 0.033 | 77 | 0.8001 ± 0.0073 | 1.5964 ± 0.0172 |
| SNR 20 | 0.8047 ± 0.0225 | 1.6007 ± 0.0332 | 0.0521 ± 0.0140 | 0.1389 ± 0.0191 | 0.952 ± 0.036 | 76 | 0.8048 ± 0.0231 | 1.6039 ± 0.0384 |
| SNR 10 | 0.8011 ± 0.0562 | 1.6301 ± 0.1144 | 0.1239 ± 0.0038 | 0.3442 ± 0.0768 | 0.930 ± 0.053 | 76 | 0.8029 ± 0.0565 | 1.6298 ± 0.1252 |
| SNR 5 | 0.7518 ± 0.1064 | 1.5295 ± 0.1179 | 0.2918 ± 0.0370 | 0.9095 ± 0.1510 | 0.935 ± 0.074 | 76 | 0.7546 ± 0.0978 | 1.5012 ± 0.1352 |
| clean | 0.7988 ± 0.0010 | 1.5986 ± 0.0016 | 0.0067 ± 0.0023 | 0.0239 ± 0.0087 | – | 75 | 0.7986 ± 0.0008 | 1.5978 ± 0.0020 |

MPS float32 columns: seeds 1, 2, 3, 4, 5. Noisy data identical to the old runs for seeds 1, 2, 3, 4, 5: True.

### Differences from the old MPS float32 runs, same seeds and same noisy data

Δ = CPU float64 − MPS float32 for the same seed (the noise for a seed is the same in both). Mean and max |Δ| over the common seeds.

| Setting | Case | common seeds | mean Δα | max abs Δα | mean Δβ | max abs Δβ |
|---|---|---|---|---|---|---|
| paper | SNR 50 | 1, 2, 3, 4 | -0.0016 | 0.0043 | -0.0001 | 0.0056 |
| paper | SNR 20 | 1, 2, 3, 4 | +0.0003 | 0.0116 | -0.0164 | 0.0444 |
| paper | SNR 10 | 1, 2, 3, 4 | +0.0413 | 0.1444 | +0.0002 | 0.0006 |
| paper | SNR 5 | 1, 2, 3, 4 | -0.0001 | 0.0006 | -0.0001 | 0.0005 |
| paper | clean | 1, 2, 3, 4 | +0.0010 | 0.0028 | +0.0025 | 0.0108 |
| wd1_lbfgs | SNR 50 | 1, 2, 3, 4, 5 | -0.0007 | 0.0027 | -0.0002 | 0.0101 |
| wd1_lbfgs | SNR 20 | 1, 2, 3, 4, 5 | -0.0002 | 0.0033 | -0.0031 | 0.0183 |
| wd1_lbfgs | SNR 10 | 1, 2, 3, 4, 5 | -0.0018 | 0.0047 | +0.0003 | 0.0207 |
| wd1_lbfgs | SNR 5 | 1, 2, 3, 4, 5 | -0.0028 | 0.0196 | +0.0282 | 0.0537 |
| wd1_lbfgs | clean | 1, 2, 3, 4, 5 | +0.0002 | 0.0008 | +0.0008 | 0.0067 |

## Control: script 13 (α(x) field), seed 1, Mac CPU float64 vs the cloud runs of PR #6 (CPU float64, seeds 1–5)

| Profile | Method | SNR | RMSE α, Mac seed 1 | RMSE α, cloud mean ± SD | (Mac − cloud mean)/SD | β, Mac | time, s |
|---|---|---|---|---|---|---|---|
| step | fpinn | inf | 0.020 | 0.029 ± 0.011 | -0.78 | 1.5959 | 245 |
| step | fpinn | 50 | 0.018 | 0.028 ± 0.009 | -1.13 | 1.6017 | 273 |
| step | ls_tikh | 50 | 0.009 | 0.013 ± 0.003 | -1.44 | 1.6021 | 8 |
| step | fpinn | 20 | 0.015 | 0.023 ± 0.007 | -1.16 | 1.6161 | 260 |
| step | ls_tikh | 20 | 0.025 | 0.046 ± 0.044 | -0.48 | 1.6105 | 6 |
| step | fpinn | 10 | 0.023 | 0.037 ± 0.013 | -1.08 | 1.5630 | 269 |
| step | ls_tikh | 10 | 0.037 | 0.035 ± 0.016 | +0.13 | 1.5742 | 12 |
| bump | fpinn | inf | 0.042 | 0.053 ± 0.015 | -0.72 | 1.5965 | 280 |
| bump | fpinn | 50 | 0.071 | 0.063 ± 0.021 | +0.37 | 1.5874 | 299 |
| bump | ls_tikh | 50 | 0.018 | 0.020 ± 0.004 | -0.57 | 1.6024 | 6 |
| bump | fpinn | 20 | 0.057 | 0.061 ± 0.016 | -0.25 | 1.6240 | 274 |
| bump | ls_tikh | 20 | 0.042 | 0.045 ± 0.017 | -0.17 | 1.6165 | 7 |
| bump | fpinn | 10 | 0.071 | 0.074 ± 0.014 | -0.24 | 1.5691 | 272 |
| bump | ls_tikh | 10 | 0.064 | 0.054 ± 0.012 | +0.80 | 1.5691 | 12 |

Cloud values: README of PR #6 (per-seed values of the cloud runs are not in the repository).

