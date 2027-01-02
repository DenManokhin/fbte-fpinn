# Fractional diffusion of a CSF tracer: what can be recovered from four images

Environment: macOS-14.6.1-arm64-arm-64bit (arm64), Python 3.12.13, numpy 2.0.2, CPU, float64; 3 processes, 1962 s. 100 noise realisations per case, seed 0.

Synthetic data: 19 depths and the surface at t = 4.5, 25, 49, 70 h; clearance r = 0.004 1/h; CSF curve with the peak 1 at 6.7 h. For each (alpha, beta) D is the value whose profiles are closest to normal diffusion with D = 0.6 mm^2/h. Fitted: the listed parameters, D, r and the three parameters of the CSF curve. Noise in percent of the CSF peak.

## 1. Solver: max error on the grid of the fits (dx = 0.5 mm, dt = 0.5 h), CSF peak = 1

| alpha, beta | D | max error |
|---|---|---|
| 1.0, 2.0 | 0.600 | 7.7e-04 |
| 1.0, 1.9 | 0.537 | 1.3e-03 |
| 1.0, 1.7 | 0.413 | 1.4e-03 |
| 0.9, 1.8 | 0.656 | 1.1e-03 |
| 0.8, 1.6 | 0.697 | 9.8e-04 |
| 0.8, 2.0 | 1.104 | 5.7e-04 |

## 2a. Cramer-Rao bound, noise 2 % (scales with the noise; beta = 2 is evaluated at 1.95)

| alpha, beta | condition | SD alpha | SD beta | SD ln D | corr(alpha, beta) | corr(alpha, ln D) | corr(beta, ln D) |
|---|---|---|---|---|---|---|---|
| 1.0, 2.0 | CSF curve and r fitted | 0.055 | 0.043 | 0.119 | +0.27 | -0.86 | +0.10 |
| 1.0, 2.0 | CSF curve known | 0.037 | 0.040 | 0.088 | +0.28 | -0.80 | +0.17 |
| 1.0, 2.0 | CSF curve and r known | 0.021 | 0.040 | 0.070 | +0.42 | -0.68 | +0.25 |
| 1.0, 1.9 | CSF curve and r fitted | 0.056 | 0.043 | 0.121 | +0.28 | -0.87 | +0.09 |
| 1.0, 1.9 | CSF curve known | 0.038 | 0.040 | 0.090 | +0.27 | -0.81 | +0.18 |
| 1.0, 1.9 | CSF curve and r known | 0.021 | 0.040 | 0.071 | +0.41 | -0.68 | +0.25 |
| 1.0, 1.7 | CSF curve and r fitted | 0.058 | 0.040 | 0.123 | +0.29 | -0.86 | +0.10 |
| 1.0, 1.7 | CSF curve known | 0.038 | 0.038 | 0.095 | +0.23 | -0.81 | +0.23 |
| 1.0, 1.7 | CSF curve and r known | 0.021 | 0.038 | 0.075 | +0.41 | -0.67 | +0.30 |
| 0.9, 1.8 | CSF curve and r fitted | 0.059 | 0.044 | 0.124 | +0.29 | -0.86 | +0.09 |
| 0.9, 1.8 | CSF curve known | 0.039 | 0.041 | 0.092 | +0.28 | -0.79 | +0.18 |
| 0.9, 1.8 | CSF curve and r known | 0.022 | 0.041 | 0.074 | +0.43 | -0.67 | +0.26 |
| 0.8, 1.6 | CSF curve and r fitted | 0.060 | 0.043 | 0.126 | +0.30 | -0.84 | +0.12 |
| 0.8, 1.6 | CSF curve known | 0.040 | 0.040 | 0.096 | +0.29 | -0.77 | +0.23 |
| 0.8, 1.6 | CSF curve and r known | 0.022 | 0.040 | 0.078 | +0.43 | -0.63 | +0.32 |
| 0.8, 2.0 | CSF curve and r fitted | 0.059 | 0.049 | 0.125 | +0.27 | -0.85 | +0.12 |
| 0.8, 2.0 | CSF curve known | 0.040 | 0.045 | 0.091 | +0.30 | -0.79 | +0.15 |
| 0.8, 2.0 | CSF curve and r known | 0.022 | 0.045 | 0.074 | +0.43 | -0.66 | +0.24 |

## 2b. Least squares, model `full` (alpha, beta, D, r), mean ± SD

| alpha, beta | noise | alpha fitted | beta fitted | D true | D fitted |
|---|---|---|---|---|---|
| 1.0, 2.0 | 1 % | 0.986 ± 0.018 | 1.990 ± 0.012 | 0.600 | 0.614 ± 0.027 |
| 1.0, 2.0 | 2 % | 0.972 ± 0.035 | 1.985 ± 0.021 | 0.600 | 0.630 ± 0.057 |
| 1.0, 2.0 | 5 % | 0.968 ± 0.048 | 1.945 ± 0.070 | 0.600 | 0.625 ± 0.124 |
| 1.0, 1.9 | 1 % | 0.988 ± 0.016 | 1.901 ± 0.023 | 0.537 | 0.553 ± 0.022 |
| 1.0, 1.9 | 2 % | 0.978 ± 0.027 | 1.899 ± 0.043 | 0.537 | 0.561 ± 0.046 |
| 1.0, 1.9 | 5 % | 0.972 ± 0.047 | 1.881 ± 0.098 | 0.537 | 0.577 ± 0.109 |
| 1.0, 1.7 | 1 % | 0.990 ± 0.016 | 1.699 ± 0.018 | 0.413 | 0.423 ± 0.018 |
| 1.0, 1.7 | 2 % | 0.983 ± 0.027 | 1.697 ± 0.043 | 0.413 | 0.431 ± 0.035 |
| 1.0, 1.7 | 5 % | 0.964 ± 0.053 | 1.701 ± 0.104 | 0.413 | 0.457 ± 0.097 |
| 0.9, 1.8 | 1 % | 0.897 ± 0.031 | 1.796 ± 0.023 | 0.656 | 0.660 ± 0.044 |
| 0.9, 1.8 | 2 % | 0.890 ± 0.052 | 1.804 ± 0.044 | 0.656 | 0.680 ± 0.079 |
| 0.9, 1.8 | 5 % | 0.913 ± 0.082 | 1.800 ± 0.098 | 0.656 | 0.652 ± 0.170 |
| 0.8, 1.6 | 1 % | 0.794 ± 0.031 | 1.598 ± 0.020 | 0.697 | 0.705 ± 0.044 |
| 0.8, 1.6 | 2 % | 0.820 ± 0.058 | 1.609 ± 0.043 | 0.697 | 0.677 ± 0.083 |
| 0.8, 1.6 | 5 % | 0.835 ± 0.102 | 1.611 ± 0.102 | 0.697 | 0.674 ± 0.182 |
| 0.8, 2.0 | 1 % | 0.792 ± 0.026 | 1.990 ± 0.013 | 1.104 | 1.117 ± 0.062 |
| 0.8, 2.0 | 2 % | 0.805 ± 0.061 | 1.978 ± 0.032 | 1.104 | 1.090 ± 0.138 |
| 0.8, 2.0 | 5 % | 0.822 ± 0.117 | 1.953 ± 0.066 | 1.104 | 1.063 ± 0.328 |

## 3. Model with the lowest BIC, percent of the realisations

`diffusion + r`: D, r; `space`: beta, D, r; `time`: alpha, D, r; `full`: alpha, beta, D, r. Delta BIC = BIC(diffusion + r) - lowest BIC of the fractional models, > 6 is strong evidence.

| alpha, beta | noise | diffusion + r | space | time | full | median Delta BIC |
|---|---|---|---|---|---|---|
| 1.0, 2.0 | 1 % | 98 | 1 | 1 | 0 | -4.0 |
| 1.0, 2.0 | 2 % | 96 | 0 | 4 | 0 | -4.1 |
| 1.0, 2.0 | 5 % | 97 | 3 | 0 | 0 | -4.1 |
| 1.0, 1.9 | 1 % | 1 | 98 | 0 | 1 | +17.1 |
| 1.0, 1.9 | 2 % | 42 | 58 | 0 | 0 | +1.2 |
| 1.0, 1.9 | 5 % | 82 | 18 | 0 | 0 | -3.2 |
| 1.0, 1.7 | 1 % | 0 | 98 | 0 | 2 | +217.4 |
| 1.0, 1.7 | 2 % | 0 | 98 | 0 | 2 | +50.9 |
| 1.0, 1.7 | 5 % | 26 | 74 | 0 | 0 | +4.1 |
| 0.9, 1.8 | 1 % | 0 | 14 | 0 | 86 | +74.8 |
| 0.9, 1.8 | 2 % | 0 | 59 | 0 | 41 | +13.0 |
| 0.9, 1.8 | 5 % | 66 | 31 | 1 | 2 | -1.7 |
| 0.8, 1.6 | 1 % | 0 | 0 | 0 | 100 | +311.0 |
| 0.8, 1.6 | 2 % | 0 | 31 | 0 | 69 | +70.4 |
| 0.8, 1.6 | 5 % | 10 | 84 | 0 | 6 | +6.5 |
| 0.8, 2.0 | 1 % | 0 | 0 | 99 | 1 | +35.1 |
| 0.8, 2.0 | 2 % | 22 | 0 | 75 | 3 | +4.6 |
| 0.8, 2.0 | 5 % | 84 | 1 | 15 | 0 | -2.8 |

## 4. Normal diffusion with effects outside the 1D model, fitted with the fractional model

The truth is alpha = 1, beta = 2 in every row. `misfit` is the RMS residual of the normal-diffusion fit without noise, percent of the CSF peak. The last two columns: noise 2 %, how often BIC prefers `full` to `diffusion + r` (a false detection).

| effect | misfit, % | alpha, no noise | beta, no noise | alpha, 2 % noise | beta, 2 % noise | false detections, % | median Delta BIC |
|---|---|---|---|---|---|---|---|
| none | 0.01 | 0.995 | 1.999 | 0.975 ± 0.031 | 1.982 ± 0.026 | 0 | -8.5 |
| cortex 3 mm, D = 0.5, white matter D = 0.7 | 0.75 | 1.000 | 1.878 | 0.981 ± 0.031 | 1.873 ± 0.041 | 54 | +0.9 |
| cortex 3 mm, D = 0.35, white matter D = 0.7 | 1.36 | 0.991 | 1.762 | 0.966 ± 0.045 | 1.747 ± 0.044 | 100 | +19.2 |
| ball of radius 60 mm | 0.12 | 1.000 | 1.995 | 0.992 ± 0.013 | 1.980 ± 0.023 | 0 | -8.5 |
| ball of radius 25 mm | 1.21 | 1.000 | 1.891 | 1.000 ± 0.000 | 1.879 ± 0.034 | 74 | +4.0 |
| gyri: sheets 6 to 40 mm thick | 1.27 | 0.992 | 1.999 | 0.990 ± 0.013 | 1.999 ± 0.001 | 0 | -8.8 |
| inflow 0.03 mm/h | 0.19 | 1.000 | 1.999 | 0.989 ± 0.016 | 1.989 ± 0.020 | 0 | -8.7 |
| inflow 0.1 mm/h | 0.89 | 1.000 | 1.999 | 1.000 ± 0.000 | 1.994 ± 0.016 | 1 | -8.6 |
| CSF curve outside the fitted family | 0.77 | 1.000 | 1.925 | 0.995 ± 0.013 | 1.913 ± 0.057 | 10 | -6.2 |

Fractional diffusion with a CSF layer of 3 mm, fitted with an infinite layer, no noise:

| alpha, beta | alpha fitted | beta fitted |
|---|---|---|
| 1.0, 1.9 | 0.999 | 1.918 |
| 1.0, 1.7 | 1.000 | 1.758 |
| 0.8, 1.6 | 0.800 | 1.680 |

## 5. Model with the lowest BIC when D may differ between the cortex (3 mm) and the white matter

`layers`: normal diffusion with D_cortex, D, r. Percent of the realisations; Delta BIC = BIC(layers) - lowest BIC of the fractional models, so it should be negative for normal diffusion and positive for the others.

| truth | noise | layers | space | time | full | median Delta BIC |
|---|---|---|---|---|---|---|
| normal, D = 0.5 / 0.7 | 1 % | 97 | 3 | 0 | 0 | -11.9 |
| normal, D = 0.5 / 0.7 | 2 % | 76 | 24 | 0 | 0 | -2.2 |
| normal, D = 0.35 / 0.7 | 1 % | 100 | 0 | 0 | 0 | -42.7 |
| normal, D = 0.35 / 0.7 | 2 % | 92 | 8 | 0 | 0 | -10.9 |
| fractional, 1.0, 1.9 | 1 % | 9 | 90 | 0 | 1 | +6.4 |
| fractional, 1.0, 1.9 | 2 % | 24 | 69 | 6 | 1 | +1.7 |
| fractional, 1.0, 1.7 | 1 % | 0 | 96 | 0 | 4 | +62.0 |
| fractional, 1.0, 1.7 | 2 % | 1 | 98 | 0 | 1 | +17.1 |
| fractional, 0.9, 1.8 | 1 % | 0 | 9 | 0 | 91 | +26.7 |
| fractional, 0.9, 1.8 | 2 % | 12 | 59 | 0 | 29 | +5.0 |
| fractional, 0.8, 1.6 | 1 % | 0 | 0 | 0 | 100 | +120.5 |
| fractional, 0.8, 1.6 | 2 % | 0 | 15 | 0 | 85 | +26.8 |
| fractional, 0.8, 2.0 | 1 % | 0 | 0 | 100 | 0 | +31.7 |
| fractional, 0.8, 2.0 | 2 % | 1 | 1 | 98 | 0 | +7.2 |
