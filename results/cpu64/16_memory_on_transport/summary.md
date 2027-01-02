# Where the memory of the fractional Bloch-Torrey equation acts

Environment: macOS-14.6.1-arm64-arm-64bit (arm64), Python 3.12.13, numpy 2.0.2, CPU, float64; 2 processes, 460 s in total. CTRW: 1000000 walkers, waiting time scale 0.01 ms, seed 0.

Test parameters unless stated otherwise: D = 1 um^1.6/ms^0.8, alpha = 0.8, beta = 1.6, G = 142 mT/m, delta / Delta = 8 / 19 ms. `full` and `transport` are averaged over |x - x0| <= 20 um.

## 1. Spins that do not move (D = 0), exact S/S0 = 1

| alpha | full | transport | inside | ctrw |
|---|---|---|---|---|
| 0.9 | 0.469819 | 1.000000 | 1.000000 | 1.000000 |
| 0.7 | 0.342117 | 1.000000 | 1.000000 | 1.000000 |

## 2. alpha = 1, exact exp(-D q^beta (Delta - (beta-1)/(beta+1) delta))

| beta | G, mT/m | exact | full | transport | inside | ctrw |
|---|---|---|---|---|---|---|
| 2.0 | 68.0 | 0.7076 | 0.7077 | 0.7077 | 0.7077 | 0.7077 |
| 2.0 | 142.0 | 0.2212 | 0.2219 | 0.2218 | 0.2218 | 0.2218 |
| 1.6 | 68.0 | 0.4559 | 0.4574 | 0.4574 | 0.4574 | 0.4574 |
| 1.6 | 142.0 | 0.0780 | 0.0785 | 0.0785 | 0.0785 | 0.0785 |

## 3. Narrow pulses, q = 0.304 rad/um: Ingo's formula gives 0.25131

| delta, ms | full | transport | inside | ctrw |
|---|---|---|---|---|
| 2.0 | 0.08926 | 0.25231 | 0.28805 | 0.28806 |
| 0.5 | 0.05102 | 0.25180 | 0.26435 | 0.26435 |
| 0.1 | 0.02110 | 0.25395 | 0.25506 | 0.25511 |
| 0.02 | - | - | 0.25233 | 0.25240 |
| 0.005 | - | - | 0.25166 | 0.25168 |

## 4. Origin of x (position of the voxel): the signal must not depend on it

| x0, um | full | transport | inside | ctrw |
|---|---|---|---|---|
| 0.0 | 0.1771 | 0.2674 | 0.3514 | 0.3514 |
| 20.0 | 0.1242 | 0.2219 | 0.3514 | 0.3514 |
| 100.0 | 0.0050 | 0.1290 | 0.3514 | 0.3514 |
| 1000.0 | 0.0005 | 0.1375 | 0.3514 | 0.3514 |

## 5. Convergence

Time step, pulses 16 / 4 ms, error against dt = 0.003125 ms:

| dt, ms | inside | order | ctrw | order |
|---|---|---|---|---|
| 0.2 | 7.22e-05 | - | 1.30e-05 | - |
| 0.1 | 1.86e-05 | 1.96 | 3.17e-06 | 2.04 |
| 0.05 | 4.75e-06 | 1.97 | 7.76e-07 | 2.03 |
| 0.025 | 1.19e-06 | 1.99 | 1.89e-07 | 2.04 |

Space step, `ctrw`, G = 290 mT/m, box +-40 um, difference between successive steps:

| dx, um | difference | order |
|---|---|---|
| 2.0 -> 1.0 | 5.53e-03 | - |
| 1.0 -> 0.5 | 1.25e-03 | 2.14 |
| 0.5 -> 0.25 | 2.88e-04 | 2.12 |
| 0.25 -> 0.125 | 6.14e-05 | 2.23 |

Box size, `ctrw`, against the infinite medium:

| half-width, um | S/S0 | error |
|---|---|---|
| 40.0 | 0.35791 | +0.00869 |
| 80.0 | 0.35141 | +0.00219 |
| 160.0 | 0.35011 | +0.00089 |
| 320.0 | 0.34973 | +0.00051 |

## 6. Against the CTRW

z = (CTRW - model) / standard error, the model with the finite tau of the walk, max over 8 gradients (they share the same walks, so their z are correlated). `spread` is the scatter of the 5 independent runs over their standard error, expected value 1. The last four columns are max abs(S_model - S_CTRW).

| tissue | sequence | spread | max abs z, inside | max abs z, ctrw | full | transport | inside | ctrw |
|---|---|---|---|---|---|---|---|---|
| white matter | CDMD, Delta = 19 | 1.48 | 1.1 | 1.1 | 0.2204 | 0.1517 | 0.0010 | 0.0010 |
| white matter | CDMD, Delta = 49 | 0.97 | 2.7 | 2.7 | 0.0559 | 0.0772 | 0.0015 | 0.0015 |
| white matter | unequal, 4 / 16 ms | 0.85 | 119.0 | 1.4 | 0.2157 | 0.0822 | 0.0706 | 0.0003 |
| white matter | unequal, 16 / 4 ms | 1.04 | 133.6 | 2.4 | 0.3615 | 0.2421 | 0.0935 | 0.0025 |
| cortex | CDMD, Delta = 19 | 1.39 | 0.6 | 0.6 | 0.2094 | 0.0623 | 0.0005 | 0.0005 |
| cortex | CDMD, Delta = 49 | 1.03 | 1.5 | 1.5 | 0.0734 | 0.0265 | 0.0010 | 0.0010 |
| cortex | unequal, 4 / 16 ms | 0.77 | 61.0 | 1.4 | 0.2585 | 0.0341 | 0.0359 | 0.0004 |
| cortex | unequal, 16 / 4 ms | 0.55 | 68.8 | 1.5 | 0.2890 | 0.1105 | 0.0481 | 0.0007 |
| test | CDMD, Delta = 19 | 1.37 | 1.6 | 1.6 | 0.1886 | 0.1050 | 0.0016 | 0.0016 |
| test | CDMD, Delta = 49 | 1.15 | 1.8 | 1.8 | 0.0418 | 0.0499 | 0.0015 | 0.0015 |
| test | unequal, 4 / 16 ms | 1.14 | 92.9 | 1.2 | 0.2066 | 0.0667 | 0.0586 | 0.0010 |
| test | unequal, 16 / 4 ms | 0.80 | 102.1 | 1.3 | 0.3044 | 0.1729 | 0.0707 | 0.0013 |
