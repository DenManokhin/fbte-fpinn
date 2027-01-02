"""Voxel made of two alternating layers with different diffusivities: echo signal with memory (beta = 2).

Layers of thickness f P (D1) and (1 - f) P (D2) repeat with the period P along the gradient; alpha is common. Spins cross
the boundaries freely. With M = exp(-i q(t) x) m(x, t) the function m is periodic, so one cell is enough:

    Caputo D^alpha m = -A(q(t)) m,    A(q) = -(d/dx - iq) D(x) (d/dx - iq),    m(x, 0) = 1,    S = mean of m at the echo.

A(q) keeps a uniform magnetisation uniform without a gradient, conserves its sum and is self-adjoint. In the basis
exp(i k_n x), k_n = 2 pi n / P, with x = 0 in the middle of a layer, the matrix of A is real:

    A_nl = (k_n - q) R_nl (k_l - q),    R = inverse of the matrix of 1 / D(x).

R instead of the matrix of D(x) gives fast convergence: the flux is continuous at a boundary and D(x) is not.

The memory can stand before A (form "inside" of src/pgse.py) or after it ("ctrw", the limit of a random walk). For two
equal pulses q(TE - t) = q(t), and A is self-adjoint, so the terms of both series differ only by the reversal of time, and
the echo is the same, as in a homogeneous voxel. That holds for any D(x).

Units as in src/cdmd.py: um, ms, rad/um; D(x) is in um^2/ms and is multiplied by t_ref^(1-alpha).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma

from src.cdmd import DELTA, DELTAS, Q, T_REF, expected, images


def flux_matrix(D1, D2, fraction, count):
    """R for the modes -count ... count."""
    n = np.arange(1, 2 * count + 1)
    c = np.append(fraction / D1 + (1 - fraction) / D2, (1 / D1 - 1 / D2) * np.sin(np.pi * n * fraction) / (np.pi * n))
    lag = np.abs(np.arange(2 * count + 1)[:, None] - np.arange(2 * count + 1))
    return np.linalg.inv(c[lag])


def pulse_shape(Delta, step, delta=DELTA):
    """Times and |q(t) / q_max|."""
    t = step * np.arange(int(round((Delta + delta) / step)) + 1)
    return t, np.minimum(np.minimum(t / delta, 1), np.maximum(Delta + delta - t, 0) / delta)


def layer_modes(Delta, D1, D2, period, alpha, fraction=0.5, q=None, count=6, dt=1.0, form="inside"):
    """t, k and the coefficients of m, shape (times, gradients, modes); product trapezoidal rule for the memory."""
    q = Q[Delta] if q is None else np.asarray(q, float)
    k = 2 * np.pi * np.arange(-count, count + 1) / period
    R = flux_matrix(D1, D2, fraction, count) * T_REF ** (1 - alpha)
    t, f = pulse_shape(Delta, dt)
    n = len(t) - 1
    j = np.arange(n + 1.0)
    power = j ** (alpha + 1)
    w = np.append(1.0, (j[1:] + 1) ** (alpha + 1) - 2 * power[1:] + power[:-1]) * dt ** alpha / gamma(alpha + 2)
    first = np.append(0.0, power[:-1] - (j[1:] - alpha - 1) * j[1:] ** alpha) * dt ** alpha / gamma(alpha + 2)
    one = (k == 0).astype(float)
    m, source, eye = np.tile(one, (n + 1, len(q), 1)), np.zeros((n + 1, len(q), len(k))), np.eye(len(k))

    def matrix(share):
        g = k - share * q[:, None]
        return g[:, :, None] * R * g[:, None, :]

    if form == "inside":                                        # m = 1 - I^alpha[A m], A m = 0 at t = 0
        inverse = {v: np.linalg.inv(eye + w[0] * matrix(v)) for v in np.unique(f)}
        for i in range(1, n + 1):
            known = one - np.tensordot(w[i:0:-1], source[:i], 1)
            m[i] = (inverse[f[i]] @ known[..., None])[..., 0]
            source[i] = (known - m[i]) / w[0]
    elif form == "ctrw":                                        # dm/dt = -A 0D^(1-alpha) m, A in the middle of a step
        past = np.zeros((len(q), len(k)))                       # I^alpha m at the last node
        for i in range(1, n + 1):
            known = first[i] * m[0] + np.tensordot(w[i - 1:0:-1], m[1:i], 1)
            a = matrix((f[i] + f[i - 1]) / 2)
            m[i] = np.linalg.solve(eye + w[0] * a, (m[i - 1] - (a @ (known - past)[..., None])[..., 0])[..., None])[..., 0]
            past = known + w[0] * m[i]
    else:
        raise ValueError(f"unknown form {form!r}")
    return t, k, m


def layer_signal(Delta, D1, D2, period, alpha, fraction=0.5, q=None, count=6, dt=1.0, form="inside", extrapolate=True):
    """S/S0 at the echo for every q_max; Richardson extrapolation in time."""
    S = [layer_modes(Delta, D1, D2, period, alpha, fraction, q, count, step, form)[2][-1][:, count]
         for step in ((dt, dt / 2) if extrapolate else (dt,))]
    return (4 * S[1] - S[0]) / 3 if extrapolate else S[0]


# Fits of voxel data, as in src/cdmd.py: ln D1, ln D2, ln P, alpha; the fractions of the layers are known
LAYER_LOW, LAYER_HIGH = (np.log(0.3), np.log(0.02), np.log(3.0), 0.5), (np.log(6.0), np.log(3.0), np.log(150.0), 1.0)
LAYER_STARTS = ((1.5, 0.5, 10.0, 0.9), (1.5, 0.5, 35.0, 0.9))                       # D1, D2, P, alpha


def layer_curve(D1, D2, period, alpha, fraction=0.5, count=6, **grid):
    """b = 0 first, then both Delta."""
    return np.concatenate([[1.0]] + [layer_signal(d, D1, D2, period, alpha, fraction, count=count, **grid) for d in DELTAS])


def fit_layers(data, snr, fraction=0.5, starts=LAYER_STARTS, alpha=None, **grid):
    """Weighted least squares with the noise floor in the model for D1, D2, P, alpha (None: free) and S0; best start."""
    error = expected(data, snr)[1] / np.sqrt(images(DELTAS))
    free = 4 if alpha is None else 3
    low, high = np.append(LAYER_LOW[:free], 0.5), np.append(LAYER_HIGH[:free], 1.5)

    def values(v):
        return (*np.exp(v[:3]), v[3] if alpha is None else alpha)

    def residual(v):
        return (expected(v[-1] * layer_curve(*values(v), fraction, **grid), snr)[0] - data) / error

    best = None
    for s in starts:
        v = np.append(np.append(np.log(s[:3]), s[3])[:free], data[0])
        r = least_squares(residual, np.clip(v, low + 1e-6, high - 1e-6), bounds=(low, high), diff_step=1e-4, xtol=1e-8, ftol=1e-8,
                          x_scale=np.append([0.3, 0.3, 0.3, 0.1][:free], 0.01))
        if best is None or r.cost < best.cost:
            best = r
    D1, D2, P, a = values(best.x)
    return dict(D1=float(D1), D2=float(D2), P=float(P), alpha=float(a), S0=float(best.x[-1]), chi2=float(2 * best.cost),
                bic=float(2 * best.cost + len(best.x) * np.log(len(data))))
