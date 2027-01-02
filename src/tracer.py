"""Spread of a CSF tracer into the brain in 1D: space-time fractional diffusion with known surface concentration.

After an intrathecal injection the tracer enters the tissue from the cerebrospinal fluid (CSF). The model is
the equation of the paper without the gradient, for the concentration c(x, t) at depth x under the surface:

    CaputoD_t^alpha p = -D (-Laplacian)^(beta/2) p,    c = exp(-r t) p,

on a slab of tissue 0 < x < 2 L with c = g(t) in the CSF on both sides and c(x, 0) = 0. With this change of
variable the clearance r acts on the tracer also while it waits between jumps, as in a CTRW with a constant
removal rate (Henry, Langlands & Wearne 2006); for alpha = 1 it is the usual term -r c. For beta < 2 the operator is
nonlocal and needs c outside the tissue: `reservoir` is the thickness of the CSF layer; there are no jumps
to points beyond it. The default is an infinite layer.

Units: mm and hours, D in mm^beta / h^alpha, concentrations relative to the CSF peak.

`solve_classical` solves normal diffusion with effects the 1D fractional model leaves out (tissue layers, curved
geometry, flow): it generates data that could be mistaken for fractional diffusion.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import gamma

from src.matrices import get_riesz_matrix_np

IMAGE_TIMES = np.array([4.5, 25.0, 49.0, 70.0])      # h after the injection, the Gonzo data set
CSF = (1.0, 20.0, 3.0)                               # peak value, decay time, rise time (h)


def csf_curve(t, peak, decay, rise):
    """Concentration in the CSF: difference of two exponentials, zero at t = 0, maximum `peak`."""
    if np.isclose(decay, rise):
        decay = decay * (1 + 1e-6)
    t_max = np.log(decay / rise) * decay * rise / (decay - rise)
    shape = np.exp(-t / decay) - np.exp(-t / rise)
    return peak * shape / (np.exp(-t_max / decay) - np.exp(-t_max / rise))


def space_operator(beta, dx, n, reservoir=None):
    """Riesz derivative at the inner nodes x_i = i dx, i = 1..n, of a slab of width (n + 1) dx.

    Returns the symmetric matrix S and the vector e: S c + e g approximates d^beta c / d|x|^beta when c = g
    outside the slab.
    """
    S = get_riesz_matrix_np(n, beta, dx)
    s = S[0]
    # sum of the weights at distances >= k; all weights sum to zero, so half the diagonal gives sum_{k >= 1}
    tail = -(s[0] / 2 + np.concatenate([[0.0], np.cumsum(s[1:])]))        # tail[i - 1] = sum_{k >= i} s_k
    if reservoir is not None:
        m = int(round(reservoir / dx))
        far = get_riesz_matrix_np(n + m + 2, beta, dx)[0]
        cum = np.concatenate([[0.0], np.cumsum(far[1:])])                # cum[j] = sum_{k <= j} s_k
        i = np.arange(1, n + 1)
        lost = -far[0] / 2 - cum[i + m]                                  # jumps beyond the CSF layer
        tail = tail - lost
        S = S + np.diag(lost + lost[::-1])
    return S, tail + tail[::-1]


def solve_tracer(alpha, beta, D, r=0.0, csf=CSF, L=20.0, dx=0.5, dt=0.25, times=IMAGE_TIMES, reservoir=None,
                 extrapolate=True):
    """Concentration at the depths 0, dx, ..., L (rows: times). `csf`: parameters of csf_curve or a function g(t).

    The solution behaves like x^(beta/2) at the surface, which makes the scheme first order in dx;
    `extrapolate` combines the grids dx and dx/2 (Richardson) to remove that term.
    """
    if extrapolate:
        kw = dict(r=r, csf=csf, L=L, dt=dt, times=times, reservoir=reservoir, extrapolate=False)
        order = 1.0 if beta < 2 else 2.0
        coarse, fine = solve_tracer(alpha, beta, D, dx=dx, **kw), solve_tracer(alpha, beta, D, dx=dx / 2, **kw)
        return fine[:, ::2] + (fine[:, ::2] - coarse) / (2 ** order - 1)
    m = int(round(L / dx))                           # unknowns: depths dx, ..., L (the slab is symmetric)
    steps = np.rint(np.asarray(times) / dt).astype(int)
    if not np.allclose(steps * dt, times) or not np.isclose(m * dx, L):
        raise ValueError("the image times must be multiples of dt, and L a multiple of dx")
    nt = steps.max()
    t = dt * np.arange(nt + 1)
    g = csf(t) if callable(csf) else csf_curve(t, *csf)
    if abs(g[0]) > 1e-12:
        raise ValueError("the CSF concentration must start from zero")
    growth = np.exp(r * t)

    S, e = space_operator(beta, dx, 2 * m - 1, reservoir)
    scale = np.full(m, np.sqrt(2.0))                 # orthonormal basis of the symmetric profiles
    scale[-1] = 1.0
    half = S[:m, :m].copy()
    half[:, :-1] += S[:m, :m - 1:-1]
    half = half * scale[:, None] / scale[None, :]
    lam, Q = np.linalg.eigh((half + half.T) / 2)
    source = Q.T @ (scale * e[:m])

    # product trapezoidal rule for the fractional integral p = I^alpha f, f = D (S p + e g), in the eigenbasis of S
    k = np.arange(1, nt + 1)
    w = np.concatenate([[1.0], (k + 1.0) ** (alpha + 1) - 2 * k ** (alpha + 1.0) + (k - 1.0) ** (alpha + 1)])
    w *= dt ** alpha / gamma(alpha + 2)
    p, f = np.zeros((nt + 1, m)), np.zeros((nt + 1, m))
    for j in range(1, nt + 1):
        load = D * source * g[j] * growth[j]
        p[j] = (w[j - 1:0:-1] @ f[1:j] + w[0] * load) / (1 - w[0] * D * lam)
        f[j] = D * lam * p[j] + load
    c = (p[steps] @ Q.T) / scale / growth[steps][:, None]
    return np.column_stack([g[steps], c])


def solve_classical(D, r=0.0, csf=CSF, L=20.0, dx=0.25, dt=0.125, times=IMAGE_TIMES, radius=None, velocity=0.0):
    """Normal diffusion 0 < x < L (no flux at x = L) with D(x), inward velocity (mm/h) and curvature.

    D: number or function of depth. radius: the tissue is a ball of this radius, x the depth under its surface.
    Finite volumes in space, Crank-Nicolson in time. Returns the nodes 0, dx, ..., L (rows: times).
    """
    n = int(round(L / dx))
    x = dx * np.arange(n + 1)
    faces = x[:-1] + dx / 2
    area = np.ones(n) if radius is None else ((radius - faces) / radius) ** 2
    volume = np.full(n + 1, dx) if radius is None else dx * ((radius - x) / radius) ** 2
    volume[-1] = volume[-1] / 2 if radius is None else dx / 2 * ((radius - L + dx / 4) / radius) ** 2
    flux_d = (D(faces) if callable(D) else np.full(n, float(D))) * area / dx
    flux_v = velocity * area / 2
    if velocity and radius is None:
        flux_v = flux_v * (1 - faces / L)            # the inflow is absorbed evenly over the depth
    # d c_i / dt = (F_{i-1/2} - F_{i+1/2}) / V_i - r c_i - (absorbed fluid leaves with its tracer)
    lower, diag, upper = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    lower[1:] = (flux_d + flux_v) / volume[1:]
    diag[1:] = (-flux_d + flux_v) / volume[1:]
    diag[:-1] += (-flux_d - flux_v) / volume[:-1]
    upper[:-1] = (flux_d - flux_v) / volume[:-1]
    if velocity:
        out = np.zeros(n + 1)
        out[1:-1] = 2 * (flux_v[:-1] - flux_v[1:]) / volume[1:-1]
        out[-1] = 2 * flux_v[-1] / volume[-1]
        diag -= out
    diag -= r
    steps = np.rint(np.asarray(times) / dt).astype(int)
    g = csf if callable(csf) else (lambda s: csf_curve(s, *csf))
    band = np.zeros((3, n))                          # unknown nodes 1..n
    band[0, 1:] = -dt / 2 * upper[1:-1]
    band[1] = 1 - dt / 2 * diag[1:]
    band[2, :-1] = -dt / 2 * lower[2:]
    c = np.zeros(n + 1)
    c[0] = g(0.0)
    out = np.zeros((steps.max() + 1, n + 1))
    for j in range(1, steps.max() + 1):
        rhs = c[1:] + dt / 2 * (lower[1:] * c[:-1] + diag[1:] * c[1:] + upper[1:] * np.append(c[2:], 0.0))
        surface = g(j * dt)
        rhs[0] += dt / 2 * lower[1] * surface
        c = np.concatenate([[surface], solve_banded((1, 1), band, rhs)])
        out[j] = c
    return out[steps]
