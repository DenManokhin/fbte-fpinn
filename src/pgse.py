"""PGSE signal of the fractional Bloch-Torrey equation: where does the memory act?

Units: x in um, t in ms, G in mT/m, D in um^beta / ms^alpha. L = (-Laplacian)^(beta/2) >= 0,
omega(x, t) = gamma G(t) x, phi(x, t) = q(t) x with q(t) = gamma * int_0^t G ds, 0D = Riemann-Liouville.

Forms (all of them are the Bloch-Torrey equation for alpha = 1):

    "full"       Caputo D^alpha M = -i omega M - D L M
                 memory on the whole equation, src/fdm_solver.py
    "transport"  dM/dt = -i omega M - D 0D^(1-alpha)[L M]
                 memory on the transport term, no phase in the kernel
    "inside"     dM/dt = -i omega M - D e^(-i phi) 0D^(1-alpha)[e^(i phi) L M]
                 phase factor in the kernel, L under the memory operator (Hanyga & Seredynska 2012;
                 in a homogeneous medium the same as the integral equation of Lin 2017)
    "ctrw"       dM/dt = -i omega M - D L{ e^(-i phi) 0D^(1-alpha)[e^(i phi) M] }
                 phase factor in the kernel, L applied last: the forward fractional Feynman-Kac
                 equation (Carmi, Turgeman, Barkai 2010; Cairoli, Baule 2017 for time-dependent U)

Homogeneous medium, M(x, 0) = 1. A shift of the origin only multiplies M by a phase, so
M = S(t) e^(-i q(t) x), and L e^(-iqx) = |q|^beta e^(-iqx) turns the last two forms into scalar equations:

    "inside"     Caputo D^alpha S = -D |q|^beta S
    "ctrw"       dS/dt = -D |q|^beta 0D^(1-alpha) S

"full" and "transport" have no such solution for alpha < 1: their signal depends on the origin of x.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import gamma as gamma_fn

from src.matrices import get_riesz_matrix_np

GAMMA = 2.6752e8 * 1e-12        # rad / (ms um mT/m)
FORMS = ("full", "transport", "inside", "ctrw")


@dataclass(frozen=True)
class PGSE:
    """Effective gradient +G on [0, delta] and -G delta / delta2 on [Delta, Delta + delta2].

    delta2 = None is the usual symmetric sequence. The area of both pulses is always the same,
    so q(TE) = 0.
    """
    G: float
    delta: float = 8.0
    Delta: float = 19.0
    delta2: float = None

    @property
    def second(self):
        return self.delta if self.delta2 is None else self.delta2

    @property
    def TE(self):
        return self.Delta + self.second

    @property
    def q_max(self):
        return GAMMA * self.G * self.delta

    def q(self, t):
        """q(t) = gamma * int_0^t G ds, rad/um."""
        t = np.asarray(t, dtype=float)
        return GAMMA * self.G * (np.clip(t, 0, self.delta)
                                 - np.clip(t - self.Delta, 0, self.second) * self.delta / self.second)

    def grid(self, dt):
        """Uniform time grid that has the pulse edges as nodes."""
        n = int(round(self.TE / dt))
        for edge in (self.delta, self.Delta, self.TE):
            if abs(edge / dt - round(edge / dt)) > 1e-6:
                raise ValueError(f"dt = {dt} ms does not divide the pulse edge {edge} ms")
        return np.linspace(0.0, self.TE, n + 1)

    def g_nodes(self, t):
        """gamma*G(t) at the nodes of a grid; the mean of both sides at a jump inside (0, TE)."""
        dt = t[1] - t[0]
        slope = np.diff(self.q(t)) / dt
        return np.concatenate([[slope[0]], 0.5 * (slope[1:] + slope[:-1]), [slope[-1]]])


def integral_weights(n, alpha, dt):
    """Weights w[0..n] of the fractional integral I^alpha f(t_n), f linear between the nodes."""
    c = dt ** alpha / gamma_fn(alpha + 2)
    w = np.ones(n + 1)
    if n == 0:
        return np.zeros(1)
    k = np.arange(1, n, dtype=float)                 # n - j for j = n-1 .. 1
    w[1:n] = ((k + 1) ** (alpha + 1) - 2 * k ** (alpha + 1) + (k - 1) ** (alpha + 1))[::-1]
    w[0] = (n - 1.0) ** (alpha + 1) - (n - 1.0 - alpha) * float(n) ** alpha
    return c * w


def _increment_weights(n, alpha, dt):
    """Weights of I^alpha f(t_n) - I^alpha f(t_{n-1})."""
    w = integral_weights(n, alpha, dt)
    w[:n] -= integral_weights(n - 1, alpha, dt)
    return w


def signal_homogeneous(form, seq, D, alpha, beta, dt=0.02, tau=None):
    """S(TE)/S0 in an infinite homogeneous medium from the scalar equation ("inside" or "ctrw").

    With `tau`, D |q|^beta is replaced by (1 - exp(-D tau^alpha |q|^beta)) / tau^alpha: the exact rate
    of the walk of signal_ctrw with finite waiting time scale tau, not of its limit tau -> 0.

    The two forms give the same S(TE) if q(t) is symmetric, q(TE - t) = q(t), as in the usual PGSE:
    their series differ only by the reversal of time. They differ for delta2 != delta.
    """
    def rate(t):
        r = D * np.abs(seq.q(t)) ** beta
        return r if tau is None else -np.expm1(-r * tau ** alpha) / tau ** alpha

    t = seq.grid(dt)
    S = np.ones(len(t))
    if form == "inside":
        r = rate(t)
        for n in range(1, len(t)):
            w = integral_weights(n, alpha, dt)
            S[n] = (1.0 - w[:n] @ (r[:n] * S[:n])) / (1.0 + w[n] * r[n])
    elif form == "ctrw":
        r = rate(0.5 * (t[1:] + t[:-1]))
        for n in range(1, len(t)):
            w = _increment_weights(n, alpha, dt)
            S[n] = (S[n - 1] - r[n - 1] * (w[:n] @ S[:n])) / (1.0 + r[n - 1] * w[n])
    else:
        raise ValueError(f"form {form!r} has no scalar equation")
    return S[-1]


def solve_pgse(form, seq, D, alpha, beta, dt=0.05, dx=0.5, half_width=80.0, x0=0.0):
    """Finite-difference solution on [x0 - half_width, x0 + half_width], M(x, 0) = 1, M = 0 outside.

    Every form is integrated in time with the product trapezoidal rule for the fractional integral.
    In the last three forms the precession is exact (m = e^(i phi) M is stepped, or M with the exact
    phase factor), so |M| = 1 for D = 0 at any time step. Returns x, M(x, TE).
    """
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}")
    t = seq.grid(dt)
    x = x0 + np.arange(-half_width, half_width + dx / 2, dx)
    nt, nx = len(t), len(x)
    L = -get_riesz_matrix_np(nx, beta, dx)
    eye = np.eye(nx)
    c = integral_weights(1, alpha, dt)[1]            # weight of the newest node
    q = seq.q(t)
    q_mid = seq.q(0.5 * (t[1:] + t[:-1]))
    hist = np.zeros((nt, nx), complex)               # the function under the memory operator
    m = np.ones(nx, complex)

    if form == "full":                               # M = 1 - I^alpha[i omega M + D L M]
        g = np.round(seq.g_nodes(t), 12)
        hist[0] = 1j * g[0] * x * m + D * (L @ m)
        inverse = {}
        for n in range(1, nt):
            if g[n] not in inverse:
                inverse[g[n]] = np.linalg.inv(eye + c * (np.diag(1j * g[n] * x) + D * L))
            m = inverse[g[n]] @ (1.0 - integral_weights(n, alpha, dt)[:n] @ hist[:n])
            hist[n] = 1j * g[n] * x * m + D * (L @ m)
        return x, m

    if form == "transport":                          # hist = L M
        slope = np.round(np.diff(q) / dt, 12)
        hist[0] = L @ m
        inverse = {}
        for n in range(1, nt):
            if slope[n - 1] not in inverse:
                inverse[slope[n - 1]] = np.linalg.inv(
                    np.diag(np.exp(0.5j * slope[n - 1] * dt * x)) + c * D * L)
            rhs = np.exp(-1j * (q_mid[n - 1] - q[n - 1]) * x) * m
            rhs = rhs - D * (_increment_weights(n, alpha, dt)[:n] @ hist[:n])
            m = inverse[slope[n - 1]] @ rhs          # here m is M itself
            hist[n] = L @ m
        return x, m

    resolvent = np.linalg.inv(eye + c * D * L)       # the phase factors are diagonal and unitary
    if form == "inside":                             # m = 1 - D I^alpha[e^(i phi) L e^(-i phi) m]
        hist[0] = L @ m
        for n in range(1, nt):
            p = np.exp(1j * q[n] * x)
            rhs = 1.0 - D * (integral_weights(n, alpha, dt)[:n] @ hist[:n])
            m = p * (resolvent @ (np.conj(p) * rhs))
            hist[n] = p * (L @ (np.conj(p) * m))
    else:                                            # "ctrw", hist = m
        hist[0] = m
        for n in range(1, nt):
            p = np.exp(1j * q_mid[n - 1] * x)
            known = np.conj(p) * (_increment_weights(n, alpha, dt)[:n] @ hist[:n])
            m = p * (resolvent @ (np.conj(p) * m - D * (L @ known)))
            hist[n] = m
    return x, np.exp(-1j * q[-1] * x) * m


def signal_pde(form, seq, D, alpha, beta, dt=0.05, dx=0.5, half_width=80.0, x0=0.0, window=20.0):
    """|mean of M(x, TE)| over |x - x0| <= window (um), divided by the same for G = 0."""
    out = []
    for s in (seq, replace(seq, G=0.0)):
        x, M = solve_pgse(form, s, D, alpha, beta, dt, dx, half_width, x0)
        out.append(abs(M[np.abs(x - x0) <= window + 1e-9].mean()))
    return out[0] / out[1]


def mittag_leffler_times(rng, alpha, tau, size):
    """Waiting times with survival function E_alpha(-(t/tau)^alpha) (Kozubowski & Rachev 1999)."""
    e = rng.exponential(size=size)
    if alpha == 1.0:
        return tau * e
    v = 1.0 - rng.random(size)                       # (0, 1]
    v = np.minimum(v, 1.0 - 1e-16)
    return tau * e * (np.sin(alpha * np.pi) / np.tan(alpha * np.pi * v) - np.cos(alpha * np.pi)) ** (1 / alpha)


def symmetric_stable(rng, beta, size):
    """Symmetric stable jumps with characteristic function exp(-|k|^beta) (Chambers-Mallows-Stuck)."""
    v = np.pi * (rng.random(size) - 0.5)
    if beta == 2.0:
        return np.sqrt(2.0) * rng.standard_normal(size)
    w = rng.exponential(size=size)
    return (np.sin(beta * v) / np.cos(v) ** (1 / beta)
            * (np.cos((1 - beta) * v) / w) ** ((1 - beta) / beta))


def signal_ctrw(seqs, D, alpha, beta, n_walkers=200_000, tau=0.01, seed=0, batch=20_000):
    """Monte Carlo: spins wait, jump, and collect the phase gamma G(t) x(t) all the time.

    No equation is solved. `seqs` are sequences that differ only in G: the walks are shared,
    only the phase is recomputed. The spins start a new waiting time at the excitation. The jump
    length is sigma = (D tau^alpha)^(1/beta). Returns arrays mean(cos phase) and its standard error.
    """
    rng = np.random.default_rng(seed)
    unit = replace(seqs[0], G=1.0)
    if any(replace(s, G=1.0) != unit for s in seqs):
        raise ValueError("the sequences may differ only in G")
    TE, sigma = unit.TE, (D * tau ** alpha) ** (1 / beta)
    G = np.array([s.G for s in seqs])
    total, total2, done = np.zeros(len(G)), np.zeros(len(G)), 0
    while done < n_walkers:
        n = min(batch, n_walkers - done)
        t, x, phase = np.zeros(n), np.zeros(n), np.zeros(n)
        all_phases = []
        while len(t):
            t_new = np.minimum(t + mittag_leffler_times(rng, alpha, tau, len(t)), TE)
            phase += x * (unit.q(t_new) - unit.q(t))
            alive = t_new < TE
            if not alive.all():
                all_phases.append(phase[~alive])
            t, x, phase = t_new[alive], x[alive], phase[alive]
            x = x + sigma * symmetric_stable(rng, beta, len(x))
        c = np.cos(np.concatenate(all_phases)[:, None] * G[None, :])
        total += c.sum(0)
        total2 += (c ** 2).sum(0)
        done += n
    mean = total / n_walkers
    return mean, np.sqrt((total2 / n_walkers - mean ** 2) / n_walkers)
