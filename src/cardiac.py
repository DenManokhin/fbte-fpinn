"""Excitation wave in a strip of cardiac tissue with a space-fractional diffusion term (monodomain equation).

    dV/dt = -D (-Laplacian)^(beta/2) V - J_ion(V, gates) + stimulus,    0 < x < L, no flux at the ends.

V is the membrane potential scaled to 0 (rest) ... 1 (peak). As in Bueno-Orovio et al. 2014 (doi
10.1098/rsif.2014.0352) the fractional operator is the power of the Laplacian with zero-flux ends, so it is diagonal
in the cosine basis: a cosine with the wavenumber k decays at the rate D k^beta.

Membrane models: `fk`, Fenton & Karma 1998, 3 variables, Beeler-Reuter parameters; `minimal`, Bueno-Orovio, Cherry &
Fenton 2008, 4 variables, human epicardium. They differ below the threshold, where the foot of the action potential is.

Units: mm and ms, D in mm^beta / ms.
"""
import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import solveh_banded

FK = dict(tau_d=0.25, tau_r=33.33, tau_si=29.0, tau_0=12.5, tau_vp=3.33, tau_v1=1250.0, tau_v2=19.6, tau_wp=870.0,
          tau_wm=41.0, u_c=0.13, u_v=0.04, u_si=0.85, k=10.0)
MINIMAL = dict(u_u=1.55, th_v=0.3, th_w=0.13, th_vm=0.006, th_0=0.006, tau_v1=60.0, tau_v2=1150.0, tau_vp=1.4506,
               tau_w1=60.0, tau_w2=15.0, k_w=65.0, u_w=0.03, tau_wp=200.0, tau_fi=0.11, tau_01=400.0, tau_02=6.0,
               tau_so1=30.0181, tau_so2=0.9957, k_so=2.0458, u_so=0.65, tau_s1=2.7342, tau_s2=16.0, k_s=2.0994,
               u_s=0.9087, tau_si=1.8875, tau_winf=0.07, w_inf=0.94)


def fk_step(u, gates, dt, p):
    """Ionic current (its sign as dV/dt) and the gates after dt (exponential step)."""
    v, w = gates
    up = u >= p["u_c"]
    current = np.where(up, v * (1 - u) * (u - p["u_c"]) / p["tau_d"] - 1 / p["tau_r"], -u / p["tau_0"])
    current += w * (1 + np.tanh(p["k"] * (u - p["u_si"]))) / (2 * p["tau_si"])
    tau_v = np.where(u >= p["u_v"], p["tau_v1"], p["tau_v2"])
    v = np.where(up, v * np.exp(-dt / p["tau_vp"]), 1 - (1 - v) * np.exp(-dt / tau_v))
    w = np.where(up, w * np.exp(-dt / p["tau_wp"]), 1 - (1 - w) * np.exp(-dt / p["tau_wm"]))
    return current, (v, w)


def minimal_step(u, gates, dt, p):
    v, w, s = gates
    high_v, high_w, high_0 = u >= p["th_v"], u >= p["th_w"], u >= p["th_0"]
    tau_so = p["tau_so1"] + (p["tau_so2"] - p["tau_so1"]) * (1 + np.tanh(p["k_so"] * (u - p["u_so"]))) / 2
    current = np.where(high_v, v * (u - p["th_v"]) * (p["u_u"] - u) / p["tau_fi"], 0.0)
    current -= np.where(high_w, 1 / tau_so, u / np.where(high_0, p["tau_02"], p["tau_01"]))
    current += np.where(high_w, w * s / p["tau_si"], 0.0)
    tau_vm = np.where(u >= p["th_vm"], p["tau_v2"], p["tau_v1"])
    v_inf = np.where(u < p["th_vm"], 1.0, 0.0)
    v = np.where(high_v, v * np.exp(-dt / p["tau_vp"]), v_inf + (v - v_inf) * np.exp(-dt / tau_vm))
    tau_wm = p["tau_w1"] + (p["tau_w2"] - p["tau_w1"]) * (1 + np.tanh(p["k_w"] * (u - p["u_w"]))) / 2
    w_inf = np.where(high_0, p["w_inf"], 1 - u / p["tau_winf"])
    w = np.where(high_w, w * np.exp(-dt / p["tau_wp"]), w_inf + (w - w_inf) * np.exp(-dt / tau_wm))
    s_inf = (1 + np.tanh(p["k_s"] * (u - p["u_s"]))) / 2
    s = s_inf + (s - s_inf) * np.exp(-dt / np.where(high_w, p["tau_s2"], p["tau_s1"]))
    return current, (v, w, s)


MEMBRANE = {"fk": (fk_step, FK, (1.0, 1.0)), "minimal": (minimal_step, MINIMAL, (1.0, 1.0, 0.0))}


def solve_cable(beta, D, L=30.0, T=90.0, model="fk", parameters=None, dx=0.05, dt=0.01, save=0.1,
                stimulus=(1.0, 2.0, 0.5)):
    """V at the cell centres x = dx/2, 3 dx/2, ... (columns) and the times 0, save, ... (rows).

    beta = 2 accepts a function D(x); then the diffusion step is a finite-volume one. `stimulus`: width (mm),
    duration (ms) and strength (1/ms) at the left end. With m values of beta, D or of a membrane parameter, m tissues
    are solved together and the result has the shape (times, m, points).
    """
    step, default, rest = MEMBRANE[model]
    p = {**default, **(parameters or {})}
    n = int(round(L / dx))
    x = dx * (np.arange(n) + 0.5)
    given = [*p.values(), beta] + ([] if callable(D) else [D])
    m = max(np.size(value) for value in given)
    batch = (n,) if m == 1 else (m, n)
    column = lambda value: value if np.size(value) == 1 else np.asarray(value, float)[:, None]
    p = {name: column(value) for name, value in p.items()}
    u, gates = np.zeros(batch), tuple(np.full(batch, g) for g in rest)
    if callable(D):
        if beta != 2:
            raise ValueError("a variable D is only implemented for beta = 2")
        flux = D(dx * np.arange(1, n)) * dt / dx ** 2          # implicit Euler step
        band = np.zeros((2, n))
        band[1] = 1 + np.append(flux, 0) + np.append(0, flux)
        band[0, 1:] = -flux
        diffuse = lambda v: solveh_banded(band, v)
    else:
        k = np.pi * np.arange(n) / L
        decay = np.exp(-dt * column(D) * k ** column(beta))
        diffuse = lambda v: idct(decay * dct(v, type=2, norm="ortho"), type=2, norm="ortho")
    push = np.where(x < stimulus[0], stimulus[2], 0.0)
    every = int(round(save / dt))
    out = [u]
    for i in range(1, int(round(T / dt)) + 1):
        current, gates = step(u, gates, dt, p)
        if (i - 1) * dt < stimulus[1]:
            current = current + push
        u = diffuse(u + dt * current)
        if i % every == 0:
            out.append(u)
    return x, save * np.arange(len(out)), np.array(out)


def solve_slab(D, thickness, bath=10.0, bath_depth=5.0, outside=1.0, across=(0.1, 0.4), depth=0.1, light=1.0,
               model="fk", L=30.0, T=90.0, dx=0.05, dz=0.1, dt=0.01, save=0.1, stimulus=(1.0, 2.0, 0.5)):
    """Classical bidomain slab under a conducting bath, wave along the fibres; no fractional term.

    The conductivities, all in units of the intracellular one along the fibres (its diffusivity is D): `outside` the
    cells along the fibres, `across` = (inside, outside) towards the bath, and `bath`. The default is 0.2, 0.2; 0.02,
    0.08; 2 S/m, close to the values tabulated by Stinstra et al. 2005 (Ann. Biomed. Eng. 33:1743). The extracellular
    potential obeys the Laplace equation in the bath, so that the current along x depends on V everywhere: the foot of
    the action potential becomes slower (Roth 2000, Circ. Res. 86:e19).
    Returns x, t, V at `depth` (mm) and the mean of V over the depth weighted by exp(-z / light).
    """
    step, p, rest = MEMBRANE[model]
    n, m = int(round(L / dx)), int(round(thickness / dz))
    x, z, k = dx * (np.arange(n) + 0.5), dz * (np.arange(m) + 0.5), np.pi * np.arange(n) / L
    chain = np.diag(np.r_[1, np.full(m - 2, 2), 1]) - np.eye(m, k=1) - np.eye(m, k=-1) if m > 1 else np.zeros((1, 1))
    along = k[:, None, None] ** 2 * np.eye(m)
    inner, outer = (D * (g * chain / dz ** 2 + h * along) for g, h in zip(across, (1.0, outside)))
    shunt = D * bath * k * np.tanh(k * bath_depth) + 1e-12
    outer[:, 0, 0] += 1 / (dz / (2 * D * across[1]) + 1 / shunt) / dz              # half a cell, then the bath
    rate = inner - inner @ np.linalg.solve(inner + outer, inner)                     # -dV/dt = rate V for every k
    value, vector = np.linalg.eigh((rate + rate.transpose(0, 2, 1)) / 2)
    decay = (vector * np.exp(-dt * value)[:, None]) @ vector.transpose(0, 2, 1)
    u, gates = np.zeros((n, m)), tuple(np.full((n, m), g) for g in rest)
    push = np.where(x < stimulus[0], stimulus[2], 0.0)[:, None]
    weight = np.exp(-z / light) / np.exp(-z / light).sum()
    every, layer = int(round(save / dt)), np.argmin(abs(z - depth))
    single, mean = [u[:, layer]], [u @ weight]
    for i in range(1, int(round(T / dt)) + 1):
        current, gates = step(u, gates, dt, p)
        if (i - 1) * dt < stimulus[1]:
            current = current + push
        modes = dct(u + dt * current, type=2, norm="ortho", axis=0)
        u = idct((decay @ modes[..., None])[..., 0], type=2, norm="ortho", axis=0)
        if i % every == 0:
            single.append(u[:, layer])
            mean.append(u @ weight)
    return x, save * np.arange(len(single)), np.array(single), np.array(mean)


def blur(v, L, width, kernel="exponential"):
    """V averaged over the depth and the neighbourhood that light reaches; `width` is the SD of the kernel over sqrt 2.

    exponential: exp(-|x| / width) / (2 width);  gaussian: the normal density of the same variance.
    """
    if not width:
        return v
    k2 = (width * np.pi * np.arange(v.shape[1]) / L) ** 2
    pass_ = 1 / (1 + k2) if kernel == "exponential" else np.exp(-k2)
    return idct(pass_ * dct(v, type=2, norm="ortho", axis=1), type=2, norm="ortho", axis=1)


def activation_times(t, v, level=0.5):
    """First crossing of `level` at every point (linear interpolation), NaN where there is none."""
    above = v >= level
    first = above.argmax(0)
    ok = above.any(0) & (first > 0)
    j = np.arange(v.shape[1])
    lo, hi = v[first - 1, j], v[first, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        time = t[first - 1] + (level - lo) / (hi - lo) * (t[first] - t[first - 1])
    return np.where(ok, time, np.nan)


def velocity(x, times, start, stop):
    """Conduction velocity (mm/ms) from a line through the activation times between two points."""
    use = (x > start) & (x < stop)
    return 1 / np.polyfit(x[use], times[use], 1)[0]


class FreeCurrentWave:
    """Plane wave whose membrane current is unknown.

    Below the threshold the membrane is a passive leak V / tau. From the moment onset(x) on it adds a current
    a(t - onset(x)) of any shape: a sum of hat functions with free coefficients. V is linear in them, so only
    beta, D, tau and the light blur remain non-linear, and beta is determined by the foot of the action potential.
    """
    KNOTS = np.concatenate([np.arange(0, 3, 0.15), [3, 3.6, 4.5, 6, 8, 11, 15, 20, 28, 40, 60, 90]])

    def __init__(self, onset, centres, pixel, frame, start, frames, L=30.0, dx=0.05, dt=0.05):
        self.frames, self.dt = frames, dt
        n = int(round(L / dx))
        self.x = dx * (np.arange(n) + 0.5)
        self.delay = onset(self.x)
        self.k = np.pi * np.arange(n) / L
        self.per_frame, self.skip = int(round(frame / dt)), int(round(start / dt))
        norm = np.sqrt(np.where(np.arange(n) == 0, 1, 2) / n)
        self.view = norm[:, None] * np.cos(self.k[:, None] * np.asarray(centres)) * np.sinc(self.k * pixel / 2 / np.pi)[:, None]

    def basis(self, cases):
        """Signals (case, hat, pixel, frame) for a list of (beta, D, tau, blur)."""
        s = [D * self.k ** beta + 1 / tau for beta, D, tau, _ in cases]
        s = np.array(s)[:, None]
        decay, gain = np.exp(-s * self.dt), -np.expm1(-s * self.dt) / s
        view = np.stack([self.view / (1 + (width * self.k[:, None]) ** 2) for *_, width in cases])
        hats = len(self.KNOTS) - 1
        state = np.zeros((len(cases), hats, len(self.k)))
        out = np.zeros((len(cases), hats, self.view.shape[1], self.frames))
        for i in range(self.skip + self.per_frame * self.frames):
            local = (i + 0.5) * self.dt - self.delay
            j = np.searchsorted(self.KNOTS, local, side="right") - 1
            on = np.flatnonzero((j >= 0) & (j < hats))
            source = np.zeros((hats + 1, len(self.k)))
            f = (local[on] - self.KNOTS[j[on]]) / (self.KNOTS[j[on] + 1] - self.KNOTS[j[on]])
            source[j[on], on], source[j[on] + 1, on] = 1 - f, f
            new = decay * state + gain * dct(source[1:], type=2, norm="ortho", axis=1)   # the current starts from 0
            if i >= self.skip:
                out[..., (i - self.skip) // self.per_frame] += (state + new) @ view / (2 * self.per_frame)
            state = new
        return out
