"""Signal of the space-time fractional model for the CDMD protocol: exact, closed formulas and Rician noise.

Model of 16_memory_on_transport.py ("ctrw") in a homogeneous voxel. Both pulses are equal, so the echo signal obeys

    Caputo D^alpha S = -lambda |q(t) / q_max|^beta S,    lambda = D q_max^beta q_ref^(2-beta) t_ref^(1-alpha),

which contains the finite pulses without any approximation. D is in um^2/ms (= 1e-3 mm^2/s) and is defined as in
dwi-research-private: q_ref, t_ref are the geometric means of the acquired q and Delta - delta/3.

Protocol: Tian et al. 2022, Sci. Data 9:7 (doi 10.1038/s41597-021-01092-6); the b-values are those of the .bval files.
Times in ms, q in rad/um, b in ms/um^2 (= 1000 s/mm^2).
"""
import numpy as np
from scipy.special import gamma, i0e, i1e

DELTA = 8.0                                         # pulse width, ms
DELTAS = (19.0, 49.0)                               # pulse separations, ms
BVALS = {19.0: np.array([50, 350, 800, 1500, 2400, 3450, 4750, 6000]) / 1e3,
         49.0: np.array([200, 950, 2300, 4250, 6750, 9850, 13500, 17800]) / 1e3}
Q = {d: np.sqrt(b / (d - DELTA / 3)) for d, b in BVALS.items()}
DIRECTIONS = {d: np.where(b < 2.4, 32, 64) for d, b in BVALS.items()}
B0_IMAGES = 50
SNR = 23.0                                          # one image, b = 0, white matter (tSNR of the data set)
Q_REF = float(np.exp(np.mean(np.log(np.concatenate(list(Q.values()))))))
T_REF = float(np.exp(np.mean([np.log(d - DELTA / 3) for d in DELTAS])))


def mittag_leffler(z, alpha, nodes=32):
    """E_alpha(-z) for z >= 0, 0 < alpha <= 1: inverse Laplace transform on the Talbot contour of Weideman (2006)."""
    theta = np.pi * (2 * np.arange(nodes // 2) + 1) / nodes
    s = nodes * (0.5017 * theta / np.tan(0.6407 * theta) - 0.6122 + 0.2645j * theta)
    ds = nodes * (0.5017 / np.tan(0.6407 * theta) - 0.5017 * 0.6407 * theta / np.sin(0.6407 * theta) ** 2 + 0.2645j)
    z = np.asarray(z, float)
    terms = np.exp(s) * s ** (alpha - 1) * ds / (s ** alpha + z[..., None])
    return 2 / nodes * terms.imag.sum(-1)


def rate(Delta, D, alpha, beta, q=None):
    """lambda for every gradient of the shell Delta."""
    q = Q[Delta] if q is None else q
    return D * q ** beta * Q_REF ** (2 - beta) * T_REF ** (1 - alpha)


def exact_signal(Delta, D, alpha, beta, q=None, dt=0.5, delta=DELTA):
    """S/S0 at the echo from the scalar equation (product trapezoidal rule and Richardson extrapolation).

    S(t) = 1 - lambda I^alpha[f S](t), f = |q(t) / q_max|^beta; f(0) = 0, so the weights form a convolution.
    """
    lam = rate(Delta, D, alpha, beta, q)
    out = []
    for step in (dt, dt / 2):
        n = int(round((Delta + delta) / step))
        t = step * np.arange(n + 1)
        f = np.minimum(np.minimum(t / delta, 1), np.maximum(Delta + delta - t, 0) / delta) ** beta
        k = np.arange(n + 1.0)
        power = k ** (alpha + 1)
        w = np.append(1.0, (k[1:] + 1) ** (alpha + 1) - 2 * power[1:] + power[:-1]) * step ** alpha / gamma(alpha + 2)
        w = w[::-1]                                             # w[n - m] belongs to the distance of m steps
        source, S = np.zeros((n + 1, len(lam))), np.ones(len(lam))
        for i in range(1, n + 1):
            S = (1 - lam * (w[n - i:n] @ source[:i])) / (1 + lam * w[n] * f[i])
            source[i] = f[i] * S
        out.append(S)
    return (4 * out[1] - out[0]) / 3


def effective_time(kind, Delta, alpha, beta, delta=DELTA):
    """T such that the formula reads S = E_alpha(-lambda T^alpha).

    "delta/3"   Delta - delta/3: exact for alpha = 1, beta = 2 (Ingo et al. 2014 and dwi-research-private)
    "beta"      Delta - delta (beta-1)/(beta+1): exact for alpha = 1 (Lin 2017)
    "Lin 2016"  b* of Lin 2016, arXiv:1609.04370, eq. 20
    "integral"  T^alpha = int_0^TE |q(t)/q_max|^beta d(t^alpha), Lin 2016: exact for alpha = 1 and for weak attenuation
    """
    if kind == "delta/3":
        return Delta - delta / 3
    if kind == "beta":
        return Delta - delta * (beta - 1) / (beta + 1)
    if kind == "Lin 2016":
        k = 2 * alpha / beta
        b = 2 / ((k + 1) * (k + 2)) * (((Delta + delta) ** (k + 2) + (Delta - delta) ** (k + 2)) / 2
                                       - Delta ** (k + 2) - delta ** (k + 2))
        return (b / delta ** 2) ** (beta / 2 / alpha)
    if kind == "integral":
        u, w = np.polynomial.legendre.leggauss(40)
        u, w = (u + 1) / 2, w / 2                       # second pulse, u = time left / delta
        last = alpha * delta * np.sum(w * (Delta + delta - delta * u) ** (alpha - 1) * u ** beta)
        return (alpha / (alpha + beta) * delta ** alpha + Delta ** alpha - delta ** alpha + last) ** (1 / alpha)
    raise ValueError(f"unknown formula {kind!r}")


FORMULAS = ("delta/3", "beta", "Lin 2016", "integral")


def formula_signal(kind, Delta, D, alpha, beta, q=None):
    return mittag_leffler(rate(Delta, D, alpha, beta, q) * effective_time(kind, Delta, alpha, beta) ** alpha, alpha)


def signal(kind, Delta, D, alpha, beta):
    return exact_signal(Delta, D, alpha, beta) if kind == "exact" else formula_signal(kind, Delta, D, alpha, beta)


def rician_moments(S, sigma):
    """Mean and variance of a magnitude image with the true signal S."""
    x = np.asarray(S, float) ** 2 / (2 * sigma ** 2)
    mean = sigma * np.sqrt(np.pi / 2) * ((1 + x) * i0e(x / 2) + x * i1e(x / 2))
    return mean, 2 * sigma ** 2 * (1 + x) - mean ** 2
