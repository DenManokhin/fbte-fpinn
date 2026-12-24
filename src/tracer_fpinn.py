"""fPINN for the CSF tracer model of src/tracer.py: alpha, beta, D, r and the CSF curve from a few images.

The network c(x, t) covers 0 <= x <= L (the slab is symmetric) and 0 <= t <= T. The equation is used in the
integral form, which contains the initial condition,

    c(x, t_n) = sum_j w_{n-j}(alpha) exp(-r (t_n - t_j)) f(x, t_j),   f = D (S(beta) c + e(beta) g),

with the weights of the product trapezoidal rule and the centred differences of src/tracer.py on a grid of
collocation points, so without noise the fPINN and least squares with that solver have the same solution. The
images are compared with the network at their own times and depths, which need not be grid points.
"""
import numpy as np
import torch

BOUNDS = {"alpha": (0.3, 1.0), "beta": (1.05, 1.999)}
# torch.optim.LBFGS leaves out curvature pairs with y's <= 1e-10. For losses near 1e-6 that is every pair, and the
# optimiser stalls, so its loss is multiplied by a constant.
SCALE = 1e6
INITIAL = {"alpha": 0.75, "beta": 1.5, "D": 0.5, "r": 0.01, "peak": 1.0, "decay": 15.0, "rise": 4.0}


def trapezoid_weights(alpha, n, dt):
    """Lower triangular matrix of the fractional integral, zero first row and column (f = 0 at t = 0)."""
    k = torch.arange(n, dtype=alpha.dtype)
    a = alpha + 1
    w = (k + 1) ** a - 2 * k ** a + torch.cat([torch.zeros(1, dtype=alpha.dtype), k[:-1] ** a])
    w = torch.cat([torch.ones(1, dtype=alpha.dtype), w[1:]]) * dt ** alpha / torch.exp(torch.lgamma(alpha + 2))
    lag = torch.arange(n)[:, None] - torch.arange(n)[None, :]
    W = torch.where(lag >= 0, w[lag.clamp(min=0)], torch.zeros((), dtype=alpha.dtype))
    keep = (torch.arange(n) > 0).to(alpha.dtype)
    return W * keep[:, None] * keep[None, :]


def riesz_weights(beta, n, dx):
    """s_0 ... s_{n-1} of the centred differences: s_k = s_{k-1} (k - 1 - beta/2) / (k + beta/2)."""
    k = torch.arange(1, n, dtype=beta.dtype)
    ratio = (k - 1 - beta / 2) / (k + beta / 2)
    first = torch.exp(torch.lgamma(beta + 1) - 2 * torch.lgamma(beta / 2 + 1))
    return -torch.cat([first[None], first * torch.cumprod(ratio, 0)]) / dx ** beta


def half_slab_operator(beta, m, dx):
    """Matrix S and vector e of src/tracer.py::space_operator for the depths dx, ..., m dx = L of a symmetric slab."""
    s = riesz_weights(beta, 2 * m, dx)
    i = torch.arange(1, m + 1)
    mirror = 2 * m - i[:, None] - i[None, :]
    S = s[(i[:, None] - i[None, :]).abs()] + torch.where(i[None, :] < m, s[mirror], torch.zeros((), dtype=s.dtype))
    tail = -(s[0] / 2 + torch.cat([torch.zeros(1, dtype=s.dtype), torch.cumsum(s[1:], 0)]))
    return S, tail[i - 1] + tail[2 * m - i - 1]


class TracerFPINN(torch.nn.Module):
    """`csf="curve"`: g(t) is the difference of two exponentials with three trainable parameters.

    `csf="network"`: g(t) = c(0, t) is the output of the network at the surface, without an assumed shape.
    """

    def __init__(self, L=20.0, T=70.0, dx=0.5, dt=1.0, width=40, depth=3, csf="curve", initial=None, power=0.5):
        super().__init__()
        self.power = power
        self.L, self.T, self.dx, self.dt, self.free_csf = L, T, dx, dt, csf == "network"
        self.nx, self.nt = int(round(L / dx)) + 1, int(round(T / dt)) + 1
        sizes = [2] + [width] * depth + [1]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        for layer in self.layers:
            torch.nn.init.xavier_normal_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        start = {**INITIAL, **(initial or {})}
        raw = {k: np.log((start[k] - lo) / (hi - start[k])) for k, (lo, hi) in BOUNDS.items()}
        raw.update({k: np.log(start[k]) for k in ("D", "r") + (() if self.free_csf else ("peak", "decay", "rise"))})
        self.raw = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.tensor(float(v))) for k, v in raw.items()})
        x, t = torch.arange(self.nx) * dx, torch.arange(self.nt) * dt
        self.register_buffer("t", t.to(torch.get_default_dtype()))
        grid = torch.stack(torch.meshgrid(t, x, indexing="ij"), -1).reshape(-1, 2)
        self.register_buffer("grid", grid.to(torch.get_default_dtype()))

    def parameters_physical(self):
        out = {k: torch.exp(v) for k, v in self.raw.items() if k not in BOUNDS}
        out.update({k: lo + (hi - lo) * torch.sigmoid(self.raw[k]) for k, (lo, hi) in BOUNDS.items()})
        return out

    def forward(self, tx):
        """Concentration at the points (t, x), zero at t = 0."""
        z = 2 * (tx / tx.new_tensor([self.T, self.L])) ** self.power - 1
        for layer in self.layers[:-1]:
            z = torch.tanh(layer(z))
        return torch.tanh(tx[:, 0] / 3) * self.layers[-1](z)[:, 0]

    def at(self, times, depths):
        """Concentration as a NumPy array, one row per time."""
        t, x = (torch.as_tensor(v, dtype=self.t.dtype) for v in (times, depths))
        with torch.no_grad():
            return self(torch.stack(torch.meshgrid(t, x, indexing="ij"), -1).reshape(-1, 2)).view(len(t), -1).numpy()

    def csf(self, t, q):
        """src/tracer.py::csf_curve in torch."""
        decay, rise = q["decay"], q["rise"]
        t_max = torch.log(decay / rise) * decay * rise / (decay - rise)
        shape = lambda s: torch.exp(-s / decay) - torch.exp(-s / rise)
        return q["peak"] * shape(t) / shape(t_max)

    def residuals(self):
        """Residual of the integral equation at the depths dx ... L and c(0, t) - g(t), both for t > 0."""
        q = self.parameters_physical()
        c = self(self.grid).view(self.nt, self.nx)
        g = c[:, 0] if self.free_csf else self.csf(self.t, q)
        S, e = half_slab_operator(q["beta"], self.nx - 1, self.dx)
        f = q["D"] * (c[:, 1:] @ S.T + g[:, None] * e[None, :])
        W = trapezoid_weights(q["alpha"], self.nt, self.dt)
        W = W * torch.exp(-q["r"] * (self.t[:, None] - self.t[None, :]).clamp(min=0))
        return (c[:, 1:] - W @ f)[1:], (c[:, 0] - g)[1:]


def train(model, times, depths, data, w_pde=1.0, stage1=2000, stage2=0, lbfgs=8000, lr=1e-3):
    """Data only (Adam), data + equation (Adam), then L-BFGS with a line search. Returns the losses at the end."""
    dtype = torch.get_default_dtype()
    points = torch.stack(torch.meshgrid(torch.as_tensor(times, dtype=dtype), torch.as_tensor(depths, dtype=dtype),
                                        indexing="ij"), -1).reshape(-1, 2)
    target = torch.as_tensor(data, dtype=dtype).reshape(-1)

    def losses():
        pde, surface = model.residuals()
        return torch.mean((model(points) - target) ** 2), torch.mean(pde ** 2) + torch.mean(surface ** 2)

    opt = torch.optim.Adam(model.layers.parameters(), lr=lr)
    for _ in range(stage1):
        opt.zero_grad()
        torch.mean((model(points) - target) ** 2).backward()
        opt.step()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(stage2):
        opt.zero_grad()
        d, p = losses()
        (d + w_pde * p).backward()
        opt.step()
    done = 0
    while done < lbfgs:                              # restarted with an empty history if it stops early
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs - done, history_size=50,
                                tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            d, p = losses()
            loss = SCALE * (d + w_pde * p)
            loss.backward()
            return loss
        opt.step(closure)
        n = opt.state[opt._params[0]]["n_iter"]
        done += n
        if n < 20:
            break
    with torch.no_grad():
        d, p = losses()
    return dict(data=float(d), pde=float(p), lbfgs=done)
