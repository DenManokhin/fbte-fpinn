"""fPINN that is trained on the echo signal of the CDMD protocol, for a homogeneous voxel and for a voxel of two layers.

The scanner gives one number for every gradient, S(TE), not the magnetisation M(x, t). Two models:

    HomogeneousFPINN    M = S(t) exp(-i q(t) x), the network gives S(t; q, Delta), src/cdmd.py;
                        fitted: D, alpha, beta, S0
    LayerFPINN          M = m(x, t) exp(-i q(t) x), the network gives m(x, t; q, Delta) in one period, src/layers.py;
                        fitted: D1, D2, period, alpha, S0

Both equations are used in the integral form, which contains the initial condition,

    u(t_n) = 1 - sum_j w_{n-j}(alpha) (A(t_j) u(t_j)),    r_n = u(t_n) - 1 + sum_j ...,

with the weights of the product trapezoidal rule. The data enter only at t = TE, through the mean of the Rician magnitude,
with the same weights as in the least squares fits. So for a large weight of the equation the fPINN and least squares with
the same grid have the same solution.

The signal at the echo is taken from the integral, S(TE) = 1 - sum_j w_{n-j} (A u)_j (`observe="integral"`), and not from
the network at t = TE. There are only 16 data and the residual of one time node costs little, so with
`observe="network"` the network bends near t = TE and follows the noise.
"""
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.special import gamma

from src.cdmd import DELTA, DELTAS, HIGH, LOW, Q, Q_REF, T_REF, expected, images
from src.layers import LAYER_HIGH, LAYER_LOW, pulse_shape
from src.tracer_fpinn import trapezoid_weights


def rician_mean(S, sigma):
    """src/cdmd.py::rician_moments in torch, the mean only."""
    x = S ** 2 / (2 * sigma ** 2)
    return sigma * np.sqrt(np.pi / 2) * ((1 + x) * torch.special.i0e(x / 2) + x * torch.special.i1e(x / 2))


class Parameters(torch.nn.Module):
    """Physical parameters inside their bounds: p = low + (high - low) sigmoid(raw)."""

    def __init__(self, start, low, high):
        super().__init__()
        low, high, start = (torch.as_tensor(np.array(v, float)) for v in (low, high, start))
        start = torch.minimum(torch.maximum(start, low + 0.01 * (high - low)), high - 0.01 * (high - low))
        self.register_buffer("low", low)
        self.register_buffer("high", high)
        self.raw = torch.nn.Parameter(torch.log((start - low) / (high - start)))

    def forward(self):
        return self.low + (self.high - self.low) * torch.sigmoid(self.raw)


def mlp(inputs, width, depth, outputs=1):
    sizes = [inputs] + [width] * depth + [outputs]
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.Tanh()]
        torch.nn.init.xavier_normal_(layers[-2].weight)
        torch.nn.init.zeros_(layers[-2].bias)
    return torch.nn.Sequential(*layers[:-1])


class EchoFPINN(torch.nn.Module):
    """Common part: the parameters (S0 is the last one), the time grids of both Delta and the loss.

    |u| = exp(-E_0 softplus(N) / ln 2). For N = 0 the exponent E_0(t) is the first term of the series solution of the
    homogeneous voxel with the starting parameters. It contains the corners of q(t) at the edges of the pulses, which a
    smooth network cannot follow; for the same reason |q(t) / q_max| is an input of the network.
    """

    def __init__(self, start, low, high, homogeneous, dt, observe):
        """homogeneous: D, alpha, beta of E_0."""
        super().__init__()
        self.dt, self.observe = dt, observe
        self.parameters_ = Parameters(start, [*low, 0.5], [*high, 1.5])
        D, alpha, beta = homogeneous
        q_max, self.shells = max(Q[d].max() for d in DELTAS), []
        for i, d in enumerate(DELTAS):
            t, f = (torch.as_tensor(v) for v in pulse_shape(d, dt))
            q = torch.as_tensor(Q[d])
            W = trapezoid_weights(torch.tensor(alpha), len(t), dt)
            first = (W @ f ** beta)[:, None] * D * q ** beta * Q_REF ** (2 - beta) * T_REF ** (1 - alpha)
            inputs = (t[:, None] / t[-1]).sqrt(), f[:, None], first / (1 + first), q / q_max, torch.tensor(float(i))
            self.shells.append(dict(q=q, f=f, first=first, x=2 * torch.stack(torch.broadcast_tensors(*inputs), -1) - 1))

    def physical(self):
        return tuple(self.parameters_())

    def rescale(self, p):
        """Weights of the residuals for the parameters p; none here."""

    def losses(self, data, error, snr):
        """chi2 of the data and the mean square of the residual of the equation."""
        p, fields = self.physical(), self.fields()
        residuals = self.residuals(fields, p)
        last = [self.mean(u[-1]) - (self.mean(r[-1]) if self.observe == "integral" else 0) for u, r in zip(fields, residuals)]
        echo = p[-1] * torch.cat([torch.ones(1)] + last)
        model = echo if snr is None else rician_mean(echo, 1 / snr)
        chi2 = torch.sum(((model - data) / error) ** 2)
        return chi2, self.size(residuals)

    def scaled(self, residuals):
        """One vector of all residuals."""
        return torch.cat([(r * s.get("scale", 1.0)).reshape(-1) for r, s in zip(residuals, self.shells)])

    def size(self, residuals):
        return self.scaled(residuals).pow(2).mean()


class HomogeneousFPINN(EchoFPINN):
    names, STEP = ("lnD", "alpha", "beta", "S0"), (0.2, 0.05, 0.1)

    def __init__(self, start, width=30, depth=3, dt=0.5, observe="integral", sensitivities=False):
        super().__init__(start, LOW, HIGH, (np.exp(start[0]), start[1], start[2]), dt, observe)
        self.net = mlp(5, width, depth, 4 if sensitivities else 1)

    def fields(self, outputs=None):
        """S(t) of every shell, one row per time."""
        outputs = [self.net(s["x"]) for s in self.shells] if outputs is None else outputs
        return [torch.exp(-s["first"] * torch.nn.functional.softplus(y[..., 0]) / np.log(2)) for s, y in zip(self.shells, outputs)]

    @staticmethod
    def mean(u):
        return u

    def residuals(self, fields, p):
        lnD, alpha, beta, _ = p
        out = []
        for s, S in zip(self.shells, fields):
            rate = torch.exp(lnD) * s["q"] ** beta * Q_REF ** (2 - beta) * T_REF ** (1 - alpha)
            f = torch.nn.functional.pad(s["f"][1:-1] ** beta, (1, 1))               # f = 0 at both ends
            out.append((S - 1 + rate * (trapezoid_weights(alpha, len(f), self.dt) @ (f[:, None] * S)))[1:])
        return out


class LayerFPINN(EchoFPINN):
    """m = |m| exp(i phase) at the points x = j P / (2 count + 1); m(-x) is the complex conjugate of m(x).

    The fields are the 2 count + 1 real coefficients of m in the basis of src/layers.py. Inputs besides those of the
    homogeneous voxel: cos(2 pi x / P) and the layer, +1 or -1.

    The equation is stiff: A is large for the short waves, so a small error of m gives a large residual there. Every
    residual is divided by 1 + D (k_n - q(t))^2 t^alpha / Gamma(1 + alpha) for given parameters (`rescale`), which turns it
    into an estimate of the error of m.
    """
    names, STEP = ("lnD1", "lnD2", "lnP", "alpha", "S0"), (0.3, 0.3, 0.2, 0.05)

    def __init__(self, start, width=40, depth=3, dt=0.5, observe="integral", sensitivities=False, count=6, fraction=0.5):
        D = 1 / (fraction / np.exp(start[0]) + (1 - fraction) / np.exp(start[1]))
        super().__init__(start, LAYER_LOW, LAYER_HIGH, (D, start[3], 2.0), dt, observe)
        self.count, self.fraction = count, fraction
        self.net = mlp(7, width, depth, 10 if sensitivities else 2)
        n, x = torch.arange(-count, count + 1), torch.arange(count + 1) / (2 * count + 1)
        self.sine = torch.sin(2 * np.pi * x)
        angle = 2 * np.pi * n[:, None] * x
        both = torch.where(x > 0, 2.0, 1.0) / (2 * count + 1)
        self.cosines, self.sines = both * torch.cos(angle), both * torch.sin(angle)   # m_n = mean of m exp(-i k_n x)
        self.n, self.lag = n.to(x.dtype), (n[:, None] - n).abs()
        extra = torch.stack([torch.cos(2 * np.pi * x), torch.where(x < fraction / 2, 1.0, -1.0)], -1)
        for s in self.shells:
            a = s["x"][:, :, None, :]
            s["x"] = torch.cat([a.expand(-1, -1, count + 1, -1), extra.expand(*a.shape[:2], -1, -1)], -1)
        self.rescale(start)

    def rescale(self, p):
        lnD1, lnD2, lnP, alpha = (float(v) for v in p[:4])
        D = T_REF ** (1 - alpha) / (self.fraction / np.exp(lnD1) + (1 - self.fraction) / np.exp(lnD2))
        for s in self.shells:
            g = 2 * np.pi * self.n / np.exp(lnP) - (s["f"][1:, None] * s["q"])[..., None]
            time = self.dt * torch.arange(1, len(s["f"]))[:, None, None]
            s["scale"] = 1 / (1 + D * g ** 2 * time ** alpha / gamma(1 + alpha))

    def fields(self, outputs=None):
        out = []
        for i, s in enumerate(self.shells):
            y, E = self.net(s["x"]) if outputs is None else outputs[i], s["first"][..., None]
            size = torch.exp(-E * torch.nn.functional.softplus(y[..., 0]) / np.log(2))
            phase = self.sine * E / (1 + E) * y[..., 1]
            out.append((size * torch.cos(phase)) @ self.cosines.T + (size * torch.sin(phase)) @ self.sines.T)
        return out

    def mean(self, u):
        return u[..., self.count]

    def residuals(self, fields, p):
        lnD1, lnD2, lnP, alpha, _ = p
        a, b, j = torch.exp(-lnD1), torch.exp(-lnD2), torch.arange(1, 2 * self.count + 1)
        c = torch.cat([(self.fraction * a + (1 - self.fraction) * b)[None],
                       (a - b) * torch.sin(np.pi * j * self.fraction) / (np.pi * j)])
        R = torch.linalg.inv(c[self.lag]) * T_REF ** (1 - alpha)
        k = 2 * np.pi * self.n * torch.exp(-lnP)
        one, out = (self.n == 0).to(k.dtype), []
        for s, m in zip(self.shells, fields):
            g = k - (s["f"][:, None] * s["q"])[..., None]
            source = g * ((g * m) @ R)
            W = trapezoid_weights(alpha, len(source), self.dt)
            out.append((m - one + (W @ source.reshape(len(W), -1)).view_as(m))[1:])
        return out


def lbfgs(parameters, loss, iterations):
    """L-BFGS with a line search, restarted with an empty history if it stops early. Returns the iterations done."""
    parameters, done = list(parameters), 0
    while done < iterations:
        opt = torch.optim.LBFGS(parameters, lr=1.0, max_iter=iterations - done, history_size=50, tolerance_grad=1e-10,
                                tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            value = loss()
            value.backward()
            return value
        opt.step(closure)
        n = opt.state[opt._params[0]]["n_iter"]
        done += n
        if n < 20:
            break
    return done


def data_error(data, snr):
    return expected(data, snr)[1] / np.sqrt(images(DELTAS))


def results(model, p, chi2, residual, iterations):
    values = {(k[2:] if k.startswith("ln") else k): float(np.exp(v) if k.startswith("ln") else v) for k, v in zip(model.names, p)}
    return dict(**values, chi2=float(chi2), residual=float(residual), iterations=iterations)


def train_joint(model, data, snr, weight=1e7, warmup=300, iterations=3000):
    """The usual inverse fPINN: one loss, chi2 + weight * mean square residual, for the network and the parameters.

    data: b = 0 and the 16 means over the directions, in units of S0. It starts from the equation alone with fixed
    parameters. Returns the fitted parameters, chi2 and the RMS of the scaled residual.
    """
    error, data = torch.as_tensor(data_error(data, snr)), torch.as_tensor(data)
    fixed = [v.detach() for v in model.physical()]

    def total():
        chi2, pde = model.losses(data, error, snr)
        return chi2 + weight * pde

    done = lbfgs(model.net.parameters(), lambda: weight * model.size(model.residuals(model.fields(), fixed)), warmup)
    done += lbfgs(model.parameters(), total, iterations)
    with torch.no_grad():
        chi2, pde = model.losses(data, error, snr)
        return results(model, model.physical(), chi2, pde ** 0.5, done)


def train_gauss_newton(model, data, snr, warmup=600, inner=300, growth=1.0, steps=5, weight=1e7, history=None):
    """fPINN whose network never sees the data: it solves the equation and its derivatives with respect to the parameters.

    The idea of two levels (the network for the equation near p, the data only for p) is that of BiLO, Zhang, Xie, Lowengrub
    2025, arXiv:2404.17789, who move p by gradient descent together with the network. Here p moves by Gauss-Newton steps.

    The outputs N_0, N_1, ..., N_n stand for N(p + d) = N_0 + sum_i d_i N_i near the current parameters p. The loss is the
    mean square residual for p plus those of the sensitivity equations (derivatives of the residual along d_i, in units of
    model.STEP). So the network gives the 16 signals S and their derivatives J. Then the parameters make one Gauss-Newton
    step: weighted least squares with S + J d, |d| <= 2 STEP. The term (d / STEP)^2 is added to chi2; it damps the jumps
    that small errors of S cause in directions that the data hardly fix, and it vanishes at the solution. After the step
    N_0 moves to N(p + d) by a change of the last layer, and the training goes on.

    `inner` iterations follow the first step, `growth` times more every next one: the first steps are long and need little
    accuracy, the last ones are short. `history` (a list) collects the parameters after every step.
    """
    error, step, n = data_error(data, snr), torch.as_tensor(model.STEP), len(model.STEP)
    low, high = model.parameters_.low.numpy(), model.parameters_.high.numpy()
    p, unit, last = torch.stack([v.detach() for v in model.physical()]), torch.eye(n + 1)[:n], model.net[-1]
    size = last.out_features // (n + 1)
    if size * (n + 1) != last.out_features:
        raise ValueError("the network has no outputs for the sensitivities")

    def evaluate():
        """Residual and signals for p, and their derivatives, one row per parameter."""
        outputs = [model.net(s["x"]).unflatten(-1, (n + 1, size)) for s in model.shells]

        def solution(q, *y):
            fields = model.fields(y)
            residuals = model.residuals(fields, tuple(q))
            signals = [model.mean(u[-1] - r[-1]) for u, r in zip(fields, residuals)]
            return model.scaled(residuals), torch.cat(signals)

        now = (p, *(y[..., 0, :] for y in outputs))
        (r, S), (dr, dS) = torch.func.vmap(lambda *v: torch.func.jvp(solution, now, v))(
            unit, *(torch.movedim(y[..., 1:, :], -2, 0) for y in outputs))
        return r[0], S[0], dr, dS

    def loss():
        r, _, dr, _ = evaluate()
        return weight * ((r ** 2).mean() + ((step[:, None] * dr) ** 2).mean(1).sum())

    done = 0
    for k in range(steps + 1):
        done += lbfgs(model.net.parameters(), loss, int(inner * growth ** (k - 1)) if k else warmup)
        with torch.no_grad():
            r, S, _, J = (v.numpy() for v in evaluate())
        old = p.numpy().copy()
        box = np.append(2 * np.array(model.STEP), 1.0)
        lower, upper = np.maximum(low, old - box), np.minimum(high, old + box)

        def misfit(v):
            return (expected(v[-1] * np.append(1, S + (v[:-1] - old[:-1]) @ J), snr)[0] - data) / error

        fit = least_squares(lambda v: np.append(misfit(v), (v[:-1] - old[:-1]) / model.STEP), np.clip(old, lower + 1e-9, upper - 1e-9),
                            bounds=(lower, upper), x_scale=np.append(model.STEP, 0.01))
        p = torch.as_tensor(fit.x)
        out = results(model, fit.x, np.sum(misfit(fit.x) ** 2), np.sqrt(np.mean(r ** 2)), done)
        if history is not None:
            history.append(out)
        with torch.no_grad():
            d = p[:n] - torch.as_tensor(old[:n])
            last.weight[:size] += torch.tensordot(d, last.weight[size:].unflatten(0, (n, size)), 1)
            last.bias[:size] += torch.tensordot(d, last.bias[size:].unflatten(0, (n, size)), 1)
        model.rescale(fit.x)
    return out
