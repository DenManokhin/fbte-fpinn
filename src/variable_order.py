"""FBTE with a spatially varying time order alpha(x): operators, FDM solver and residual.

The Caputo derivative at node x_i has its own order alpha_i = alpha(x_i):

    D_t^{alpha_i} u =  C x v - R u + D d^beta u/d|x|^beta
    D_t^{alpha_i} v = -C x u - R v + D d^beta v/d|x|^beta

Each node uses the L1 scheme (eq. 12) with its own weights, so with a constant alpha everything
reduces to src/matrices.py, src/fdm_solver.py and src/physics.py::fbte_residual.
"""
import numpy as np
import torch
from scipy.linalg import lu_factor, lu_solve
from scipy.special import gamma

from src.matrices import get_riesz_matrix_np


def l1_weights_field_np(n_time, alpha_nodes, dt):
    """L1 weights b_k for every node, shape (N_SPACE, N_TIME); row i equals get_l1_weights(n, alpha_i, dt)."""
    a = np.asarray(alpha_nodes, dtype=np.float64)[:, None]
    k = np.arange(n_time)[None, :]
    b = np.power(k + 1.0, 1.0 - a) - np.power(k, 1.0 - a)
    return b / (gamma(2.0 - a) * dt ** a)


def solve_fdm_field(alpha_nodes, beta, p, u0, v0=None):
    """Implicit L1/Riesz scheme of src/fdm_solver.py with alpha given per spatial node.

    alpha_nodes: (N_SPACE,) orders; u0, v0: initial profiles on the grid (v0 = 0 if None).
    Returns u, v of shape (N_TIME, N_SPACE). The orders at the two Dirichlet nodes have no effect.
    """
    n_s, n_t = p["N_SPACE"], p["N_TIME"]
    dt = (p["T_RANGE"][1] - p["T_RANGE"][0]) / (n_t - 1)
    dx = (p["X_RANGE"][1] - p["X_RANGE"][0]) / (n_s - 1)
    x = np.linspace(p["X_RANGE"][0], p["X_RANGE"][1], n_s)

    S = get_riesz_matrix_np(n_s, beta, dx)
    b = l1_weights_field_np(n_t, alpha_nodes, dt)

    op = np.diag(b[:, 0]) - p["DIFFUSION"] * S + p["RELAX"] * np.eye(n_s)
    cpl = np.diag(p["COUPLING_CONST"] * x)
    lhs = np.block([[op, -cpl], [cpl, op]])
    for r in (0, n_s - 1, n_s, 2 * n_s - 1):
        lhs[r, :] = 0
        lhs[r, r] = 1
    lu_piv = lu_factor(lhs)

    u = np.zeros((n_t, n_s))
    v = np.zeros((n_t, n_s))
    u[0] = u0
    v[0] = 0.0 if v0 is None else v0
    u[0, [0, -1]] = v[0, [0, -1]] = 0.0

    # History weights w_k = b_{k-1} - b_k (k < n) and w_n = b_{n-1}, per node
    w_full = b[:, :-1] - b[:, 1:]  # (N_SPACE, N_TIME-1): w_full[:, k-1] = b_{k-1} - b_k
    for n in range(1, n_t):
        w = w_full[:, :n].copy()
        w[:, n - 1] = b[:, n - 1]
        # state[n-k] for k = 1..n is u[n-1::-1]
        hist_u = np.einsum("ik,ki->i", w, u[n - 1::-1])
        hist_v = np.einsum("ik,ki->i", w, v[n - 1::-1])
        rhs = np.concatenate([hist_u, hist_v])
        rhs[[0, n_s - 1, n_s, 2 * n_s - 1]] = 0.0
        sol = lu_solve(lu_piv, rhs)
        u[n], v[n] = sol[:n_s], sol[n_s:]
    return u, v


def torch_l1_matrix_field(n, orders, dt):
    """L1 matrices for every node, shape (N_SPACE, n, n); [i] equals torch_l1_matrix(n, orders[i], dt).

    Differentiable with respect to orders.
    """
    orders = torch.as_tensor(orders)
    dtype, dev = orders.dtype, orders.device
    a = orders.reshape(-1, 1)
    k = torch.arange(n, dtype=dtype, device=dev)
    b_k = torch.pow(k + 1, 1.0 - a) - torch.pow(k, 1.0 - a)  # (N_SPACE, n)
    scale = 1.0 / (dt ** a * torch.exp(torch.lgamma(2.0 - a)))  # (N_SPACE, 1)

    idx = torch.arange(n, device=dev)
    m = idx[:, None] - idx[None, :]
    m_safe = m.clamp(min=1, max=n - 1)
    diffs = b_k[:, m_safe] - b_k[:, m_safe - 1]  # (N_SPACE, n, n)
    first_col = (-b_k[:, (idx - 1).clamp(min=0)])[:, :, None].expand(-1, n, n)
    zero = torch.zeros((), dtype=dtype, device=dev)
    diag = b_k[:, :1, None].expand(-1, n, n)

    mat = torch.where(m == 0, diag, zero)
    mat = torch.where((m > 0) & (idx[None, :] > 0), diffs, mat)
    mat = torch.where((idx[None, :] == 0) & (idx[:, None] > 0), first_col, mat)
    mat = torch.where(idx[:, None] == 0, zero, mat)
    return mat * scale[:, :, None]


def fbte_residual_field(u, v, x, M_t_field, M_s, p):
    """Residual of the FBTE with alpha(x) on a (N_TIME, N_SPACE) grid; M_t_field from torch_l1_matrix_field."""
    u_t = torch.einsum("inm,mi->ni", M_t_field, u)
    v_t = torch.einsum("inm,mi->ni", M_t_field, v)
    u_riesz = u @ M_s.T
    v_riesz = v @ M_s.T
    c = p["COUPLING_CONST"]
    res_u = u_t - c * x * v + p["RELAX"] * u - p["DIFFUSION"] * u_riesz
    res_v = v_t + c * x * u + p["RELAX"] * v - p["DIFFUSION"] * v_riesz
    return res_u, res_v
