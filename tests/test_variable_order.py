"""Checks of the alpha(x) operators against the constant-order ones (src/variable_order.py)."""
import numpy as np
import torch

from src.fdm_solver import FDMSolver
from src.matrices import get_l1_weights, torch_l1_matrix, torch_riesz_matrix
from src.physics import PARAMS, INVERSE_GRID, gaussian_ic, interior_mask
from src.variable_order import (fbte_residual_field, l1_weights_field_np, solve_fdm_field,
                                torch_l1_matrix_field)

DTYPE = torch.float64
P = {**PARAMS, **INVERSE_GRID}


def grid(p):
    x = np.linspace(*p["X_RANGE"], p["N_SPACE"])
    dt = (p["T_RANGE"][1] - p["T_RANGE"][0]) / (p["N_TIME"] - 1)
    return x, dt


def test_l1_weights_field_rows():
    _, dt = grid(P)
    alphas = np.array([0.3, 0.8, 0.95])
    b = l1_weights_field_np(P["N_TIME"], alphas, dt)
    for i, a in enumerate(alphas):
        assert np.allclose(b[i], get_l1_weights(P["N_TIME"], a, dt))


def test_torch_l1_field_matches_constant():
    _, dt = grid(P)
    alphas = torch.tensor([0.2, 0.55, 0.8], dtype=DTYPE)
    M = torch_l1_matrix_field(P["N_TIME"], alphas, dt)
    for i in range(3):
        ref = torch_l1_matrix(P["N_TIME"], alphas[i].item(), dt, torch.device("cpu"), dtype=DTYPE)
        assert torch.allclose(M[i], ref, atol=1e-12)


def test_fdm_field_constant_alpha_matches_fdm_solver():
    x, _ = grid(P)
    u_ref, v_ref = FDMSolver(P).solve()[2:]
    u, v = solve_fdm_field(np.full(P["N_SPACE"], P["ALPHA"]), P["BETA"], P, gaussian_ic(x))
    assert np.allclose(u, u_ref, atol=1e-12) and np.allclose(v, v_ref, atol=1e-12)


def test_fdm_field_has_zero_residual():
    x, dt = grid(P)
    alpha = 0.6 + 0.3 / (1 + np.exp(-(x - 0.2) / 0.1))
    u, v = solve_fdm_field(alpha, P["BETA"], P, gaussian_ic(x))
    u_t, v_t = torch.tensor(u), torch.tensor(v)
    M_t = torch_l1_matrix_field(P["N_TIME"], torch.tensor(alpha), dt)
    M_s = torch_riesz_matrix(P["N_SPACE"], P["BETA"], 2.0, torch.device("cpu"), dtype=DTYPE)
    xx = torch.tensor(np.broadcast_to(x, u.shape).copy())
    ru, rv = fbte_residual_field(u_t, v_t, xx, M_t, M_s, P)
    mask = interior_mask(u_t)
    assert (ru * mask).abs().max() < 1e-10 and (rv * mask).abs().max() < 1e-10
