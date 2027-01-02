import numpy as np
import pytest
import torch

from src.cdmd import DELTAS, curve, expected, rician_moments
from src.layers import layer_modes
from src.signal_fpinn import HomogeneousFPINN, LayerFPINN, rician_mean, train_gauss_newton, train_joint

LAYERS = (2.0, 0.1, 20.0, 0.85)
START = (*np.log(LAYERS[:3]), LAYERS[3], 1.0)


@pytest.fixture(autouse=True)
def float64():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(before)


def tensors(values):
    return [torch.tensor(float(v)) for v in values]


def test_rician_mean_matches_numpy():
    S = np.array([0.0, 0.01, 0.1, 1.0])
    assert np.allclose(rician_mean(torch.tensor(S), 0.04).numpy(), rician_moments(S, 0.04)[0], atol=1e-14)


def test_discrete_solution_of_the_layers_has_zero_residual():
    model = LayerFPINN(START, dt=1.0)
    fields = [torch.tensor(layer_modes(d, *LAYERS, dt=1.0)[2]) for d in DELTAS]
    assert max(float(r.abs().max()) for r in model.residuals(fields, tensors(START))) < 1e-12
    assert max(float(r.abs().max()) for r in model.residuals(fields, tensors((*START[:3], 0.9, 1.0)))) > 1e-2


def test_discrete_solution_of_the_homogeneous_voxel_has_zero_residual():
    D, alpha = 0.8, 0.85                                          # layers with D1 = D2, beta = 2
    model = HomogeneousFPINN((np.log(D), alpha, 2.0, 1.0), dt=1.0)
    fields = [torch.tensor(layer_modes(d, D, D, 20.0, alpha, dt=1.0)[2][..., 6]) for d in DELTAS]
    assert max(float(r.abs().max()) for r in model.residuals(fields, tensors((np.log(D), alpha, 2.0, 1.0)))) < 1e-12


def test_fields_start_from_a_uniform_magnetisation():
    for u in LayerFPINN(START, dt=1.0).fields():
        assert np.allclose(u[0].detach().numpy(), np.eye(13)[6], atol=1e-14)
    for S in HomogeneousFPINN((0.0, 0.9, 1.9, 1.0), dt=1.0).fields():
        assert np.allclose(S[0].detach().numpy(), 1.0)


def test_steps_recover_the_parameters_without_scatter():
    truth = (0.83, 0.87, 1.86)
    data = expected(curve("exact", DELTAS, *truth), 23.0)[0]
    history = []
    model = HomogeneousFPINN((np.log(0.7), 0.8, 1.7, 1.0), width=20, depth=2, dt=1.0, sensitivities=True)
    r = train_gauss_newton(model, data, 23.0, warmup=300, inner=100, steps=4, history=history)
    assert len(history) == 5
    assert (r["D"], r["alpha"], r["beta"], r["S0"]) == pytest.approx((*truth, 1.0), abs=0.012)


def test_one_loss_fits_the_data():
    data = expected(curve("exact", DELTAS, 0.83, 0.87, 1.86), 23.0)[0]
    model = HomogeneousFPINN((np.log(0.7), 0.8, 1.7, 1.0), width=20, depth=2, dt=1.0)
    r = train_joint(model, data, 23.0, warmup=100, iterations=300)
    assert r["chi2"] < 20 and r["residual"] < 3e-3 and abs(r["alpha"] - 0.87) < 0.05


def test_network_without_sensitivities_is_refused():
    with pytest.raises(ValueError):
        train_gauss_newton(HomogeneousFPINN((0.0, 0.9, 1.9, 1.0), dt=1.0), np.ones(17), 23.0)
