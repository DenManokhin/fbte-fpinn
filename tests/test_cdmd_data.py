"""Checks of the CDMD reader and of script 24 on a synthetic subject.  Run: python -m pytest tests"""
import gzip
import importlib
import struct

import numpy as np
import pytest

from src.cdmd import BVALS, DELTAS, DIRECTIONS, curve
from src.cdmd_data import load, read_slice, sigma_from_floor, sigma_from_pair

study = importlib.import_module("24_sub005_noise_floor")
SIGMA, S0, SHAPE = 8.0, 200.0, (8, 6, 3)
TRUTH = {"cortex": (0.8, 0.9, 1.9)}


def write(path, data, code, dtype):
    dim = (data.ndim, *data.shape, *(1,) * (7 - data.ndim))
    head = bytearray(352)
    head[:4], head[40:56], head[70:72] = struct.pack("<i", 348), struct.pack("<8h", *dim), struct.pack("<h", code)
    head[76:108], head[108:120] = struct.pack("<8f", *[2.0] * 8), struct.pack("<3f", 352.0, 1.0, 0.0)
    with gzip.open(path, "wb", compresslevel=1) as fh:
        fh.write(bytes(head) + data.astype(dtype).tobytes(order="F"))


@pytest.fixture(scope="module")
def subject(tmp_path_factory):
    """Slice 1: rows 0-2 cortex (fractional diffusion), 3-5 free water, 6-7 air outside the brain mask."""
    root = tmp_path_factory.mktemp("cdmd")
    rng = np.random.default_rng(5)
    counts = np.concatenate([[50]] + [DIRECTIONS[d] for d in DELTAS])
    b = np.repeat(np.concatenate([[0]] + [1000 * BVALS[d] for d in DELTAS]), counts)
    delta = np.repeat([0.0] + [d for d in DELTAS for _ in range(8)], counts)
    water = np.concatenate([[1.0]] + [np.exp(-3.0 * BVALS[d]) for d in DELTAS])
    signal = np.zeros(SHAPE + (len(b),))
    signal[:3] = S0 * np.repeat(curve("exact", DELTAS, *TRUTH["cortex"]), counts)
    signal[3:6] = S0 * np.repeat(water, counts)
    noisy = signal + SIGMA * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape))
    labels, mask = np.zeros(SHAPE, int), np.zeros(SHAPE, int)
    labels[:3], labels[3:6], mask[:6] = 1005, 4, 1
    for kind, data in (("dwi", np.abs(noisy)), ("dwi_real", noisy.real)):
        folder = root / "sub_005" / kind
        folder.mkdir(parents=True)
        prefix = str(folder / f"sub_005_{kind}")
        write(prefix + ".nii.gz", data, 16, "<f4")
        write(prefix + "_brainmask.nii.gz", mask, 4, "<i2")
        write(prefix + "_aparc+aseg.nii.gz", labels, 8, "<i4")
        np.savetxt(prefix + ".bval", b)
        np.savetxt(prefix + ".delta", delta)
    return root, np.abs(noisy)


def test_slice_is_read_in_the_right_order(subject):
    root, magnitude = subject
    assert np.allclose(read_slice(root / "sub_005/dwi/sub_005_dwi.nii.gz", 1), magnitude[:, :, 1], rtol=1e-6)


def test_noise_level_from_csf_and_from_both_images(subject):
    noise = study.noise_levels(load(str(subject[0]), "sub_005", 1))
    assert noise["csf_voxels"] == 18 and noise["air_voxels"] == 12
    assert sigma_from_floor(noise["csf"]) == pytest.approx(SIGMA, rel=0.03)
    assert sigma_from_floor(noise["air"]) == pytest.approx(SIGMA, rel=0.05)       # 12 voxels only: SD 1.3 %
    assert np.nanmedian(noise["sigma"]) == pytest.approx(SIGMA, rel=0.05)
    assert np.isnan(sigma_from_pair(np.full(17, 1.0), np.full(17, 5.0)))


def test_floor_in_the_model_gives_the_orders_of_the_real_valued_images(subject):
    data = load(str(subject[0]), "sub_005", 1)
    jobs = [("v", "cortex", {k: data[k][x, y] for k in ("dwi", "dwi_real")}, SIGMA, 0.0)
            for x in range(2) for y in range(6)]
    rows = [r for job in jobs for r in study.one_voxel(job)]
    mean = lambda method, key: np.mean([r[key] for r in rows if r["method"] == method])
    D, alpha, beta = TRUTH["cortex"]
    for method in ("real, exact", "magnitude, exact, floor", "magnitude, exact, floor, b up to 6"):
        assert mean(method, "alpha") == pytest.approx(alpha, abs=0.012), method
        assert mean(method, "beta") == pytest.approx(beta, abs=0.04), method
        assert mean(method, "alpha_change") == pytest.approx(0, abs=0.02), method
    assert mean("magnitude, delta/3, floor ignored", "alpha_change") < -0.03
    assert abs(mean("real, delta/3", "alpha_change")) < 0.03


def test_script_writes_its_tables(subject, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["24", "--data-dir", str(subject[0]), "--slice", "1", "--voxels", "16", "--jobs", "2",
                                     "--results-dir", str(tmp_path)])
    study.main()
    out = tmp_path / "24_sub005_noise_floor"
    assert (out / "noise_floor.png").stat().st_size > 10_000
    text = (out / "summary.md").read_text()
    assert "nan" not in text.split("## 4.")[0]
    print(text)
