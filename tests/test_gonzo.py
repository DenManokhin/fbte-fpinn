import gzip
import http.server
import importlib
import io
import struct
import threading
import zipfile

import numpy as np
import pytest

from src import gonzo

script = importlib.import_module("19_gonzo_profiles")


def write_nifti(path, data, voxel=(1.0, 1.0, 1.0), slope=1.0, inter=0.0):
    code = {"uint8": 2, "int16": 4, "int32": 8, "float32": 16, "float64": 64}[data.dtype.name]
    h = bytearray(352)
    h[0:4] = struct.pack("<i", 348)
    h[40:56] = struct.pack("<8h", 3, *data.shape, 1, 1, 1, 1)
    h[70:72] = struct.pack("<h", code)
    h[76:108] = struct.pack("<8f", 1.0, *voxel, 0, 0, 0, 0)
    h[108:120] = struct.pack("<3f", 352.0, slope, inter)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=1) as fh:
        fh.write(bytes(h) + data.tobytes(order="F"))


def test_read_nifti(tmp_path):
    a = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    write_nifti(tmp_path / "a.nii.gz", a, (0.5, 1.0, 2.0))
    data, voxel = gonzo.read_nifti(tmp_path / "a.nii.gz")
    assert np.array_equal(data, a) and np.allclose(voxel, (0.5, 1.0, 2.0))
    write_nifti(tmp_path / "b.nii.gz", a, slope=0.1, inter=2.0)
    assert np.allclose(gonzo.read_nifti(tmp_path / "b.nii.gz")[0], 0.1 * a + 2, atol=1e-6)


def test_download_reads_single_members(tmp_path, monkeypatch):
    archive = io.BytesIO()
    noise = np.random.default_rng(0).bytes(200_000)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("big.bin", noise)
        z.writestr("folder/wanted.txt", "wanted")
    body, sent = archive.getvalue(), []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            first, last = (int(v) for v in self.headers["Range"][6:].split("-"))
            part = body[first:last + 1]
            sent.append(len(part))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{first + len(part) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        monkeypatch.setattr(gonzo, "URL", f"http://127.0.0.1:{server.server_port}/{{}}")
        monkeypatch.setattr(gonzo, "FILES", {"a.zip": ["folder/wanted.txt"]})
        assert gonzo.download(tmp_path) == 6
        assert (tmp_path / "folder/wanted.txt").read_text() == "wanted"
        requests = len(sent)
        assert gonzo.download(tmp_path) == 0 and len(sent) == requests
    finally:
        server.shutdown()


def test_block_covariance_independent_and_correlated_noise():
    rng = np.random.default_rng(1)
    B, n = 400, 25
    blocks, bins = np.repeat(np.arange(B), n), np.zeros(B * n, int)
    white = rng.standard_normal(B * n)
    mean, cov = script.block_covariance(white, bins, blocks, 1)
    assert mean[0] == pytest.approx(white.mean())
    assert np.sqrt(cov[0, 0]) == pytest.approx(1 / np.sqrt(B * n), rel=0.15)
    shared = np.repeat(rng.standard_normal(B), n)    # every block has its own shift
    cov = script.block_covariance(np.stack([white + shared, shared], 1), bins, blocks, 1)[1]
    assert np.sqrt(cov[0, 0]) == pytest.approx(np.sqrt((1 + 1 / n) / B), rel=0.15)
    assert cov[0, 1] == pytest.approx(1 / B, rel=0.3)


def test_profiles_of_a_synthetic_head(tmp_path, monkeypatch, capsys):
    """Sphere with a cortex, white matter, a ventricle and CSF outside; the concentration depends on the depth."""
    n = 90
    g = np.indices((n, n, n)) - (n - 1) / 2
    r = np.sqrt((g ** 2).sum(0))
    left = g[0] < 0
    aseg = np.where(r < 8, 4, np.where(r < 32, np.where(left, 2, 41), np.where(r < 35, np.where(left, 3, 42), 0)))
    csf = (r < 8) | ((r >= 34.5) & (r < 39))         # the outer half millimetre of the cortex is also in the CSF mask
    csf_aseg = np.where(csf, np.where(r < 8, 4, np.where(left, 3, 42)), 0)
    csf_aparc = np.where(csf, np.where(r < 8, 4, np.where(left, 1028, 2008)), 0)
    for key, data in {"aseg_refined": aseg, "csf_binary": csf, "csf-aseg": csf_aseg, "csf-aparc+aseg": csf_aparc}.items():
        write_nifti(tmp_path / gonzo.SEG.format(key), data.astype(np.int16))
    base = tmp_path / "mri_processed_data/sub-01"
    rng = np.random.default_rng(2)
    for s in gonzo.SESSIONS:
        c = np.where(csf, 1.0, np.exp(-np.maximum(34.5 - r, 0) / 5)) * (s > 1) + 0.05 * rng.standard_normal(r.shape)
        write_nifti(base / f"concentrations/sub-01_ses-{s:02d}_concentration.nii.gz", c.astype(np.float32))
    write_nifti(base / "registered/sub-01_ses-01_dDTI_MD_registered.nii.gz", np.full(r.shape, 8e-4, np.float32))
    (tmp_path / "mri_dataset").mkdir()
    (tmp_path / "mri_dataset/timetable.tsv").write_text("session\ttime\n")
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--data-dir", str(tmp_path), "--results-dir", str(out)])
    script.main()
    z = np.load(out / "covariance.npz")
    depth = z["edges"][:-1] + 0.5
    profile = z["all/mean"][2]
    assert np.allclose(profile[1:12], np.exp(-depth[1:12] / 5), atol=0.05)
    assert np.isnan(profile[-3:]).all() and np.isfinite(profile[:12]).all()
    assert np.isnan(np.diag(z["all/covariance"]).reshape(5, -1)[2]).tolist() == np.isnan(profile).tolist()
    assert "nan" not in (out / "summary.md").read_text() + (out / "profiles.csv").read_text()
    assert z["all/csf"][2] == pytest.approx(1.0, abs=0.01)
    assert z["frontal/count"].sum() > 0 and z["parietal/count"].sum() > 0 and "temporal/count" not in z
    assert {p.name for p in out.iterdir()} == {"summary.md", "profiles.csv", "covariance.npz", "profiles.png"}
