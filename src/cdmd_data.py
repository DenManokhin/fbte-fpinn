"""One slice of a CDMD subject (Tian et al. 2022): magnitude and real-valued images, tissue labels, noise level."""
import gzip
import os
import struct

import numpy as np
from scipy.optimize import brentq

from src.cdmd import B0_IMAGES, BVALS, DELTAS, DIRECTIONS, rician_moments
from src.gonzo import read_nifti

# Labels of FreeSurfer aparc+aseg
TISSUES = {"white matter": lambda s: np.isin(s, (2, 41)) | ((s >= 251) & (s <= 255)),
           "cortex": lambda s: (s >= 1000) & (s < 3000),
           "deep grey matter": lambda s: np.isin(s, (10, 11, 12, 13, 26, 49, 50, 51, 52, 58)),
           "CSF": lambda s: np.isin(s, (4, 14, 15, 24, 43))}


def read_slice(path, z):
    """[:, :, z, :] of a float32 .nii.gz, read volume by volume so that the 4D array never is in memory."""
    with gzip.open(path, "rb") as fh:
        head = fh.read(352)
        order = "<" if struct.unpack("<i", head[:4])[0] == 348 else ">"
        dim = struct.unpack(order + "8h", head[40:56])
        code = struct.unpack(order + "h", head[70:72])[0]
        offset, slope, inter = struct.unpack(order + "3f", head[108:120])
        if code != 16 or slope not in (0.0, 1.0) or inter != 0.0:
            raise ValueError(f"{path}: expected unscaled float32")
        nx, ny, nz, nt = dim[1:5]
        fh.read(int(offset) - 352)
        size, out = 4 * nx * ny, np.empty((nx, ny, nt))
        for t in range(nt):
            volume = fh.read(size * nz)
            out[..., t] = np.frombuffer(volume, order + "f4", nx * ny, z * size).reshape((nx, ny), order="F")
    return out


def shell_index(prefix):
    """Volumes of b = 0 and of every (Delta, b), in the order of src/cdmd.py."""
    b, delta = np.loadtxt(prefix + ".bval"), np.loadtxt(prefix + ".delta")
    index = [np.flatnonzero(b == 0)] + [np.flatnonzero((delta == d) & (np.abs(b - 1000 * v) < 1)) for d in DELTAS for v in BVALS[d]]
    counts = [B0_IMAGES] + [n for d in DELTAS for n in DIRECTIONS[d]]
    if [len(i) for i in index] != counts:
        raise ValueError(f"{prefix}: unexpected numbers of volumes {[len(i) for i in index]}")
    return index


def load(root, subject, z):
    """Means over the volumes of every shell (voxels x 17) for both kinds of images, labels and noise estimates."""
    prefix = {kind: os.path.join(root, subject, kind, f"{subject}_{kind}") for kind in ("dwi", "dwi_real")}
    index = shell_index(prefix["dwi"])
    if any(not np.array_equal(a, b) for a, b in zip(index, shell_index(prefix["dwi_real"]))):
        raise ValueError("the magnitude and the real-valued images have different volumes")
    mask = read_nifti(prefix["dwi"] + "_brainmask.nii.gz")[0][:, :, z] > 0
    mask &= read_nifti(prefix["dwi_real"] + "_brainmask.nii.gz")[0][:, :, z] > 0
    labels = read_nifti(prefix["dwi"] + "_aparc+aseg.nii.gz")[0][:, :, z]
    out = {}
    for kind, path in prefix.items():
        image = read_slice(path + ".nii.gz", z)
        out[kind] = np.stack([image[..., i].mean(-1) for i in index], -1)
        out[kind + "_sd0"] = image[..., index[0]].std(-1, ddof=1)
    keep = mask & (out["dwi"][..., 0] > 0) & (out["dwi_real"][..., 0] > 0)
    tissue = np.full(mask.shape, "other", dtype=object)
    for name, member in TISSUES.items():
        tissue[member(labels)] = name
    return dict(keep=keep, tissue=tissue, **out)


def sigma_from_floor(level):
    """Noise SD of one channel from the mean magnitude where the signal is zero."""
    return level / np.sqrt(np.pi / 2)


def sigma_from_pair(magnitude, real, shells=slice(-3, None)):
    """Noise SD that turns the mean real-valued signal of the last shells into the mean magnitude; nan if there is none."""
    m, r = np.mean(magnitude[shells]), np.maximum(real[shells], 0)
    f = lambda s: np.mean(rician_moments(r, s)[0]) - m
    top = 2 * m
    return brentq(f, 1e-3 * m, top) if m > 0 and f(1e-3 * m) < 0 < f(top) else np.nan
