"""Gonzo data set (doi 10.5281/zenodo.14266867, CC BY 4.0): download of single files and a NIfTI-1 reader.

The archives are not downloaded: the needed members are read from the remote ZIP files with HTTP Range requests,
and zipfile checks their CRC.
"""
import gzip
import io
import os
import struct
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np

URL = "https://zenodo.org/records/14266867/files/{}?download=1"
SESSIONS = (1, 2, 3, 4, 5)
SEG = "mri_processed_data/sub-01/segmentations/sub-01_seg-{}.nii.gz"
FILES = {
    "mri-dataset.zip": ["mri_dataset/timetable.tsv"],
    "mri-processed.zip":
        [f"mri_processed_data/sub-01/concentrations/sub-01_ses-{s:02d}_concentration.nii.gz" for s in SESSIONS]
        + [SEG.format(k) for k in ("aseg_refined", "csf_binary", "csf-aseg", "csf-aparc+aseg")]
        + ["mri_processed_data/sub-01/registered/sub-01_ses-01_dDTI_MD_registered.nii.gz"],
}


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP Range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with self._get(0, 0) as r:
            if r.status != 206:
                raise OSError("the server ignores Range requests")
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, first, last):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        for wait in (5, 20, 60, None):               # Zenodo sometimes answers 504
            try:
                return urllib.request.urlopen(request, timeout=120)
            except urllib.error.HTTPError as e:
                if e.code < 500 or wait is None:
                    raise
                time.sleep(wait)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        with self._get(self.pos, self.pos + n - 1) as r:
            data = r.read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(folder):
    """Fetch the members of FILES that are not in `folder` yet; returns the number of bytes fetched."""
    fetched = 0
    for archive, names in FILES.items():
        missing = [n for n in names if not os.path.exists(os.path.join(folder, n))]
        if not missing:
            continue
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(URL.format(archive)), buffer_size=1 << 23)) as z:
            for name in missing:
                path = os.path.join(folder, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                data = z.read(name)
                with open(path + ".part", "wb") as fh:
                    fh.write(data)
                os.replace(path + ".part", path)
                fetched += len(data)
                print(f"{name}: {len(data) / 1e6:.1f} MB", flush=True)
    return fetched


def read_nifti(path):
    """Array (float32, or the stored integers if there is no scaling) and voxel size in mm."""
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    order = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(order + "8h", raw[40:56])
    code = struct.unpack(order + "h", raw[70:72])[0]
    voxel = struct.unpack(order + "8f", raw[76:108])[1:4]
    offset, slope, inter = struct.unpack(order + "3f", raw[108:120])
    dtype = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}[code]
    shape = [n for n in dim[1:dim[0] + 1] if n > 1]
    data = np.frombuffer(raw, np.dtype(dtype).newbyteorder(order), int(np.prod(shape)), int(offset))
    data = data.reshape(shape, order="F")
    if slope not in (0.0, 1.0) or inter != 0.0:
        data = data * np.float32(slope) + np.float32(inter)
    if data.dtype.kind == "f":
        data = data.astype(np.float32)
    return data, np.array(voxel)
