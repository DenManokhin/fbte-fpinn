"""Depth profiles of a CSF tracer in a human brain (Gonzo data set) and how noisy they are.

Data: doi 10.5281/zenodo.14266867 (CC BY 4.0), one volunteer, intrathecal gadobutrol, five sessions. Only the needed
files are downloaded (about 0.15 GB of 6.6 GB). The depth of a voxel of the cerebral cortex or white matter is its
distance to the nearest voxel of the CSF over the cortex; voxels closer to the ventricles are left out. The layers are
1 mm thick. The lobe of a voxel is that of the cortex next to its nearest CSF voxel.

Noise of a layer mean: neighbouring voxels are correlated (interpolation, registration, real differences between
places), so SD / sqrt(N) is too small. The standard error is computed from blocks of 10, 20 and 30 mm. Layers that lie
in fewer than MIN_BLOCKS blocks of 20 mm are left out (NaN in covariance.npz): the folds of the cortex leave little
tissue that is far from the CSF.

NumPy and SciPy on the CPU. Usage: python 19_gonzo_profiles.py --data-dir <folder outside the repository>
Writes results/19_gonzo_profiles/{summary.md, profiles.csv, covariance.npz, profiles.png} (--results-dir to change).
"""
import argparse
import csv
import os
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.gonzo import SEG, SESSIONS, download, read_nifti

CORTEX, WHITE = (3, 42), (2, 41)                     # FreeSurfer labels, left and right
EDGES = np.arange(0.0, 26.0)                         # mm
MIN_BLOCKS = 10
SHOWN = (1, 3, 5, 7, 9, 11)                          # layers in the table of the summary
DEEP = 7.0                                           # mm; the first image shows hardly any tracer below this depth
LOBES = {"frontal": (3, 12, 14, 17, 18, 19, 20, 24, 27, 28, 32), "parietal": (8, 22, 25, 29, 31),
         "temporal": (1, 6, 7, 9, 15, 16, 30, 33, 34), "occipital": (5, 11, 13, 21), "cingulate": (2, 10, 23, 26),
         "insula": (35,)}                            # Desikan-Killiany atlas, label - 1000 (left) or - 2000 (right)


def table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def block_covariance(values, bins, blocks, n_bins):
    """Means over the bins and their covariance from blocks (ratio estimator); `values` may have several columns.

    Returns arrays of the length n_bins * columns, ordered by column and then by bin.
    """
    values = values.reshape(len(values), -1)
    _, blocks = np.unique(blocks, return_inverse=True)
    B = blocks.max() + 1
    index = blocks * n_bins + bins
    count = np.bincount(index, minlength=B * n_bins).reshape(B, n_bins).astype(float)
    total = np.maximum(count.sum(0), 1)
    means, scores = [], []
    for column in values.T:
        s = np.bincount(index, column, minlength=B * n_bins).reshape(B, n_bins)
        mean = s.sum(0) / total
        means.append(mean)
        scores.append((s - mean * count) / total)
    scores = np.hstack(scores)
    return np.hstack(means), scores.T @ scores * B / max(B - 1, 1)


def block_index(shape, voxel, size):
    """Number of the cube with the side `size` mm that each voxel belongs to."""
    parts = [np.floor(np.arange(n) * v / size).astype(np.int64) for n, v in zip(shape, voxel)]
    n = [p.max() + 1 for p in parts]
    return (parts[0][:, None, None] * n[1] + parts[1][None, :, None]) * n[2] + parts[2][None, None, :]


def geometry(folder):
    """Boolean mask of the used tissue voxels and, for each of them, depth, lobe and tissue; CSF masks by lobe."""
    aseg, voxel = read_nifti(os.path.join(folder, SEG.format("aseg_refined")))
    csf = read_nifti(os.path.join(folder, SEG.format("csf_binary")))[0] > 0
    csf_aseg = read_nifti(os.path.join(folder, SEG.format("csf-aseg")))[0]
    csf_aparc = np.rint(read_nifti(os.path.join(folder, SEG.format("csf-aparc+aseg")))[0]).astype(np.int32)
    tissue = np.isin(aseg, CORTEX + WHITE)
    outer = csf & np.isin(csf_aseg, CORTEX)          # CSF whose nearest labelled tissue is the cerebral cortex
    depth, nearest = distance_transform_edt(~outer, voxel, return_indices=True)
    other = csf & ~outer                             # ventricles, cisterns, CSF around the cerebellum
    # the refined segmentation and the CSF mask overlap by a few percent of the cortex: these voxels are left out
    keep = tissue & ~csf & (depth < distance_transform_edt(~other, voxel)) & (depth < EDGES[-1])
    depth = depth - voxel.min() / 2                  # from the face of the CSF voxel, not from its centre
    lobe_of = np.full(3000, -1)
    for k, labels in enumerate(LOBES.values()):
        lobe_of[[1000 + v for v in labels] + [2000 + v for v in labels]] = k
    csf_lobe = np.where(outer & (csf_aparc < 3000), lobe_of[np.clip(csf_aparc, 0, 2999)], -1)
    lobe = csf_lobe[tuple(n[keep] for n in nearest)]
    touching = outer & (distance_transform_edt(~tissue, voxel) <= 1.0)
    return keep, depth[keep], lobe, np.isin(aseg[keep], CORTEX), csf_lobe, touching, voxel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--results-dir", default=os.path.join("results", "19_gonzo_profiles"))
    a = parser.parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    download(a.data_dir)
    with open(os.path.join(a.data_dir, "mri_dataset", "timetable.tsv")) as fh:
        timetable = fh.read()

    keep, depth, lobe, cortex, csf_lobe, touching, voxel = geometry(a.data_dir)
    name = os.path.join(a.data_dir, "mri_processed_data/sub-01/concentrations/sub-01_ses-{:02d}_concentration.nii.gz")
    outer = csf_lobe >= 0
    tissue_c, csf_c, stats = [], [], []
    for s in SESSIONS:
        c = read_nifti(name.format(s))[0]
        v = c[keep]
        stats.append([s, f"{100 * np.mean(~np.isfinite(v)):.2f}", f"{100 * np.mean(v == 0):.2f}",
                      f"{100 * np.mean(v < 0):.2f}"]
                     + [f"{q:.4f}" for q in np.nanpercentile(v, (0.1, 5, 50, 95, 99.9))]
                     + [f"{q:.3f}" for q in np.nanpercentile(c[outer], (5, 50, 95))])
        tissue_c.append(v)
        csf_c.append(c[outer])
    tissue_c, csf_c = np.array(tissue_c).T, np.array(csf_c).T
    good = np.isfinite(tissue_c).all(1)              # the same voxels in all sessions
    good_csf = np.isfinite(csf_c).all(1)
    bins = np.digitize(depth, EDGES) - 1
    n_bins = len(EDGES) - 1
    md = ["# Gonzo data set: concentration profiles by depth and their noise\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, numpy "
          f"{np.__version__}, CPU. Voxel {' x '.join(f'{v:.3g}' for v in voxel)} mm, {good.sum()} tissue voxels used, "
          f"{100 * np.mean(~good):.2f} % left out because a session has no value.\n",
          "Timetable (seconds from the injection):\n", "```", timetable.strip(), "```\n",
          "## Values in the maps, mmol/l\n",
          table(stats, ["session", "NaN, %", "zero, %", "negative, %", "tissue 0.1 %", "5 %", "median", "95 %", "99.9 %",
                        "CSF 5 %", "CSF median", "CSF 95 %"])]

    # `cortex` and `white matter` at the same depth show whether the tissue matters and not only the depth
    regions = {"all": np.ones(len(depth), bool), "cortex": cortex, "white matter": ~cortex,
               **{k: lobe == i for i, k in enumerate(LOBES) if (lobe == i).any()}}
    csf_region = {k: csf_lobe[outer] == list(LOBES).index(k) if k in LOBES else np.ones(outer.sum(), bool)
                  for k in regions}
    touch = touching[outer]
    later = [i for i, s in enumerate(SESSIONS) if s > 1]
    rows = []
    csf_mean, csf_near = {}, {}
    for r, m in csf_region.items():
        csf_mean[r] = csf_c[m & good_csf].mean(0)
        csf_near[r] = near = csf_c[m & touch & good_csf].mean(0)
        if r == "all" or r in LOBES:
            rows.append([r, m.sum()] + [f"{csf_mean[r][i]:.3f} / {near[i]:.3f}" for i in later])
    md += ["\n## CSF over the cortex: mean of all voxels / of those within 1 mm from the tissue, mmol/l\n",
           table(rows, ["region", "voxels"] + [f"session {SESSIONS[i]}" for i in later])]

    def number(value, digits):
        return "–" if np.isnan(value) else f"{value:.{digits}f}"

    blocks = {size: np.broadcast_to(block_index(keep.shape, voxel, size), keep.shape)[keep] for size in (10, 20, 30)}
    records, save, summary, layers = [], {}, [], []
    for r, m in regions.items():
        m = m & good
        peak = csf_mean[r].max()
        cov = {}
        for size, b in blocks.items():
            mean, cov[size] = block_covariance(tissue_c[m], bins[m], b[m], n_bins)
        se = {size: np.sqrt(np.diag(C)).reshape(len(SESSIONS), n_bins) for size, C in cov.items()}
        mean = mean.reshape(len(SESSIONS), n_bins)
        count = np.bincount(bins[m], minlength=n_bins)
        pairs = np.unique(np.stack([bins[m], blocks[20][m]]), axis=1)
        enough = np.bincount(pairs[0], minlength=n_bins) >= MIN_BLOCKS
        mean[:, ~enough] = np.nan
        for size in blocks:
            se[size][:, ~enough] = np.nan
            cov[size][~np.outer(*[np.tile(enough, len(SESSIONS))] * 2)] = np.nan
        grey = np.bincount(bins[m], cortex[m], minlength=n_bins) / np.maximum(count, 1)
        sd = np.array([[tissue_c[m & (bins == k), i].std() if enough[k] else np.nan for k in range(n_bins)]
                       for i in range(len(SESSIONS))])
        save.update({f"{r}/mean": mean, f"{r}/covariance": cov[20], f"{r}/count": count, f"{r}/csf": csf_mean[r],
                     f"{r}/csf_near": csf_near[r]})
        for i, s in enumerate(SESSIONS):
            for k in np.flatnonzero(enough):
                records.append([r, s, EDGES[k] + 0.5, count[k], f"{grey[k]:.3f}", f"{mean[i, k]:.6f}", f"{sd[i, k]:.6f}"]
                               + [f"{se[size][i, k]:.6f}" for size in blocks])
        used = np.flatnonzero(enough)[1:]            # without the first mm, as in the synthetic data
        below = EDGES[:-1] >= DEEP
        layers.append([r, f"{EDGES[used[-1] + 1]:g}"]
                      + [f"{count[k] / 1e3:.0f}" for k in SHOWN] + [f"{100 * grey[k]:.0f}" for k in SHOWN])
        for i in later:
            deep_mean = np.sum((mean[i] * count)[enough & below]) / max(count[enough & below].sum(), 1)
            summary.append([r, SESSIONS[i], f"{100 * np.median(sd[i, used]) / peak:.1f}"]
                           + [f"{100 * np.median(se[size][i, used]) / peak:.2f}" for size in blocks]
                           + [number(100 * mean[i, k] / peak, 1) for k in SHOWN]
                           + [number(100 * deep_mean / peak if (enough & below).any() else np.nan, 1)])
        if r == "all":
            all_mean, all_se = mean, se[20]
    names = [f"{k + 0.5:g} mm" for k in SHOWN]
    md += ["\n## Layers\n", "Number of voxels, thousands, and the share of the cortex, percent.\n",
           table(layers, ["region", "deepest layer ends at, mm"] + [f"voxels, {n}" for n in names]
                 + [f"cortex, {n}" for n in names])]
    md += ["\n## Noise of the layers, percent of the highest session mean of the CSF of the region\n",
           "`voxel SD` is the spread inside a layer, `SE` the standard error of a layer mean from blocks of the given size "
           "(medians over the layers without the first mm). Then the layer means at some depths and the mean of all layers "
           f"below {DEEP:g} mm: in session 2 it should be near zero, so it shows the shift of the zero between the sessions.\n",
           table(summary, ["region", "session", "voxel SD", "SE, 10 mm", "SE, 20 mm", "SE, 30 mm"]
                 + names + [f"> {DEEP:g} mm"])]

    deep = good & ~cortex & (depth > DEEP)
    rows = []
    for i in later:
        row = [SESSIONS[i], f"{tissue_c[deep, i].mean():+.4f}", f"{tissue_c[deep, i].std():.4f}"]
        for size in (1, 2, 4, 8, 16):
            _, b = np.unique(np.broadcast_to(block_index(keep.shape, voxel, size), keep.shape)[keep][deep],
                             return_inverse=True)
            n = np.bincount(b)
            means = np.bincount(b, tissue_c[deep, i]) / n
            full = n >= 0.5 * n.max()
            row.append(f"{means[full].std():.4f} ({full.sum()})")
        rows.append(row)
    md += [f"\n## White matter deeper than {DEEP:g} mm, mmol/l\n",
           f"{deep.sum()} voxels. The SD of the block means (in brackets: the number of blocks at least half as full as the "
           "fullest one) shows how fast the noise averages out.\n",
           table(rows, ["session", "mean", "voxel SD"] + [f"SD of {s} mm blocks" for s in (1, 2, 4, 8, 16)])]

    md_map = read_nifti(os.path.join(a.data_dir, "mri_processed_data/sub-01/registered/"
                                     "sub-01_ses-01_dDTI_MD_registered.nii.gz"))[0][keep]
    rows = [[n, m.sum()] + [f"{1e3 * q:.3f}" for q in np.nanpercentile(md_map[m & (md_map > 0)], (25, 50, 75))]
            for n, m in (("cortex", cortex & (depth > 1)), ("white matter", ~cortex))]
    md += ["\n## Mean diffusivity of water, 10^-3 of the unit of the map: quartiles\n",
           table(rows, ["tissue", "voxels", "25 %", "50 %", "75 %"]), ""]

    np.savez_compressed(os.path.join(a.results_dir, "covariance.npz"), edges=EDGES, **save)
    with open(os.path.join(a.results_dir, "profiles.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "session", "depth_mm", "voxels", "cortex_fraction", "mean_mmol_l", "sd", "se_10mm",
                    "se_20mm", "se_30mm"])
        w.writerows(records)
    with open(os.path.join(a.results_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=(8, 5))
    x = EDGES[:-1] + 0.5
    for i, color in zip(later, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]):
        ax.fill_between(x, all_mean[i] - 2 * all_se[i], all_mean[i] + 2 * all_se[i], color=color, alpha=0.25, lw=0)
        ax.plot(x, all_mean[i], color=color, lw=2, marker="o", ms=4, label=f"session {SESSIONS[i]}")
    ax.set(xlabel="Distance to the CSF over the cortex, mm", ylabel="Mean concentration, mmol/l", xlim=(0, 14),
           title="Tracer in the cerebral cortex and white matter, mean ± 2 SE (20 mm blocks)")
    ax.axhline(0, color="#999999", lw=1)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results_dir, "profiles.png"), dpi=200)


if __name__ == "__main__":
    main()
