"""Can a fractional order beta < 2 be seen in the spread of excitation through the heart? (synthetic data)

A plane wave runs along 30 mm of tissue (src/cardiac.py). It is recorded
    camera      optical mapping of a ventricle: 16 mm field, pixel 0.32 mm, 500 frames/s, light blur 1 mm, noise 0.5 %
    camera thin optical mapping of a thin atrium: 3.2 mm field, pixel 0.071 mm, 1000 frames/s, blur 0.15 mm, noise 0.5 %
    electrodes  three microelectrodes 2 mm apart, 20 samples/ms, noise 0.2 %
(noise in per cent of the action potential, after averaging over beats and rows). Every pixel has its own gain and
offset. The record is used up to 10 ms after the local activation (the upstroke) or to the end (90 ms, `long`).

Part 1. Cramer-Rao bound of the SD of beta when more and more is unknown.
Part 2. Fits with free beta and with beta = 2 to noisy data, also from tissues that break one assumption of the fit:
    known form     the membrane model of the fit has the right equations or not, its parameters are free;
    free current   the membrane current is any function of the time since the activation, only its start (V = 10 % of
                   the action potential) is given.
"""
import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from src.cardiac import FK, FreeCurrentWave, activation_times, blur, solve_cable, solve_slab, velocity

CLERC = dict(outside=3.65, across=(0.11, 1.41), bath=11.8)   # 0.17, 0.62; 0.019, 0.24; 2 S/m (Clerc 1976)
LENGTH, SPEED, WINDOW = 30.0, 0.6, 10.0             # mm, mm/ms, ms after the activation
RECORDERS = {
    "camera": dict(start=8.0, pixel=0.32, count=50, frame=2.0, blur=1.0, noise=0.005),
    "camera thin": dict(start=10.0, pixel=0.071, count=45, frame=1.0, blur=0.15, noise=0.005),
    "electrodes": dict(start=10.0, pixel=2.0, count=3, frame=0.05, blur=0.0, noise=0.002),
}
IONIC = ("tau_d", "tau_r", "tau_0", "tau_vp", "tau_si", "u_c")
STEP = 0.02                      # for derivatives: the switches of the membrane model make smaller steps noisy
PRIOR = dict(beta=1.0, D=2.0, shift=5.0, blur=1.0, **{name: 0.7 for name in IONIC})   # SD; ln for all but beta, shift
CASES = [("none", 2.0, 0.1), ("none", 1.75, 0.1), ("none", 1.5, 0.1), ("other membrane", 2.0, 0.1),
         ("other membrane", 1.75, 0.1), ("bath, 0.5 mm sheet", 2.0, 0.1), ("bath, 2 mm slab", 2.0, 0.1),
         ("bath, 0.5 mm sheet, Clerc", 2.0, 0.1), ("bath, 2 mm slab, Clerc", 2.0, 0.1),
         ("D varies, 5 mm", 2.0, 0.1), ("D varies, 20 mm", 2.0, 0.1), ("gaussian blur", 2.0, 0.1),
         ("none", 2.0, 0.05), ("none", 1.75, 0.05), ("none", 2.0, 0.2), ("none", 1.75, 0.2)]     # truth, beta, start


def matched_D(beta, target=SPEED, **options):
    """D that gives the wanted conduction velocity; the velocity grows as D^(1/beta)."""
    x, t, v = solve_cable(beta, 0.18, L=LENGTH, T=70.0, **options)
    return 0.18 * (target / velocity(x, activation_times(t, v), 8, 22)) ** beta


def record(recorder, x, t, v, shift=0.0, width=None, kernel="exponential"):
    """Signal of every pixel (rows) in every frame (columns); time runs `shift` ms late."""
    r = RECORDERS[recorder]
    v = blur(v, LENGTH, r["blur"] if width is None else width, kernel)
    centres = r["start"] + r["pixel"] * np.arange(r["count"])
    step = np.arange(5) - 2 if recorder != "electrodes" else np.zeros(1)
    fine = centres[:, None] + step * r["pixel"] / 5                                  # mean over the pixel
    j = np.clip(np.searchsorted(x, fine) - 1, 1, len(x) - 3)
    s = (fine - x[j]) / (x[1] - x[0])
    weight = (-s * (s - 1) * (s - 2) / 6, (s + 1) * (s - 1) * (s - 2) / 2, -(s + 1) * s * (s - 2) / 2, (s + 1) * s * (s - 1) / 6)
    pixels = sum(w * v[:, j + o] for w, o in zip(weight, (-1, 0, 1, 2))).mean(2)      # cubic interpolation
    edges = np.arange(4.0, t[-1] - 4.0, r["frame"])
    total = CubicSpline(t, pixels, axis=0).antiderivative()(edges - shift)            # mean over the exposure
    return (np.diff(total, axis=0) / r["frame"]).T, edges[:-1] + r["frame"] / 2


def predict(recorder, cases, kernel="exponential"):
    """Records (case, pixel, frame) of the fitted model for a list of parameter dictionaries."""
    column = lambda name: np.array([q[name] for q in cases])
    ionic = {name: FK[name] * np.exp(column(name)) for name in IONIC}
    x, t, v = solve_cable(column("beta"), np.exp(column("D")), L=LENGTH, parameters=ionic)
    v = v.reshape(len(t), len(cases), len(x))
    return np.stack([record(recorder, x, t, v[:, i], q["shift"], np.exp(q["blur"]) if "blur" in q else None, kernel)[0]
                     for i, q in enumerate(cases)])


def start_values(recorder, beta, D):
    q = dict(beta=beta, D=np.log(D), shift=0.0, **{name: 0.0 for name in IONIC})
    if RECORDERS[recorder]["blur"]:
        q["blur"] = np.log(RECORDERS[recorder]["blur"])
    return q


def mask_after(data, centres, window):
    """Frames up to `window` ms after the pixel passes half of its range."""
    low, high = data.min(1, keepdims=True), data.max(1, keepdims=True)
    half = ((data - low) >= 0.5 * (high - low)).argmax(1)
    return centres[None] <= centres[half][:, None] + window


def reduce(signal, mask, noise, data=None):
    """Weighted residual with the best gain and offset of every pixel removed (variable projection)."""
    out = []
    for i, use in enumerate(mask):
        s = signal[i, use]
        if data is None:
            basis = np.stack([np.ones(use.sum()), s], 1)
            out.append(basis)
            continue
        d = data[i, use]
        s0, d0 = s - s.mean(), d - d.mean()
        out.append((d0 - s0 * (s0 @ d0) / (s0 @ s0)) / noise)
    return out if data is None else np.concatenate(out)


def bounds(job):
    """Cramer-Rao SD of beta for growing sets of unknowns."""
    recorder, beta, window = job
    D = matched_D(beta)
    q = start_values(recorder, beta, D)
    x, t, v = solve_cable(beta, D, L=LENGTH)
    base, centres = record(recorder, x, t, v)
    mask = mask_after(base, centres, window)
    bases = [np.linalg.qr(b)[0] for b in reduce(base, mask, 1.0)]
    noise = RECORDERS[recorder]["noise"]
    signals = predict(recorder, [{**q, name: q[name] + sign * STEP / 2} for name in q for sign in (1, -1)])
    columns = {}
    for d, name in zip((signals[::2] - signals[1::2]) / (STEP * noise), q):
        columns[name] = np.concatenate([d[i, use] - b @ (b.T @ d[i, use]) for i, (use, b) in enumerate(zip(mask, bases))])
    sets = {"D": ("D", "shift"), "D, blur": ("D", "shift", "blur"), "D, membrane": ("D", "shift") + IONIC,
            "D, blur, membrane": ("D", "shift", "blur") + IONIC}
    rows = []
    for label, free in sets.items():
        if "blur" in label and "blur" not in q:
            continue
        names = ("beta",) + free
        J = np.stack([columns[n] for n in names], 1)
        F = J.T @ J + np.diag([PRIOR[n] ** -2.0 for n in names])
        rows.append(dict(recorder=recorder, beta=beta, window="upstroke" if window == WINDOW else "long", unknown=label,
                         sd_beta=float(np.sqrt(np.linalg.inv(F)[0, 0]))))
    return rows


def gauss_newton(residuals, start, low, high):
    """Bounded least squares; `residuals` takes several points at once, which makes the central differences cheap."""
    start, low, high = (np.array(v, float) for v in (start, low, high))

    def jacobian(z):
        up = np.minimum(z + np.eye(len(z)) * STEP / 2, high)
        down = np.maximum(z - np.eye(len(z)) * STEP / 2, low)
        r = residuals(np.concatenate([up, down]))
        return ((r[:len(z)] - r[len(z):]) / np.diag(up - down)[:, None]).T

    return least_squares(lambda z: residuals([z])[0], np.clip(start, low, high), jac=jacobian, bounds=(low, high),
                         x_scale=np.full(len(start), 0.2), xtol=1e-4, ftol=1e-4, max_nfev=30)


def tissue(case, beta):
    """x, t, V of a tissue that breaks one assumption of the fitted model, and V averaged over the depth for a camera."""
    if case.startswith("bath"):
        options = dict(thickness=float(case.split()[1]), L=LENGTH, dz=0.05, **(CLERC if "Clerc" in case else {}))
        D = 0.23
        for _ in range(2):                                      # nearly the same velocity as in the other cases
            x, t, v, seen = solve_slab(D, **options)
            D *= (SPEED / velocity(x, activation_times(t, v), 8, 22)) ** 2
        return x, t, v, seen
    options = {"model": "minimal"} if case == "other membrane" else {}
    D = matched_D(beta, **options)
    if case.startswith("D varies"):
        mean, wave = D, float(case.split()[-2])
        D = lambda x: mean * np.exp(0.3 * np.sin(2 * np.pi * x / wave))
    x, t, v = solve_cable(beta, D, L=LENGTH, **options)
    return x, t, v, v


def truth(job):
    """Noise-free records and, for `fit_free`, the time at which V reaches given shares of its peak mid-field."""
    case, beta = job
    x, t, v, seen = tissue(case, beta)
    out = {}
    for recorder, r in RECORDERS.items():
        clean, centres = record(recorder, x, t, seen if r["blur"] else v, kernel="gaussian" if case == "gaussian blur" else "exponential")
        middle = r["start"] + r["pixel"] * (r["count"] - 1) / 2
        out[recorder] = dict(name=case, beta=beta, clean=clean, centres=centres, start={
            share: float(np.interp(middle, x, activation_times(t, v, share * v.max()))) for share in (0.05, 0.1, 0.2)})
    return out


def fit(job):
    """Fit with free beta (fixed=None) or a fixed one; chi2 per datum and the estimates."""
    recorder, true, seed, fixed = job
    started = time.time()
    clean, centres = true["clean"], true["centres"]
    noise = RECORDERS[recorder]["noise"] * np.median(np.ptp(clean, axis=1))
    data = clean + noise * np.random.default_rng(seed).standard_normal(clean.shape)
    mask = mask_after(clean, centres, WINDOW)
    begin = 1.9 if fixed is None else fixed
    q0 = start_values(recorder, begin, matched_D(begin))
    names = [n for n in q0 if not (n == "beta" and fixed is not None)]
    centre = {n: q0[n] for n in names} | ({"beta": 1.9} if fixed is None else {})

    def residuals(points):
        cases = [{**q0, **dict(zip(names, z))} for z in points]
        with np.errstate(all="ignore"):
            rows = [reduce(signal, mask, noise, data) for signal in predict(recorder, cases)]
        prior = [[(q[n] - centre[n]) / PRIOR[n] for n in names] for q in cases]
        return np.concatenate([np.nan_to_num(rows, nan=200.0, posinf=1e3, neginf=-1e3), prior], 1)

    s = gauss_newton(residuals, [q0[n] for n in names],
                     [{"beta": 1.05, "shift": -15.0}.get(n, q0[n] - 1.5) for n in names],
                     [{"beta": 2.4, "shift": 15.0}.get(n, q0[n] + 1.5) for n in names])
    q = {**q0, **dict(zip(names, s.x))}
    r = s.fun[:-len(names)]
    cov = np.linalg.pinv(s.jac.T @ s.jac)
    return dict(method="known form", recorder=recorder, case=true["name"], onset="", beta_true=true["beta"], seed=seed, fixed=fixed or "",
                beta=q["beta"], sd_beta=0.0 if fixed else float(np.sqrt(cov[0, 0])), D=float(np.exp(q["D"])),
                blur=float(np.exp(q["blur"])) if "blur" in q else 0.0, chi2=float(r @ r), n=len(r), evaluations=s.nfev,
                status=s.status, seconds=round(time.time() - started, 1),
                extra=json.dumps({n: round(float(np.exp(q[n])), 3) for n in IONIC}))


def fit_free(job):
    """The same with an unknown membrane current (FreeCurrentWave): only D, beta, the leak and the blur are fitted."""
    recorder, true, seed, fixed, onset = job
    started = time.time()
    r = RECORDERS[recorder]
    clean, centres = true["clean"], true["centres"]
    noise = r["noise"] * np.median(np.ptp(clean, axis=1))
    data = clean + noise * np.random.default_rng(seed).standard_normal(clean.shape)
    where = r["start"] + r["pixel"] * np.arange(r["count"])
    mask = mask_after(clean, centres, 3 * WINDOW)
    fine = np.linspace(centres[0], centres[-1], 20 * len(centres)) if r["frame"] > 0.1 else centres
    smooth = CubicSpline(centres, data.T)(fine).T
    rough = mask_after(clean, centres, 0.0).sum(1) * r["frame"] + centres[0]
    after = (centres > rough[:, None] + 4) & (centres < rough[:, None] + 10)
    before = centres < np.maximum(rough[:, None] - 6, centres[0] + r["frame"])
    low, high = ((data * use).sum(1, keepdims=True) / use.sum(1, keepdims=True) for use in (before, after))
    smooth = ((smooth - low) / (high - low)).T
    middle = where.mean()
    path = np.polyfit(where - middle, activation_times(fine, smooth), 2)            # activation time along the tissue
    wave = FreeCurrentWave(lambda x: np.polyval(path, x - middle) - path[2] + true["start"][onset], where, r["pixel"] if r["frame"] > 0.1 else 1e-9,
                           r["frame"], 4.0, clean.shape[1], L=LENGTH)
    names = [n for n in ("beta", "D", "tau", "blur") if not (n == "beta" and fixed) and (n != "blur" or r["blur"])]
    q0 = dict(beta=fixed or 1.9, D=np.log(0.18), tau=np.log(10.0), blur=np.log(r["blur"] or 1.0))
    spread = dict(beta=1.0, D=2.0, tau=1.0, blur=1.0)
    gains = (high - low)[:, 0]
    centred = lambda f: (f - (f * mask).sum(-1, keepdims=True) / mask.sum(-1, keepdims=True)) * mask   # free offset

    def residuals(points, details=False):
        cases = [{**q0, **dict(zip(names, z))} for z in points]
        signals = wave.basis([(q["beta"], np.exp(q["D"]), np.exp(q["tau"]), np.exp(q["blur"]) if r["blur"] else 0.0) for q in cases])
        rows = []
        for q, hats in zip(cases, signals):
            g, y = gains.copy(), centred(data)
            hats = centred(hats)
            for _ in range(6):                                  # current with the gains fixed, then the gains
                A = (hats * g[None, :, None]).reshape(len(hats), -1) / noise
                ridge = 1 / 5.0 ** 2
                a = np.linalg.solve(A @ A.T + ridge * np.eye(len(A)), A @ y.ravel() / noise)
                shape = np.tensordot(a, hats, 1)
                g = (shape * y).sum(1) / (shape ** 2).sum(1)
                g *= gains.mean() / g.mean()
            shape = shape * g[:, None]
            rows.append(np.concatenate([((y - shape) / noise).ravel(), a / 5.0, [(q[n] - q0[n]) / spread[n] for n in names]]))
        return np.array(rows)

    limits = dict(beta=(1.05, 2.4), D=(-5.0, 1.0), tau=(-1.0, 7.0), blur=(q0["blur"] - 1.5, q0["blur"] + 1.5))
    s = gauss_newton(residuals, [q0[n] for n in names], *zip(*(limits[n] for n in names)))
    q = {**q0, **dict(zip(names, s.x))}
    size = data.size
    cov = np.linalg.inv(s.jac.T @ s.jac)
    return dict(method="free current", recorder=recorder, case=true["name"], onset=onset, beta_true=true["beta"], seed=seed,
                fixed=fixed or "", beta=q["beta"], sd_beta=0.0 if fixed else float(np.sqrt(cov[0, 0])),
                D=float(np.exp(q["D"])), blur=float(np.exp(q["blur"])) if r["blur"] else 0.0,
                chi2=float(s.fun[:size] @ s.fun[:size]), n=int(mask.sum()), evaluations=s.nfev, status=s.status,
                seconds=round(time.time() - started, 1),
                extra=json.dumps(dict(tau=round(float(np.exp(q["tau"])), 2), speed=round(1 / path[1], 4))))


def run(task):
    return globals()[task[0]](task[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--recorders", nargs="+", default=list(RECORDERS), choices=list(RECORDERS))
    parser.add_argument("--results-dir", default="results")
    a = parser.parse_args()
    out = os.path.join(a.results_dir, "21_heart_identifiability")
    os.makedirs(out, exist_ok=True)
    start = time.time()

    cases = list(dict.fromkeys((case, beta) for case, beta, _ in CASES))
    with ProcessPoolExecutor(a.jobs) as pool:
        true = dict(zip(cases, pool.map(truth, cases)))
        first = [("bounds", (r, beta, window)) for r in a.recorders for beta in (2.0, 1.75) for window in (WINDOW, 1e9)]
        known = [("fit", (r, true[case][r], seed, fixed)) for r in a.recorders for case in
                 (("none", 2.0), ("none", 1.75), ("other membrane", 2.0)) for seed in a.seeds[:2] for fixed in (None, 2.0)]
        free = [("fit_free", (r, true[case, beta][r], seed, fixed, onset)) for r in a.recorders for case, beta, onset in CASES
                if case != "gaussian blur" or RECORDERS[r]["blur"] for seed in a.seeds for fixed in (None, 2.0)]
        done = list(pool.map(run, known + free + first))
    fits = done[:len(known) + len(free)]
    limits = [row for rows in done[len(fits):] for row in rows]
    for name, rows in (("fits", fits), ("bounds", limits)):
        with open(os.path.join(out, name + ".csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(rows[0])
            w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in row.values()] for row in rows)
    groups = collect(fits)
    write_summary(groups, limits, a, time.time() - start, os.path.join(out, "summary.md"))
    plot(groups, a, os.path.join(out, "heart_order.png"))


def collect(fits):
    """One entry per method, recorder and truth: estimates over the seeds and the gain of chi2 over beta = 2."""
    groups = {}
    for f in fits:
        key = (f["method"], f["recorder"], f["case"], f["onset"], f["beta_true"])
        groups.setdefault(key, {}).setdefault(f["seed"], {})["fixed" if f["fixed"] else "free"] = f
    out = []
    for (method, recorder, case, onset, beta), seeds in groups.items():
        free, fixed = ([s[k] for s in seeds.values()] for k in ("free", "fixed"))
        out.append(dict(method=method, recorder=recorder, case=case, onset=onset, beta_true=beta,
                        beta=np.array([f["beta"] for f in free]), sd=np.median([f["sd_beta"] for f in free]),
                        leak=np.median([json.loads(f["extra"]).get("tau", np.nan) for f in free]),
                        misfit=np.mean([f["chi2"] / f["n"] for f in free]),
                        gain=np.array([b["chi2"] - f["chi2"] for f, b in zip(free, fixed)]), n=free[0]["n"]))
    return out


def label(g):
    names = {"none": "fit assumptions hold", "other membrane": "other membrane model", "gaussian blur": "blur of other shape"}
    text = names.get(g["case"], g["case"])
    return text + (f", start set to {100 * g['onset']:g} %" if g["onset"] not in ("", 0.1) else "")


def write_summary(groups, limits, a, seconds, path):
    line = lambda cells: "| " + " | ".join(cells) + " |"
    md = ["# Fractional order from the spread of excitation in the heart (synthetic data)\n",
          f"Environment: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, NumPy "
          f"{np.__version__}, SciPy {scipy.__version__}, CPU, float64; {a.jobs} processes, {seconds:.0f} s. "
          f"Seeds {', '.join(map(str, a.seeds))} (known form: the first two).\n",
          "## 1. Cramer-Rao SD of beta, membrane model of known form\n",
          line(["recorder", "record", "unknown besides beta", "SD at beta = 2", "SD at beta = 1.75"]), line(["---"] * 5)]
    table = {}
    for r in limits:
        table.setdefault((r["recorder"], r["window"], r["unknown"]), {})[r["beta"]] = r["sd_beta"]
    md += [line([*key, f"{v[2.0]:.4f}", f"{v[1.75]:.4f}"]) for key, v in table.items()]
    md += ["\n## 2. Fits to noisy data\n",
           "`SD` is the spread over the seeds and, in brackets, the one predicted by the fit. `leak`: fitted time constant "
           "of the resting membrane (12.5 ms in the tissue, 6 ms in the other membrane model). `misfit`: chi2 per datum of the "
           "free fit, 1 = noise. `gain`: chi2 at beta = 2 minus chi2 at the fitted beta, mean over the seeds; `found`: "
           "share of the seeds in which it is larger than ln n, so that BIC chooses beta < 2. The fit may go up to beta = 2.4, "
           "otherwise the estimates near 2 would be biased.\n",
           line(["method", "recorder", "tissue", "true beta", "fitted beta", "SD", "leak, ms", "misfit", "gain", "found"]),
           line(["---"] * 10)]
    for g in groups:
        spread = f"{np.std(g['beta'], ddof=1):.3f}" if len(g["beta"]) > 1 else "–"
        md.append(line([g["method"], g["recorder"], label(g), f"{g['beta_true']:g}", f"{g['beta'].mean():.3f}",
                        f"{spread} ({g['sd']:.3f})", "–" if np.isnan(g["leak"]) else f"{g['leak']:.1f}",
                        f"{g['misfit']:.2f}", f"{g['gain'].mean():.1f}",
                        f"{100 * np.mean((g['gain'] > np.log(g['n'])) & (g['beta'] < 2)):.0f} %"]))
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")


def plot(groups, a, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), width_ratios=(1, 1.25), layout="constrained")
    ax = axes[0]
    for case, beta, color, style in (("none", 2.0, "#257de0", "-"), ("none", 1.75, "#f47230", "-"),
                                     ("none", 1.5, "#1a9e77", "-"), ("bath, 0.5 mm sheet", 2.0, "#222222", ":")):
        x, t, v, _ = tissue(case, beta)
        i = np.argmin(abs(t - np.interp(14.0, x, activation_times(t, v))))
        ahead = (x >= 14) & (x < 26)
        ax.semilogy(x[ahead] - 14, 100 * v[i, ahead] / v.max(), style, color=color, lw=2,
                    label=f"$\\beta$ = {beta:g}" + (" (0.5 mm sheet under a bath)" if style == ":" else ""))
        if case == "none" and beta == 2:
            seen = blur(v, LENGTH, RECORDERS["camera"]["blur"])[i]
            ax.semilogy(x[ahead] - 14, 100 * seen[ahead] / v.max(), "--", color=color, lw=2,
                        label="$\\beta$ = 2 through 1 mm of light blur")
    ax.axhline(0.5, color="#999999", lw=1)
    ax.text(11.9, 0.44, "camera noise", ha="right", va="top", color="#555555")
    ax.set(xlabel="distance ahead of the wave front, mm", ylabel="V, % of the action potential", ylim=(1e-2, 100),
           title="Foot of the action potential")
    ax.legend(frameon=False)
    ax = axes[1]
    order = [(case, beta, onset) for case, beta, onset in CASES]
    styles = {"camera": ("#8a8a8a", "s"), "camera thin": ("#f47230", "D"), "electrodes": ("#257de0", "o")}
    for shift, recorder in zip((-0.24, 0, 0.24), a.recorders):
        color, marker = styles[recorder]
        seen = [g for g in groups if g["method"] == "free current" and g["recorder"] == recorder]
        y = [order.index((g["case"], g["beta_true"], g["onset"])) + shift for g in seen]
        spread = [np.std(g["beta"], ddof=1) if len(g["beta"]) > 1 else g["sd"] for g in seen]
        ax.errorbar([g["beta"].mean() for g in seen], y, xerr=spread, fmt=marker, color=color, ms=7, lw=1.5, capsize=3,
                    label=recorder)
    for row, (_, beta, _) in enumerate(order):
        ax.plot([beta, beta], [row - 0.42, row + 0.42], color="#222222", lw=1.5, label="truth" if row == 0 else None)
    ax.set_yticks(range(len(order)), [label(dict(case=c, onset=o)) for c, _, o in order])
    ax.set(xlabel="fitted $\\beta$ (mean ± SD)", xlim=(1.0, 2.45), title="Fits with an unknown membrane current")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
