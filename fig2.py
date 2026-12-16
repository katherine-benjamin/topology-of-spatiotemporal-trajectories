"""Figure 2: synthetic examples (standing vs traveling wave, flock vs gas, two cyclic orders, contact
networks).

    python fig2.py landscapes   # landscapes of the ring and network simulations
    python fig2.py results      # class-mean landscapes, off-diagonal mass, network accuracy -> cache/fig2.pkl
    python fig2.py              # figure
"""
import colorsys
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import mph
import numpy as np
import seaborn as sns
from joblib import Parallel, delayed
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut

from common import (AXIS, CACHE, DATA, FIG_WIDTH, axis_labels, landscape_colorbar, savefig,
                    scene_png, style, tick_labels, volume_trace)

LANDSCAPES = DATA / "fig2"
NS, SUB, N_LAYERS = 24, 5, 5
C1, C2 = "#7570b3", "#1b9e77"
C_3PH, C_1PH = "#e6550d", "#9ecae1"


def ring_wave(klass, seed):
    """Coupled oscillators on a ring: standing (A) or traveling (B) phase wave."""
    rng = np.random.default_rng(seed)
    N, T = 28, 120
    dt, R, amp, q, W, gmap = 0.05, 5.0, 1.2, 2, 0.9, 0.6
    phi = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    ph0 = 0.2 * rng.standard_normal(N)
    Wm = W * (1.0 + 0.30 * rng.standard_normal())
    t0 = rng.uniform(0.0, 2.0 * np.pi / W)
    traj = np.zeros((N, T, 3))
    for t in range(T):
        tt = t * dt + t0
        if klass == "A":
            theta = ph0 + amp * np.cos(q * phi) * np.cos(Wm * tt)
        else:
            theta = ph0 + amp * np.cos(q * phi - Wm * tt)
        psi = phi + gmap * np.sin(theta)
        traj[:, t, 0] = R * np.cos(psi)
        traj[:, t, 1] = R * np.sin(psi)
    return traj


def flock(klass, seed):
    """Vicsek model in a box with reflecting walls; low (A, flock) or high (B, gas) angular noise."""
    rng = np.random.default_rng(seed)
    N, T, L, v, R = 50, 60, 20.0, 0.6, 1.5
    eta = 0.4 if klass == "A" else 1.6
    pos = rng.uniform(0.0, L, size=(N, 2))
    theta = rng.uniform(-np.pi, np.pi, size=N)
    traj = np.zeros((N, T, 3))
    for t in range(T):
        traj[:, t, :2] = pos
        dx = pos[:, None, 0] - pos[None, :, 0]
        dy = pos[:, None, 1] - pos[None, :, 1]
        nb = (dx * dx + dy * dy) <= R * R
        mean_theta = np.arctan2((nb * np.sin(theta)[None, :]).sum(1), (nb * np.cos(theta)[None, :]).sum(1))
        theta = mean_theta + eta * rng.uniform(-np.pi, np.pi, size=N)
        pos[:, 0] += v * np.cos(theta)
        pos[:, 1] += v * np.sin(theta)
        for ax in range(2):
            lo = pos[:, ax] < 0.0
            pos[lo, ax] = -pos[lo, ax]
            theta[lo] = (np.pi - theta[lo]) if ax == 0 else (-theta[lo])
            hi = pos[:, ax] > L
            pos[hi, ax] = 2 * L - pos[hi, ax]
            theta[hi] = (np.pi - theta[hi]) if ax == 0 else (-theta[hi])
    return traj


def two_loops(klass, seed, N=12, radius=6.0, jitter=0.15, n_events=20):
    """Cells on a ring in one fixed cyclic order (A), or alternating between two orders (B)."""
    rng = np.random.default_rng(seed)

    def ring_pos(order):
        ang = 2 * np.pi * np.arange(N) / N
        slots = np.stack([radius * np.cos(ang), radius * np.sin(ang), np.zeros(N)], 1)
        pos = np.empty((N, 3))
        pos[order] = slots
        return pos

    pos_a, pos_b = ring_pos(np.arange(N)), ring_pos((N // 2 + 1) * np.arange(N) % N)
    keys = [pos_a if klass == "A" or k % 2 == 0 else pos_b for k in range(n_events)]
    for k in range(n_events):
        th = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(th), np.sin(th)
        keys[k] = keys[k] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T
    traj = np.empty((N, (n_events - 1) * SUB + 1, 3))
    for seg in range(n_events - 1):
        for u in range(SUB):
            ease = 0.5 - 0.5 * np.cos(np.pi * u / SUB)
            traj[:, seg * SUB + u] = (1 - ease) * keys[seg] + ease * keys[seg + 1]
    traj[:, -1] = keys[-1]
    return traj + jitter * rng.standard_normal(traj.shape)


CENTRES = 18.0 * np.column_stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3), np.zeros(6)])
EDGES = {
    "disjoint": [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
    "ring": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
    "path": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
    "star": [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "matching": [(0, 1), (2, 3), (4, 5)],
    "tadpole": [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)],
    "tree": [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5)],
    "bowtie": [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)],
}
TOPOS = ["disjoint", "matching", "bowtie", "ring", "tadpole", "path", "star", "tree"]


def network_seed(topo, s):
    return 1000 * list(EDGES).index(topo) + s


def shuttle(a, b, n_steps, speed, mean_wait, jitter, seed):
    """Back and forth along the segment ab at constant speed, with exponential waits at the ends."""
    rng = np.random.default_rng(seed)
    ends, v, segs, total = (a, b), 0, [], 0
    while total < n_steps:
        wait = int(round(rng.exponential(mean_wait)))
        if wait > 0:
            segs.append(np.repeat(ends[v][None], wait, axis=0))
            total += wait
            if total >= n_steps:
                break
        u = int(rng.choice([1 - v], p=[1.0]))
        n = max(1, math.ceil(float(np.linalg.norm(ends[u] - ends[v])) / speed))
        fr = (np.arange(1, n + 1) / n)[:, None]
        segs.append((1.0 - fr) * ends[v] + fr * ends[u])
        total += n
        v = u
    traj = np.concatenate(segs, axis=0)[:n_steps]
    return traj + jitter * rng.standard_normal(traj.shape)


def contact_network(topo, seed, residents=2, commuters=6, n_steps=180, speed=6.0, mean_wait=10.0):
    """Residents jiggling around each of six community centres, and commuters each shuttling along
    one edge of the network."""
    rng = np.random.default_rng(seed)
    edges = sorted(tuple(sorted(e)) for e in EDGES[topo])
    home = np.repeat(np.arange(6), residents)
    res = np.empty((len(home), n_steps, 3))
    pos = CENTRES[home] + 1.5 * rng.standard_normal((len(home), 3))
    kicks = 0.6 * rng.standard_normal((n_steps, len(home), 3))
    for t in range(n_steps):
        pos = pos + 0.25 * (CENTRES[home] - pos) + kicks[t]
        res[:, t] = pos
    com = [shuttle(*CENTRES[list(edges[c % len(edges)])], n_steps, speed, mean_wait, 0.15, seed * 131 + c + 1)
           for c in range(commuters)]
    return np.concatenate([res, np.array(com)], axis=0)


# name: (simulation, homology degree, max metric, radii, subsample, landscape layer shown)
BINARY = {
    "ring": (ring_wave, 1, 14.0, np.linspace(0.0, 10.0, 18), SUB, 0),
    "flock": (flock, 0, 20.0, np.linspace(0.0, 8.0, 40), SUB, 0),
    "two_loops": (two_loops, 1, 40.0, np.linspace(0.0, 16.0, 50), SUB, 1),
}
NETWORK_RS, NETWORK_SUB = np.linspace(0.0, 12.0, 16), 6
BINARY_SPECS = [("A", s) for s in range(NS)] + [("B", 100 + s) for s in range(NS)]
NETWORK_SPECS = [(t, network_seed(t, s)) for t in TOPOS for s in range(NS)]


def save_landscape(job):
    path, traj, hom_dim, max_metric = job
    mph.compute_spatiotemporal_landscapes_sparse(np.ascontiguousarray(traj), max_metric, hom_dim).save(
        str(path), precision=6)


def landscapes():
    jobs = []
    for d in ("ring", "network_h0", "network_h1"):
        (LANDSCAPES / d).mkdir(parents=True, exist_ok=True)
    for kl, sd in BINARY_SPECS:
        jobs.append((LANDSCAPES / "ring" / f"{kl}_{sd}.slan", ring_wave(kl, sd)[:, ::SUB], 1, 14.0))
    for hd in (0, 1):
        for topo, sd in NETWORK_SPECS:
            jobs.append((LANDSCAPES / f"network_h{hd}" / f"{topo}_{sd}.slan",
                         contact_network(topo, sd)[:, ::NETWORK_SUB], hd, 40.0))
    with ProcessPoolExecutor() as ex:
        list(ex.map(save_landscape, jobs))


def grid(T, rs):
    i, j, k = np.meshgrid(np.arange(T), np.arange(T), rs, indexing="ij")
    return np.stack([i.ravel(), j.ravel(), k.ravel()], 1).astype(float)


def features(L, T, rs):
    """First N_LAYERS layers on the (start, end, r) grid, as (start, end, r, layer), start in time order."""
    return L.eval2(grid(T, rs), k_max=N_LAYERS).reshape(T, T, len(rs), N_LAYERS)[::-1]


def loo_accuracy(F, y):
    """Leave-one-out accuracy of a random forest on 50 principal components."""
    Z = PCA(n_components=min(50, *F.shape), random_state=0).fit_transform(F) if F.shape[1] > 50 else F

    def fold(tr, te):
        clf = RandomForestClassifier(n_estimators=150, max_features="sqrt", random_state=0, n_jobs=1)
        return clf.fit(Z[tr], y[tr]).predict(Z[te])[0]
    preds = Parallel(n_jobs=-1)(delayed(fold)(tr, te) for tr, te in LeaveOneOut().split(Z))
    return float((np.array(preds) == y).mean())


def compute_results():
    out = {}
    for name, (sim, hd, max_metric, rs, sub, layer) in BINARY.items():
        T = sim("A", 0)[:, ::sub].shape[1]
        if name == "ring":
            Ls = [mph.SparseLandscape.load(str(LANDSCAPES / "ring" / f"{kl}_{sd}.slan")) for kl, sd in BINARY_SPECS]
        else:
            Ls = [mph.compute_spatiotemporal_landscapes_sparse(np.ascontiguousarray(sim(kl, sd)[:, ::sub]),
                                                               max_metric, hd) for kl, sd in BINARY_SPECS]
        F = np.array([features(L, T, rs) for L in Ls])
        y = np.array([kl for kl, _ in BINARY_SPECS])
        out[name] = dict(T=T, rs=rs, y=y, mass=offdiag_mass(F, rs, layer if name == "two_loops" else None),
                         fields={k: F[y == k].mean(0)[..., layer] for k in "AB"})

    T = contact_network(TOPOS[0], 0)[:, ::NETWORK_SUB].shape[1]
    y = np.array([t for t, _ in NETWORK_SPECS])
    F = {hd: np.array([features(mph.SparseLandscape.load(str(LANDSCAPES / f"network_h{hd}" / f"{t}_{sd}.slan")),
                                T, NETWORK_RS) for t, sd in NETWORK_SPECS]) for hd in (0, 1)}
    diag = np.eye(T, dtype=bool)
    flat = {k: np.concatenate([F[hd][:, ::-1].reshape(len(y), -1) for hd in hds], 1)
            for k, hds in [("H0", (0,)), ("H1", (1,)), ("H0+H1", (0, 1))]}
    static = np.concatenate([F[hd][:, diag].reshape(len(y), -1) for hd in (0, 1)], 1)
    out["network"] = dict(T=T, rs=NETWORK_RS, fields={"A": F[1][y == "bowtie"].mean(0)[..., 0],
                                                      "B": F[1][y == "ring"].mean(0)[..., 0]},
                          acc={**{k: loo_accuracy(v, y) for k, v in flat.items()},
                               "1PH": loo_accuracy(static, y)})
    CACHE.mkdir(exist_ok=True)
    (CACHE / "fig2.pkl").write_bytes(pickle.dumps(out))


def offdiag_mass(F, rs, layer=None):
    """Per sample, sum over start < end of the integral over r of the landscape (one layer, or all)."""
    T = F.shape[1]
    vol = F if layer is None else F[..., layer]
    return vol[:, np.arange(T)[None, :] > np.arange(T)[:, None]].reshape(len(F), -1).sum(1) * float(rs[1] - rs[0])


def volume_png(field, rs, T, cmax, crop_box=None, return_box=False):
    ts = 1.5
    ax = dict(title=dict(text=""), showticklabels=False, **AXIS)
    rmax = rs.max()
    scene = dict(xaxis=dict(autorange="reversed", **ax), yaxis=ax, zaxis=dict(nticks=4, **ax),
                 aspectmode="cube",
                 annotations=axis_labels(T, rmax, ts) + tick_labels(
                     T, sorted({0, T - 1, int(round((T - 1) / 2))}),
                     [(0.0, "0"), (rmax / 2, f"{rmax / 2:.1f}"), (rmax, f"{rmax:.1f}")], int(21 * ts)))
    return scene_png(volume_trace(field, np.arange(T), rs, cmax), scene, 820, 620,
                     (int(30 * ts), int(95 * ts), int(100 * ts), int(40 * ts)),
                     crop_box=crop_box, pad=0.04, return_box=return_box)


def place_cube(fig, cell, img):
    ax = fig.add_subplot(cell)
    ax.imshow(img, clip_on=False)
    ax.axis("off")
    q, s = ax.get_position(), 1.16
    ax.set_position([q.x0 - q.width * (s - 1) / 2, q.y0 - q.height * (s - 1) / 2, q.width * s, q.height * s])
    return ax


def cube_extent(ax):
    """Rows and columns of the rendered cube's wireframe and volume (excluding the dark axis text)."""
    arr = ax.images[0].get_array()
    cube = (arr[..., 3] > 0.01) & (arr[..., :3].mean(2) > 0.35)
    return np.where(cube.any(1))[0], np.where(cube.any(0))[0], arr.shape[0]


def tag_cube(ax, tag, dy_frac):
    rows, cols, H = cube_extent(ax)
    ax.text(0.5 * (cols[0] + cols[-1]), rows[0] + dy_frac * H, tag, ha="center", va="top", fontsize=8.5,
            color="0.15", zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.8", lw=0.4, alpha=0.82))


def draw_topo(ax, topo, color, lw, node_s, frame=None):
    for u, v in EDGES[topo]:
        ax.plot(*CENTRES[[u, v], :2].T, color=color, lw=lw, alpha=0.9, zorder=1)
    ax.scatter(CENTRES[:, 0], CENTRES[:, 1], s=node_s, c="0.82", edgecolor="k", lw=0.4, zorder=2)
    ax.set_aspect("equal")
    ax.set_xlim(-26, 26)
    ax.set_ylim(-26, 26)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame is not None)
        if frame is not None:
            s.set_edgecolor(frame)
            s.set_linewidth(1.4)


def inset_topo(ax, topo, color):
    """Small graph of the topology, low in the cube."""
    rows, cols, _ = cube_extent(ax)
    cx, cy, s = 0.5 * (cols[0] + cols[-1]), rows[0] + 0.78 * (rows[-1] - rows[0]), 0.30 * (cols[-1] - cols[0])
    iax = ax.inset_axes([cx - s / 2, cy - s / 2, s, s], transform=ax.transData)
    draw_topo(iax, topo, color, 1.2, 9, frame=color)
    iax.patch.set_facecolor("white")
    iax.patch.set_alpha(0.85)


def ring_base(ax, N, lim):
    a = np.linspace(0.0, 2 * np.pi, N, endpoint=False)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis("off")
    return a, np.c_[np.cos(a), np.sin(a)]


def schem_standing(ax):
    """Antinodes sliding back and forth along the ring; nodes fixed."""
    N = 28
    a, xy = ring_base(ax, N, 1.62)
    anti = [int(round(k * N / 4)) % N for k in range(4)]
    nodes = [int(round((k + 0.5) * N / 4)) % N for k in range(4)]
    other = np.ones(N, bool)
    other[anti + nodes] = False
    ax.scatter(*xy[other].T, s=10, color="0.82", edgecolor="0.5", lw=0.3, zorder=2)
    ax.scatter(*xy[nodes].T, s=20, color="0.45", edgecolor="k", lw=0.3, zorder=3)
    ax.scatter(*xy[anti].T, s=30, color=C1, edgecolor="k", lw=0.4, zorder=4)
    for k in anti:
        ts = np.linspace(a[k] - 0.5, a[k] + 0.5, 30)
        ax.add_patch(FancyArrowPatch(path=MplPath(np.c_[1.34 * np.cos(ts), 1.34 * np.sin(ts)]),
                                     arrowstyle="<|-|>", mutation_scale=8, color=C1, lw=1.6, zorder=5,
                                     shrinkA=0, shrinkB=0))


def schem_traveling(ax):
    """A bump travelling around the ring."""
    a, xy = ring_base(ax, 28, 1.62)
    near = np.argsort(np.abs(np.angle(np.exp(1j * (a - np.pi / 2)))))[:5]
    ax.scatter(*xy.T, s=10, color="0.8", edgecolor="0.5", lw=0.3, zorder=2)
    ax.scatter(*xy[near].T, s=28, color=C2, edgecolor="k", lw=0.4, zorder=3)
    ts = np.linspace(np.pi / 2 - 0.15, np.pi / 2 + 1.45, 40)
    ax.add_patch(FancyArrowPatch(path=MplPath(np.c_[1.34 * np.cos(ts), 1.34 * np.sin(ts)]),
                                 arrowstyle="-|>", mutation_scale=11, color=C2, lw=1.7, zorder=4))


def schem_flock(ax, kl, seed=3, lw=0.5):
    """Each bird's path fading into the past, with its current heading."""
    tr = flock(kl, seed)
    N, T = tr.shape[:2]
    cols = np.array([colorsys.hls_to_rgb(h, 0.5, 0.55) for h in np.linspace(0, 1, N, endpoint=False)])
    alpha = np.linspace(0, 1, T - 1) ** 1.6 * 0.8
    for i in range(N):
        pts = tr[i, :, :2].reshape(-1, 1, 2)
        rgba = np.concatenate([np.tile(cols[i], (T - 1, 1)), alpha[:, None]], axis=1)
        ax.add_collection(LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), colors=rgba, lw=lw))
    d = tr[:, -1, :2] - tr[:, -2, :2]
    h = np.arctan2(d[:, 1], d[:, 0])
    ax.quiver(tr[:, -1, 0], tr[:, -1, 1], np.cos(h), np.sin(h), color=cols, scale=36, width=0.013,
              headwidth=6, headlength=7, headaxislength=6.5, pivot="tail", zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xticks([])
    ax.set_yticks([])


def schem_two_loops(ax, kl):
    """Cells on a ring; in B, the antipodal swaps between the two cyclic orders."""
    N = 12
    _, xy = ring_base(ax, N, 1.4)
    if kl == "B":
        slot = np.argsort((7 * np.arange(N)) % N)
        for p, q in sorted({tuple(sorted((c, int(slot[c])))) for c in range(N) if slot[c] != c}):
            ax.add_patch(FancyArrowPatch(xy[p], xy[q], arrowstyle="<|-|>", mutation_scale=7, color=C2,
                                         lw=1.1, shrinkA=3, shrinkB=3, zorder=2, alpha=0.9))
    ax.scatter(*xy.T, s=42, c="0.82", edgecolor="k", lw=0.6, zorder=3)


ROWS = [
    ("ring", ("Standing", "Traveling"), (schem_standing, schem_traveling), r"$H_1,\ \lambda_1$", r"$\lambda_1$"),
    ("flock", ("Flock", "Gas"), (lambda ax: schem_flock(ax, "A"), lambda ax: schem_flock(ax, "B")),
     r"$H_0,\ \lambda_1$", r"$\lambda_1$"),
    ("two_loops", ("Static", "Swap"), (lambda ax: schem_two_loops(ax, "A"), lambda ax: schem_two_loops(ax, "B")),
     r"$H_1,\ \lambda_2$", r"$\lambda_2$"),
    ("network", None, None, r"$H_1,\ \lambda_1$", r"$\lambda_1$"),
]


def tidy(ax, title):
    ax.tick_params(labelsize=6.3, length=2)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_title(title, fontsize=7.2, color="0.2", pad=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def mass_panel(ax, res, labels, rng):
    data = [res["mass"][res["y"] == "A"], res["mass"][res["y"] == "B"]]
    bp = ax.boxplot(data, positions=[0, 1], widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(lw=1.2), whiskerprops=dict(color="0.55", lw=0.9),
                    capprops=dict(color="0.55", lw=0.9), boxprops=dict(lw=1.0), zorder=2)
    for patch, med, col in zip(bp["boxes"], bp["medians"], (C1, C2)):
        patch.set_facecolor(col)
        patch.set_alpha(0.45)
        patch.set_edgecolor(col)
        med.set_color(col)
        med.set_linewidth(1.4)
    for xi, v in enumerate(data):
        ax.scatter(xi + rng.uniform(-0.12, 0.12, v.size), v, s=4, color="k", lw=0, zorder=3, alpha=0.35)
    ax.set_xticks([0, 1])
    for lab, col in zip(ax.set_xticklabels(labels, fontsize=6.5, fontweight="bold"), (C1, C2)):
        lab.set_color(col)
    ax.set_xlim(-0.62, 1.62)
    ax.set_ylim(0, float(res["mass"].max()) * 1.18)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    tidy(ax, "Off-diagonal landscape mass")


def accuracy_panel(ax, acc):
    degrees = ["H0", "H1", "H0+H1"]
    pretty = {"H0": r"$H_0$", "H1": r"$H_1$", "H0+H1": r"$H_0\!+\!H_1$"}
    xs = [i + 1.4 for i in range(3)]
    ax.bar([0], [acc["1PH"]], width=0.7, color=C_1PH, edgecolor="k", lw=0.5, zorder=3)
    ax.bar(xs, [acc[d] for d in degrees], width=0.7, color=C_3PH, edgecolor="k", lw=0.5, zorder=3)
    ax.axhline(1 / len(TOPOS), color="0.15", ls="--", lw=1.0, zorder=4)
    for x, v, col in [(0, acc["1PH"], "0.35")] + [(x, acc[d], C_3PH) for x, d in zip(xs, degrees)]:
        ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.4,
                    color=col, fontweight="bold" if col == C_3PH else "normal")
    ax.set_xticks([0] + xs)
    ax.set_xticklabels([pretty["H0+H1"]] + [pretty[d] for d in degrees], fontsize=6.0)
    ax.annotate("1PH", xy=(0, -0.26), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6.8,
                color="0.3")
    ax.annotate("3PH", xy=(sum(xs) / 3, -0.26), xycoords=("data", "axes fraction"), ha="center", va="top",
                fontsize=6.8, color=C_3PH, fontweight="bold")
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1.0])
    tidy(ax, "Leave-one-out accuracy")


def plot(res):
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_WIDTH))
    atlas = fig.add_gridspec(len(ROWS), 1, hspace=0.34, left=0.05, right=0.975, top=0.925, bottom=0.065)
    for r, (name, titles, schems, tag, lam) in enumerate(ROWS):
        d = res[name]
        cmax = float(max(d["fields"]["A"].max(), d["fields"]["B"].max())) or 1.0
        _, box = volume_png(d["fields"]["B"], d["rs"], d["T"], cmax, return_box=True)
        imgA, imgB = (volume_png(d["fields"][k], d["rs"], d["T"], cmax, crop_box=box) for k in "AB")
        dy = 0.02 if r == 0 else -0.10
        if name == "network":
            top = atlas[r].subgridspec(1, 4, width_ratios=[1.30, 1.92, 0.42, 0.72], wspace=0.10)
            taxonomy = top[0].subgridspec(2, 4, wspace=0.20, hspace=0.35)
            accent = {"bowtie": C1, "ring": C2}
            for i, topo in enumerate(TOPOS):
                draw_topo(fig.add_subplot(taxonomy[divmod(i, 4)]), topo, accent.get(topo, "0.5"),
                          1.4 if topo in accent else 0.9, 11, frame=accent.get(topo))
            vg = top[1].subgridspec(1, 2, wspace=0.02)
            axL, axR = place_cube(fig, vg[0], imgA), place_cube(fig, vg[1], imgB)
            inset_topo(axL, "bowtie", C1)
            inset_topo(axR, "ring", C2)
            readcell = top[3]
        else:
            top = atlas[r].subgridspec(1, 6, width_ratios=[0.65, 0.96, 0.65, 0.96, 0.42, 0.72], wspace=0.10)
            for cell, draw, title, col in zip((top[0], top[2]), schems, titles, (C1, C2)):
                ax = fig.add_subplot(cell)
                draw(ax)
                ax.set_title(title, fontsize=7.0, color=col, fontweight="bold", pad=2)
            axL, axR = place_cube(fig, top[1], imgA), place_cube(fig, top[3], imgB)
            readcell = top[5]
        tag_cube(axL, tag, dy)
        tag_cube(axR, tag, dy)
        fig.text(0.008, atlas[r].get_position(fig).y1 + 0.012, "ABCD"[r], fontsize=12, fontweight="bold",
                 va="top", ha="left")

        pB = axR.get_position(fig)
        ch = 0.58 * pB.height
        cb_x, cb_y0 = pB.x1 + 0.006, pB.y0 + 0.5 * (pB.height - ch)
        landscape_colorbar(fig, cmax, labelsize=6.3, cax=fig.add_axes([cb_x, cb_y0, 0.011, ch]),
                           orientation="vertical")
        fig.text(cb_x + 0.0055, cb_y0 - 0.011, lam, ha="center", va="top", fontsize=7.6, color="0.2")

        axfin = fig.add_subplot(readcell)
        if name == "network":
            accuracy_panel(axfin, d["acc"])
        else:
            mass_panel(axfin, d, titles, np.random.default_rng(100 + r))
        bh, qb = 0.82 * pB.height, axfin.get_position(fig)
        axfin.set_position([qb.x0, pB.y0 + 0.5 * (pB.height - bh), qb.width, bh])
    return fig


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "plot"
    if step == "landscapes":
        landscapes()
    elif step == "results":
        compute_results()
    else:
        sns.set_theme(context="paper", style="whitegrid", palette="Set2")
        style(**{"lines.linewidth": 1.4, "hatch.linewidth": 0.5})
        savefig(plot(pickle.loads((CACHE / "fig2.pkl").read_bytes())), "atlas_rows", png_dpi=300)
