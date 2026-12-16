"""Figure 4: H2 spatiotemporal landscapes of a simulated growing sphere and of C. elegans embryos.

    python fig4.py simulate     # sphere simulation and backsample
    python fig4.py landscapes   # H2 landscapes of the sphere and the 90 C. elegans subsamples
    python fig4.py              # figure
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import mph
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch
from treecloud import (grad_toward_sphere, iterative_backsample, lognormal_spawn_times,
                       lognormal_split_times, run_multi_simulation, sparse_times_to_csv, sparse_to_csv,
                       write_metadata_json)
from treecloud.plot import plot_sparse
from treecloud.utils import trees_to_sparse

from common import (AXIS, DATA, FIG_WIDTH, VOL_FRAC, axis_labels, landscape_colorbar,
                    landscape_grid, savefig, scene_png, style, volume_trace)

SPHERE = DATA / "sphere"
CELEGANS = DATA / "celegans"
EMBRYOS = ["s1", "s2", "s3"]
N_T = 20
RS = np.linspace(0.0, 2.1, 120)
RS_SPHERE = np.linspace(0.0, 1.9, 120)
MAX_METRIC = 800.0
# per embryo, the subsample shown in C (those with the strongest H2 landscapes)
EXAMPLE = {"s1": "t20_n20_s10", "s2": "t20_n20_s2387487287", "s3": "t20_n20_s29384798237"}
EMBRYO_CUTS = [4, 12, 20]
EMBRYO_CMAPS = {"s1": "Greens", "s2": "Oranges", "s3": "Purples"}
EMBRYO_FRAC = 0.08


def simulate_sphere(center=np.zeros(3), radius=1.0):
    rng = np.random.default_rng(42)

    def project_to_sphere(pos):
        d = pos - center
        n = np.linalg.norm(d)
        return center + np.array([radius, 0.0, 0.0]) if n < 1e-12 else center + radius * d / n

    v = rng.standard_normal(3)
    return run_multi_simulation(
        grad_fn=grad_toward_sphere(center=center, radius=radius), max_active_vertices=100,
        split_time_fn=lognormal_split_times(100, 0.1), grad_scale=0.1, repulsion_scale=0.005,
        perturbation_scale=0.02, sphere_center=center, sphere_radius=radius,
        spawn_time_fn=lognormal_spawn_times(100, 0.1), max_trees=1, n_spawn_candidates=100,
        softening=0.2, max_step=0.2, n_initial_trees=1, position_constraint_fn=project_to_sphere,
        initial_positions=center + radius * v / np.linalg.norm(v), rng=rng)


def simulate():
    trees, meta = simulate_sphere()
    sampled, meta_bs = iterative_backsample(trees, num_samples=20, num_t_samples=30,
                                            rng=np.random.default_rng(42))
    sparse = trees_to_sparse(sampled, times=meta_bs["times"], root_value=-1)
    SPHERE.mkdir(parents=True, exist_ok=True)
    sparse_to_csv(sparse, SPHERE / "sphere_sparse.csv")
    sparse_times_to_csv(meta_bs["times"], SPHERE / "sphere_sparse_times.csv")
    write_metadata_json({"simulation": meta, "backsample_times": meta_bs["times"].tolist()},
                        SPHERE / "sphere_metadata.json")


def load_sparse(csv):
    df = pd.read_csv(csv)
    rows = [df[df["time_idx"] == t].sort_values("point_idx") for t in range(int(df["time_idx"].max()) + 1)]
    return ([r[["x", "y", "z"]].to_numpy(dtype=np.float64) for r in rows],
            [r["parent_idx"].to_numpy(dtype=np.int32) for r in rows])


def celegans_landscape(csv):
    """H2 landscape with positions scaled to unit RMS radius at the final time."""
    pos, parents = load_sparse(csv)
    P = pos[-1]
    c = float(np.sqrt(((P - P.mean(axis=0)) ** 2).sum(axis=1).mean()))
    L = mph.compute_spatiotemporal_landscapes_tree_sparse([p / c for p in pos], parents,
                                                          max_metric_value=MAX_METRIC / c, hom_dim=2)
    L.save(str(csv.parent / "landscape_h2.slan"))


def landscapes():
    pos, parents = load_sparse(SPHERE / "sphere_sparse.csv")
    mph.compute_spatiotemporal_landscapes_tree_sparse(
        pos, parents, max_metric_value=MAX_METRIC, hom_dim=2).save(str(SPHERE / "landscape_h2.slan"))
    with ProcessPoolExecutor() as ex:
        list(ex.map(celegans_landscape, sorted(CELEGANS.glob("s*/t20_n20_s*/sparse.csv"))))


def sparse_struct(csv):
    """A sparse.csv as the per-time lists of (coords, parent) that treecloud.plot_sparse takes."""
    df = pd.read_csv(csv)
    out = []
    for t in range(int(df["time_idx"].max()) + 1):
        rows = df[df["time_idx"] == t].sort_values("point_idx")
        out.append([(r[["x", "y", "z"]].to_numpy(float), int(r["parent_idx"])) for _, r in rows.iterrows()])
    return out


def upto(sparse, cut):
    """Frames before cut; later frames blanked so the time coloring stays fixed."""
    return list(sparse[:cut]) + [[] for _ in range(len(sparse) - cut)]


def load(path, rs, n_t):
    return landscape_grid(mph.SparseLandscape.load(str(path)), rs, n_t)


def volume(ax, field, rs, n_t, frac=VOL_FRAC, cmax=None, ts=1.3, nticks=None):
    cmax = (float(field.max()) if cmax is None else cmax) or 1.0
    axis = dict(AXIS, tickangle=0, tickfont=dict(size=14 * ts), **({"nticks": nticks} if nticks else {}))
    scene = dict(xaxis=dict(title=dict(text=""), autorange="reversed", **axis),
                 yaxis=dict(title=dict(text=""), **axis), zaxis=dict(title=dict(text=""), **axis),
                 annotations=axis_labels(n_t, rs.max(), ts))
    ax.imshow(scene_png(volume_trace(field, np.arange(n_t), rs, cmax, frac), scene, 820, 620,
                        (0, 0, 0, 0)))
    ax.axis("off")
    ax.grid(False)
    return cmax


def volume_panel(fig, ax, field, rs, n_t, label=r"$\lambda_1\,(H_2)$", left_align=False, **kw):
    x0 = ax.get_position().x0
    cmax = volume(ax, field, rs, n_t, **kw)
    cb = landscape_colorbar(fig, cmax, ax=ax, fraction=0.046, pad=0.10)
    cb.ax.set_title(label, fontsize=8, pad=4)
    if left_align:
        fig.canvas.draw()
        dx = ax.get_position().x0 - x0
        if dx > 1e-4:
            for a in (ax, cb.ax):
                p = a.get_position()
                a.set_position([p.x0 - dx, p.y0, p.width, p.height])


def draw_sphere(ax, center, radius):
    u, v = np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20)
    ax.plot_surface(center[0] + radius * np.outer(np.cos(u), np.sin(v)),
                    center[1] + radius * np.outer(np.sin(u), np.sin(v)),
                    center[2] + radius * np.outer(np.ones_like(u), np.cos(v)),
                    color="lightgrey", alpha=0.15, shade=True, zorder=1, edgecolor="none",
                    antialiased=True)


def embryo_grid(fig, cell):
    """Per embryo: the example subsample at three times, then its H2 landscape."""
    sparse = {e: sparse_struct(CELEGANS / e / EXAMPLE[e] / "sparse.csv") for e in EMBRYOS}
    fields = {e: load(CELEGANS / e / EXAMPLE[e] / "landscape_h2.slan", RS, N_T) for e in EMBRYOS}
    cmax = max(float(f.max()) for f in fields.values())
    nt = len(EMBRYO_CUTS)
    sub = cell.subgridspec(len(EMBRYOS), nt + 3, wspace=0.0, hspace=0.0,
                           width_ratios=[0.30] + [1.0] * nt + [1.5, 0.18])
    for r, e in enumerate(EMBRYOS):
        cmap = ListedColormap(plt.get_cmap(EMBRYO_CMAPS[e])(np.linspace(0.15, 1.0, 256)))
        axl = fig.add_subplot(sub[r, 0])
        axl.set_axis_off()
        axl.text(0.5, 0.5, e, transform=axl.transAxes, fontsize=10, va="center", ha="center")
        for c, cut in enumerate(EMBRYO_CUTS):
            ax = fig.add_subplot(sub[r, c + 1], projection="3d")
            plot_sparse(upto(sparse[e], cut + 1), ax=ax, color_mode="time", cmap=cmap, markersize=3,
                        linewidth=0.3, alpha=0.9, root_value=-1)
            ax.set_axis_off()
            ax.view_init(elev=18, azim=45)
            ax.set_box_aspect([1, 1, 1], zoom=1.458)
            if r == 0:
                ax.set_title(f"t = {cut}", fontsize=8)
        axv = fig.add_subplot(sub[r, nt + 1])
        volume(axv, fields[e], RS, N_T, frac=EMBRYO_FRAC, cmax=cmax)
        axv.set_anchor((0.7, 0.5))
    for r in range(len(EMBRYOS)):
        bc, bv = sub[r, nt].get_position(fig), sub[r, nt + 1].get_position(fig)
        y, hx = bc.y0 + bc.height / 2, bv.x0 + 0.15 * bv.width
        n = (0.34 * bv.width + 0.15 * bc.width) / 3
        fig.add_artist(FancyArrowPatch((hx - n, y), (hx, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=9, lw=1.0, color="0.35",
                                       clip_on=False, zorder=6))
    cax = fig.add_subplot(sub[:, nt + 2])
    landscape_colorbar(fig, cmax, frac=EMBRYO_FRAC, cax=cax).ax.set_title(
        r"$\lambda_1\,(H_2)$", fontsize=8, pad=4)
    p = cax.get_position()
    cax.set_position([p.x0 + 0.35 * p.width, p.y0 + 0.275 * p.height, 0.4 * p.width, 0.45 * p.height])


def plot():
    meta = json.loads((SPHERE / "sphere_metadata.json").read_text())
    center = np.array(meta["simulation"]["sphere_center"], dtype=float)
    radius = float(meta["simulation"]["sphere_radius"])
    sphere = sparse_struct(SPHERE / "sphere_sparse.csv")
    sphere_times = pd.read_csv(SPHERE / "sphere_sparse_times.csv")["t"].to_numpy()
    trees, _ = simulate_sphere(center, radius)
    grids, curves = [], {}
    for p in sorted(CELEGANS.glob("s*/t20_n20_s*/landscape_h2.slan")):
        g = load(p, RS, N_T)
        grids.append(g)
        curves.setdefault(p.parent.parent.name, []).append(np.trapezoid(g, RS, axis=2).sum(axis=0))

    fig = plt.figure(figsize=(FIG_WIDTH, FIG_WIDTH * 1.25))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.0, 3.6, 1.4], hspace=0.05,
                          left=0.03, right=0.95, top=0.97, bottom=0.05)

    # A: the sphere simulation over time; B: its H2 landscape
    top = gs[0].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.1)
    suba = top[0].subgridspec(2, 3, wspace=0.0, hspace=0.28)
    for k, cut in enumerate([5, 10, 15, 20, 25, len(sphere)]):
        ax = fig.add_subplot(suba[divmod(k, 3)], projection="3d")
        draw_sphere(ax, center, radius)
        for tree in trees:
            for vx in tree.all_vertices():
                seg = vx.trajectory[vx.trajectory[:, 0] <= sphere_times[cut - 1] + 1e-9]
                if len(seg) >= 2:
                    ax.plot(seg[:, 1], seg[:, 2], seg[:, 3], color="#444444", lw=0.4, alpha=0.5, zorder=2)
        plot_sparse(upto(sphere, cut), ax=ax, color_mode="component_time", markersize=3, linewidth=0.4,
                    alpha=0.9, root_value=-1)
        ax.set_axis_off()
        ax.view_init(elev=20, azim=45)
        ax.set_box_aspect([1, 1, 1], zoom=1.6)
        ax.set_title(f"t = {cut}", fontsize=8, pad=-4)
    volume_panel(fig, fig.add_subplot(top[1]), load(SPHERE / "landscape_h2.slan", RS_SPHERE, len(sphere)),
                 RS_SPHERE, len(sphere), nticks=6, ts=0.9)

    # C: C. elegans embryos
    embryo_grid(fig, gs[1])

    # D: mean H2 landscape over all subsamples; E: its mass by end time
    sub3 = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.3)
    volume_panel(fig, fig.add_subplot(sub3[0]), np.array(grids).mean(0), RS, N_T,
                 label=r"$\overline{\lambda}_1\,(H_2)$", left_align=True)
    ax = fig.add_subplot(sub3[1])
    colors = sns.color_palette("Dark2")
    for i, e in enumerate(sorted(curves)):
        ax.plot(np.arange(N_T), np.array(curves[e]).mean(0), color=colors[i], lw=1.4,
                linestyle=["-", "--", ":"][i], label=e)
    ax.set_xlabel("End time")
    ax.set_ylabel(r"$\|\overline{\lambda}_1\|_1$", rotation=0, ha="right", va="center")
    ax.set_xlim(0, N_T - 1)
    ax.margins(x=0)
    ax.set_ylim(0, 0.05)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=7)

    b0, b1, b2 = (gs[i].get_position(fig) for i in range(3))
    lab = dict(fontsize=11, fontweight="bold", va="bottom", ha="left")
    fig.text(b0.x0, b0.y1, "A", **lab)
    fig.text(top[1].get_position(fig).x0, b0.y1, "B", **lab)
    fig.text(b0.x0, b1.y1, "C", **lab)
    fig.text(b0.x0, b2.y1, "D", **lab)
    fig.canvas.draw()
    yl = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    fig.text(fig.transFigure.inverted().transform((yl.x0, 0))[0], b2.y1, "E", **lab)
    return fig


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "plot"
    if step == "simulate":
        simulate()
    elif step == "landscapes":
        landscapes()
    else:
        style(**{"axes.titlesize": 11, "axes.labelsize": 10})
        savefig(plot(), "mskcc_paper_figure")
