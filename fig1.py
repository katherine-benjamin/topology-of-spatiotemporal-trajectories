"""Figure 1: schematic of spatiotemporal persistence landscapes.

    python fig1.py
"""
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, ConnectionPatch
from pypdf import PdfReader, PdfWriter, Transformation
from ripser import ripser

from common import FIGURES, grey_below_colorscale, landscape_colorbar, scene_png, style, volume_trace

N = 16
T_GRID = np.linspace(0.0, 1.0, 241)
ANCHORS = (0.12, 0.50, 0.88)
R_MAX = 2.0
H1_COLOR = "#CC79A7"
LAND_COLOR = "#a8487f"
WINDOWS = [(0.50, 0.50), (0.12, 0.50), (0.12, 0.88)]
WINDOW_COLORS = ["#1b9e77", "#7570b3", "#e7298a"]
SHAPE_FILL = "0.9"
CMAP_DIST = LinearSegmentedColormap.from_list("dist_blues", plt.cm.Blues(np.linspace(0.08, 0.95, 256)))
WIDTH, A_WIDTH, C_WIDTH = 7.043, 2.4, 3.4
SCENE_TEXT_SCALE = 1.6 * 8 / 7
RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "text.usetex": False, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "hatch.linewidth": 0.5, "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black", "grid.color": "0.9", "grid.linewidth": 0.6,
    "figure.dpi": 1000, "savefig.dpi": 300, "savefig.bbox": "standard", "pdf.fonttype": 42,
    "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
    "xtick.labelcolor": "black", "ytick.labelcolor": "black",
}


def ring(center, radius, n, seed):
    rng = np.random.default_rng(seed)
    th = 2 * np.pi * np.arange(n) / n + 0.05 * rng.normal(size=n)
    return np.c_[np.cos(th), np.sin(th)] * radius + center + 0.03 * rng.normal(size=(n, 2))


def cloud_one_loop(seed=3):
    rng = np.random.default_rng(seed)
    th = 2 * np.pi * np.arange(13) / 13 + 0.07 * rng.normal(size=13)
    return np.c_[np.cos(th), np.sin(th)] + 0.04 * rng.normal(size=(13, 2))


def cloud_components(seed=4):
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.15, -0.6), (1.2, -0.5), (0.05, 1.1)])
    return np.vstack([c + 0.16 * rng.normal(size=(n, 2)) for c, n in zip(centers, (8, 7, 8))])


def cloud_two_loops(seed=0):
    return np.vstack([ring((-1.25, 0.00), 0.95, 7, seed), ring((1.35, 0.10), 0.70, 12, seed + 50)])


def cloud_three_loops(seed=0):
    return np.vstack([ring((-1.30, -0.10), 1.02, 6, seed), ring((1.00, 0.85), 0.81, 7, seed + 50),
                      ring((1.35, -0.95), 0.55, 11, seed + 100)])


def cloud_sphere(seed=5):
    rng = np.random.default_rng(seed)
    i = np.arange(40) + 0.5
    phi, theta = np.arccos(1 - 2 * i / 40), np.pi * (1 + 5 ** 0.5) * i
    sph = np.c_[np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    return sph + 0.04 * rng.normal(size=(40, 3))


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def trajectories(seed=7):
    """N points moving from two clusters to a circle to a smaller circle, shape (len(T_GRID), N, 2).
    Points 0, 8 and then 4, 12 pass through the origin during the morphs."""
    rng = np.random.default_rng(seed)
    theta = 2 * np.pi * (np.arange(N) + 0.5) / N
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    lr = np.where((circle[:, 0] < 0)[:, None], (-1.7, 0.12), (1.7, -0.12)) + 0.20 * rng.normal(size=(N, 2))
    small = 0.55 * circle + 0.03 * rng.normal(size=(N, 2))
    a12 = smoothstep((T_GRID - 0.25) / 0.15)[:, None]
    a23 = smoothstep((T_GRID - 0.60) / 0.15)[:, None]

    def bezier(a, start, end, via):
        return (1 - a) ** 2 * start + 2 * a * (1 - a) * via + a ** 2 * end
    pos = np.zeros((len(T_GRID), N, 2))
    for i in range(N):
        via1 = (-1 if i in (0, 8) else 1) * (lr[i] + circle[i]) / 2
        via2 = (-1 if i in (4, 12) else 1) * (circle[i] + small[i]) / 2
        pos[:, i] = np.where(a23 > 1e-9, bezier(a23, circle[i], small[i], via2), bezier(a12, lr[i], circle[i], via1))
    ph = rng.uniform(0, 2 * np.pi, size=(N, 2))
    fr = rng.uniform(1.0, 2.0, size=(N, 2))
    return pos + 0.02 * np.sin(2 * np.pi * fr[None] * T_GRID[:, None, None] + ph[None])


def dist_matrix(pts):
    return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)


def window_dist(pos, s, e):
    """Entrywise min of the distance matrices over the times in [s, e]."""
    i0, i1 = (int(np.argmin(np.abs(T_GRID - t))) for t in (s, e))
    return np.stack([dist_matrix(p) for p in pos[i0:i1 + 1]]).min(axis=0)


def h1(D):
    return ripser(np.asarray(D, dtype=float), distance_matrix=True, maxdim=1)["dgms"][1]


def landscape1(dgm, grid):
    dgm = dgm[np.isfinite(dgm).all(axis=1)] if len(dgm) else dgm
    if len(dgm) == 0:
        return np.zeros(len(grid))
    return np.clip(np.minimum(grid[None] - dgm[:, :1], dgm[:, 1:] - grid[None]), 0.0, None).max(axis=0)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def points(ax, pts, s=9, lw=0.4):
    ax.scatter(*pts.T, s=s, c="0.82", edgecolors="k", linewidths=lw, zorder=3, clip_on=False)


def arrow(fig, ax_from, ax_to, b=(0.0, 0.5)):
    return fig.add_artist(ConnectionPatch(xyA=(1.0, 0.5), coordsA=ax_from.transAxes, xyB=b,
                                          coordsB=ax_to.transAxes, arrowstyle="-|>", mutation_scale=9,
                                          color="black", lw=0.9, shrinkA=4, shrinkB=4))


def heatmap(ax, D, vmax):
    im = ax.imshow(D, cmap=CMAP_DIST, vmin=0.0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_edgecolor("black")
        sp.set_linewidth(0.6)
    return im


def barcode(ax, dgm):
    order = np.lexsort((np.where(np.isfinite(dgm[:, 1]), dgm[:, 1], np.inf), dgm[:, 0]))
    for y, (b, d) in enumerate(dgm[order]):
        ax.hlines(y, b, min(d, R_MAX), color=H1_COLOR, lw=1.6)
    ax.set_xlim(0, R_MAX)
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(-1.0, len(dgm))
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Rips scale $r$")


def landscape_plot(ax, dgm):
    grid = np.linspace(0, R_MAX, 400)
    lam = landscape1(dgm, grid)
    ax.fill_between(grid, 0, lam, color=LAND_COLOR, alpha=0.25, lw=0)
    ax.plot(grid, lam, color=LAND_COLOR, lw=1.2)
    ax.set_xlim(0, R_MAX)
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(0, 1.2 * lam.max() if lam.max() > 0 else 1.0)
    ax.set_xlabel("Rips scale $r$")


def panel_a(fig):
    """Point clouds with a component, loop and void feature, over the shapes they were sampled from."""
    gs = fig.add_gridspec(1, 3, wspace=0.08)
    axes = []
    for j, (pts, k, feature) in enumerate([(cloud_components(), 0, "Components"),
                                           (cloud_one_loop(), 1, "Loop"), (cloud_sphere(), 2, "Void")]):
        if k == 2:
            ax = fig.add_subplot(gs[j], projection="3d")
            u, v = np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20)
            ax.plot_surface(0.97 * np.outer(np.cos(u), np.sin(v)), 0.97 * np.outer(np.sin(u), np.sin(v)),
                            0.97 * np.outer(np.ones_like(u), np.cos(v)), color=SHAPE_FILL, alpha=0.35,
                            linewidth=0, shade=False, zorder=0)
            ax.scatter(*pts.T, s=8, c="0.82", edgecolors="k", linewidths=0.35, depthshade=True)
            ax.set_axis_off()
            for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                set_lim(-1.3, 1.3)
            ax.set_box_aspect((1, 1, 1), zoom=1.4)
            ax.view_init(elev=14, azim=-63)
        else:
            ax = fig.add_subplot(gs[j])
            if k == 0:
                for c in [(-1.15, -0.6), (1.2, -0.5), (0.05, 1.1)]:
                    ax.add_patch(Circle(c, 0.42, fc=SHAPE_FILL, ec="none", zorder=1))
            else:
                ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=SHAPE_FILL, lw=3.5, zorder=1))
            points(ax, pts)
            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-1.55, 1.55)
            ax.set_aspect("equal")
            bare(ax)
        ax.set_title(f"$H_{k}$\n{feature}", fontsize=9, fontweight="bold", linespacing=1.15)
        axes.append(ax)
    return axes


def panel_b(fig):
    """Point cloud -> distance matrix -> barcode -> landscape."""
    pts = cloud_two_loops()
    D = dist_matrix(pts)
    dgm = h1(D)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.0, 1.0, 1.0], wspace=0.35)
    ax_cloud = fig.add_subplot(gs[0])
    points(ax_cloud, pts, s=10)
    ax_cloud.set(xlim=(-2.2, 2.2), ylim=(-1.25, 1.25))
    ax_cloud.set_aspect("equal")
    bare(ax_cloud)
    ax_cloud.set_title("Point cloud $X$")
    ax_mat = fig.add_subplot(gs[1])
    heatmap(ax_mat, D, D.max())
    ax_mat.set_title("Distances $D$")
    ax_bar = fig.add_subplot(gs[2])
    barcode(ax_bar, dgm)
    ax_bar.set_title("Barcode ($H_1$)")
    ax_land = fig.add_subplot(gs[3])
    landscape_plot(ax_land, dgm)
    ax_land.set_yticks([0, 0.4])
    ax_land.set_yticklabels(["0", "0.4"])
    ax_land.set_title(r"Landscape $\lambda_1$ ($H_1$)")
    arr = arrow(fig, ax_cloud, ax_mat)
    arrow(fig, ax_mat, ax_bar)
    arrow(fig, ax_bar, ax_land, b=(-0.2, 0.5))
    fig.manual_layout = lambda: layout_b(fig, ax_cloud, [ax_mat, ax_bar, ax_land], arr)
    return [ax_cloud, ax_mat, ax_bar, ax_land]


def layout_b(fig, ax_cloud, squares, arr, side=52, gap=20, top=17, left=16, right=3, drop=14, halfwidth=2.2):
    """Positions in points: three equal squares with equal gaps, and the cloud centred level with them."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    r = fig.canvas.get_renderer()
    W, H = (v * 72 for v in fig.get_size_inches())
    land = squares[-1]
    tick_w = land.get_position().x0 * W - min(t.get_window_extent(r).x0 for t in land.get_yticklabels()) * 72 / fig.dpi
    title_over = max(0, (land.title.get_window_extent(r).width * 72 / fig.dpi - side) / 2)
    y0 = H - top - side
    xs = [W - right - title_over - side]
    xs.insert(0, xs[0] - tick_w - gap - side)
    xs.insert(0, xs[0] - gap - side)
    for ax, x in zip(squares, xs):
        ax.set_aspect("auto")
        ax.set_position([x / W, y0 / H, side / W, side / H])
    wc, hc = xs[0] - gap - left, side + drop
    f = (drop + side / 2) / hc
    k = wc / (2 * halfwidth)
    ax_cloud.set_aspect("auto")
    ax_cloud.set_position([left / W, (y0 - drop) / H, wc / W, hc / H])
    ax_cloud.set(xlim=(-halfwidth, halfwidth), ylim=(-f * hc / k, (1 - f) * hc / k))
    arr.xy1 = (1.0, f)


def panel_c(fig):
    """1, 2 and 3 loops: point cloud, distance matrix, landscape."""
    gs = fig.add_gridspec(3, 3, width_ratios=[1.0, 0.85, 1.3], wspace=0.25, hspace=0.18)
    lands = []
    for k, (pts, label) in enumerate([(cloud_one_loop(), "1 loop"), (cloud_two_loops(), "2 loops"),
                                      (cloud_three_loops(), "3 loops")]):
        D = dist_matrix(pts)
        ax_cloud = fig.add_subplot(gs[k, 0])
        points(ax_cloud, pts, s=5, lw=0.3)
        ax_cloud.set_xlim(-2.45, 2.45)
        ax_cloud.set_ylim(-1.7, 1.7)
        ax_cloud.set_aspect("equal")
        bare(ax_cloud)
        ax_cloud.set_xlabel(label, fontsize=8, labelpad=5, color="black")
        ax_mat = fig.add_subplot(gs[k, 1])
        heatmap(ax_mat, D, D.max())
        ax_land = fig.add_subplot(gs[k, 2])
        landscape_plot(ax_land, h1(D))
        lands.append(ax_land)
        if k == 0:
            ax_cloud.set_title("Point cloud")
            ax_mat.set_title("Distance matrix")
            ax_land.set_title(r"Landscape $\lambda_1$ ($H_1$)")
            titled = [ax_cloud, ax_mat, ax_land]
        if k < 2:
            ax_land.set_xlabel(None)
        arrow(fig, ax_cloud, ax_mat)
        arrow(fig, ax_mat, ax_land, b=(-0.28, 0.5))
    ymax = max(ax.get_ylim()[1] for ax in lands)
    for ax in lands:
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, 0.25, 0.5])
        ax.set_yticklabels(["0", "0.25", "0.5"])
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"] if ax is lands[-1] else [])
    return titled


def panel_d(fig):
    """Distance matrices of time intervals, placed at (start, end), with the inclusion maps."""
    pos = trajectories()
    t1, t2, t3 = ANCHORS
    lattice = [(t1, t1), (t2, t2), (t3, t3), (t1, t2), (t2, t3), (t1, t3)]
    mats = {w: window_dist(pos, *w) for w in lattice}
    vmax = max(D.max() for D in mats.values())
    marked = dict(zip(WINDOWS, WINDOW_COLORS))
    ax = fig.add_subplot(111)
    ax.grid(False)
    LO, HI = -0.08, 1.0
    ax.fill([LO, HI, LO], [LO, HI, HI], fc="0.95", ec="none", lw=0, zorder=1)
    ax.plot([LO, HI], [LO, HI], ls="--", color="black", lw=0.7, zorder=2)
    side = 0.20
    for (s, e) in lattice:
        axm = ax.inset_axes([s - side / 2, e - side / 2, side, side], transform=ax.transData, zorder=4)
        im = heatmap(axm, mats[(s, e)], vmax)
        if (s, e) in marked or s == e:
            for sp in axm.spines.values():
                sp.set_edgecolor(marked.get((s, e), "black"))
                sp.set_linewidth(1.6 if (s, e) in marked else 0.8)
    da = 0.15
    t0, t9 = LO + da + 0.03, HI - da - 0.03
    ax.annotate("", xy=(t9 + da, t9 - da), xytext=(t0 + da, t0 - da),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=8), annotation_clip=False)
    dl = da + 0.045
    ax.text(0.5 + dl, 0.5 - dl, "Trajectory over time", rotation=45, rotation_mode="anchor", ha="center",
            va="center", fontsize=8, color="black")
    gap = side / 2 + 0.02
    for (sa, ea), (sb, eb) in [((t1, t1), (t1, t2)), ((t1, t2), (t1, t3)), ((t2, t2), (t2, t3)),
                               ((t2, t2), (t1, t2)), ((t3, t3), (t2, t3)), ((t2, t3), (t1, t3))]:
        if sa == sb:
            xy, xytext = (sb, eb - gap), (sa, ea + gap)
        else:
            xy, xytext = (sb + gap, eb), (sa - gap, ea)
        ax.annotate("", xy=xy, xytext=xytext, arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8,
                                                              mutation_scale=7))
    ax.set_xlim(LO, HI)
    ax.set_ylim(LO, HI)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Start time $t_1$", labelpad=6)
    ax.set_ylabel("End time $t_2$", labelpad=6)
    cb = fig.colorbar(im, ax=ax, shrink=0.55, aspect=14, pad=0.07)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title("$D_{[t_1,t_2]}$", fontsize=8, pad=4)


def scene(traces, ts):
    """Plotly scene over (end, start, r) in [0, 1]^2 x [0, R_MAX], with native ticks."""
    axd = dict(showbackground=False, showgrid=True, gridcolor="rgb(200,200,200)", zeroline=False, tickangle=0,
               tickfont=dict(size=10 * ts, family="Arial", color="black"), title=dict(text=""))

    def a(x, y, z, text, xs, ys, angle):
        return dict(x=x, y=y, z=z, text=text, showarrow=False, xshift=xs * ts, yshift=ys * ts, textangle=angle,
                    font=dict(size=14 * ts, family="Arial", color="black"))
    sc = dict(xaxis=dict(autorange="reversed", range=[0, 1], tickvals=[0, 0.5, 1], **axd),
              yaxis=dict(range=[0, 1], tickvals=[0, 0.5, 1], **axd),
              zaxis=dict(range=[0, R_MAX], tickvals=[0, 1, 2], **axd), aspectmode="cube",
              annotations=[a(0.5, 1, 0, "End time <i>t</i><sub>2</sub>", 27, -42, -29),
                           a(0, 0.5, 0, "Start time <i>t</i><sub>1</sub>", -27, -42, 29),
                           a(0, 0, R_MAX / 2, "Rips scale <i>r</i>", -50, 0, -90)])
    return scene_png(traces, sc, 900, 820, (10, 110, 110, 60), scale=2)


def tent_traces(pos, cmax):
    """The base triangle and, over each marked interval, its lambda_1 as a sheet along r, colored as in
    the volume."""
    import plotly.graph_objects as go
    flat = dict(ambient=1, diffuse=0, specular=0)
    traces = [
        go.Mesh3d(x=[0, 1, 1], y=[0, 1, 0], z=[0, 0, 0], i=[0], j=[1], k=[2], color="rgb(235,235,235)",
                  opacity=0.8, lighting=flat, hoverinfo="skip"),
        go.Scatter3d(x=[0, 1, 1, 0], y=[0, 1, 0, 0], z=[0, 0, 0, 0], mode="lines", line=dict(color="black", width=3)),
        go.Scatter3d(x=[0, 1], y=[0, 1], z=[0, 0], mode="lines", line=dict(color="black", width=3, dash="dash")),
    ]
    grid = np.linspace(0, R_MAX, 240)
    u = 0.45 / np.sqrt(2)
    cs = dict(colorscale=grey_below_colorscale(), cmin=0.0, cmax=cmax)
    for s, e in WINDOWS:
        lam = landscape1(h1(window_dist(pos, s, e)), grid)
        nz = np.nonzero(lam > 1e-6)[0]
        ztop = min(R_MAX, grid[nz[-1]] + 0.06) if len(nz) else 0.0
        m = grid <= ztop
        z, xs, ys, n = grid[m], e + u * lam[m], s + u * lam[m], int(m.sum())
        i = np.arange(n - 1)
        traces += [
            go.Mesh3d(x=np.r_[np.full(n, e), xs], y=np.r_[np.full(n, s), ys], z=np.r_[z, z],
                      i=np.r_[i, i], j=np.r_[i + n, i + n + 1], k=np.r_[i + n + 1, i + 1],
                      intensity=np.r_[lam[m], lam[m]], showscale=False, opacity=0.6, hoverinfo="skip",
                      lighting=flat, **cs),
            go.Scatter3d(x=np.r_[e, xs, e], y=np.r_[s, ys, s], z=np.r_[0, z, ztop], mode="lines",
                         line=dict(color=np.r_[0, lam[m], 0], width=5, **cs)),
            go.Scatter3d(x=[e, e], y=[s, s], z=[0, R_MAX], mode="lines", line=dict(color="black", width=3, dash="dot")),
            go.Scatter3d(x=[e], y=[s], z=[0], mode="markers", marker=dict(size=5, color="black")),
        ]
    return traces


def lambda_field(pos, res=121, n_r=120):
    """lambda_1(start, end, r) of H1 over all intervals on a res x res grid of times."""
    stack = np.stack([dist_matrix(p) for p in pos])
    svals = np.linspace(0, 1, res)
    idx = np.abs(T_GRID[None, :] - svals[:, None]).argmin(axis=1)
    rgrid = np.linspace(0, R_MAX, n_r)
    F = np.zeros((res, res, n_r))
    for i in range(res):
        D, last = stack[idx[i]].copy(), idx[i]
        for j in range(i, res):
            if idx[j] > last:
                D = np.minimum(D, stack[last + 1:idx[j] + 1].min(axis=0))
                last = idx[j]
            F[i, j] = landscape1(h1(D), rgrid)
    return svals, rgrid, F


def panel_e(fig):
    pos = trajectories()
    svals, rgrid, F = lambda_field(pos)
    cmax = float(F.max())
    left = scene(tent_traces(pos, cmax), SCENE_TEXT_SCALE)
    right = scene([volume_trace(F, svals, rgrid, cmax)], SCENE_TEXT_SCALE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.32, 1], wspace=0.02)
    ax1, ax_mid, ax2 = (fig.add_subplot(gs[i]) for i in range(3))
    bare(ax_mid)
    ax_mid.set(xlim=(0, 1), ylim=(0, 1))
    ax_mid.annotate("", xy=(0.97, 0.5), xytext=(0.03, 0.5),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2, mutation_scale=11))
    ax_mid.text(0.5, 0.54, "Stack $\\lambda_1$\nover all\nintervals", ha="center", va="bottom", fontsize=8,
                color="black", linespacing=1.2)
    for ax, img, title in [(ax1, left, r"Landscape $\lambda_1$ for each interval $[t_1, t_2]$"),
                           (ax2, right, r"Spatiotemporal landscape $\lambda_1(t_1, t_2, r)$")]:
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title)
    ax1.set_anchor("E")
    ax2.set_anchor("W")
    cb = landscape_colorbar(fig, cmax, labelsize=7, ax=ax2, shrink=0.6, aspect=14, pad=0.02)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title(r"$\lambda_1$", fontsize=8, pad=4)


def align_titles(fig, axes):
    """Move the axes titles to one common height."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    inv = fig.transFigure.inverted()
    y = max(inv.transform(ax.title.get_window_extent())[0, 1] for ax in axes)
    for ax in axes:
        (x0, _), (x1, _) = inv.transform(ax.title.get_window_extent())
        t = ax.title
        fig.text(max((x0 + x1) / 2, (x1 - x0) / 2 + 0.003), y, t.get_text(), ha="center", va="bottom",
                 fontsize=t.get_fontsize(), color=t.get_color(), fontweight=t.get_fontweight(),
                 linespacing=t.get_linespacing())
        ax.set_title("")


ROWS = [([("A", panel_a, A_WIDTH), ("B", panel_b, WIDTH - A_WIDTH)], 1.33),
        ([("C", panel_c, C_WIDTH), ("D", panel_d, WIDTH - C_WIDTH)], 3.1),
        ([("E", panel_e, WIDTH)], 3.1)]


def stack_pdfs(rows, dest):
    """Place one-page PDFs in rows, each row centred and its panels top-aligned."""
    rows = [[PdfReader(p).pages[0] for p in row] for row in rows]
    widths = [sum(float(p.mediabox.width) for p in row) for row in rows]
    heights = [max(float(p.mediabox.height) for p in row) for row in rows]
    writer = PdfWriter()
    page = writer.add_blank_page(width=max(widths), height=sum(heights))
    y = sum(heights)
    for row, rw, rh in zip(rows, widths, heights):
        y -= rh
        x = (max(widths) - rw) / 2
        for p in row:
            page.merge_transformed_page(p, Transformation().translate(x, y + rh - float(p.mediabox.height)))
            x += float(p.mediabox.width)
    page.compress_content_streams()
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    with open(dest, "wb") as fh:
        writer.write(fh)


def main():
    style(**RC)
    FIGURES.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for row, height in ROWS:
            for letter, draw, width in row:
                fig = plt.figure(figsize=(width, height), layout="constrained")
                fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
                titled = draw(fig)
                if hasattr(fig, "manual_layout"):
                    fig.manual_layout()
                fig.suptitle(letter, x=0.004, ha="left", fontsize=11, fontweight="bold")
                if titled:
                    align_titles(fig, titled)
                fig.savefig(Path(tmp) / f"{letter}.pdf")
                plt.close(fig)
        stack_pdfs([[Path(tmp) / f"{letter}.pdf" for letter, *_ in row] for row, _ in ROWS],
                   FIGURES / "figure_full.pdf")


if __name__ == "__main__":
    main()
