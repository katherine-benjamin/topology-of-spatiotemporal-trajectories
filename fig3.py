"""Figure 3 and Tables S1-S2: swarm behavior from spatiotemporal landscapes.

    python fig3.py landscapes   # landscapes of the 500 swarms (needs the raw swarm data)
    python fig3.py results      # cross-validation and example trajectories -> cache/fig3.pkl
    python fig3.py              # figure
    python fig3.py tables       # LaTeX for Tables S1 and S2
"""
import pickle
import sys

import h5py
import matplotlib.pyplot as plt
import mph
import numpy as np
import scipy.stats as sstats
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from common import (AXIS, CACHE, DATA, FIG_WIDTH, axis_labels, landscape_colorbar, landscape_grid,
                    savefig, scene_png, style, tick_labels, volume_trace)

RAW = DATA / "swarm_raw"
LANDSCAPES = DATA / "swarm"
N, N_AGENTS, N_T = 500, 30, 20
TARGETS = ["C", "l", "P", "M"]
TEX = {"C": "$C$", "l": r"$\ell$", "P": "$P$", "M": "$M$"}
EXAMPLES = [9, 73, 297]
RS_VOL = {0: np.linspace(0.0, 1.35, 70), 1: np.linspace(0.0, 1.4, 70)}
J = 15
TCRIT = sstats.t.ppf(0.975, J - 1)


def load_raw(idx=range(N)):
    with h5py.File(RAW / "swarmdata3d_PP.mat", "r") as f:
        refs = np.array(f["PP"])
        return np.array([f[refs[i]][:] for i in idx])


def frames(n_total):
    return np.unique(np.linspace(0, n_total - 1, N_T).round().astype(int))


def size(sub):
    """Mean over frames of the RMS distance to the centroid; sub is (agents, frames, 3)."""
    return float(np.sqrt(((sub - sub.mean(0, keepdims=True)) ** 2).sum(-1).mean(0)).mean())


def landscape_path(deg, i):
    return LANDSCAPES / f"landscape_h{deg}_{i}.slan"


def compute_landscapes():
    LANDSCAPES.mkdir(parents=True, exist_ok=True)
    traj = load_raw()
    fr = frames(traj.shape[1])
    for deg in (0, 1):
        for i in range(N):
            sub = np.ascontiguousarray(traj[i][np.ix_(fr, np.arange(N_AGENTS))].transpose(1, 0, 2),
                                       dtype=np.float64)
            L = mph.compute_spatiotemporal_landscapes_sparse(sub / size(sub), 800.0, deg)
            L.save(str(landscape_path(deg, i)))
            print(f"H{deg} {i}", flush=True)


def behavior(traj, last_n=40):
    pos = traj[:, -last_n:]
    vel = np.diff(traj[:, -(last_n + 1):], axis=1)
    r_rel = pos - pos.mean(axis=2, keepdims=True)
    v_hat = vel / np.maximum(np.linalg.norm(vel, axis=-1, keepdims=True), 1e-12)
    r_hat = r_rel / np.maximum(np.linalg.norm(r_rel, axis=-1, keepdims=True), 1e-12)
    P = np.linalg.norm(v_hat.mean(axis=2), axis=-1).mean(axis=1)
    M = np.linalg.norm(np.cross(r_hat, v_hat, axis=-1).mean(axis=2), axis=-1).mean(axis=1)
    return P, M


def windows(rs):
    """lambda_1 on the valid (start, end) windows and the radii rs, as (N_T, N_T, len(rs))."""
    t = np.arange(N_T, dtype=float)
    pairs = [(i, j) for i in range(N_T) for j in range(N_T) if N_T - t[i] <= t[j]]
    pi, pj = np.array(pairs).T
    grades = np.array([(t[i], t[j], r) for i, j in pairs for r in rs], dtype=float)

    def dense(L):
        out = np.zeros((N_T, N_T, len(rs)))
        out[pi, pj] = L.eval2(grades, 1)[:, 0].reshape(len(pairs), len(rs))
        return out
    return dense


def r_max(deg, sample, wide=40.0, npts=300):
    """Largest radius at which the mean landscape of the sample is non-negligible."""
    rs = np.linspace(0, wide, npts)
    dense = windows(rs)
    acc = sum(dense(mph.SparseLandscape.load(str(landscape_path(deg, i)))).reshape(-1, npts).mean(0)
              for i in sample)
    nz = np.where(acc > 1e-4 * acc.max())[0]
    return rs[nz[-1]] if len(nz) else wide


def compute_results():
    traj = load_raw()
    with h5py.File(RAW / "CL_data.mat", "r") as f:
        CL = np.array(f["CL"])
    P, M = behavior(traj)
    beh = {"C": CL[0], "l": CL[1], "P": P, "M": M}
    fr = frames(traj.shape[1])
    sizes = np.array([size(traj[i][np.ix_(fr, np.arange(N_AGENTS))].transpose(1, 0, 2))
                      for i in range(N)]).reshape(N, 1)
    t = np.arange(N_T)
    diag = (t[:, None] + t[None, :]) == N_T
    F = {}
    for deg in (0, 1):
        dense = windows(np.linspace(0, r_max(deg, range(0, N, 12)) * 1.03, 100))
        D = np.array([dense(mph.SparseLandscape.load(str(landscape_path(deg, i)))) for i in range(N)])
        F[f"1PH_H{deg}"] = D[:, diag].reshape(N, -1)
        F[f"3PH_H{deg}"] = D.reshape(N, -1)
    F["1PH"] = np.concatenate([F["1PH_H0"], F["1PH_H1"]], 1)
    F["3PH"] = np.concatenate([F["3PH_H0"], F["3PH_H1"]], 1)
    feats = {"size": sizes, **{k: F[k] for k in ["1PH_H0", "1PH_H1", "1PH", "3PH_H0", "3PH_H1", "3PH"]}}
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=0)
    ladder = {m: {} for m in feats}
    for target in TARGETS:
        for m, X in feats.items():
            steps = [PCA(n_components=50, random_state=0)] if X.shape[1] > 50 else []
            model = make_pipeline(*steps, RandomForestRegressor(
                n_estimators=150, max_features="sqrt", random_state=0, n_jobs=-1))
            ladder[m][target] = cross_val_score(model, X, beh[target], cv=cv, scoring="r2")
        print(f"{target} done", flush=True)
    segs = {}
    for i in EXAMPLES:
        seg = traj[i][-40:, :60, :]
        seg = seg - seg.reshape(-1, 3).mean(0)
        segs[i] = seg / np.sqrt((seg ** 2).sum(-1).mean())
    CACHE.mkdir(exist_ok=True)
    (CACHE / "fig3.pkl").write_bytes(pickle.dumps((beh, ladder, segs)))


def volume_png(field, rs, cmax, show, crop_box=None, return_box=False):
    ts = 1.6
    tick = dict(tickmode="array", tickvals=[0, 10, 20])
    scene = dict(
        xaxis=dict(title=dict(text=""), range=[N_T, 0], showticklabels=False, **tick, **AXIS),
        yaxis=dict(title=dict(text=""), range=[0, N_T], showticklabels=False, **tick, **AXIS),
        zaxis=dict(title=dict(text=""), nticks=4, showticklabels=False, **AXIS),
        annotations=axis_labels(N_T, rs.max(), ts, show)
        + tick_labels(N_T, (0, 10, 20), [(0.0, "0"), (0.5, "0.5"), (1.0, "1")], int(21.5 * ts)))
    return scene_png(volume_trace(field, np.arange(N_T), rs, cmax), scene, 820, 620,
                     (int(35 * ts), int(105 * ts), int(115 * ts), int(45 * ts)),
                     crop_box=crop_box, pad=0.05, return_box=return_box)


def example_volumes():
    """H0 and H1 landscapes of the example swarms, one color scale per degree; time axis titles
    on the bottom row and radius titles on the H0 column, at a fixed crop so all match in size."""
    vols, cmax = {0: {}, 1: {}}, {}
    for deg in (0, 1):
        fields = {i: landscape_grid(mph.SparseLandscape.load(str(landscape_path(deg, i))),
                                    RS_VOL[deg], N_T, valid_only=True) for i in EXAMPLES}
        cmax[deg] = max(float(f.max()) for f in fields.values())
        _, box = volume_png(fields[EXAMPLES[-1]], RS_VOL[deg], cmax[deg], ("time", "radius"),
                            return_box=True)
        for i in EXAMPLES:
            show = (("time",) if i == EXAMPLES[-1] else ()) + (("radius",) if deg == 0 else ())
            vols[deg][i] = volume_png(fields[i], RS_VOL[deg], cmax[deg], show, crop_box=box)
    return vols, cmax


def view_angle(n):
    return np.degrees(np.arcsin(np.clip(n[2], -1, 1))), np.degrees(np.arctan2(n[1], n[0]))


def rotation_view(seg):
    """View along the mean angular momentum."""
    r = (seg - seg.mean((0, 1)))[:-1]
    L = np.cross(r.reshape(-1, 3), np.diff(seg, axis=0).reshape(-1, 3)).mean(0)
    return view_angle(L / (np.linalg.norm(L) + 1e-12))


def velocity_view(seg, last=8):
    """View perpendicular to the mean velocity and to the swarm's widest lateral spread."""
    v = np.diff(seg[-last:], axis=0).reshape(-1, 3).mean(0)
    v = v / (np.linalg.norm(v) + 1e-12)
    pos = seg[-1] - seg[-1].mean(0)
    w = np.linalg.svd(pos - np.outer(pos @ v, v), full_matrices=False)[2][0]
    view = np.cross(v, w)
    return tuple(float(a) for a in view_angle(view / (np.linalg.norm(view) + 1e-12)))


def tails(ax, seg, tail=8, nsub=20, color=(0.121, 0.466, 0.705), lw=1.0, nsmooth=32):
    """Recent paths of a subsample of agents, fading into the past, with arrowheads."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from scipy.interpolate import make_interp_spline
    seg = seg[-tail:]
    agents = np.random.default_rng(1).choice(seg.shape[1], size=min(nsub, seg.shape[1]), replace=False)
    rgb = np.array(color)
    alpha = np.linspace(0.08, 1, nsmooth - 1) ** 1.3
    colors = np.concatenate([np.tile(rgb, (nsmooth - 1, 1)), alpha[:, None]], axis=1)
    ext = (seg.reshape(-1, 3).max(0) - seg.reshape(-1, 3).min(0)).max()
    t_old, t_new = np.linspace(0, 1, tail), np.linspace(0, 1, nsmooth)
    for a in agents:
        pts = seg[:, a, :]
        rp = make_interp_spline(t_old, pts, k=min(3, tail - 1), axis=0)(t_new)
        ax.add_collection3d(Line3DCollection(np.stack([rp[:-1], rp[1:]], axis=1), colors=colors,
                                             linewidths=lw))
        d = pts[-1] - pts[-2]
        if np.linalg.norm(d) > 1e-9:
            dh, L = d / np.linalg.norm(d), 0.07 * ext
            ax.quiver(*(pts[-1] - L * dh), *dh, length=L, normalize=True, color=rgb,
                      arrow_length_ratio=0.85, lw=0.9)
    lo, hi = seg.reshape(-1, 3).min(0), seg.reshape(-1, 3).max(0)
    pad = (hi - lo) * 0.12 + 1e-9
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])


def gain(ladder, a, b, t):
    d = np.asarray(ladder[a][t]) - np.asarray(ladder[b][t])
    return float(d.mean()), TCRIT * float(d.std(ddof=1)) / np.sqrt(J)


def plot(beh, ladder, segs):
    vols, vol_cmax = example_volumes()
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_WIDTH * 0.956))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 0.7], hspace=0.34,
                          left=0.09, right=0.95, top=0.96, bottom=0.10)
    top = gs[0].subgridspec(1, 2, width_ratios=[2.4, 1.0], wspace=0.30)

    # A: example swarms and their H0, H1 landscapes
    band = top[0].subgridspec(3, 3, hspace=-0.22, wspace=0.02)
    for r, i in enumerate(EXAMPLES):
        seg = segs[i]
        axt = fig.add_subplot(band[r, 0], projection="3d")
        tails(axt, seg, tail=3 if r == 1 else 8)
        axt.set_axis_off()
        axt.set_box_aspect((1, 1, 1), zoom=1.3)
        if r == 2:
            el, az = rotation_view(seg)
        elif r == 1:
            el, az = velocity_view(seg)
            az += 180
        else:
            el, az = 18, 40
        axt.view_init(elev=el, azim=az)
        sym = {"C": "C", "l": r"\ell", "P": "P", "M": "M"}
        axt.text2D(-0.10, 0.5, "\n".join(rf"${sym[k]} = {beh[k][i]:.2f}$" for k in TARGETS),
                   transform=axt.transAxes, va="center", ha="center", fontsize=8.5, linespacing=1.6)
        for col, deg in [(1, 0), (2, 1)]:
            axv = fig.add_subplot(band[r, col])
            axv.imshow(vols[deg][i], clip_on=False)
            axv.axis("off")
            axv.grid(False)
            q, s = axv.get_position(), 1.15
            axv.set_position([q.x0 - q.width * (s - 1) / 2, q.y0 - q.height * (s - 1) / 2,
                              q.width * s, q.height * s])
            if r == 0:
                axv.set_title(["(i)", "(ii)", "(iii)"][col], fontsize=11, pad=2, x=0.57)
        if r == 0:
            axt.set_title("(i)", fontsize=11, pad=-2)
    fig.canvas.draw()
    for col, deg in [(1, 0), (2, 1)]:
        p = band[2, col].get_position(fig)
        cax = fig.add_axes([p.x0 + 0.12 * p.width, p.y0 - 0.005, 0.76 * p.width, 0.008])
        cb = landscape_colorbar(fig, vol_cmax[deg], nbins=3, labelsize=8, cax=cax,
                                orientation="horizontal")
        cb.set_label(rf"$\lambda_1\;\;(H_{deg})$", fontsize=9.5, labelpad=1)

    # B, C: parameter space colored by polar and milling order
    right = top[1].subgridspec(2, 1, hspace=0.5)
    axp, axm = fig.add_subplot(right[0]), fig.add_subplot(right[1])
    for ax, key, title in [(axp, "P", "Polar order $P$"), (axm, "M", "Milling order $M$")]:
        sc = ax.scatter(beh["C"], beh["l"], c=beh[key], cmap="flare", s=9, edgecolor="none",
                        vmin=0, vmax=1)
        ax.set_xlabel("Interaction strength ($C$)", fontsize=8.5)
        ax.set_ylabel(r"Characteristic length ($\ell$)", fontsize=8.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6, length=2)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

    bot = gs[1].subgridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.34)

    # D: cross-validated R^2 per target and feature set
    colors = {"size": "#969696", "1PH": "#9ecae1", "3PH": "#e6550d"}
    bars = ["size", "1PH_H0", "3PH_H0", "1PH_H1", "3PH_H1"]
    axd = fig.add_subplot(bot[0])
    x = np.arange(len(TARGETS)) * 1.4
    G = 0.7
    u = [0.5, 1.5 + G, 2.5 + G, 3.5 + 2 * G, 4.5 + 2 * G]
    span = 5 + 2 * G
    w = 0.85 / span
    off = [(c - span / 2) * w for c in u]
    vals = {k: [np.mean(ladder[k][t]) for t in TARGETS] for k in bars}
    for k, key in enumerate(bars):
        axd.bar(x + off[k], vals[key], w, color=colors[key.split("_")[0]], edgecolor="black",
                linewidth=0.6)
    for ia, ib, lab in [(1, 2, r"$H_0$"), (3, 4, r"$H_1$")]:
        for gi in range(len(TARGETS)):
            axd.text(x[gi] + (off[ia] + off[ib]) / 2,
                     max(vals[bars[ia]][gi], vals[bars[ib]][gi]) + 0.02, lab,
                     ha="center", va="bottom", fontsize=5.5)
    axd.axhline(0, color="0.1", lw=1.3, zorder=2.5)
    axd.set_xticks(x)
    axd.set_xticklabels([TEX[t] for t in TARGETS])
    axd.tick_params(labelsize=7.5)
    axd.set_ylabel(r"CV $R^2$", fontsize=8.5)
    axd.set_ylim(-0.25, 1.0)
    handles = [Patch(facecolor=colors[k], edgecolor="black", linewidth=0.6, label=lab)
               for k, lab in [("size", "Average swarm size"), ("1PH", "1PH"), ("3PH", "3PH")]]
    axd.legend(handles=handles, frameon=False, fontsize=6.5, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.3, handlelength=1.2, handletextpad=0.5)
    axd.set_title("Random forest predictive performance", fontsize=9, pad=20)

    # E: 3PH - 1PH per degree, paired t intervals over the folds
    axe = fig.add_subplot(bot[1])
    xe = np.arange(len(TARGETS))
    for di, (a, b, lab, c, mk) in enumerate([("3PH_H0", "1PH_H0", r"$H_0$", "#009E73", "o"),
                                             ("3PH_H1", "1PH_H1", r"$H_1$", "#CC79A7", "s")]):
        m, e = zip(*[gain(ladder, a, b, t) for t in TARGETS])
        axe.errorbar(xe + (di - 0.5) * 0.2, m, yerr=e, fmt=mk, ms=3.6, color=c, ecolor=c,
                     elinewidth=1.0, capsize=1.5, label=lab, markeredgecolor="black",
                     markeredgewidth=0.4)
    axe.axhline(0, color="0.45", lw=0.7, ls="--")
    axe.set_xticks(xe)
    axe.set_xticklabels([TEX[t] for t in TARGETS])
    axe.tick_params(labelsize=7.5)
    axe.set_ylabel(r"CV $\Delta R^2$  (3PH $-$ 1PH)", fontsize=8.5)
    axe.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               columnspacing=0.8, handlelength=0.8, handletextpad=0.3)
    axe.set_title("Spatiotemporal gain", fontsize=9, pad=20)

    # panel letters: columns at the y-label edges, rows at the title tops
    fig.canvas.draw()
    ren, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()

    def left(ax):
        return inv.transform((ax.yaxis.label.get_window_extent(ren).x0, 0))[0]

    def top_of(ax):
        return inv.transform((0, ax.title.get_window_extent(ren).y1))[1]
    lab = dict(fontsize=11, fontweight="bold", va="top", ha="left")
    xr, yb = min(left(axp), left(axm)), max(top_of(axd), top_of(axe))
    fig.text(left(axd), top_of(axp), "A", **lab)
    fig.text(xr, top_of(axp), "B", **lab)
    fig.text(xr, top_of(axm), "C", **lab)
    fig.text(left(axd), yb, "D", **lab)
    fig.text(left(axe), yb, "E", **lab)
    return fig


def tables(ladder):
    rule = "0.05em"
    degrees = [(r"$H_0$", "1PH_H0", "3PH_H0"), (r"$H_1$", "1PH_H1", "3PH_H1"),
               (r"$H_0{+}H_1$", "1PH", "3PH")]
    keys = ["size"] + [k for _, lo, hi in degrees for k in (lo, hi)]
    n = len(keys)
    mid = ["", r"\SetCell[r=2]{c} {Mean swarm size}"]
    for label, *_ in degrees:
        mid += [r"\SetCell[c=2]{c} {%s}" % label, ""]
    body, bold = [], []
    for ri, t in enumerate(TARGETS, start=4):
        means = [float(np.mean(ladder[k][t])) for k in keys]
        body.append(f"{TEX[t]} & " + " & ".join(f"{m:.3f}" for m in means) + r" \\")
        bold.append(r"  cell{%d}{%d} = {font=\bfseries}," % (ri, int(np.argmax(means)) + 2))
    r2 = [r"\begin{table*}", r"\centering", r"\begin{tblr}{", r"  width = \linewidth,",
          r"  colspec = {Q[l] *{%d}{X[c, si={table-format=-1.3, detect-weight=true}]}}," % n,
          r"  row{1,2,3} = {font=\bfseries},", *bold,
          r"  hline{2} = {2-%d}{%s}," % (n + 1, rule), r"  hline{3} = {3-%d}{%s}," % (n + 1, rule),
          r"}", r"\toprule",
          r"\SetCell[r=3]{l} {Target} & \SetCell[c=%d]{c} {Cross-validated mean $R^2$}" % n
          + " &" * (n - 1) + r" \\",
          " & ".join(mid) + r" \\",
          " & ".join(["", ""] + ["{1PH}", "{3PH}"] * len(degrees)) + r" \\",
          r"\midrule", *body, r"\bottomrule", r"\end{tblr}", r"\end{table*}"]

    body, bold = [], []
    for ri, t in enumerate(TARGETS, start=3):
        cells = []
        for ci, (_, lo, hi) in enumerate(degrees, start=2):
            m, h = gain(ladder, hi, lo, t)
            cells.append(f"{m:.3f}({round(h * 1000)})")
            if abs(m) > h:
                bold.append(r"  cell{%d}{%d} = {font=\bfseries}," % (ri, ci))
        body.append(f"{TEX[t]} & " + " & ".join(cells) + r" \\")
    k = len(degrees)
    gain_table = [
        r"\begin{table*}", r"\centering", r"\begin{tblr}{", r"  width = \linewidth,",
        r"  colspec = {Q[l] *{%d}{X[c, si={table-format=+1.3(2), separate-uncertainty=true, "
        r"print-implicit-plus=true, detect-weight=true}]}}," % k,
        r"  row{1,2} = {font=\bfseries},", r"  hline{2} = {2-%d}{%s}," % (k + 1, rule), *bold,
        r"}", r"\toprule",
        r"\SetCell[r=2]{l} {Target} & \SetCell[c=%d]{c} {%s}"
        % (k, r"Spatiotemporal gain $\Delta R^2$ (3PH $-$ 1PH)") + " &" * (k - 1) + r" \\",
        "& " + " & ".join("{" + d[0] + "}" for d in degrees) + r" \\",
        r"\midrule", *body, r"\bottomrule", r"\end{tblr}", r"\end{table*}"]
    print("\n".join(r2) + "\n\n" + "\n".join(gain_table) + "\n")

    print("% H0+H1 minus the better single degree (paired t over the folds)")
    for m in ["1PH", "3PH"]:
        for t in TARGETS:
            a, b, c = (np.asarray(ladder[m + s][t]) for s in ["_H0", "_H1", ""])
            best, name = (a, "H0") if a.mean() > b.mean() else (b, "H1")
            d = c - best
            h = TCRIT * d.std(ddof=1) / np.sqrt(J)
            print(f"% {m} {t}: best={name}, combined - best = {d.mean():+.3f} "
                  f"[{d.mean() - h:+.3f}, {d.mean() + h:+.3f}], p={sstats.ttest_1samp(d, 0).pvalue:.3g}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "plot"
    if step == "landscapes":
        compute_landscapes()
    elif step == "results":
        compute_results()
    else:
        beh, ladder, segs = pickle.loads((CACHE / "fig3.pkl").read_bytes())
        if step == "tables":
            tables(ladder)
        else:
            style(**{"hatch.linewidth": 0.5})
            savefig(plot(beh, ladder, segs), "swarmfig", png_dpi=150)
