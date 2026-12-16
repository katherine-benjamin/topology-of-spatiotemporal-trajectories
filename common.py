"""Paths, plot style and landscape rendering shared by the figure scripts."""
import io
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
DATA, CACHE, FIGURES = ROOT / "data", ROOT / "cache", ROOT / "figures"
FIG_WIDTH = 179.0 / 25.4
VOL_FRAC = 0.15
EYE = (1.4, 1.4, 1.3)


def style(**rc):
    sns.set_style("whitegrid")
    mpl.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        **rc})


def savefig(fig, name, png_dpi=None):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    if png_dpi:
        fig.savefig(FIGURES / f"{name}.png", dpi=png_dpi)


def landscape_grid(L, rs, n_t, valid_only=False):
    """lambda_1 of landscape L on the (start, end, r) grid, start axis in time order."""
    i, j, r = np.meshgrid(np.arange(n_t), np.arange(n_t), rs, indexing="ij")
    g = np.stack([i.ravel(), j.ravel(), r.ravel()], axis=1).astype(np.float64)
    grid = L.eval2(g, k_max=1).reshape(n_t, n_t, len(rs))
    if valid_only:
        ii, jj = np.meshgrid(np.arange(n_t), np.arange(n_t), indexing="ij")
        grid[(n_t - ii) > jj] = 0.0
    return grid[::-1]


def grey_below_colorscale(frac=VOL_FRAC, n=32):
    """Plotly colorscale: flat grey below frac, viridis above."""
    grey = "rgb(238,238,238)"
    stops = [[0.0, grey], [frac, grey]]
    for i in range(n + 1):
        p = i / n
        r, g, b, _ = plt.cm.viridis(p)
        stops.append([frac + (1.0 - frac) * p, f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"])
    return stops


def grey_below_cmap(frac=VOL_FRAC, n=256):
    ng = int(round(frac * n))
    return ListedColormap(np.vstack([np.tile([0.933, 0.933, 0.933, 1.0], (ng, 1)),
                                     plt.cm.viridis(np.linspace(0, 1, n - ng))]))


def landscape_colorbar(fig, cmax, frac=VOL_FRAC, nbins=4, labelsize=6, **kw):
    sm = ScalarMappable(norm=Normalize(0, cmax), cmap=grey_below_cmap(frac))
    sm.set_array([])
    cb = fig.colorbar(sm, **kw)
    cb.ax.minorticks_off()
    axis = cb.ax.xaxis if kw.get("orientation") == "horizontal" else cb.ax.yaxis
    axis.set_major_locator(MaxNLocator(nbins=nbins))
    cb.ax.tick_params(labelsize=labelsize, length=2)
    return cb


def volume_trace(field, svals, rs, cmax, frac=VOL_FRAC):
    """Plotly volume of field[start, end, r], with x = end, y = start, z = r."""
    import plotly.graph_objects as go
    s, e, r = np.meshgrid(svals, svals, rs, indexing="ij")
    return go.Volume(x=e.ravel(), y=s.ravel(), z=r.ravel(), value=field.ravel(),
                     isomin=frac * cmax, isomax=cmax, cmin=0.0, cmax=cmax, opacity=0.25,
                     surface_count=10, colorscale=grey_below_colorscale(frac), showscale=False)


def axis_labels(n_t, r_max, ts, show=("time", "radius")):
    """Axis titles as scene annotations, which (unlike 3D axis titles) can be offset in pixels."""
    def a(x, y, z, text, xs, ys, angle):
        return dict(x=x, y=y, z=z, text=text, showarrow=False, xshift=xs * ts, yshift=ys * ts,
                    textangle=angle, font=dict(size=26 * ts))
    m = (n_t - 1) / 2
    out = []
    if "time" in show:
        out += [a(m, n_t - 1, 0, "End time", 35, -55, -29), a(0, m, 0, "Start time", -35, -55, 29)]
    if "radius" in show:
        out.append(a(0, 0, r_max / 2, "Rips scale", -75, 0, -90))
    return out


def tick_labels(n_t, times, radii, size):
    """Tick labels as scene annotations, offset clear of the axes."""
    def t(x, y, z, text, xs, ys):
        return dict(x=x, y=y, z=z, text=text, showarrow=False, xshift=xs, yshift=ys,
                    font=dict(size=size))
    out = []
    for v in times:
        out += [t(v, n_t - 1, 0, str(v), 24, -34), t(0, v, 0, str(v), -24, -34)]
    return out + [t(0, 0, v, text, -40, 0) for v, text in radii]


def scene_png(traces, scene, w, h, margin, scale=3, crop_box=None, pad=0.0, return_box=False):
    """Render plotly 3D traces on a transparent background; crop to the content (or crop_box)
    and pad by a fraction of the larger side."""
    import plotly.graph_objects as go
    fig = go.Figure(traces)
    fig.update_scenes(**scene, bgcolor="rgba(0,0,0,0)",
                      camera=dict(projection=dict(type="orthographic"),
                                  eye=dict(x=EYE[0], y=EYE[1], z=EYE[2])))
    t, b, l, r = margin
    fig.update_layout(width=w, height=h, margin=dict(t=t, b=b, l=l, r=r), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    img = plt.imread(io.BytesIO(fig.to_image(format="png", scale=scale)))
    if crop_box is None:
        m = img[..., 3] > 0.01
        rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
        crop_box = (max(rows[0] - 6, 0), rows[-1] + 6, max(cols[0] - 6, 0), cols[-1] + 6)
    img = img[crop_box[0]:crop_box[1], crop_box[2]:crop_box[3]]
    p = int(pad * max(img.shape[:2]))
    img = np.pad(img, ((p, p), (p, p), (0, 0)))
    return (img, crop_box) if return_box else img


AXIS = dict(showbackground=False, showgrid=True, gridcolor="rgb(200,200,200)", zeroline=False)
