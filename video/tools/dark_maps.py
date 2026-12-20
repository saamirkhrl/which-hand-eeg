"""Dark re-plots of the saliency and mu ERD maps for the video, plus sensor pixel positions.

Run on a machine with MNE (the PC venv), from the repo root:
    python video/tools/dark_maps.py
Writes video/assets/saliency64_dark.png, erd_mu_dark.png (1400x1400, transparent) and sensors64.json.
Uses train.figures.topomap() with the same cmap and vlim as the original figures.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train.figures import topomap, make_info, reds_vlim, sym_vlim  # noqa: E402

OUT = ROOT / "video" / "assets"
GREY = "#C8CED6"
PX = 1400


def get_names():
    try:
        from train import data as D
        return D.load_ch_names()
    except Exception as e:  # fall back to the standard 64-channel EEGBCI order
        print("load_ch_names failed:", e)
        raise


def render(values, names, cmap, vlim, fname):
    info = make_info(names)
    fig = plt.figure(figsize=(PX / 100, PX / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0)
    im, _ = topomap(ax, values, names, cmap, vlim, info)
    # restyle: light grey outline + sensors
    for ln in ax.lines:
        ln.set_color(GREY)
        ln.set_markeredgecolor(GREY)
        ln.set_markerfacecolor(GREY)
    for p in ax.patches:
        try:
            p.set_edgecolor(GREY)
        except Exception:
            pass
    for c in ax.collections:
        try:
            c.set_edgecolor(GREY)
        except Exception:
            pass
    ax.set_axis_off()
    # clip the colour field to the drawn head circle (the default extrapolation spills past it)
    head_r = max(max(abs(v) for v in ln.get_xdata()) for ln in ax.lines)
    # the head circle is the line with the widest x-range that is roughly circular
    circ = [ln for ln in ax.lines if len(ln.get_xdata()) > 50]
    head_r = float(max(np.hypot(c.get_xdata(), c.get_ydata()).max() for c in circ)) if circ else 0.095
    clip = matplotlib.patches.Circle((0, 0), head_r, transform=ax.transData)
    im.set_clip_path(clip)
    for ln in ax.lines:
        if ln.get_marker() not in (None, "None", ""):
            ln.set_markersize(6)
            ln.set_markeredgecolor("#0A0C10")
            ln.set_markeredgewidth(0.6)
    ax.set_xlim(-0.12, 0.12)
    ax.set_ylim(-0.12, 0.12)
    ax.set_aspect("equal")
    fig.canvas.draw()
    return fig, ax, info


def main():
    import mne
    from mne.viz.topomap import _prepare_topomap_plot
    names = get_names()
    m = json.load(open(ROOT / "results" / "metrics.json"))
    sal = np.asarray(m["neuro"]["saliency_grad_x_input"]["values"], float)
    erd = np.asarray(m["neuro"]["erd"]["mu"]["values"], float)
    assert len(names) == 64 == len(sal) == len(erd)
    sensors = None
    for fname, vals, cmap, vlim in (
        ("saliency64_dark.png", sal, "Reds", reds_vlim(sal)),
        ("erd_mu_dark.png", erd, "RdBu_r", sym_vlim(erd)),
    ):
        fig, ax, info = render(vals, names, cmap, vlim, fname)
        # tight square around the head circle (radius 0.095 in MNE head units, plus ears/nose)
        xl, yl = ax.get_xlim(), ax.get_ylim()
        print(fname, "xlim", xl, "ylim", yl, "lines", len(ax.lines), "colls", len(ax.collections))
        pos = _prepare_topomap_plot(info, "eeg")[1]
        fig.canvas.draw()
        pts = ax.transData.transform(pos)  # display px, origin bottom-left
        H = fig.get_size_inches()[1] * fig.dpi
        px = [[float(x), float(H - y)] for x, y in pts]
        if sensors is None:
            sensors = dict(size=PX, names=names, xy=px, xlim=list(xl), ylim=list(yl))
        fig.savefig(OUT / fname, dpi=100, transparent=True)
        plt.close(fig)
    json.dump(sensors, open(OUT / "sensors64.json", "w"))
    print("ok", len(sensors["xy"]))


if __name__ == "__main__":
    main()
