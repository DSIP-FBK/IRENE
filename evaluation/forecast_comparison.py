"""
Paper Fig. 3: one test sample, the observation and four ensemble members per model (columns) at
+15/+30/+60/+90 min (rows).

    python evaluation/forecast_comparison.py --obs inference_out/obs.zarr \
        --models IRENE=inference_out/IRENE.zarr,IRENE-GAN=...,IRENE-GAN-RAPSD=...,STEPS=...,DGMR=... --out figures

Sample 13538 starts 2025-11-02 18:10 UTC (input ends 18:35) and covers 45.1-47.4 N, 10.5-13.9 E. Panels are
drawn north up and to scale (1 px = 1 km); the first observation panel has a north arrow and a scale bar. A
model left out gets an empty row.
"""

import os

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import zarr

RAIN_THR_MMH = 0.037
MODELS = ["IRENE", "IRENE-GAN", "IRENE-GAN-RAPSD", "STEPS", "DGMR"]
LEADS_MIN = [15, 30, 60, 90]
BOUNDS = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
COLORS = ["#f7f7f7", "#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#31a354", "#f6d965", "#e6862a", "#e34a33"]


def load(path: str, sample: int, members: list[int]) -> np.ndarray:
    """(members, lead, y, x) in mm/h, values below 0.037 mm/h set to 0 (NaN stays blank)."""
    x = np.asarray(zarr.open_group(path, mode="r")["precipitation_rate"][sample][members], dtype=np.float32)
    return np.where(x < RAIN_THR_MMH, 0.0, x)


def add_scale_north(ax, n: int, km: int = 50):
    """Scale bar and north arrow in the top-right corner of a north-up n x n panel at 1 km per pixel.

    The DPC grid is transverse Mercator (lon_0 = 12.5 E), so grid north is within 0.3 deg of true north here."""
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    tkw = dict(fontsize=6.5, ha="center", path_effects=halo)
    x1 = n - 8
    x0, y = x1 - km, 30
    ax.plot([x0, x1], [y, y], color="k", lw=2.0, solid_capstyle="butt", path_effects=halo)
    for xe in (x0, x1):
        ax.plot([xe, xe], [y - 3, y + 3], color="k", lw=0.8, path_effects=halo)
    ax.text((x0 + x1) / 2, y + 5, f"{km} km", va="top", **tkw)
    xa, tip = x0 - 16, 26
    ax.plot([xa, xa], [tip + 36, tip + 8], color="k", lw=1.4, solid_capstyle="butt", path_effects=halo)
    ax.annotate(
        "",
        xy=(xa, tip),
        xytext=(xa, tip + 36),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.55", fc="k", ec="white", lw=0.6),
    )
    ax.text(xa, tip - 5, "N", va="bottom", fontweight="bold", **tkw)


def main(obs: str, models: str | dict = "", out: str = "figures", sample: int = 13538, members=(0, 1, 2, 3)):
    if isinstance(models, str):
        models = dict(item.split("=", 1) for item in models.split(",") if item)
    if isinstance(members, str):  # fire passes "0,1,2,3" as a tuple, "0" as an int
        members = members.split(",")
    members = [int(m) for m in np.atleast_1d(members)]
    obs_frames = load(obs, sample, [0])[0]
    preds = {name: load(path, sample, members) for name, path in models.items()}
    lead_idx = [lt // 5 - 1 for lt in LEADS_MIN]

    cmap = mcolors.ListedColormap(COLORS)
    cmap.set_bad("white")
    norm = mcolors.BoundaryNorm(BOUNDS, cmap.N)
    kw = dict(cmap=cmap, norm=norm, interpolation="nearest", aspect="equal", origin="upper")

    nr, nc = len(LEADS_MIN), 1 + len(MODELS)
    fig_w, ws, hs = 8.7, 0.06, 0.06
    left_in, right_in, top_in, bottom_in = 0.3, 0.04, 0.28, 1.05  # titles, labels and the colorbar band
    cell = (fig_w - left_in - right_in) / (nc + (nc - 1) * ws)  # square cells keep the patches to scale
    fig_h = top_in + bottom_in + cell * (nr + (nr - 1) * hs)
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = fig.add_gridspec(
        nr,
        nc,
        left=left_in / fig_w,
        right=1 - right_in / fig_w,
        top=1 - top_in / fig_h,
        bottom=bottom_in / fig_h,
        wspace=ws,
        hspace=hs,
    )
    for r, (lt, li) in enumerate(zip(LEADS_MIN, lead_idx, strict=True)):
        ax = fig.add_subplot(outer[r, 0])
        ax.imshow(obs_frames[li], **kw)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel(f"+{lt} min", fontsize=12)
        if r == 0:
            ax.set_title("Observation", fontsize=12)
            add_scale_north(ax, obs_frames.shape[-1])
        for c, name in enumerate(MODELS, start=1):
            inner = outer[r, c].subgridspec(2, 2, wspace=0, hspace=0)
            for k in range(4):
                sub = fig.add_subplot(inner[k // 2, k % 2])
                sub.set_xticks([]), sub.set_yticks([])
                if name in preds and k < len(members):
                    sub.imshow(preds[name][k, li], **kw)
                elif k == 0:
                    sub.text(0.5, 0.5, "no data", transform=sub.transAxes, ha="center", va="center", fontsize=7)
            if r == 0:
                lab = fig.add_subplot(outer[r, c], frameon=False)
                lab.set_xticks([]), lab.set_yticks([])
                lab.set_title(name, fontsize=12)

    cax = fig.add_axes([0.08, 0.55 / fig_h, 0.86, 0.14 / fig_h])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=BOUNDS, spacing="uniform"
    )
    cb.set_label(r"Precipitation rate (mm h$^{-1}$)")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"forecast_comparison_{sample}")
    fig.savefig(base + ".png", dpi=200)
    fig.savefig(base + ".pdf")
    print("saved", base + ".{png,pdf}")


if __name__ == "__main__":
    fire.Fire(main)
