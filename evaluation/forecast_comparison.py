"""
Paper Fig. 3: one test sample, the observation and four ensemble members per model at +15/+30/+60/+90 min.

    python evaluation/forecast_comparison.py --obs inference_out/obs.zarr \
        --models IRENE=inference_out/IRENE.zarr,IRENE-GAN=...,IRENE-GAN-RAPSD=...,STEPS=...,DGMR=... --out figures

Sample 13538 starts 2025-11-02 18:10 UTC (input ends 18:35) and covers 45.1-47.4 N, 10.5-13.9 E. Panels are
drawn north up and stretched to the figure grid (not to scale), as in the paper. A model left out gets an
empty row.
"""

import os

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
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
    kw = dict(cmap=cmap, norm=norm, interpolation="nearest", aspect="auto", origin="upper")

    fig = plt.figure(figsize=(8.7, 10.8))
    outer = fig.add_gridspec(
        1 + len(MODELS), len(LEADS_MIN), left=0.035, right=0.995, top=0.975, bottom=0.11, wspace=0.04, hspace=0.08
    )
    for c, (lt, li) in enumerate(zip(LEADS_MIN, lead_idx, strict=True)):
        ax = fig.add_subplot(outer[0, c])
        ax.imshow(obs_frames[li], **kw)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"+{lt} min")
        if c == 0:
            ax.set_ylabel("Observation", fontsize=12)
        for r, name in enumerate(MODELS, start=1):
            inner = outer[r, c].subgridspec(2, 2, wspace=0, hspace=0)
            for k in range(4):
                sub = fig.add_subplot(inner[k // 2, k % 2])
                sub.set_xticks([]), sub.set_yticks([])
                if name in preds and k < len(members):
                    sub.imshow(preds[name][k, li], **kw)
                elif k == 0:
                    sub.text(0.5, 0.5, "no data", transform=sub.transAxes, ha="center", va="center", fontsize=7)
            if c == 0:
                lab = fig.add_subplot(outer[r, c], frameon=False)
                lab.set_xticks([]), lab.set_yticks([])
                lab.set_ylabel(name, fontsize=12)

    cax = fig.add_axes([0.08, 0.055, 0.86, 0.015])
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
