"""Paper Figs. 4-7 (mae.pdf, crps.pdf, rkh.pdf, rpsd_leadtime_3x3.pdf) from the tables written by verify.py.

  python evaluation/paper_figures.py --tables-dir tables --out figures [--file-suffix S] [--font-dir DIR]
                                     [--rescale-obs]

Tables from the original paper scripts (groups convGRU, convGRU-GAN, ...) are read too.

Definitions:
  MAE, CRPS : ae_sum / n and CRPS_sum / n per lead time (ensemble-mean MAE, CRPS over valid pixels).
  Rank hist.: p_r(tau) = n_r(tau) / sum_r n_r(tau); "full" = counts summed over all lead times.
  RMSD      : Eq. (21), sqrt(mean_r (p_r - 1/(K+1))^2).
  RAPSD     : psd = psd_sum / n (mean over samples). Observation line in the spectra panels = mean over lead
              times. Time Average = mean over the lead times each model has (DGMR: 18, i.e. 90 min).
  Excess    : 10 log10(psd_model(tau, k) / psd_obs(tau, k)) at the radial bin nearest 74, 16 and 4 km.
  --rescale-obs (paper Fig. 7): spectra panels only, each lead scaled by mean_tau psd_obs / psd_obs(tau),
              so the distance from the black line is the excess power. The bottom row is unchanged.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

p = argparse.ArgumentParser()
p.add_argument("--tables-dir", required=True)
p.add_argument("--file-suffix", default="")
p.add_argument("--out", required=True)
p.add_argument("--rescale-obs", action="store_true", help="Fig. 7 top rows: scale each lead by mean_obs/obs(lead)")
p.add_argument("--font-dir", default=None, help="folder with Libertinus OTFs (paper font); else serif fallback")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

if a.font_dir:
    for f in glob.glob(os.path.join(a.font_dir, "**", "Libertinus*.otf"), recursive=True):
        font_manager.fontManager.addfont(f)
    mpl.rcParams.update(
        {
            "font.family": "Libertinus Serif",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Libertinus Serif",
            "mathtext.it": "Libertinus Serif:italic",
        }
    )
else:
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix"})
mpl.rcParams.update({"font.size": 9, "axes.titlesize": 10, "pdf.fonttype": 42})

COLUMNWIDTH, TEXTWIDTH = 3.34, 6.96
MODELS = [
    ("IRENE", "IRENE"),
    ("IRENE-GAN", "IRENE-GAN"),
    ("IRENE-GAN-RAPSD", "IRENE-GAN-RAPSD"),
    ("STEPS", "STEPS"),
    ("DGMR", "DGMR"),
]
LEGACY = {"IRENE": "convGRU", "IRENE-GAN": "convGRU-GAN", "IRENE-GAN-RAPSD": "convGRU-GAN-RAPSD"}
COLOR = {k: f"C{i}" for i, (k, _) in enumerate(MODELS)}
LEADS = np.arange(5, 125, 5)


class Table:
    """An HDF5 table whose model groups can also be looked up by their legacy names."""

    def __init__(self, path):
        self.f = h5py.File(path, "r")

    def __getitem__(self, name):
        return self.f[name] if name in self.f else self.f[LEGACY[name]]


def table(metric):
    return Table(os.path.join(a.tables_dir, f"tables_verification_{metric}{a.file_suffix}.h5"))


def per_lead(g, key):
    n = g["n"][:]
    v = g[key][:]
    if v.ndim == 2:
        n = n[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, v / np.where(n > 0, n, 1), np.nan)


def save(fig, name):
    fig.savefig(os.path.join(a.out, name + ".pdf"))
    fig.savefig(os.path.join(a.out, name + ".png"), dpi=200)
    plt.close(fig)
    print("saved", os.path.join(a.out, name + ".pdf"))


def lead_axis(ax):
    ax.set_xlim(5, 125 - 3)
    ax.set_xticks([5, 30, 60, 90, 120])
    ax.set_xlabel("Lead time (min)")
    ax.grid(True, alpha=0.3)


# ---- Figs. 4 and 5: MAE and CRPS -------------------------------------------------------------------------
for metric, key, ylabel, name in (("mae", "ae_sum", "MAE (mm/h)", "mae"), ("crps", "CRPS_sum", "CRPS (mm/h)", "crps")):
    h = table(metric)
    fig, ax = plt.subplots(figsize=(COLUMNWIDTH, 3.0), layout="constrained")
    for k, lab in MODELS:
        ax.plot(LEADS, per_lead(h[k], key), color=COLOR[k], label=lab)
    lead_axis(ax)
    ax.set_xlim(5, 125)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower left", ncols=2, fontsize=8)
    save(fig, name)

# ---- Fig. 6: rank histograms + RMSD ----------------------------------------------------------------------
h = table("rkh")
LT_SEL = {5: "#08306b", 30: "#2171b5", 60: "#9ecae1", 90: "#ef3b2c", 120: "#99000d"}
fig, axs = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.9), layout="constrained")
for ax, (k, lab) in zip(axs.flat, MODELS, strict=False):
    n = h[k]["n"][:].astype(float)
    K1 = n.shape[1]
    with np.errstate(invalid="ignore"):
        freq = n / n.sum(1, keepdims=True)
    full = n.sum(0) / n.sum()
    ranks = np.arange(K1)
    ax.bar(ranks, full, color="0.5", width=0.85)
    for lt, c in LT_SEL.items():
        if not np.isnan(freq[lt // 5 - 1]).all():
            ax.plot(ranks, freq[lt // 5 - 1], color=c)
    ax.axhline(1 / K1, color="k", ls="--", lw=1.5)
    ax.set_ylim(0, 0.21)
    ax.set_yticks(np.arange(0, 0.21, 0.04))
    ax.set_xlim(-0.6, K1 - 0.4)
    ax.set_xticks(ranks)
    ax.set_xlabel("Rank of Observation")
    ax.text(0.5, 0.9, lab, transform=ax.transAxes, ha="center", va="top", fontsize=11)
    if ax in axs[:, 0]:
        ax.set_ylabel("Relative frequency")
    else:
        ax.set_yticklabels([])
ax = axs[1, 2]
for k, lab in MODELS:
    n = h[k]["n"][:].astype(float)
    with np.errstate(invalid="ignore"):
        freq = n / n.sum(1, keepdims=True)
    ax.plot(LEADS, np.sqrt(((freq - 1 / n.shape[1]) ** 2).mean(1)), color=COLOR[k], label=lab)
lead_axis(ax)
ax.set_xlim(5, 120)
ax.set_xticks(np.arange(15, 121, 15))
ax.set_ylim(bottom=0)
ax.yaxis.tick_right(), ax.yaxis.set_label_position("right")
ax.set_ylabel("RMSD from uniform")
handles = [mpl.lines.Line2D([], [], color=c, label=str(lt)) for lt, c in LT_SEL.items()]
handles.append(mpl.patches.Patch(color="0.5", label="full"))
fig.legend(handles=handles, loc="outside upper center", ncols=6, title="Lead time (minutes)", fontsize=8)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=5, fontsize=8)
save(fig, "rkh")

# ---- Fig. 7: RAPSD vs lead time, time average and excess power ------------------------------------------
h = table("psd")
scale = 1.0 / h["obs"]["k_centers"][:]
psd = {k: per_lead(h[k], "psd_sum") for k in [m for m, _ in MODELS] + ["obs"]}
DB = lambda x: 10 * np.log10(x)  # noqa: E731
cmap = plt.get_cmap("RdBu_r", len(LEADS) - 1)
norm = mpl.colors.BoundaryNorm(LEADS, cmap.N)

fig = plt.figure(figsize=(TEXTWIDTH, 7.3), layout="constrained")
gs = fig.add_gridspec(2, 1, height_ratios=[2, 1.05])
top = gs[0].subgridspec(2, 3).subplots(sharex=True, sharey=True)
bot = gs[1].subgridspec(1, 3).subplots(sharex=True, sharey=True)
obs_mean = DB(np.nanmean(psd["obs"], axis=0))
# spectra panels only: optionally remove the mask-driven change of the observed spectrum with lead time
G = np.nanmean(psd["obs"], axis=0) / psd["obs"] if a.rescale_obs else np.ones_like(psd["obs"])
spec = {k: psd[k] * G for k, _ in MODELS}
for ax, (k, lab) in zip(top.flat, MODELS, strict=False):
    for i, lt in enumerate(LEADS):
        if not np.isnan(spec[k][i]).all():
            ax.plot(scale, DB(spec[k][i]), color=cmap(norm(lt)), lw=1)
    ax.plot(scale, obs_mean, color="k", lw=2)
    ax.set_title(lab)
ax = top[1, 2]
ax.plot(scale, obs_mean, color="k", lw=2, label="Observation")
for k, lab in MODELS:
    ax.plot(scale, DB(np.nanmean(spec[k], axis=0)), color=COLOR[k], label=lab)
ax.set_title("Time Average")
for ax in top.flat:
    ax.set_xscale("log")
    ax.set_xlim(300, 2)
    ax.set_xticks([128, 64, 32, 16, 8, 4])
    ax.xaxis.set_major_formatter(plt.ScalarFormatter())
    ax.minorticks_off()
    ax.grid(True, alpha=0.3)
for ax in top[1]:
    ax.set_xlabel("Scale (km)")
top[1, 0].set_ylabel(r"Power $10\log_{10}(\mathrm{mm^2/h^2\,km})$")
top[1, 0].yaxis.set_label_coords(-0.2, 1.05)

for ax, target in zip(bot, (74, 16, 4), strict=True):
    j = int(np.argmin(np.abs(scale - target)))
    for k, _ in MODELS:
        ax.plot(LEADS, DB(psd[k][:, j] / psd["obs"][:, j]), color=COLOR[k])
    ax.axhline(0, color="0.4", ls="--", lw=1)
    ax.set_title(f"Scale ≈ {target} km")
    lead_axis(ax)
    ax.set_xticks([0, 50, 100]), ax.set_xlim(0, 125)
    print(f"excess-power bin for {target} km: index {j}, {scale[j]:.2f} km")
bot[0].set_ylabel("Excess power (dB)")
fig.colorbar(
    mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
    ax=top,
    location="top",
    aspect=40,
    shrink=0.95,
    ticks=[5, 30, 60, 90, 120],
    label="Lead time (min)",
)
fig.legend(*top[1, 2].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
save(fig, "rpsd_leadtime_3x3")
