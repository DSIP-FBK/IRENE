"""
Verification tables of the paper: MAE of the ensemble mean, CRPS, rank histograms and radially averaged PSD,
per lead time, accumulated over the test set.

    python evaluation/verify.py --obs inference_out/obs.zarr --out tables \
        --models IRENE=inference_out/IRENE.zarr,IRENE-GAN=...,IRENE-GAN-RAPSD=...,STEPS=...,DGMR=...

Writes ``tables_verification_{mae,crps,rkh,psd}<suffix>.h5`` with one group per model (and ``obs`` for the PSD):
``ae_sum``/``n``, ``CRPS_sum``/``n``, rank counts ``n`` (n_lead, K+1), ``psd_sum``/``n``/``k_centers``.
Models may have fewer lead times than the observations (DGMR: 18). Values below 0.037 mm/h are set to 0 in
observations and forecasts alike. All metrics use a common validity mask: at each lead time a pixel is scored only
if the observation and every member of every model available at that lead are finite (STEPS leaves NaN where
advection brings in data from outside the domain). For the PSD, masked pixels are filled with the mean of the valid
ones. Interrupted runs resume.
"""

import os

import fire
import h5py
import numpy as np
import xarray as xr
from common import RAIN_THR_MMH
from joblib import Parallel, delayed
from pysteps.verification.ensscores import rankhist_accum, rankhist_init
from pysteps.verification.probscores import CRPS_accum, CRPS_init
from tqdm import tqdm

METRICS = ("mae", "crps", "rkh", "psd")


def homogenize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where((x >= RAIN_THR_MMH) | np.isnan(x), x, 0.0)  # NaN stays NaN for the validity mask


def hann_psd(field: np.ndarray) -> np.ndarray:
    """2-D power spectrum of a Hann-windowed field (unit grid spacing)."""
    ny, nx = field.shape
    window = np.outer(np.hanning(ny), np.hanning(nx))
    return np.abs(np.fft.fft2(field * window)) ** 2 / (nx * ny * np.mean(window**2))


def radial_bins(ny: int, nx: int, nbins: int):
    """Bin index of each 2-D wavenumber and the bin centres (cycles per pixel)."""
    kx, ky = np.fft.fftfreq(nx), np.fft.fftfreq(ny)
    kr = np.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2).ravel()
    edges = np.linspace(0.0, min(kx.max(), ky.max()), nbins + 1)
    which = np.digitize(kr, edges) - 1
    return which, 0.5 * (edges[:-1] + edges[1:])


def radial_psd(field: np.ndarray, which: np.ndarray, k_centers: np.ndarray) -> np.ndarray:
    nbins = len(k_centers)
    ok = (which >= 0) & (which < nbins)
    sums = np.bincount(which[ok], weights=hann_psd(field).ravel()[ok], minlength=nbins)
    counts = np.bincount(which[ok], minlength=nbins)
    return 2 * np.pi * k_centers * sums / np.maximum(counts, 1)


def validity_mask(obs: np.ndarray, preds: dict[str, np.ndarray]) -> np.ndarray:
    """(n_lead, H, W) True where the observation and all members of all models available at that lead are finite."""
    valid = np.isfinite(obs)
    for p in preds.values():
        n_lead_m = p.shape[1]
        valid[:n_lead_m] &= np.isfinite(p).all(axis=0)
    return valid


def fill_masked(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Masked pixels -> mean of the valid ones, so that the FFT sees no NaN."""
    return np.where(valid, field, field[valid].mean() if valid.any() else 0.0)


def score_sample(obs: np.ndarray, preds: dict[str, np.ndarray], which, k_centers) -> dict:
    """obs (n_lead, H, W), preds {name: (n_ens, n_lead_m, H, W)} -> per-lead accumulators of one sample."""
    n_lead = obs.shape[0]
    valid = validity_mask(obs, preds)
    flat_obs, flat_valid = obs.reshape(n_lead, -1), valid.reshape(n_lead, -1)
    obs_psd = [radial_psd(fill_masked(obs[t], valid[t]), which, k_centers) for t in range(n_lead)]
    out = {"psd": {"obs": np.stack(obs_psd)}}
    for m in ("mae", "crps", "rkh"):
        out[m] = {}
    for name, p in preds.items():
        n_ens, n_lead_m = p.shape[:2]
        flat = p.reshape(n_ens, n_lead_m, -1)
        crps, rkh, mae = [], [], []
        for t in range(n_lead_m):
            v = flat_valid[t]
            f, o = flat[:, t, v], flat_obs[t, v]
            c = CRPS_init()
            CRPS_accum(c, f, o)
            crps.append((c["CRPS_sum"], c["n"]))
            r = rankhist_init(n_ens)
            rankhist_accum(r, f, o)
            rkh.append(r["n"])
            mae.append((np.abs(f.mean(axis=0) - o).sum(), v.sum()))
        out["crps"][name] = np.array(crps)
        out["rkh"][name] = np.array(rkh)
        out["mae"][name] = np.array(mae)
        out["psd"][name] = np.stack(
            [
                np.mean([radial_psd(fill_masked(p[e, t], valid[t]), which, k_centers) for e in range(n_ens)], axis=0)
                for t in range(n_lead_m)
            ]
        )
    return out


def init_tables(out_dir, suffix, names, n_lead, n_ens, k_centers, n_pix):
    paths = {m: os.path.join(out_dir, f"tables_verification_{m}{suffix}.h5") for m in METRICS}
    if all(os.path.exists(p) for p in paths.values()):
        return paths
    nb = len(k_centers)
    for m, path in paths.items():
        with h5py.File(path, "w") as f:
            f.create_dataset("samples_done", data=np.array(0, dtype=np.int64))
            f.attrs["pixels_per_frame"] = n_pix
            for name in names + (["obs"] if m == "psd" else []):
                g = f.create_group(name)
                if m == "mae":
                    g.create_dataset("ae_sum", data=np.zeros(n_lead))
                elif m == "crps":
                    g.create_dataset("CRPS_sum", data=np.zeros(n_lead))
                elif m == "rkh":
                    g.create_dataset("n", data=np.zeros((n_lead, n_ens[name] + 1), dtype=np.int64))
                    continue
                else:
                    g.create_dataset("psd_sum", data=np.zeros((n_lead, nb)))
                    g.create_dataset("k_centers", data=k_centers)
                g.create_dataset("n", data=np.zeros(n_lead, dtype=np.int64))
    return paths


def accumulate(paths, results):
    for m, path in paths.items():
        with h5py.File(path, "r+") as f:
            for res in results:
                for name, v in res[m].items():
                    g, nl = f[name], len(v)
                    if m == "mae":
                        g["ae_sum"][:nl] += v[:, 0]
                        g["n"][:nl] += v[:, 1].astype(np.int64)
                    elif m == "crps":
                        g["CRPS_sum"][:nl] += v[:, 0]
                        g["n"][:nl] += v[:, 1].astype(np.int64)
                    elif m == "rkh":
                        g["n"][:nl] += v
                    else:
                        g["psd_sum"][:nl] += v
                        g["n"][:nl] += 1
            f["samples_done"][()] += len(results)


def main(obs: str, models: str | dict, out: str = "tables", suffix: str = "", batch_size: int = 32, n_jobs: int = 8):
    """
    Args:
        obs: Observation Zarr written by run_irene.py --obs.
        models: NAME=path pairs, comma-separated (or a dict).
        out: Output directory.
        suffix: Appended to the table file names.
    """
    if isinstance(models, str):
        models = dict(item.split("=", 1) for item in models.split(","))
    obs_da = xr.open_zarr(obs)["precipitation_rate"]
    preds = {name: xr.open_zarr(path)["precipitation_rate"] for name, path in models.items()}
    n_samples = min(len(obs_da), *(len(p) for p in preds.values()))
    _, _, n_lead, ny, nx = obs_da.shape
    which, k_centers = radial_bins(ny, nx, min(ny, nx) // 2)

    os.makedirs(out, exist_ok=True)
    n_ens = {name: p.shape[1] for name, p in preds.items()}
    paths = init_tables(out, suffix, list(models), n_lead, n_ens, k_centers, ny * nx)
    with h5py.File(paths["mae"], "r") as f:
        start = int(f["samples_done"][()])

    for lo in tqdm(range(start, n_samples, batch_size), desc="verify"):
        hi = min(lo + batch_size, n_samples)
        o = homogenize(obs_da[lo:hi].values)[:, 0]
        p = {name: homogenize(da[lo:hi].values) for name, da in preds.items()}
        results = Parallel(n_jobs=n_jobs)(
            delayed(score_sample)(o[i], {name: v[i] for name, v in p.items()}, which, k_centers) for i in range(hi - lo)
        )
        accumulate(paths, results)
    print("tables:", ", ".join(paths.values()))


if __name__ == "__main__":
    fire.Fire(main)
