"""
STEPS (pysteps) forecasts for the paper's test set on Zenodo: 10 members, 120 min, Lucas-Kanade motion.

    python evaluation/run_steps.py --out inference_out/STEPS.zarr --workers 8

One process per sample (about 4 s each). Resumes an interrupted run; failed samples stay NaN.
"""

import concurrent.futures
import contextlib
import multiprocessing as mp
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import fire
import numpy as np
from common import FUTURE_STEPS, PAST_STEPS, RAIN_THR_MMH, TEST_INDEX, ZARR_PATH, open_forecast_zarr, test_loader
from tqdm import tqdm

from convgru_ensemble.utils import normalized_to_rainrate

STEPS_PARAMS = {
    "mask_method": "incremental",
    "kmperpixel": 1.0,
    "timestep": 5,
    "n_cascade_levels": 6,
    "precip_thr": 10.0 * np.log10(RAIN_THR_MMH),
    "norain_thr": 0.0,
    "extrap_method": "semilagrangian",
    "decomp_method": "fft",
    "bandpass_filter_method": "gaussian",
    "noise_method": "nonparametric",
    "ar_order": 2,
    "vel_pert_method": "bps",
    "conditional": False,
    "probmatching_method": "cdf",
    "seed": 42,
    "num_workers": 1,
    "fft_method": "numpy",
    "domain": "spatial",
}


def forecast_sample(inputs: np.ndarray, n_members: int) -> np.ndarray:
    """Normalized past frames (6, H, W) -> rain-rate ensemble (n_members, 24, H, W)."""
    import dask
    from pysteps import motion
    from pysteps.nowcasts import steps
    from pysteps.utils.transformation import dB_transform

    dask.config.set(scheduler="synchronous")
    rr = np.nan_to_num(normalized_to_rainrate(inputs), nan=0.0)
    dbr, _ = dB_transform(rr, threshold=RAIN_THR_MMH, zerovalue=-15.0)
    velocity = motion.get_method("LK")(dbr)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        out = steps.forecast(dbr, velocity, FUTURE_STEPS, n_ens_members=n_members, **STEPS_PARAMS)
    out, _ = dB_transform(out, threshold=STEPS_PARAMS["precip_thr"], inverse=True)
    return out


def main(
    out: str,
    zarr_path: str = ZARR_PATH,
    index_csv: str = TEST_INDEX,
    ensemble_size: int = 10,
    workers: int = min(mp.cpu_count() - 1, 8),
    max_samples: int | None = None,
):
    loader = test_loader(zarr_path, index_csv, batch_size=1, num_workers=4, max_samples=max_samples)
    pred, start = open_forecast_zarr(out, len(loader.dataset), ensemble_size, FUTURE_STEPS, index_csv)
    failed = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {}
        samples = ((i, b["data"][0, :PAST_STEPS, 0].numpy()) for i, b in enumerate(loader) if i >= start)
        pbar = tqdm(total=len(loader.dataset) - start, desc="STEPS")
        while True:
            for i, inputs in samples:
                pending[pool.submit(forecast_sample, inputs, ensemble_size)] = i
                if len(pending) >= 2 * workers:
                    break
            if not pending:
                break
            done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                i = pending.pop(fut)
                try:
                    pred[i] = fut.result()
                except Exception as e:  # noqa: BLE001
                    print(f"sample {i} failed: {e}")
                    failed.append(i)
                pbar.update(1)
        pbar.close()
    print(f"done, {len(failed)} failed samples: {sorted(failed)}")


if __name__ == "__main__":
    fire.Fire(main)
