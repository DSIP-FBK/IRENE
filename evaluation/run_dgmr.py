"""
DGMR (Ravuri et al., 2021) forecasts for the paper's test set on Zenodo, with DeepMind's 256x256 TF-Hub module.

DGMR takes 4 input frames: the last 4 of IRENE's 6. It returns 22 frames (4 reconstructed inputs + 18 leads,
90 min); the 18 leads are kept. Context frames are converted to rain rate and set to 0 below 0.037 mm/h.

    python models/download_pretrained_models.py --dgmr
    cd evaluation
    uv run --no-project --python 3.13 --with-requirements requirements-dgmr.txt python run_dgmr.py --out DGMR.zarr

Runs outside the project environment, from requirements-dgmr.txt: TensorFlow and PyTorch need different CUDA
libraries, and torch crashes when loaded in the same process as TensorFlow. Resumes an interrupted run.
"""

import os

import fire
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub
import xarray as xr
from common import PAST_STEPS, RAIN_THR_MMH, REPO, TEST_INDEX, ZARR_PATH, open_forecast_zarr
from tqdm import tqdm

DGMR_CONTEXT = 4
DGMR_LEADS = 18
RR_MAX = (1e6 / 200) ** (1 / 1.6)  # 60 dBZ, the upper clip of the preprocessing


@tf.function
def _sample(module, context: tf.Tensor) -> tf.Tensor:
    """One stochastic forward pass, (B, 4, H, W, 1) -> (B, 18, H, W, 1)."""
    batch = tf.shape(context)[0]
    out = module.signatures["default"](
        labels_cond_frames=context,
        labels_onehot=tf.ones([batch, 1], dtype=tf.float32),
        z=tf.random.normal([batch, 512]),
    )
    return out["default"][:, DGMR_CONTEXT:]


def main(
    out: str,
    dgmr_path: str = os.path.join(REPO, "models", "dgmr", "256x256"),
    zarr_path: str = ZARR_PATH,
    index_csv: str = TEST_INDEX,
    ensemble_size: int = 10,
    max_samples: int | None = None,
):
    module = hub.load(dgmr_path)
    index = pd.read_csv(index_csv, parse_dates=["time"]).iloc[:max_samples]
    rr = xr.open_zarr(zarr_path)["RR"]
    times = pd.DatetimeIndex(rr["time"].values)
    pred, start = open_forecast_zarr(out, len(index), ensemble_size, DGMR_LEADS, index_csv)

    for i, (t, x, y) in enumerate(tqdm(index.itertuples(index=False), total=len(index), desc="DGMR")):
        if i < start:
            continue
        context = np.zeros((DGMR_CONTEXT, 256, 256), np.float32)  # a slot missing from Zenodo stays dry
        for k in range(DGMR_CONTEXT):
            z = times.get_indexer([t + pd.Timedelta(minutes=5 * (PAST_STEPS - DGMR_CONTEXT + k))])[0]
            if z >= 0:
                context[k] = rr[z, x : x + 256, y : y + 256].values
        context = np.where(context >= RAIN_THR_MMH, np.minimum(context, RR_MAX), 0.0)  # NaN -> 0
        context = tf.constant(context[np.newaxis, ..., np.newaxis], dtype=tf.float32)
        pred[i] = np.stack([_sample(module, context).numpy()[0, ..., 0] for _ in range(ensemble_size)])


if __name__ == "__main__":
    fire.Fire(main)
