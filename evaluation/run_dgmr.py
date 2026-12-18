"""
DGMR (Ravuri et al., 2021) forecasts for the paper's test set on Zenodo, with DeepMind's 256x256 TF-Hub module.

DGMR takes 4 input frames: the last 4 of IRENE's 6. It returns 22 frames (4 reconstructed inputs + 18 leads,
90 min); the 18 leads are kept. Context frames are converted to rain rate and set to 0 below 0.037 mm/h.

    python models/download_pretrained_models.py --dgmr
    python evaluation/run_dgmr.py --out inference_out/DGMR.zarr

Needs ``tensorflow`` and ``tensorflow-hub``. Resumes an interrupted run.
"""

import os

import fire
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from common import PAST_STEPS, RAIN_THR_MMH, REPO, TEST_INDEX, ZARR_PATH, open_forecast_zarr, test_loader
from tqdm import tqdm

from convgru_ensemble.utils import normalized_to_rainrate

DGMR_CONTEXT = 4
DGMR_LEADS = 18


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
    batch_size: int = 8,
    num_workers: int = 8,
    cache_frames: int = 0,
    max_samples: int | None = None,
):
    module = hub.load(dgmr_path)
    loader = test_loader(zarr_path, index_csv, batch_size, num_workers, cache_frames, max_samples)
    pred, start = open_forecast_zarr(out, len(loader.dataset), ensemble_size, DGMR_LEADS, index_csv)

    for i, batch in enumerate(tqdm(loader, desc="DGMR")):
        lo = i * batch_size
        data = batch["data"]
        if lo + len(data) <= start:
            continue
        context = normalized_to_rainrate(data[:, PAST_STEPS - DGMR_CONTEXT : PAST_STEPS, 0].numpy())
        context = np.where(context >= RAIN_THR_MMH, context, 0.0).astype(np.float32)[..., np.newaxis]
        context = tf.constant(context)
        members = [_sample(module, context).numpy()[..., 0] for _ in range(ensemble_size)]
        pred[lo : lo + len(data)] = np.stack(members, axis=1)


if __name__ == "__main__":
    fire.Fire(main)
