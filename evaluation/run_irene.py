"""
IRENE forecasts (10 members, 120 min) for the paper's test set on Zenodo, and the matching observations.

    python evaluation/run_irene.py --variant irene --out inference_out/IRENE.zarr --obs inference_out/obs.zarr
    python evaluation/run_irene.py --checkpoint my.ckpt --out inference_out/mine.zarr

Resumes an interrupted run.
"""

import fire
import numpy as np
import torch
from common import FUTURE_STEPS, PAST_STEPS, TEST_INDEX, ZARR_PATH, open_forecast_zarr, test_loader
from tqdm import tqdm

from convgru_ensemble.lightning_model import RadarLightningModel
from convgru_ensemble.utils import normalized_to_rainrate


def main(
    out: str,
    variant: str = "irene",
    checkpoint: str | None = None,
    obs: str | None = None,
    zarr_path: str = ZARR_PATH,
    index_csv: str = TEST_INDEX,
    ensemble_size: int = 10,
    batch_size: int = 8,
    num_workers: int = 8,
    cache_frames: int = 0,
    max_samples: int | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 0,
):
    """
    Args:
        out: Output Zarr for the forecasts.
        variant: Pretrained model ('irene', 'irene-gan', 'irene-gan-rapsd'), unless checkpoint is given.
        checkpoint: Local inference checkpoint (see convgru_ensemble.lightning_model.export_generator).
        obs: Also write the observed 24 future frames here (as rain rate, same preprocessing).
        max_samples: Only the first N test samples (smoke test).
    """
    torch.manual_seed(seed)
    if checkpoint:
        model = RadarLightningModel.from_checkpoint(checkpoint, device=device)
    else:
        model = RadarLightningModel.from_pretrained(variant=variant, device=device)
    model.eval()

    loader = test_loader(zarr_path, index_csv, batch_size, num_workers, cache_frames, max_samples)
    n = len(loader.dataset)
    pred, start = open_forecast_zarr(out, n, ensemble_size, FUTURE_STEPS, index_csv)
    gt, gt_start = open_forecast_zarr(obs, n, 1, FUTURE_STEPS, index_csv) if obs else (None, n)
    start = min(start, gt_start)

    for i, batch in enumerate(tqdm(loader, desc="IRENE")):
        lo = i * batch_size
        if lo + len(batch["data"]) <= start:
            continue
        data = batch["data"]
        with torch.no_grad():
            x = data[:, :PAST_STEPS].to(model.device)
            y_hat = model(x, forecast_steps=FUTURE_STEPS, ensemble_size=ensemble_size)  # (B, T, E, H, W)
        pred[lo : lo + len(data)] = normalized_to_rainrate(y_hat.cpu().numpy().swapaxes(1, 2))
        if gt is not None:
            y = data[:, PAST_STEPS : PAST_STEPS + FUTURE_STEPS, 0].numpy()[:, np.newaxis]
            gt[lo : lo + len(data)] = normalized_to_rainrate(y)


if __name__ == "__main__":
    fire.Fire(main)
