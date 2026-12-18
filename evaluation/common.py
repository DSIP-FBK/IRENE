"""Shared pieces of the evaluation scripts: the paper's test set on Zenodo and the forecast Zarr layout."""

import os
import sys

import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from convgru_ensemble.datamodule import TimeIndexedRadarDataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZARR_PATH = os.path.join(REPO, "data", "italian-radar-dpc-sri.zarr")
TEST_INDEX = os.path.join(REPO, "data", "test_index.csv")
PAST_STEPS = 6
FUTURE_STEPS = 24  # 120 min
RAIN_THR_MMH = 0.037  # 0 dBZ: the lowest rain rate after the preprocessing


def test_loader(
    zarr_path: str = ZARR_PATH,
    index_csv: str = TEST_INDEX,
    batch_size: int = 8,
    num_workers: int = 8,
    cache_frames: int = 0,
    max_samples: int | None = None,
) -> DataLoader:
    """The paper's 17,950 test samples: 6 past + 24 future frames, normalized reflectivity, in index order."""
    dataset = TimeIndexedRadarDataset(zarr_path, index_csv, steps=PAST_STEPS + FUTURE_STEPS, cache_frames=cache_frames)
    if max_samples is not None:
        dataset.frames = dataset.frames[:max_samples]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        prefetch_factor=8 if num_workers > 0 else None,
    )


def open_forecast_zarr(path: str, n_samples: int, n_members: int, n_leads: int, index_csv: str = TEST_INDEX):
    """
    Create (or reopen, to resume) a forecast store with ``precipitation_rate`` (mm/h, float16) of shape
    (time_reference, ensemble, time_delta, y, x). ``time_reference`` is the time of the last input frame.
    Returns the array and the number of leading samples already written.
    """
    if not os.path.exists(path):
        times = pd.read_csv(index_csv, parse_dates=["time"])["time"].iloc[:n_samples]
        t_ref = (times + pd.Timedelta(minutes=5 * (PAST_STEPS - 1))).to_numpy("datetime64[m]").astype(np.int64)
        root = zarr.open_group(path, mode="w", zarr_format=2)
        compressor = Blosc(cname="zstd", clevel=9, shuffle=0)
        coords = {
            "time_reference": (t_ref, {"units": "minutes since 1970-01-01", "calendar": "proleptic_gregorian"}),
            "ensemble": (np.arange(n_members), {}),
            "time_delta": (np.arange(1, n_leads + 1) * 5, {"units": "minutes", "long_name": "Lead time"}),
            "y": (np.arange(256), {}),
            "x": (np.arange(256), {}),
        }
        for name, (values, attrs) in coords.items():
            arr = root.create_array(name, data=values, compressors=compressor, fill_value=None)
            arr.attrs.update({"_ARRAY_DIMENSIONS": [name], **attrs})
        pr = root.create_array(
            "precipitation_rate",
            shape=(n_samples, n_members, n_leads, 256, 256),
            chunks=(1, 1, n_leads, 256, 256),
            dtype="float16",
            fill_value=np.nan,
            compressors=compressor,
        )
        pr.attrs.update({"_ARRAY_DIMENSIONS": list(coords), "units": "mm/h"})
        zarr.consolidate_metadata(path)
    pr = zarr.open_group(path, mode="r+")["precipitation_rate"]
    done = ~np.isnan(pr[:, 0, 0, 0, 0])
    return pr, int(done.argmin()) if not done.all() else len(done)
