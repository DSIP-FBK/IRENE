import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import xarray as xr
from torch.utils.data import DataLoader, Dataset

from .utils import rainrate_to_normalized


def _augment(rng: np.random.Generator, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Same random 90-degree rotation and flips (each with probability 0.5) for all tensors."""
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        tensors = [torch.rot90(t, k, dims=[-2, -1]) for t in tensors]
    if rng.random() < 0.5:
        tensors = [torch.flip(t, dims=[-1]) for t in tensors]
    if rng.random() < 0.5:
        tensors = [torch.flip(t, dims=[-2]) for t in tensors]
    return tuple(t.contiguous() for t in tensors)


def _to_sample(rr: np.ndarray, return_mask: bool = False) -> dict[str, torch.Tensor]:
    """Rain rate (T, H, W) -> normalized reflectivity (T, 1, H, W), NaN -> -1, plus optional (1, 1, H, W) mask."""
    data = rainrate_to_normalized(rr)
    sample = {}
    if return_mask:
        valid = ~np.isnan(data).any(axis=0)
        sample["mask"] = torch.from_numpy(valid.astype(np.float32)[np.newaxis, np.newaxis])
    sample["data"] = torch.from_numpy(np.nan_to_num(data, nan=-1.0).astype(np.float32)[:, np.newaxis])
    return sample


class SampledRadarDataset(Dataset):
    """
    Datacubes ``(steps, 1, 256, 256)`` of normalized reflectivity read from the radar Zarr at the
    ``(t, x, y)`` corners listed in a CSV (from ``importance_sampler/``). ``t`` is a position on the
    Zarr time axis and ``x``, ``y`` index its two spatial axes.

    Parameters
    ----------
    zarr_path, csv_path : str
        Radar archive with an ``RR`` variable (mm/h) and the sampled corners.
    steps : int
        Frames per sample. If ``steps < dt``, the start is drawn at random inside the ``dt``-frame cube.
    return_mask : bool
        Also return ``'mask'`` (1, 1, H, W): 1 where no frame is NaN.
    deterministic : bool
        Seed the sampling RNG with 42 instead of the clock.
    augment : bool
        Random rotations and flips.
    indices : sequence of int or None
        Rows of the (time-sorted) CSV to use.
    dt : int
        Length of the sampled cubes (24 in the paper).
    """

    def __init__(
        self,
        zarr_path: str,
        csv_path: str,
        steps: int,
        return_mask: bool = False,
        deterministic: bool = False,
        augment: bool = False,
        indices=None,
        dt: int = 24,
    ):
        self.coords = pd.read_csv(csv_path).sort_values("t")
        if indices is not None:
            self.coords = self.coords.iloc[list(indices)].reset_index(drop=True)
        self.RR = xr.open_zarr(zarr_path)["RR"]
        self.rng = np.random.default_rng(seed=42) if deterministic else np.random.default_rng(int(time.time()))
        self.return_mask = return_mask
        self.augment = augment
        self.w = self.h = 256
        self.dt = dt
        self.steps = steps

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        t0, x0, y0 = (int(v) for v in self.coords.iloc[idx][["t", "x", "y"]])
        t_start = int(self.rng.integers(t0, t0 + self.dt - self.steps + 1)) if self.steps < self.dt else t0
        xs, ys = slice(x0, x0 + self.w), slice(y0, y0 + self.h)
        rr = np.asarray(self.RR[t_start : t_start + self.steps, xs, ys], dtype=np.float32)

        sample = _to_sample(rr, self.return_mask)

        if self.augment:
            keys = list(sample)
            sample = dict(zip(keys, _augment(self.rng, *(sample[k] for k in keys)), strict=True))
        return sample


class TimeIndexedRadarDataset(Dataset):
    """
    Test samples addressed by time, for the Zenodo archive.

    Zenodo dropped the time slots that had no data, so positions on its time axis drift from those of the
    archive used in the paper. Here each sample is ``steps`` consecutive 5-minute frames starting at
    ``time``; a slot missing from the archive is read as an all-zero (dry) frame, which normalizes to the
    same value (-1) as the original's NaN frame. ``data/test_index.csv`` lists the paper's 17,950 test samples.

    ``cache_frames`` keeps the last N decoded full frames per worker (Zenodo stores one chunk per frame and
    consecutive samples share most frames); use it with few workers.
    """

    def __init__(
        self,
        zarr_path: str,
        index_csv: str,
        steps: int = 30,
        cache_frames: int = 0,
    ):
        index = pd.read_csv(index_csv, parse_dates=["time"])
        self.x = index["x"].to_numpy()
        self.y = index["y"].to_numpy()
        ds = xr.open_zarr(zarr_path)
        times = pd.DatetimeIndex(ds["time"].values)
        offsets = pd.to_timedelta(5 * np.arange(steps), unit="min")
        wanted = (pd.DatetimeIndex(index["time"]).values[:, None] + offsets.values[None, :]).ravel()
        self.frames = times.get_indexer(wanted).reshape(len(index), steps)  # -1 = missing slot
        self.RR = ds["RR"]
        self.steps = steps
        self.cache_frames = cache_frames
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self):
        return len(self.frames)

    def _frame(self, z: int) -> np.ndarray:
        if z not in self.cache:
            self.cache[z] = np.asarray(self.RR[z], dtype=np.float32)
            if len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)
        self.cache.move_to_end(z)
        return self.cache[z]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        zs, x0, y0 = self.frames[i], int(self.x[i]), int(self.y[i])
        xs, ys = slice(x0, x0 + 256), slice(y0, y0 + 256)
        rr = np.zeros((self.steps, 256, 256), np.float32)
        have = np.flatnonzero(zs >= 0)
        if self.cache_frames > 0:
            for k in have:
                rr[k] = self._frame(int(zs[k]))[xs, ys]
        elif len(have):
            lo, hi = int(zs[have].min()), int(zs[have].max()) + 1
            rr[have] = np.asarray(self.RR[lo:hi, xs, ys], dtype=np.float32)[zs[have] - lo]
        return _to_sample(rr)


class RadarDataModule(pl.LightningDataModule):
    """
    Train/validation/test split of the sampled cubes, in time order: the first ``train_ratio`` of the
    CSV rows (sorted by ``t``) for training, the next ``val_ratio`` for validation, the rest for testing.
    Augmentation applies to training only. Remaining keyword arguments go to ``DataLoader``.
    """

    def __init__(
        self,
        zarr_path: str,
        csv_path: str,
        steps: int,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        return_mask: bool = False,
        deterministic: bool = False,
        augment: bool = True,
        dt: int = 24,
        **dataloader_kwargs,
    ):
        super().__init__()
        self.zarr_path = zarr_path
        self.csv_path = csv_path
        self.steps = steps
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.return_mask = return_mask
        self.deterministic = deterministic
        self.augment = augment
        self.dt = dt
        self.dataloader_kwargs = dataloader_kwargs

    def _dataset(self, rows: range, augment: bool) -> SampledRadarDataset:
        return SampledRadarDataset(
            self.zarr_path,
            self.csv_path,
            self.steps,
            return_mask=self.return_mask,
            deterministic=self.deterministic,
            augment=augment,
            indices=rows,
            dt=self.dt,
        )

    def setup(self, stage=None):
        n = len(pd.read_csv(self.csv_path, usecols=["t"]))
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))
        self.train_dataset = self._dataset(range(0, train_end), self.augment)
        self.val_dataset = self._dataset(range(train_end, val_end), False)
        self.test_dataset = self._dataset(range(val_end, n), False)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, shuffle=True, **self.dataloader_kwargs)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, shuffle=False, **self.dataloader_kwargs)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, shuffle=False, **self.dataloader_kwargs)
