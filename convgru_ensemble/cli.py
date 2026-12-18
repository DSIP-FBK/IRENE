"""Command-line inference: ``convgru-ensemble predict``."""

import time

import fire
import numpy as np
import xarray as xr

from .hub import DEFAULT_REPO


def predict(
    input: str,
    variant: str = "irene",
    checkpoint: str | None = None,
    hub_repo: str = DEFAULT_REPO,
    variable: str = "RR",
    forecast_steps: int = 12,
    ensemble_size: int = 10,
    device: str = "cpu",
    output: str = "predictions.nc",
):
    """
    Forecast from a NetCDF file of past rain rates and write the ensemble to NetCDF.

    Args:
        input: NetCDF file with a (T, H, W) rain-rate variable in mm/h.
        variant: Pretrained model: 'irene', 'irene-gan' or 'irene-gan-rapsd'.
        checkpoint: Local .ckpt to use instead of a pretrained variant.
        hub_repo: HuggingFace repository with the pretrained variants.
        variable: Name of the rain-rate variable.
        forecast_steps: Number of 5-min steps to forecast.
        ensemble_size: Number of ensemble members.
        device: 'cpu' or 'cuda'.
        output: Output NetCDF file.
    """
    from .lightning_model import RadarLightningModel

    if checkpoint is not None:
        model = RadarLightningModel.from_checkpoint(checkpoint, device=device)
        source = checkpoint
    else:
        model = RadarLightningModel.from_pretrained(hub_repo, variant=variant, device=device)
        source = f"{hub_repo}:{variant}"

    ds = xr.open_dataset(input)
    if variable not in ds:
        raise ValueError(f"Variable '{variable}' not found. Available: {list(ds.data_vars)}")
    past = ds[variable].values.astype(np.float32)
    if past.ndim != 3:
        raise ValueError(f"Expected (T, H, W) data, got shape {past.shape}")

    t0 = time.perf_counter()
    preds = model.predict(past, forecast_steps=forecast_steps, ensemble_size=ensemble_size)
    print(f"{source}: {past.shape} -> {preds.shape} (ensemble, time, H, W) in {time.perf_counter() - t0:.1f}s")

    xr.Dataset(
        {
            "precipitation_forecast": xr.DataArray(
                preds,
                dims=["ensemble_member", "forecast_step", "y", "x"],
                attrs={"units": "mm/h", "long_name": "Ensemble precipitation forecast"},
            )
        },
        attrs={"model": source, "forecast_steps": forecast_steps, "ensemble_size": ensemble_size},
    ).to_netcdf(output)
    print(f"Saved {output}")


def main():
    fire.Fire({"predict": predict})


if __name__ == "__main__":
    main()
