<div align="center">

# IRENE: a convolutional GRU ensemble for radar precipitation nowcasting over Italy

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://lightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white"></a>
<a href="https://github.com/google/fiddle"><img alt="Config: fiddle" src="https://img.shields.io/badge/Config-fiddle-89b8cd"></a><br>
[![Data](http://img.shields.io/badge/Data-Zenodo-4b44ce.svg)](https://doi.org/10.5281/zenodo.18637608)
[![Models](https://img.shields.io/badge/Models-HuggingFace-ffcc4d.svg)](https://huggingface.co/DSIP-FBK/IRENE)

</div>

## Description

Code release for the paper **"IRENE: A Convolutional GRU Ensemble Model for Radar Precipitation Nowcasting over Italy"**.
IRENE forecasts 10-member ensembles of precipitation rate up to 2 hours ahead from 30 minutes of radar observations
of the Italian Civil Protection (DPC) composite. The repository contains the model, the training of the three paper
variants, the STEPS and DGMR baselines and the verification behind the paper's figures.

| Variant | Training | Checkpoint |
|---|---|---|
| IRENE | afCRPS, temporal penalty | [`DSIP-FBK/IRENE`](https://huggingface.co/DSIP-FBK/IRENE) |
| IRENE-GAN | afCRPS + 3-D PatchGAN | `irene-gan/` |
| IRENE-GAN-RAPSD | IRENE-GAN + windowed RAPSD loss | `irene-gan-rapsd/` |

<p align="center"><img src="assets/forecast.gif" width="560" alt="One-hour forecasts of the three variants on the sample data"></p>
<p align="center"><em>Next-hour forecast from the sample data, one ensemble member per variant
(<a href="notebooks/example_forecast.ipynb">notebook</a>).</em></p>

```
@article{irene2026,
  author  = {Camilletti, Alessandro and Franch, Gabriele and Tomasi, Elena and Coviello, Luca and Cristoforetti, Marco},
  title   = {IRENE: A Convolutional GRU Ensemble Model for Radar Precipitation Nowcasting over Italy},
  journal = {Remote Sensing},
  year    = {2026},
  note    = {submitted}
}
```

## Installation

```bash
git clone https://github.com/DSIP-FBK/IRENE.git && cd IRENE
uv sync                    # model, training and inference
uv sync --extra eval       # + verification, STEPS and figures (pysteps has no macOS wheels)
# the DGMR baseline runs in its own environment (see Evaluation): TensorFlow and PyTorch need different CUDA
```

## Use the pretrained models

```bash
# forecast 12 steps (60 min) from a NetCDF file of past rain rates (T, H, W) in mm/h
uv run convgru-ensemble predict --input examples/sample_data.nc --variant irene-gan --output forecast.nc
```

```python
from convgru_ensemble import RadarLightningModel

model = RadarLightningModel.from_pretrained(variant="irene")  # or "irene-gan", "irene-gan-rapsd"
forecast = model.predict(past_rain_rate, forecast_steps=12, ensemble_size=10)  # (members, steps, H, W)
```

[notebooks/example_forecast.ipynb](notebooks/example_forecast.ipynb) runs the three variants on the sample data and
writes the animation above. To keep local copies of the checkpoints, run `python models/download_pretrained_models.py`.

## Data

```bash
python data/download_data.py                  # DPC SRI archive 2010-2025 from Zenodo (~50 GB .tar.zst), unpacked into data/
```

Missing data (outside radar coverage, radars down) is NaN, as in the archive used for the paper, but the Zenodo
release leaves out the time slots without any data. `data/test_index.csv` therefore lists the 17,950 test samples of
the paper by time (first input frame) and position, so the evaluation reads exactly the paper's test set from Zenodo;
missing slots are read as dry frames.

## Training

Training samples are 24-frame, 256x256 km cubes drawn by importance sampling (Ravuri et al., 2021) after discarding
cubes with more than 10,000 missing pixels:

```bash
cd data
python ../importance_sampler/filter_nan.py italian-radar-dpc-sri.zarr --start_date 2021-01-01 --end_date 2025-12-11
python ../importance_sampler/sample_valid_datacubes.py italian-radar-dpc-sri.zarr \
    valid_datacubes_2021-01-01-2025-12-11_24x256x256_3x16x16_10000.csv
```

Samples are split in time order: 90% training, 5% validation, 5% test.

```bash
python -m convgru_ensemble.train --config config:experiment          # IRENE
python -m convgru_ensemble.train --config config:gan_experiment      # IRENE-GAN
python -m convgru_ensemble.train --config config:gan_rapsd_experiment \
    --config set:checkpoint_path='"logs/IRENE-GAN/<run>/checkpoints/<best>.ckpt"'   # IRENE-GAN-RAPSD
```

Any setting can be changed with `--config set:path.to.value=X`; `--print_config` shows the full configuration.
Logs, the configuration and checkpoints go to `logs/<name>/<run>/`. `scripts/train.sh` is a Slurm template.
IRENE-GAN-RAPSD continues a trained IRENE-GAN run with the spectral loss added, as in the paper.
To use a trained GAN checkpoint for inference, convert it with
`convgru_ensemble.lightning_model.export_generator(checkpoint, output)`.

## Evaluation

```bash
cd evaluation
python run_irene.py --variant irene --out ../inference_out/IRENE.zarr --obs ../inference_out/obs.zarr
python run_irene.py --variant irene-gan --out ../inference_out/IRENE-GAN.zarr
python run_irene.py --variant irene-gan-rapsd --out ../inference_out/IRENE-GAN-RAPSD.zarr
python run_steps.py --out ../inference_out/STEPS.zarr
uv run --no-project --python 3.13 --with-requirements requirements-dgmr.txt \
    python run_dgmr.py --out ../inference_out/DGMR.zarr     # after models/download_pretrained_models.py --dgmr

python verify.py --obs ../inference_out/obs.zarr --out ../tables --models \
    IRENE=../inference_out/IRENE.zarr,IRENE-GAN=../inference_out/IRENE-GAN.zarr,IRENE-GAN-RAPSD=../inference_out/IRENE-GAN-RAPSD.zarr,STEPS=../inference_out/STEPS.zarr,DGMR=../inference_out/DGMR.zarr
python paper_figures.py --tables-dir ../tables --out ../figures --rescale-obs  # Figs. 4-7
python forecast_comparison.py --obs ../inference_out/obs.zarr --out ../figures --models IRENE=...,STEPS=...   # Fig. 3
```

Forecasts cover 24 lead times (120 min); DGMR covers 18 (90 min) from the last 4 input frames.

## License

BSD 2-Clause, see [LICENSE](LICENSE). The radar data are © Dipartimento della Protezione Civile, CC BY-SA 4.0.
