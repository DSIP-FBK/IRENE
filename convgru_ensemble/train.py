"""
Training of the three paper models, configured with fiddle.

    python -m convgru_ensemble.train --config config:experiment            # IRENE
    python -m convgru_ensemble.train --config config:gan_experiment        # IRENE-GAN
    python -m convgru_ensemble.train --config config:gan_rapsd_experiment \
        --config set:checkpoint_path=<IRENE-GAN training checkpoint>       # IRENE-GAN-RAPSD

Any value can be overridden with ``--config set:path.to.value=X``; ``--print_config`` shows the result.
"""

import os
import sys
from datetime import datetime

import fiddle as fdl
import torch
import yaml
from absl import app, flags
from fiddle import absl_flags, printing
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from .datamodule import RadarDataModule
from .lightning_model import RadarGANLightningModel, RadarLightningModel

seed_everything(42, workers=True)

# checkpoints store optimizer/scheduler classes in their hyperparameters
torch.serialization.add_safe_globals([torch.optim.Adam, torch.optim.lr_scheduler.ReduceLROnPlateau])

FLAGS = flags.FLAGS
flags.DEFINE_bool("print_config", False, "Print configuration and exit.")
flags.DEFINE_string("export_yaml", None, "Export configuration to YAML file and exit.")

ZARR_PATH = "data/italian-radar-dpc-sri.zarr"
CSV_PATH = "data/sampled_datacubes_2021-01-01-2025-12-11_24x256x256_3x16x16_10000.csv"


def _datamodule(batch_size: int, return_mask: bool) -> fdl.Config:
    return fdl.Config(
        RadarDataModule,
        zarr_path=ZARR_PATH,
        csv_path=CSV_PATH,
        steps=18,  # 6 past + 12 future frames
        train_ratio=0.90,
        val_ratio=0.05,
        return_mask=return_mask,
        deterministic=False,
        augment=True,
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True,
        multiprocessing_context="fork",
    )


def _callbacks(val_metric: str, train_metric: str) -> fdl.Config:
    callbacks = fdl.Config(dict)
    callbacks.checkpoint_val = fdl.Config(ModelCheckpoint, monitor=val_metric, save_top_k=1, mode="min")
    callbacks.checkpoint_train = fdl.Config(
        ModelCheckpoint, monitor=train_metric, save_top_k=1, mode="min", save_on_train_epoch_end=True
    )
    callbacks.early_stopping = fdl.Config(EarlyStopping, monitor=val_metric, patience=100, mode="min")
    callbacks.lr_monitor = fdl.Config(LearningRateMonitor, logging_interval="step")
    return callbacks


def _common(cfg: fdl.Config) -> fdl.Config:
    cfg.checkpoint_path = None  # resume a run (full training state)
    cfg.warm_start_path = None  # initialise weights only (strict=False), e.g. from another model class
    cfg.float32_matmul_precision = None
    cfg.compile_model = False
    cfg.trainer = fdl.Config(Trainer, accelerator="auto", max_epochs=300)
    cfg.loggers = fdl.Config(dict)
    cfg.loggers.tensorboard = fdl.Config(TensorBoardLogger, save_dir="logs", name=None, version=None)
    return cfg


def experiment() -> fdl.Config:
    """IRENE: afCRPS with temporal penalty, masked loss, 10 members (paper run job27027)."""
    cfg = fdl.Config(dict)
    cfg.name = "IRENE"
    cfg.datamodule = _datamodule(batch_size=32, return_mask=True)
    cfg.model = fdl.Config(
        RadarLightningModel,
        input_channels=1,
        forecast_steps=12,
        num_blocks=5,
        ensemble_size=10,
        noisy_decoder=True,
        loss_class="afcrps",
        loss_params={"temporal_lambda": 0.01},
        masked_loss=True,
        optimizer_class=torch.optim.Adam,
        optimizer_params={"lr": 1e-4, "fused": True},
        lr_scheduler_class=torch.optim.lr_scheduler.ReduceLROnPlateau,
        lr_scheduler_params={"mode": "min", "factor": 0.5, "patience": 10},
    )
    cfg.callbacks = _callbacks("val_loss", "train_loss_epoch")
    return _common(cfg)


def gan_experiment() -> fdl.Config:
    """IRENE-GAN: afCRPS + 3-D PatchGAN from step 400,000, unmasked (paper run job33448)."""
    cfg = fdl.Config(dict)
    cfg.name = "IRENE-GAN"
    cfg.datamodule = _datamodule(batch_size=16, return_mask=False)
    cfg.model = fdl.Config(
        RadarGANLightningModel,
        input_channels=1,
        forecast_steps=12,
        num_blocks=5,
        ensemble_size=10,
        noisy_decoder=True,
        gan_loss={
            "disc_start": 400_000,
            "disc_num_layers": 3,
            "disc_in_channels": 1,
            "disc_ndf": 16,
            "disc_factor": 1.0,
            "disc_weight": 0.04,
            "pixelloss_weight": 1.0,
            "pixel_loss_class": "afcrps",
            "pixel_loss_params": {"temporal_lambda": 0.01},
            "pixel_loss_masked": False,
            "ensemble_mode": True,
        },
        lr=1e-4,
    )
    cfg.callbacks = _callbacks("val/gen_loss", "train/gen_loss_epoch")
    return _common(cfg)


def gan_rapsd_experiment() -> fdl.Config:
    """
    IRENE-GAN-RAPSD: IRENE-GAN continued with the windowed RAPSD term, weight 0.02 (paper run job43955).

    In the paper the run resumed a trained IRENE-GAN run; pass its checkpoint as ``checkpoint_path``.
    """
    cfg = gan_experiment()
    cfg.name = "IRENE-GAN-RAPSD"
    cfg.datamodule.batch_size = 32
    cfg.model.gan_loss = {
        **cfg.model.gan_loss,
        "disc_start": 0,
        "spectral_loss_class": "rapsd",
        "spectral_weight": 0.02,
        "spectral_loss_params": {"max_members": 2},
    }
    return cfg


_CONFIG = absl_flags.DEFINE_fiddle_config(
    "config", default_module=sys.modules[__name__], help_string="Experiment configuration."
)


def config_to_dict(cfg: fdl.Config) -> dict:
    return {k: config_to_dict(v) if isinstance(v, fdl.Config) else v for k, v in fdl.ordered_arguments(cfg).items()}


def train(cfg: fdl.Config) -> None:
    if cfg.float32_matmul_precision is not None:
        torch.set_float32_matmul_precision(cfg.float32_matmul_precision)

    # run folder: logs/<name>/<job id or date>_<settings>/
    past_steps = cfg.datamodule.steps - cfg.model.forecast_steps
    run = f"{past_steps}past-{cfg.model.forecast_steps}fut_bs{cfg.datamodule.batch_size}"
    stamp = (
        f"job{os.environ['SLURM_JOB_ID']}" if "SLURM_JOB_ID" in os.environ else datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    tb = cfg.loggers.tensorboard
    tb.name = tb.name or cfg.name
    tb.version = f"{stamp}_{run}" + (f"_{tb.version}" if tb.version else "")
    log_dir = f"{tb.save_dir}/{tb.name}/{tb.version}"
    for key, metric in (("checkpoint_val", "val"), ("checkpoint_train", "train")):
        cb = getattr(cfg.callbacks, key)
        cb.dirpath = cb.dirpath or f"{log_dir}/checkpoints"
        cb.filename = cb.filename or f"best-{metric}-{run}" + "_{epoch:03d}"

    callbacks = fdl.build(cfg.callbacks)
    cfg.trainer.logger = list(fdl.build(cfg.loggers).values())
    cfg.trainer.callbacks = list(callbacks.values())
    print(printing.as_str_flattened(cfg))

    os.makedirs(log_dir, exist_ok=True)
    with open(f"{log_dir}/config.yaml", "w") as f:
        yaml.dump(config_to_dict(cfg), f, default_flow_style=False, sort_keys=False)

    built = fdl.build(cfg)
    datamodule, model, trainer = built["datamodule"], built["model"], built["trainer"]
    datamodule.setup()
    print(
        f"Train: {len(datamodule.train_dataset)}, Val: {len(datamodule.val_dataset)}, Test: {len(datamodule.test_dataset)}"
    )

    if cfg.warm_start_path:
        state_dict = torch.load(cfg.warm_start_path, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Warm start from {cfg.warm_start_path}: {len(missing)} missing, {len(unexpected)} ignored keys")
    if cfg.compile_model:
        model = torch.compile(model, dynamic=True)

    if cfg.checkpoint_path is not None:
        if not os.path.isfile(cfg.checkpoint_path):
            raise FileNotFoundError(f"checkpoint_path: no such file: {cfg.checkpoint_path!r}")
        trainer.strategy.strict_loading = False  # a resumed GAN run may add a spectral loss
    trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.checkpoint_path)
    print(f"Best val: {callbacks['checkpoint_val'].best_model_path}")
    print(f"Best train: {callbacks['checkpoint_train'].best_model_path}")
    trainer.test(model, datamodule=datamodule, ckpt_path="best")


def main(argv: list[str]) -> None:
    del argv
    cfg = _CONFIG.value
    if FLAGS.print_config:
        print(printing.as_str_flattened(cfg))
    elif FLAGS.export_yaml:
        with open(FLAGS.export_yaml, "w") as f:
            yaml.dump(config_to_dict(cfg), f, default_flow_style=False, sort_keys=False)
    else:
        train(cfg)


if __name__ == "__main__":
    app.run(main)
