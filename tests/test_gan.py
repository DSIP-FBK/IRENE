import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from convgru_ensemble.discriminator import GANLoss
from convgru_ensemble.lightning_model import RadarGANLightningModel, RadarLightningModel, export_generator
from convgru_ensemble.losses import WindowedRAPSDLoss

GAN_LOSS = {
    "disc_start": 0,
    "disc_ndf": 4,
    "spectral_loss_class": "rapsd",
    "spectral_weight": 0.02,
    "spectral_loss_params": {"win": 16, "stride": 8, "max_members": 2},
}


def _batches(n=4, steps=6, size=32):
    data = torch.rand(n, steps, 1, size, size) * 2 - 1
    return DataLoader([{"data": d} for d in data], batch_size=2)


def test_rapsd_loss_is_zero_for_identical_fields():
    loss = WindowedRAPSDLoss(win=16, stride=8)
    target = torch.randn(2, 6, 1, 32, 32)
    assert loss(target.expand(-1, -1, 3, -1, -1), target).item() < 1e-5
    assert loss(torch.randn(2, 6, 3, 32, 32), target).item() > 0


def test_gan_loss_generator_and_discriminator_steps():
    gan = GANLoss(**GAN_LOSS)
    preds = torch.randn(2, 4, 3, 32, 32, requires_grad=True)
    target = torch.randn(2, 4, 1, 32, 32)
    g_loss, g_log = gan(preds, target, 0, global_step=1, last_layer=preds)
    d_loss, d_log = gan(preds, target, 1, global_step=1)
    assert g_loss.dim() == 0 and d_loss.dim() == 0
    assert "train/spectral_loss" in g_log and "train/disc_loss" in d_log


def test_gan_training_and_generator_export(tmp_path):
    model = RadarGANLightningModel(num_blocks=2, ensemble_size=2, forecast_steps=2, gan_loss=GAN_LOSS)
    trainer = pl.Trainer(
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
        num_sanity_val_steps=0,
    )
    model.log_images_iterations = [10**9]
    trainer.fit(model, _batches(), _batches())
    trainer.save_checkpoint(tmp_path / "gan.ckpt")

    hp = export_generator(tmp_path / "gan.ckpt", tmp_path / "generator.ckpt")
    assert hp["loss_class"] == "afcrps" and hp["loss_params"] == {"temporal_lambda": 0.01}
    generator = RadarLightningModel.from_checkpoint(str(tmp_path / "generator.ckpt"))
    for k, v in generator.state_dict().items():
        assert torch.equal(v, model.state_dict()[k])
