"""3-D PatchGAN discriminator and the adversarial loss of IRENE-GAN and IRENE-GAN-RAPSD."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .losses import build_loss


def hinge_loss(logits_real: torch.Tensor, logits_fake: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.mean(F.relu(1.0 - logits_real)) + torch.mean(F.relu(1.0 + logits_fake)))


def weights_init(m: nn.Module) -> None:
    if isinstance(m, nn.Conv3d):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm3d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class NLayerDiscriminator3D(nn.Module):
    """
    3-D PatchGAN (pix2pix layout with 3-D convolutions).

    Kernels are (3, 4, 4) over (time, y, x); the first ``n_layers`` convolutions halve the spatial size
    and keep the temporal one. Input ``(B, T, C, H, W)``, output a patch-logit map ``(B, T, 1, H', W')``.
    """

    def __init__(self, input_nc: int = 1, ndf: int = 16, n_layers: int = 3):
        super().__init__()
        kw, pad = (3, 4, 4), (1, 1, 1)
        down, same = (1, 2, 2), (1, 1, 1)

        sequence = [nn.Conv3d(input_nc, ndf, kernel_size=kw, stride=down, padding=pad), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev, nf_mult = nf_mult, min(2**n, 8)
            sequence += [
                nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=down, padding=pad, bias=False),
                nn.BatchNorm3d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        nf_mult_prev, nf_mult = nf_mult, min(2**n_layers, 8)
        sequence += [
            nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=same, padding=pad, bias=False),
            nn.BatchNorm3d(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
            nn.Conv3d(ndf * nf_mult, 1, kernel_size=kw, stride=same, padding=pad),
        ]
        self.main = nn.Sequential(*sequence)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4)


class GANLoss(nn.Module):
    """
    Generator and discriminator objectives of the adversarial IRENE variants.

    Generator: ``pixelloss_weight * pixel_loss + d_weight * disc_factor * adv_loss (+ spectral_weight * spectral)``,
    where ``d_weight`` balances the gradients of the pixel and adversarial terms at the decoder's last layer
    (scaled by ``disc_weight``). Discriminator: hinge loss on one random ensemble member per sample.
    The adversarial terms are switched on at global step ``disc_start``.

    Parameters
    ----------
    disc_start : int
        Global step at which the discriminator starts.
    disc_num_layers, disc_in_channels, disc_ndf :
        Size of :class:`NLayerDiscriminator3D`.
    disc_factor, disc_weight : float
        Factor on both adversarial losses; scale of the adaptive generator weight.
    pixelloss_weight : float
        Weight of the pixel (reconstruction) loss.
    pixel_loss_class, pixel_loss_params, pixel_loss_masked :
        Pixel loss, see :func:`convgru_ensemble.losses.build_loss`. The paper runs use afCRPS with
        ``temporal_lambda=0.01`` and no mask.
    ensemble_mode : bool
        Predictions carry ``M`` members on dim 2; the discriminator sees one random member per sample.
    spectral_loss_class, spectral_weight, spectral_loss_params :
        Optional spectral term (``'rapsd'`` for IRENE-GAN-RAPSD). It is kept out of the pixel loss so the
        adaptive weight is unaffected.
    """

    def __init__(
        self,
        disc_start: int,
        disc_num_layers: int = 3,
        disc_in_channels: int = 1,
        disc_ndf: int = 16,
        disc_factor: float = 1.0,
        disc_weight: float = 0.04,
        pixelloss_weight: float = 1.0,
        pixel_loss_class: str = "afcrps",
        pixel_loss_params: dict[str, Any] | None = None,
        pixel_loss_masked: bool = False,
        ensemble_mode: bool = True,
        spectral_loss_class: str | None = None,
        spectral_weight: float = 1.0,
        spectral_loss_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        params = {"temporal_lambda": 0.01} if pixel_loss_params is None else dict(pixel_loss_params)
        self.pixel_loss = build_loss(pixel_loss_class, {**params, "reduction": "none"}, masked_loss=pixel_loss_masked)
        self.pixelloss_weight = pixelloss_weight
        self.pixel_loss_masked = pixel_loss_masked
        self.ensemble_mode = ensemble_mode

        self.spectral_loss = (
            build_loss(spectral_loss_class, spectral_loss_params) if spectral_loss_class is not None else None
        )
        self.spectral_weight = spectral_weight

        self.discriminator = NLayerDiscriminator3D(disc_in_channels, disc_ndf, disc_num_layers).apply(weights_init)
        self.disc_start = disc_start
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight

        self.on_disc_start = None  # optional callback, run once when the discriminator starts
        self._disc_activated = False

    def adaptive_weight(self, rec_loss: torch.Tensor, g_loss: torch.Tensor, last_layer: torch.Tensor) -> torch.Tensor:
        rec_grads = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        d_weight = torch.norm(rec_grads) / (torch.norm(g_grads) + 1e-4)
        return torch.clamp(d_weight, 0.0, 1e4).detach() * self.discriminator_weight

    def current_disc_factor(self, global_step: int) -> float:
        if global_step < self.disc_start:
            return 0.0
        if not self._disc_activated:
            self._disc_activated = True
            if callable(self.on_disc_start):
                self.on_disc_start()
        return self.disc_factor

    @staticmethod
    def random_member(preds: torch.Tensor) -> torch.Tensor:
        """(B, T, M, H, W) -> (B, T, 1, H, W), one random member per sample."""
        idx = torch.randint(0, preds.shape[2], (preds.shape[0],), device=preds.device)
        return preds[torch.arange(preds.shape[0], device=preds.device), :, idx].unsqueeze(2)

    def forward(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        optimizer_idx: int,
        global_step: int,
        mask: torch.Tensor | None = None,
        last_layer: torch.Tensor | None = None,
        split: str = "train",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Generator loss for ``optimizer_idx=0``, discriminator loss for ``optimizer_idx=1``."""
        disc_factor = self.current_disc_factor(global_step)
        log = {f"{split}/disc_factor": torch.tensor(disc_factor)}
        preds_disc = self.random_member(preds) if self.ensemble_mode else preds

        if optimizer_idx == 0:
            pixel = self.pixel_loss(preds, target, mask) if self.pixel_loss_masked else self.pixel_loss(preds, target)
            rec_loss = torch.mean(self.pixelloss_weight * pixel)

            g_loss = -torch.mean(self.discriminator(preds_disc.contiguous()))
            try:
                d_weight = self.adaptive_weight(rec_loss, g_loss, last_layer)
            except RuntimeError:  # no graph in validation
                assert not self.training
                d_weight = torch.tensor(0.0)
            loss = rec_loss + d_weight * disc_factor * g_loss
            log |= {
                f"{split}/rec_loss": rec_loss.detach(),
                f"{split}/g_loss": g_loss.detach(),
                f"{split}/d_weight": d_weight.detach(),
            }
            if self.ensemble_mode:
                log[f"{split}/ensemble_std"] = preds.std(dim=2).mean().detach()
            if self.spectral_loss is not None:
                spec = self.spectral_loss(preds, target)
                log[f"{split}/spectral_loss"] = spec.detach()
                loss = loss + self.spectral_weight * spec
            log[f"{split}/total_loss"] = loss.detach()
            return loss, log

        logits_real = self.discriminator(target.contiguous().detach())
        logits_fake = self.discriminator(preds_disc.contiguous().detach())
        d_loss = disc_factor * hinge_loss(logits_real, logits_fake)
        log |= {
            f"{split}/disc_loss": d_loss.detach(),
            f"{split}/logits_real": logits_real.detach().mean(),
            f"{split}/logits_fake": logits_fake.detach().mean(),
        }
        return d_loss, log
