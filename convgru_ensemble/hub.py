"""Pretrained checkpoints on the HuggingFace Hub."""

from huggingface_hub import hf_hub_download

DEFAULT_REPO = "DSIP-FBK/IRENE"

VARIANTS = ("irene", "irene-gan", "irene-gan-rapsd")
"""Paper variants: ``irene`` at the repository root, the adversarial ones in subfolders."""


def variant_filename(variant: str) -> str:
    """Path of a variant's checkpoint inside the Hub repository."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose one of {', '.join(VARIANTS)}.")
    return "model.ckpt" if variant == "irene" else f"{variant}/model.ckpt"


def download_checkpoint(variant: str = "irene", repo_id: str = DEFAULT_REPO) -> str:
    """Download (or reuse from the local HF cache) a variant's checkpoint and return its path."""
    return hf_hub_download(repo_id=repo_id, filename=variant_filename(variant))


def from_pretrained(
    repo_id: str = DEFAULT_REPO,
    filename: str | None = None,
    device: str = "cpu",
    variant: str | None = None,
):
    """
    Load a pretrained :class:`RadarLightningModel` from the Hub.

    Give either ``variant`` (``'irene'``, ``'irene-gan'``, ``'irene-gan-rapsd'``; default ``'irene'``)
    or the checkpoint ``filename`` inside ``repo_id``.
    """
    from .lightning_model import RadarLightningModel

    if variant is not None and filename is not None:
        raise ValueError("Give either variant or filename, not both.")
    if filename is None:
        filename = variant_filename(variant or "irene")
    ckpt_path = hf_hub_download(repo_id=repo_id, filename=filename)
    return RadarLightningModel.from_checkpoint(ckpt_path, device=device)
