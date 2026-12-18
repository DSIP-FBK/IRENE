from unittest.mock import MagicMock, patch

import pytest

from convgru_ensemble.hub import from_pretrained


@pytest.mark.parametrize(
    "variant, expected",
    [
        (None, "model.ckpt"),
        ("irene", "model.ckpt"),
        ("irene-gan", "irene-gan/model.ckpt"),
        ("irene-gan-rapsd", "irene-gan-rapsd/model.ckpt"),
    ],
)
@patch("convgru_ensemble.hub.hf_hub_download")
def test_from_pretrained_variant_picks_subfolder(mock_download, variant, expected):
    mock_download.return_value = "/tmp/cached/model.ckpt"
    with patch("convgru_ensemble.lightning_model.RadarLightningModel") as mock_cls:
        mock_cls.from_checkpoint.return_value = MagicMock()
        from_pretrained("DSIP-FBK/IRENE", variant=variant)
    mock_download.assert_called_once_with(repo_id="DSIP-FBK/IRENE", filename=expected)


def test_from_pretrained_rejects_bad_variant_and_both_args():
    with pytest.raises(ValueError, match="Unknown variant"):
        from_pretrained("DSIP-FBK/IRENE", variant="irene-foo")
    with pytest.raises(ValueError, match="either variant or filename"):
        from_pretrained("DSIP-FBK/IRENE", filename="model.ckpt", variant="irene-gan")


@patch("convgru_ensemble.hub.hf_hub_download")
def test_model_from_pretrained_defaults_to_paper_repo(mock_download):
    from convgru_ensemble.lightning_model import RadarLightningModel

    mock_download.return_value = "/tmp/cached/model.ckpt"
    with patch.object(RadarLightningModel, "from_checkpoint", return_value=MagicMock()):
        RadarLightningModel.from_pretrained(variant="irene-gan")
    mock_download.assert_called_once_with(repo_id="DSIP-FBK/IRENE", filename="irene-gan/model.ckpt")
