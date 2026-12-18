"""
Download the pretrained models into models/.

    python models/download_pretrained_models.py            # IRENE, IRENE-GAN, IRENE-GAN-RAPSD (HuggingFace)
    python models/download_pretrained_models.py --dgmr     # also DeepMind's DGMR 256x256 module (~520 MB)

The IRENE checkpoints are fetched from https://huggingface.co/DSIP-FBK/IRENE; the package can also load them
directly with ``RadarLightningModel.from_pretrained(variant=...)``.
"""

import os
import urllib.request

import fire
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ID = "DSIP-FBK/IRENE"
FILES = {"irene": "model.ckpt", "irene-gan": "irene-gan/model.ckpt", "irene-gan-rapsd": "irene-gan-rapsd/model.ckpt"}
DGMR_URL = "https://storage.googleapis.com/dm-nowcasting-example-data/tfhub_snapshots/256x256"
DGMR_FILES = [
    "saved_model.pb",
    "tfhub_module.pb",
    "smart_module.pb",
    "variables/variables.data-00000-of-00001",
    "variables/variables.index",
]


def main(path: str = HERE, dgmr: bool = False):
    for variant, filename in FILES.items():
        local = hf_hub_download(REPO_ID, filename, local_dir=path)
        print(f"{variant}: {local}")
    if dgmr:
        for name in DGMR_FILES:
            dest = os.path.join(path, "dgmr", "256x256", name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if not os.path.exists(dest):
                urllib.request.urlretrieve(f"{DGMR_URL}/{name}", dest)
            print(f"dgmr: {dest}")


if __name__ == "__main__":
    fire.Fire(main)
