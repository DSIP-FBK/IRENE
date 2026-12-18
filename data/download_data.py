"""
Download the Italian DPC radar archive (SRI, 2010-2025, Zarr) from Zenodo into data/.

    python data/download_data.py [--path data] [--overwrite]

Record: https://doi.org/10.5281/zenodo.18637608: one file, italian-radar-dpc-sri.zarr.tar.zst (~50 GB), which is
checked against its md5 and unpacked next to the download (needs ``tar`` with zstd support).
"""

import hashlib
import json
import os
import subprocess
import urllib.request

import fire
from tqdm import tqdm

RECORD = "18637608"


def _download(url: str, dest: str, size: int | None) -> None:
    bar = tqdm(total=size, unit="B", unit_scale=True, desc=os.path.basename(dest))
    with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f, bar:
        while chunk := r.read(1 << 22):
            f.write(chunk)
            bar.update(len(chunk))
    os.replace(dest + ".part", dest)


def main(path: str = os.path.dirname(os.path.abspath(__file__)), overwrite: bool = False):
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}") as r:
        record = json.load(r)
    os.makedirs(path, exist_ok=True)
    for entry in record["files"]:
        dest = os.path.join(path, entry["key"])
        if overwrite or not os.path.exists(dest) or os.path.getsize(dest) != entry.get("size"):
            _download(entry["links"]["self"], dest, entry.get("size"))
        if "checksum" in entry:
            algo, expected = entry["checksum"].split(":", 1)
            h = hashlib.new(algo)
            with open(dest, "rb") as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
            if h.hexdigest() != expected:
                raise RuntimeError(f"{dest}: {algo} mismatch, delete it and download again")
        if dest.endswith(".tar.zst"):
            subprocess.run(["tar", "--zstd", "-xf", dest, "-C", path], check=True)
    print(f"Data in {path}")


if __name__ == "__main__":
    fire.Fire(main)
