import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import gdown
from huggingface_hub import hf_hub_download


def extract(archive, root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        if any(
            not (root / member).resolve().is_relative_to(root)
            for member in z.namelist()
        ):
            raise ValueError("Invalid archive path")
        z.extractall(root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    args = p.parse_args()
    root = args.data.resolve()
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    det = downloads / "V2X-Sim-det.zip"
    if not det.exists():
        gdown.download(
            id="1ZM_JkugZHmTwkR1gwG8ZuFq0YBwPDcDV", output=str(det), resume=True
        )
    h = hashlib.sha256()
    with det.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    if (
        h.hexdigest()
        != "e2527149f01508a67898dd18efe8376ef4b74a4373a4d93323fee8a98d1e50fa"
    ):
        raise ValueError("V2X-Sim-det.zip does not match the official archive")
    extract(det, root)
    for name in ("v2.0", "maps", "bev", "lidar1", "lidar2", "lidar3", "lidarseg"):
        archive = hf_hub_download(
            repo_id="ai4ce-drive/V2X-Sim-2.0",
            repo_type="dataset",
            revision="a4e10459c1820ab21ee12d45fcfc7b169cd1c040",
            filename=name + ".zip",
            local_dir=downloads,
        )
        extract(archive, root / "V2X-Sim-2.0")


if __name__ == "__main__":
    main()
