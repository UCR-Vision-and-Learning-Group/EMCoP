import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "UCR-VLG/EMCoP"
REVISION = "cbcbc78113a8b2246f114695888699f9be44ac70"
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


def resolve_checkpoints(*, include_policy=True, include_rules=True):
    paths = {}
    for line in (CHECKPOINTS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if name == "policy.pt" and not include_policy:
            continue
        if name == "rules.json":
            if not include_rules:
                continue
            path = CHECKPOINTS / name
        else:
            path = Path(hf_hub_download(REPO_ID, name, revision=REVISION))

        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name} at {path}")
        paths[name] = path
    return paths


if __name__ == "__main__":
    for name in resolve_checkpoints():
        print(f"{name}: OK")
