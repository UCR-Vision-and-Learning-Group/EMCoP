import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO_ID = "UCR-VLG/EMCoP"
REVISION = "ea63b6d20d095cba71786e0bb7ad7367590db463"
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


def resolve_checkpoints(*, include_policy=True, include_rules=True):
    checksums = {}
    for line in (CHECKPOINTS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        checksums[name] = digest

    def verified(name):
        expected = checksums[name]
        if name == "rules.json":
            path = CHECKPOINTS / name
        else:
            path = Path(hf_hub_download(REPO_ID, name, revision=REVISION))

        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name} at {path}")
        return path

    config = json.loads(verified("config.json").read_text())
    paths = {
        component: verified(filename)
        for component, filename in config["weights"].items()
        if component != "policy" or include_policy
    }
    if include_rules:
        paths["rules"] = verified("rules.json")
    return paths, config


def load_state(path, component):
    prefix = component + "."
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {
            key.removeprefix(prefix): f.get_tensor(key)
            for key in f.keys()
            if key.startswith(prefix)
        }


if __name__ == "__main__":
    paths, _ = resolve_checkpoints()
    print("config.json: OK")
    for path in paths.values():
        print(f"{path.name}: OK")
