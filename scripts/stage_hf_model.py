"""Derive a strict inference-only export from an immutable public release."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

EXPECTED = "unetplusplus-efficientnet-b3-isic2017"
FILES = ("model.safetensors", "README.md", "CODE_LICENSE.txt", "model_manifest.yaml")
REPO = "dongtingshuo/medical-image-segmentation"
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    manifest_path, slug, output = sys.argv[1:]
    manifest = json.loads(Path(manifest_path).read_text())
    if slug != EXPECTED or os.getenv("GITHUB_REPOSITORY") != REPO:
        raise SystemExit("Unexpected publish resource")
    if manifest.get("inference_only_verified") is not True or manifest.get("redistribution_reviewed") is not True:
        raise SystemExit("Missing review attestations")
    tag, source = manifest["tag"], manifest["source"]
    if tag != "v1.0.0" or source["asset"] != "best_model.pth":
        raise SystemExit("Unexpected source")
    if not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]) or not 0 < source["size"] <= 2_000_000_000:
        raise SystemExit("Invalid digest or size")
    out = Path(output)
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as temporary:
        original = Path(temporary) / source["asset"]
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
            "--proto", "=https", "--max-filesize", str(source["size"]), "--output", str(original),
            f"https://github.com/{REPO}/releases/download/{tag}/{source['asset']}",
        ], check=True)
        if original.stat().st_size != source["size"] or sha(original) != source["sha256"]:
            raise SystemExit("Source checkpoint integrity mismatch")
        checkpoint = torch.load(original, map_location="cpu", weights_only=True)
        state = checkpoint["model_state_dict"]
        if len(state) != manifest["model_tensor_count"] or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise SystemExit("Unexpected tensor inventory")
        safe = {name: tensor.detach().contiguous().clone() for name, tensor in state.items()}
        save_file(safe, out / "model.safetensors")
        restored = load_file(out / "model.safetensors")
        if restored.keys() != state.keys() or any(not torch.equal(restored[k], state[k]) for k in state):
            raise SystemExit("Tensor round trip failed")
    root = ROOT
    for dest, source in {
        "README.md": root / "docs/generated/hf-models" / slug / "README.md",
        "CODE_LICENSE.txt": root / "LICENSE",
        "model_manifest.yaml": root / "models/model_manifest.yaml",
    }.items():
        shutil.copyfile(source, out / dest)
    if set(p.name for p in out.iterdir()) != set(FILES):
        raise SystemExit("Unexpected staged files")
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha(out / name)}  {name}\n" for name in FILES))
    print("Verified inference-only tensor export and exact staged inventory.")


if __name__ == "__main__":
    main()
