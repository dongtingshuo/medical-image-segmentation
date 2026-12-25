"""Stage immutable, reviewed inference-only release files (no model execution)."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ALLOWED = {'unetplusplus-efficientnet-b3-isic2017': ['model.safetensors', 'README.md', 'CODE_LICENSE.txt', 'model_manifest.yaml']}
manifest_path, slug, output = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text())
expected = ALLOWED[slug]
tag = manifest["tag"]
if not isinstance(tag,str) or not re.fullmatch(r"[A-Za-z0-9._-]+",tag) or tag.startswith("-"):
    raise SystemExit("invalid release tag")
entries = manifest["files"]
if set(entries) != set(expected):
    raise SystemExit("Missing or unexpected artifacts")
if manifest.get("inference_only_verified") is not True or manifest.get("redistribution_reviewed") is not True:
    raise SystemExit("Missing inference-only and redistribution attestation")
out = Path(output)
out.mkdir(exist_ok=False)
repo = os.environ["GITHUB_REPOSITORY"]
for name in expected:
    entry=entries[name]
    asset=entry["asset"]
    if asset != name or not re.fullmatch(r"[A-Za-z0-9._-]+",asset):
        raise SystemExit("Release asset name must equal approved target name")
    if not re.fullmatch(r"[0-9a-f]{64}",entry["sha256"]):
        raise SystemExit("Invalid SHA256")
    if not isinstance(entry["size"],int) or not 0<entry["size"]<=2_000_000_000:
        raise SystemExit("Invalid asset size")
    file=out/name
    # Only the same public source repository and reviewed version, not arbitrary URLs.
    subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","2",
                    "--proto","=https","--max-filesize",str(entry["size"]),
                    "--output",str(file),
                    f"https://github.com/{repo}/releases/download/{tag}/{asset}"],check=True)
    with file.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if file.stat().st_size!=entry["size"] or digest!=entry["sha256"]:
        raise SystemExit(f"Integrity mismatch: {name}")
(out/"SHA256SUMS.txt").write_text("".join(entries[n]["sha256"]+"  "+n+"\n" for n in expected))
