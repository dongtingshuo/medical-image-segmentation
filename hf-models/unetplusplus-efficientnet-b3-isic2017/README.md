## Reviewed inference artifacts

Create `release.json` with the exact GitHub release tag and per-artifact SHA256, size, and asset filename. Only an inference package reviewed for redistribution may be referenced. Do not reference the old full training/optimizer checkpoint. Expected Hub files: model.safetensors, README.md, CODE_LICENSE.txt, model_manifest.yaml. The workflow refuses missing or unexpected artifacts.
