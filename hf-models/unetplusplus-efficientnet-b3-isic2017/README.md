## Reviewed inference artifacts

The pinned original public checkpoint is safely loaded via weights_only. The exporter writes 706 model-state tensors into safetensors and verifies each tensor on reload. It does not publish optimizer state.

The immutable source inventory is in `release.json`. The workflow emits SHA256SUMS for the staged package and verifies all files by fresh Hub download after publishing is explicitly enabled. No original GitHub release asset is deleted.
