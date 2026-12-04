"""Compatibility of the exact inference resource sampling change."""

import json
from pathlib import Path

from src.tennis_scene.pipeline.provenance import source_identity
from src.utils.checksum import dual_sha256
from src.utils.paths import PROJECT_ROOT


def test_resource_sampler_preserves_cpu_worker_cache_for_exact_sources() -> None:
    directory = Path(source_identity.__file__).parent
    changed = json.loads((directory / "inference_resource_sampling_cache_compatibility.json").read_text())["files"]
    worker_files = json.loads((directory / "cpu_worker_cache_compatibility.json").read_text())["files"]
    live = {name: dual_sha256(PROJECT_ROOT / "src" / name) for name in changed}
    other = {"other.py": "1" * 64}
    before = {name: version["after"] for name, version in worker_files.items()} | other
    assert before | {name: version["before"] for name, version in changed.items()} == before
    reviewed = before | live

    assert source_identity.compatible_source_digests(reviewed, tensorrt=True) == before
    flags = {"standard_recipe": True, "standard_people": True, "tensorrt": True}
    older = {name: version["before"] for name, version in worker_files.items() if version["before"] is not None}
    assert source_identity.compatible_source_digests(reviewed, **flags) == older | other
    for path in live:
        edited = reviewed | {path: "0" * 64}
        assert source_identity.compatible_source_digests(edited, **flags) == edited
