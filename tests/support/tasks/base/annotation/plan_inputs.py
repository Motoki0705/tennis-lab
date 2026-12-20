from __future__ import annotations

import hashlib
from pathlib import Path


def payload(root: Path) -> dict[str, object]:
    artifact = root.parent / "outputs/configs/policy.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"fixture input")
    ref = {
        "role": "artifact",
        "path": "configs/policy.json",
        "digest": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "size_bytes": artifact.stat().st_size,
    }
    return {
        "campaign_id": "new-clips",
        "phase": "preview",
        "annotation_root": str(root),
        "counts": {"channels": 10, "videos_per_channel": 10, "max_clips_per_video": 5},
        "selection": ref,
        "preparation": ref,
        "code_commit": "a" * 40,
        "code_diff_digest": "b" * 64,
        "agent_model": "gpt-6.1-sol",
        "agent_effort": "max",
        "resources": {
            "codex_workers": 50,
            "additional_storage_bytes": 30 * 1024**3,
            "minimum_free_bytes": 30 * 1024**3,
            "total_pss_bytes": 22 * 1024**3,
            "gpu_seconds": 12 * 3600,
            "stages": [
                {
                    "stage": "review",
                    "kind": "codex",
                    "parallel": 50,
                    "threads_per_process": 1,
                }
            ],
        },
        "tasks": [
            {
                "task": "detector",
                "model": {
                    "task": "detector",
                    "version": "adopted-v1",
                    "training_weights": ref,
                    "inference_weights": ref,
                    "configuration": ref,
                },
                "inference": ref,
                "review": None,
                "learning": None,
                "products": [
                    {
                        "product": "boxes",
                        "dataset_task": "detector",
                        "dataset_version": "v2",
                        "component": "frames",
                        "base_snapshot": ref,
                        "generation_policy": ref,
                    }
                ],
            }
        ],
    }
