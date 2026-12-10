"""Freeze match-level visual hitter labels using the checked historical evaluator."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.ingest.published_clip import match_clip_key
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.player_observations.reference import match_visual_players
from src.tennis_scene.analytics.visual_labels import read_visual_labels
from src.tennis_scene.evaluation.match import (
    VisualHitterReference, read_player_identity_reference, read_visual_hitter_reference,
)
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.utils.configuration import PathResolver, RuntimePathRoots

from migrate_annotations import MEIJI, RECONSTRUCTION

HISTORICAL = "0dc500c843000f15b67aba4cc6262d3f1b6d8da6"
LABELS = Path("knowledge/runs/run-i2759-v4-hitter-rule-eval/visual_ground_truth.csv")
LABELS_SHA256 = "036e3bd6b57b852a09d87a0631b7591d5978553d3cae9ee1f5de558df5e4af1f"


def historical_references():
    path = "src/tennis_scene/analytics/player_observations/reference.py"
    source = subprocess.check_output(["git", "show", f"{HISTORICAL}:{path}"])
    module = ModuleType("archived_player_observations_reference")
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module.visual_player_references


def migrate(data: Path, *, publish: bool) -> dict:
    layout = MatchLayout.under(data, "match_001")
    benchmarks = (data / MEIJI / "benchmarks").resolve(strict=True)
    latest = FileRef(benchmarks / "multiview-v6/manifest.json", RECONSTRUCTION).read_json()
    v4_root = benchmarks / "multiview-v4"
    v4 = read_v4(v4_root, manifest_sha256=latest["base"]["v4_manifest_sha256"], verify_scene_exports=False)
    v5 = IdentityBenchmark.load(benchmarks / "multiview-v5", latest["base"]["manifest_sha256"])
    identities = read_player_identity_reference(layout)
    if set(identities.registry_ids) != set(v5.sidecars.registry["registry_ids"]):
        raise ValueError("The historical and match-local player ID namespaces differ")
    resolver = PathResolver(RuntimePathRoots(*(data,) * 7))
    scored = read_scores(v4, layout.root, resolver)
    expected = historical_references()(scored, v4_root, v5, FileRef(LABELS, LABELS_SHA256))
    visual, source_digest = read_visual_labels(LABELS, {clip.clip_id: clip.split for clip in v4.clips})
    assert source_digest == LABELS_SHA256 and len(visual) == 111 and expected.keys() <= visual.keys()
    names = {
        clip_id: match_clip_key(v4.dataset_id, clip_id, match_id=layout.match_id)
        for clip_id, _ in visual
    }
    rows = [
        {
            "clip_name": names[label.clip_id], "source_event_id": label.source_event_id,
            "frame": label.frame, "subtype": label.subtype, "player_id": expected.get(key),
            "visibility_status": label.visibility_status, "audit_note": label.audit_note,
            "missing_reason": None if key in expected else (
                "unidentifiable" if label.gt_local_player_index is None else "no_match_player_identity"
            ),
        }
        for key, label in sorted(visual.items())
    ]
    document = VisualHitterReference.model_validate({
        "schema_version": 1, "match_id": layout.match_id, "source_labels_sha256": source_digest,
        "labels": rows,
    })
    v6 = read_v4(benchmarks / "multiview-v6", manifest_sha256=RECONSTRUCTION,
                 allow_scene_v5=True, verify_scene_exports=False)
    assert match_visual_players(v6, document) == expected
    destination = layout.evaluation_visual_hitters_json
    layout.relative(destination)
    assert all(row["player_id"] is None or row["player_id"] in identities.registry_ids for row in rows)
    raw = document.canonical_bytes() + b"\n"
    with match_lock(layout, exclusive=publish):
        if publish and not destination.exists():
            with TemporaryDirectory(dir=destination.parent, prefix=".visual-hitters-") as directory:
                candidate = Path(directory) / destination.name
                candidate.write_bytes(raw)
                destination.hardlink_to(candidate)
        saved, digest = read_visual_hitter_reference(layout, identities)
        assert destination.read_bytes() == raw and saved == document
        assert match_visual_players(v6, saved) == expected
    comparisons = []
    for (key, label), installed in zip(sorted(visual.items()), saved.labels, strict=True):
        assert (installed.clip_name, installed.source_event_id, installed.frame, installed.subtype) == (
            names[label.clip_id], label.source_event_id, label.frame, label.subtype,
        )
        assert installed.player_id == expected.get(key)
        comparisons.append({
            "clip_name": installed.clip_name,
            "source_event_id": installed.source_event_id,
            "historical_player_id": expected.get(key),
            "installed_player_id": installed.player_id,
            "missing_reason": installed.missing_reason,
        })
    return {
        "source_labels_sha256": source_digest, "reference_sha256": digest,
        "historical_evaluator": HISTORICAL, "v4_manifest_sha256": v4.manifest_sha256,
        "v5_manifest_sha256": v5.manifest_sha256, "v5_links_sha256": v5.sidecars.links_sha256,
        "labels": len(rows), "matched_player_ids": len(expected), "mismatches": 0,
        "excluded_labels": dict(Counter(row["missing_reason"] for row in rows if row["missing_reason"])),
        "registry_ids_equal": True, "registry_count": len(identities.registry_ids),
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--include-rows", action="store_true")
    arguments = parser.parse_args()
    result = migrate(arguments.data_root.resolve(), publish=arguments.publish)
    if not arguments.include_rows:
        result.pop("comparisons")
    print(json.dumps(result, indent=2 if arguments.include_rows else None, sort_keys=True))
