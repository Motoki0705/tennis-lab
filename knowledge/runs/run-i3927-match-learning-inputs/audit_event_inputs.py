"""Trace the fixed replay and measure the effect of the old ID exclusion."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.domain_corpus.curation_input import load_collection
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import (
    EvaluationIndex,
    load_meiji_evaluation,
    with_sft_evaluation,
)
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import load_json

REPLAY = "2ff8014a52db5b40cb1b0b161326dcbe9a017138b72b8bb5e31dc914f4bef083"
WINDOWS = "f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea"
TEACHERS = "499db5885181260a488b9082e2656a9c109e5fc0c99be9db85e43e03107f2c3f"
OLD_CLIP = re.compile(r"video_000(?:/|%2f|--)(clip_[0-9]{3})", re.IGNORECASE)


def _measure_rows(
    path: Path, before: EvaluationIndex, after: EvaluationIndex,
) -> dict[str, Any]:
    raw = path.read_bytes()
    lines = [line for line in raw.decode().splitlines() if line.strip()]
    rows = [OLD_CLIP.findall(line) for line in lines]
    before_hits = {index for index, line in enumerate(lines) if before.mentions_clip(line)}
    after_hits = {index for index, line in enumerate(lines) if after.mentions_clip(line)}
    changed = before_hits ^ after_hits
    return {
        "sha256": sha256(raw).hexdigest(),
        "rows": len(rows),
        "rows_with_old_ids": sum(bool(references) for references in rows),
        "clips_with_old_ids": len({clip for references in rows for clip in references}),
        "id_matches_before": len(before_hits),
        "id_matches_after": len(after_hits),
        "changed_row_count": len(changed),
        "changed_row_indices_sha256": sha256(
            json.dumps(sorted(changed)).encode()
        ).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True, type=Path)
    parser.add_argument("--event-root", required=True, type=Path)
    parser.add_argument("--replay-manifest", required=True, type=Path)
    parser.add_argument("--corpus-root", required=True, type=Path)
    args = parser.parse_args()
    plan = load_json(Path("knowledge/runs/run-i3146-tennis-domain-corpus-curation/plan.json"))
    wide = load_json(Path("knowledge/runs/run-i3275-wide-text-pilot/inputs.json"))

    windows = args.event_root / "meiji-v4-short-windows-v2"
    teachers = args.event_root / "meiji-v4-teachers-v1/pilot"
    sft = args.event_root / "event-vlm-sft-v1"
    replay = read_pinned_json(args.replay_manifest, REPLAY)
    window_manifest = read_pinned_json(windows / "manifest.json", WINDOWS)
    teacher_manifest = read_pinned_json(teachers / "manifest.json", TEACHERS)
    sft_pins = wide["known_sft_evaluation"]
    sft_manifest = read_pinned_json(sft / "manifest.json", sft_pins["manifest_sha256"])
    if (
        window_manifest["upstream_prediction_manifest"]["sha256"] != REPLAY
        or teacher_manifest["campaign"]["input_manifest_sha256"] != WINDOWS
        or sft_manifest["inputs"][windows.name] != WINDOWS
        or sft_manifest["inputs"][f"{teachers.parent.name}/{teachers.name}"] != TEACHERS
    ):
        raise ValueError("Replay, windows, teachers and SFT manifests disagree")

    if plan["meiji_teacher_files"] or wide["meiji"]["teacher_files"]:
        raise ValueError("The saved plans have a different teacher file inventory")
    before = load_meiji_evaluation(args.match)
    after = replace(before, clip_ids=frozenset(clip for clip in before.clip_ids if not OLD_CLIP.fullmatch(clip)))
    sft_index = with_sft_evaluation(
        before, sft / "manifest.json",
        manifest_sha256=sft_pins["manifest_sha256"],
        checksums_sha256=sft_pins["sha256sums_sha256"],
    )
    collection = load_collection(
        CorpusStore(plan["source_version"], root=args.corpus_root),
        plan["selection_sha256"], plan["collection_manifest_sha256"],
    )
    blocked = [
        {key for key, source in collection.sources.items() if index.blocked_source(source)}
        for index in (before, after)
    ]
    counts = {
        name: _measure_rows(path, before, after)
        for name, path in {
            "window_candidates": windows / "candidates.jsonl",
            "teacher_candidates": teachers / "cases.jsonl",
            "accepted_teachers": teachers / "teachers.jsonl",
            **{f"sft_{split}": sft / split / "examples.jsonl" for split in ("train", "val", "test")},
        }.items()
    }
    print(json.dumps({
        "replay_manifest_sha256": REPLAY,
        "replay_clips": len(replay["clips"]),
        "window_manifest_sha256": WINDOWS,
        "teacher_manifest_sha256": TEACHERS,
        "sft_manifest_sha256": sft_pins["manifest_sha256"],
        "match_evaluation_annotations": before.gt_annotations,
        "sft_evaluation_examples": sft_index.sft_evaluation_examples,
        "collection_manifest_sha256": plan["collection_manifest_sha256"],
        "collection_source_count": len(collection.sources),
        "collection_blocked_source_counts": [len(keys) for keys in blocked],
        "collection_blocked_sources_equal": blocked[0] == blocked[1],
        "external_rows": counts,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
