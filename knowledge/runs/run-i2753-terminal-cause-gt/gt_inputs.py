"""Load the pinned score ledger and the sparse human V4 annotations."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import (
    MEIJI_V4_MANIFEST_SHA256,
    MEIJI_V4_SHA256SUMS_SHA256,
    V4Clip,
    V4Release,
    _BenchmarkFiles,
    _decoded_events,
    _event_counts,
    _event_rows,
    _splits,
    _validate_coverage,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.utils.configuration import PathResolver, RuntimePathRoots

ROOT = Path(__file__).resolve().parents[3]
PROJECTS_SHA256 = "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"
MEIJI = Path("tennis_multiview/processed/meiji_4cam")
RELEASE = MEIJI / "benchmarks/multiview-v4"
CAMERAS = ("cam0", "cam1", "cam2", "cam3")
EVENT_COLUMNS = (
    "ball_event_frame",
    "ball_event_kind",
    "ball_event_subtype",
    "ball_event_status",
    "ball_event_frame_uncertainty",
    "ball_event_side",
    "ball_event_coverage",
)


def read_inputs(data_root: Path) -> ScoredVideo:
    data_root = data_root.resolve()
    v4_root = data_root / RELEASE
    sums = (v4_root / "SHA256SUMS").read_bytes()
    if sha256(sums).hexdigest() != MEIJI_V4_SHA256SUMS_SHA256:
        raise ValueError("V4 SHA256SUMS differs from the pinned release")
    files = _BenchmarkFiles(v4_root, sums)
    manifest_path = Path("manifest.json")
    files.expected(manifest_path, MEIJI_V4_MANIFEST_SHA256)
    manifest = files.json(manifest_path)
    assignments = _splits(manifest, {row["clip_id"] for row in manifest["clips"]})
    clips = []
    for row in manifest["clips"]:
        clip_path = files.reference(row["clip_json"])
        raw = files.json(clip_path)
        clip = ClipManifest.from_dict(raw, clip_dir=v4_root / clip_path.parent)
        if (clip.clip_id, clip.num_frames, clip.fps, tuple(clip.camera_ids)) != (
            row["clip_id"],
            row["frames"],
            row["fps"],
            CAMERAS,
        ):
            raise ValueError(f"{clip.clip_id}: manifest and clip metadata differ")

        component_path = files.reference(
            row["ball_events"]["component"], directory=clip_path.parent / "scene"
        )
        component = files.json(component_path)
        payload = component["payload"]
        # Resolve named event arrays only. No scene export or tracking arrays are opened.
        arrays = {}
        for name in EVENT_COLUMNS:
            member = payload[name]["array"]
            path = files.reference(
                {"path": member, "sha256": component["arrays"][member]["sha256"]},
                directory=component_path.parent,
            )
            arrays[name] = np.load(BytesIO(files.read(path)), allow_pickle=False)
        evidence = payload["event_evidence"]
        events = _event_rows(
            evidence,
            _decoded_events(arrays, payload["metadata"]["ball_events"]),
            clip.num_frames,
        )
        coverage = arrays["ball_event_coverage"]
        _validate_coverage(coverage, evidence["unlabelable"])
        v4 = V4Clip(
            clip,
            assignments[clip.clip_id],
            raw["global_start_sec"],
            raw["global_end_sec"],
            events,
            coverage,
            {},
        )
        if any(
            row["ball_events"][key] != value
            for key, value in _event_counts((v4,)).items()
        ):
            raise ValueError(f"{clip.clip_id}: event counts disagree with the manifest")
        clips.append(v4)
    if (
        len(clips) != 69
        or len(assignments) != 69
        or manifest["ball_events"] != _event_counts(tuple(clips))
    ):
        raise ValueError("Expected the frozen 69-clip V4 inventory")

    release = V4Release(
        "meiji_4cam/multiview-v4",
        "meiji_4cam",
        "video_000",
        MEIJI_V4_MANIFEST_SHA256,
        MEIJI_V4_SHA256SUMS_SHA256,
        len(files.verified),
        len(files.digests),
        tuple(clips),
    )
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=ROOT,
            data_root=data_root,
            checkpoint_root=ROOT,
            artifact_root=ROOT,
            output_root=ROOT,
            cache_root=ROOT,
            external_asset_root=ROOT,
        )
    )
    return read_scores(
        release,
        data_root / MEIJI / "projects.json",
        resolver,
        projects_sha256=PROJECTS_SHA256,
    )
