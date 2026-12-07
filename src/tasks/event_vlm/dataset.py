"""Publish a versioned set of candidates, native media, and split-wise matches."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import av

from src.tasks.ball_refiner_3d.inference.segmentation import DEFAULT_PICKING
from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.ball_refiner_3d.post_training.labels import MATCH_TOLERANCE
from src.tasks.event_vlm.context import context_report
from src.tasks.event_vlm.inputs import DEFAULT_AFTER_S, DEFAULT_BEFORE_S, bounded_span
from src.tasks.event_vlm.matching import match_clip
from src.tasks.event_vlm.media import (
    CODEC_THREADS,
    ENCODER,
    inspect_view,
    materialize_view,
)
from src.tasks.event_vlm.schema import (
    DIAGNOSTIC_TOLERANCE,
    Asset,
    Candidate,
    GroundTruth,
    Split,
    UpstreamPeak,
    Window,
    require_training_split,
)
from src.tasks.event_vlm.sources import (
    MEIJI_FPS,
    MEIJI_SIZE,
    MatchEventClip,
    annotation_candidates,
    read_match_events,
    target_views,
    within,
)
from src.tasks.event_vlm.upstream import (
    BASE_SHA256,
    FUSION_SHA256,
    PREDICTION_SCHEMA,
    PREPARED_SHA256,
    RUN_NAME,
    TRAINING_SOURCE_SHA256,
    read_scores,
)
from src.tennis_scene.analytics.ingest.published_clip import published_clip_id
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic, write_jsonl

DATASET_SCHEMA = "event_vlm.dataset.v1"
OUTCOMES = ("tp", "misclassified", "fp", "duplicate", "timing_shift", "unscored")
IGNORE_REASONS = ("outside_coverage", "near_uncertain", "excluded_v4_contact")
CANDIDATES_JSONL = "candidates.jsonl"
WINDOWS_JSONL = "windows.jsonl"


@dataclass(frozen=True, slots=True)
class ClipWindows:
    clip: MatchEventClip
    candidates: tuple[Candidate, ...]
    windows: tuple[Window, ...]
    missed: tuple[GroundTruth, ...]
    annotation: Asset
    prediction: Asset


def _make_clip(
    clip: MatchEventClip,
    match_root: Path,
    prediction_root: Path,
    prediction: Asset,
    stage: Path,
) -> ClipWindows:
    views = tuple(
        inspect_view(match_root, camera, asset, MEIJI_FPS, MEIJI_SIZE, clip.frames)
        for camera, asset in clip.assets
    )
    oracle = annotation_candidates(
        clip.clip_id, clip.split, "oracle_gt", MEIJI_FPS, views, clip.events, clip.coverage
    )
    staged_prediction = Asset(
        path=f"upstream/{prediction.path}", sha256=prediction.sha256
    )
    prediction_path = stage / staged_prediction.path
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    copyfile(within(prediction_root, prediction.path), prediction_path)
    probability = read_scores(
        prediction_path,
        prediction.sha256,
        clip_id=published_clip_id(clip.clip_id),
        frames=clip.frames,
        fps=MEIJI_FPS[0] / MEIJI_FPS[1],
    )
    peaks, missed = match_clip(
        probability,
        clip.events,
        clip.coverage,
        clip.evidence["excluded_events"],
        fps=MEIJI_FPS[0] / MEIJI_FPS[1],
    )
    upstream = tuple(
        Candidate(
            clip_id=clip.clip_id,
            candidate_id=f"{clip.clip_id}/upstream_pred/{peak.frame}-{peak.kind}",
            split=clip.split,
            source="upstream_pred",
            original_frame=peak.frame,
            original_fps=MEIJI_FPS,
            camera_views=target_views(views, peak.frame),
            annotation_coverage=bool(clip.coverage[peak.frame]),
            upstream=UpstreamPeak(kind=peak.kind, score=peak.score, coverage=True),
            ground_truth=peak.label,
            match=peak.outcome,
            score_clip_outcome=peak.score_clip_outcome,
            ignored_reason=peak.ignored_reason,
            excluded_event_id=peak.excluded_event_id,
            nearby_gt_event_ids=peak.nearby_gt_event_ids,
            nearby_excluded_contacts=peak.nearby_excluded_contacts,
        )
        for peak in peaks
    )
    candidates = oracle + upstream
    spans = [
        bounded_span(
            c.original_frame, clip.frames, MEIJI_FPS, DEFAULT_BEFORE_S, DEFAULT_AFTER_S
        )
        for c in candidates
    ]
    by_view = (
        [
            materialize_view(
                match_root, stage, clip.clip_id, view, MEIJI_FPS, clip.frames, spans
            )
            for view in views
        ]
        if spans
        else []
    )
    windows = tuple(
        Window(
            candidate_id=c.candidate_id,
            clip_id=c.clip_id,
            split=c.split,
            original_fps=MEIJI_FPS,
            clip_frames=clip.frames,
            source_start=span[0],
            source_stop=span[1],
            target_frame=c.original_frame,
            camera_views=tuple(view[span] for view in by_view),
        )
        for c, span in zip(candidates, spans, strict=True)
    )
    for window, candidate in zip(windows, candidates, strict=True):
        window.require_candidate(candidate)
    annotation = _json_asset(stage, f"labels/{clip.clip_id}.json", clip.evidence)
    return ClipWindows(clip, candidates, windows, missed, annotation, staged_prediction)


def _json_asset(root: Path, name: str, value: object) -> Asset:
    path = root / name
    write_json_atomic(path, value)
    return Asset(path=name, sha256=sha256_file(path))


def _matching_report(
    clips: list[ClipWindows],
) -> tuple[dict[str, object], dict[Split, dict[str, Any]]]:
    split_totals: dict[Split, Counter[str]] = defaultdict(Counter)
    decisions: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    for item in clips:
        clip = item.clip
        totals = split_totals[clip.split]
        totals["clips"] += 1
        totals["annotation_coverage_frames"] += int(clip.coverage.sum())
        totals["source_frames"] += clip.frames
        totals["oracle"] += len(clip.events)
        for candidate in item.candidates:
            if candidate.match is not None:
                assert candidate.upstream is not None
                assert candidate.score_clip_outcome is not None
                totals[candidate.match] += 1
                totals[f"score_clip_{candidate.score_clip_outcome}"] += 1
                if candidate.ignored_reason is not None:
                    totals[candidate.ignored_reason] += 1
                decisions.append(
                    {
                        "clip_id": clip.clip_id,
                        "split": clip.split,
                        "candidate_id": candidate.candidate_id,
                        "frame": candidate.original_frame,
                        "upstream": candidate.upstream.model_dump(mode="json"),
                        "outcome": candidate.match,
                        "score_clip_outcome": candidate.score_clip_outcome,
                        "ignored_reason": candidate.ignored_reason,
                        "annotation_coverage": candidate.annotation_coverage,
                        "excluded_event_id": candidate.excluded_event_id,
                        "nearby_gt_event_ids": candidate.nearby_gt_event_ids,
                        "nearby_excluded_contacts": [
                            e.model_dump(mode="json")
                            for e in candidate.nearby_excluded_contacts
                        ],
                        "gt_event_id": None
                        if candidate.ground_truth is None
                        else candidate.ground_truth.event_id,
                        "gt_frame": None
                        if candidate.ground_truth is None
                        else candidate.ground_truth.original_frame,
                        "gt_kind": None
                        if candidate.ground_truth is None
                        else candidate.ground_truth.kind,
                    }
                )
        totals["fn"] += len(item.missed)
        false_negatives.extend(
            {
                "clip_id": clip.clip_id,
                "split": clip.split,
                "label": label.model_dump(mode="json"),
            }
            for label in item.missed
        )
    summary = {}
    for split, totals in sorted(split_totals.items()):
        fp = sum(
            totals[outcome]
            for outcome in ("misclassified", "fp", "duplicate", "timing_shift")
        )
        scorable = fp + totals["tp"]
        summary[split] = {
            **{
                key: totals[key]
                for key in (
                    *OUTCOMES,
                    *IGNORE_REASONS,
                    "fn",
                    "oracle",
                    "clips",
                    "annotation_coverage_frames",
                    "source_frames",
                )
            },
            "upstream_candidates": scorable + totals["unscored"],
            "scorable_predictions": scorable,
            "false_positives": fp,
            "false_positive_share_of_scorable_predictions": fp / scorable
            if scorable
            else None,
            "score_clip": {
                **{
                    kind: totals[f"score_clip_{kind}"]
                    for kind in ("tp", "fp", "outside_coverage", "near_uncertain")
                },
                "fn": totals["fn"],
            },
            "upstream_train_examples_seen_by_detector": split == "train",
        }
    return {
        "schema_version": "event_vlm.matches.v1",
        "tolerance_frames": MATCH_TOLERANCE,
        "diagnostic_tolerance_frames": DIAGNOSTIC_TOLERANCE,
        "summary": summary,
        "predictions": decisions,
        "false_negatives": false_negatives,
    }, summary


def _write_version(
    stage: Path,
    clips: list[ClipWindows],
    upstream: Asset,
    selected_ids: tuple[str, ...],
    commit: str,
    train_context: dict[str, object],
    split_asset: Asset,
) -> None:
    candidates = [c for item in clips for c in item.candidates]
    windows = [w for item in clips for w in item.windows]
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be globally unique")
    candidate_path = write_jsonl(
        stage / CANDIDATES_JSONL, (c.model_dump(mode="json") for c in candidates)
    )
    window_path = write_jsonl(
        stage / WINDOWS_JSONL, (w.model_dump(mode="json") for w in windows)
    )
    matches, split_summary = _matching_report(clips)
    index = [
        Asset(path=path.name, sha256=sha256_file(path))
        for path in (candidate_path, window_path)
    ]
    index.append(_json_asset(stage, "matches.json", matches))
    index.append(_json_asset(stage, "context.json", train_context))
    index.extend(item.annotation for item in clips)
    media = {
        view.video.path: view.video.sha256
        for window in windows
        for view in window.camera_views
    }
    manifest = _json_asset(
        stage,
        "manifest.json",
        {
            "schema_version": DATASET_SCHEMA,
            "scope": "pilot" if selected_ids else "full",
            "code_commit": commit,
            "match_evaluation_splits": split_asset.model_dump(mode="json"),
            "upstream_prediction_manifest": upstream.model_dump(mode="json"),
            "original_fps": MEIJI_FPS,
            "original_size": MEIJI_SIZE,
            "max_window": {"before_s": DEFAULT_BEFORE_S, "after_s": DEFAULT_AFTER_S},
            "encoding": {
                "codec": "libx264",
                "options": ENCODER,
                "threads": CODEC_THREADS,
                "pyav": av.__version__,
                "libav": av.library_versions,
            },
            "records": [asset.model_dump(mode="json") for asset in index],
            "counts": {
                "candidates": len(candidates),
                "media_files": len(media),
                "by_split": split_summary,
            },
            "media_bytes": sum((stage / path).stat().st_size for path in media),
            "clips": {
                item.clip.clip_id: {
                    "split": item.clip.split,
                    "source_frames": item.clip.frames,
                    "source_spans": [asdict(span) for span in item.clip.source_spans],
                    "clip": item.clip.clips_asset.model_dump(mode="json"),
                    "event_annotation": item.clip.event_asset.model_dump(mode="json"),
                    "predictions": item.prediction.model_dump(mode="json"),
                }
                for item in clips
            },
        },
    )
    predictions = [item.prediction for item in clips]
    pinned = {
        **media,
        **{
            asset.path: asset.sha256
            for asset in [*index, manifest, upstream, *predictions]
        },
    }
    (stage / "SHA256SUMS").write_text(
        "".join(f"{sha}  {path}\n" for path, sha in sorted(pinned.items())),
        encoding="utf-8",
    )


def _load_upstream_manifest(
    path: Path,
    expected_sha256: str,
    splits: dict[str, list[str]],
) -> dict[str, Asset]:
    upstream = read_pinned_json(path, expected_sha256)
    match_to_published = {
        clip_id: published_clip_id(clip_id) for ids in splits.values() for clip_id in ids
    }
    published_splits = {
        role: [match_to_published[clip_id] for clip_id in ids]
        for role, ids in splits.items()
    }
    if (
        upstream["schema"] != PREDICTION_SCHEMA
        or upstream["run"] != RUN_NAME
        or upstream["prepared_manifest_sha256"] != TRAINING_SOURCE_SHA256
        or upstream["prepared_sha256"] != PREPARED_SHA256
        or upstream["base_sha256"] != BASE_SHA256
        or upstream["fusion_sha256"] != FUSION_SHA256
        or upstream["picking"] != asdict(DEFAULT_PICKING)
        or upstream["splits"] != published_splits
        or set(upstream["clips"]) != set(match_to_published.values())
        or set(upstream["archived_test_peak_replay_max_abs_delta"])
        != set(published_splits["test"])
    ):
        raise ValueError(
            "Predictions must supply the fixed Coverage R2 Shared replay of all 69 clips"
        )
    return {
        clip_id: Asset(**upstream["clips"][old_id])
        for clip_id, old_id in match_to_published.items()
    }


def generate_dataset(
    match_root: Path,
    prediction_manifest: Path,
    prediction_sha256: str,
    output: Path,
    *,
    workers: int = 1,
    clip_ids: Iterable[str] = (),
) -> str:
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("Workers must be positive")
    match, clips = read_match_events(match_root)
    train_context = context_report([clip for clip in clips if clip.split == "train"])
    upstream = _load_upstream_manifest(
        prediction_manifest, prediction_sha256, match.splits
    )
    selected = tuple(sorted(set(clip_ids)))
    if not set(selected) <= upstream.keys():
        raise ValueError("A requested clip does not belong to the match evaluation split")
    if selected:
        clips = tuple(clip for clip in clips if clip.clip_id in selected)
    commit = source_commit()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        stage = Path(temporary)
        staged_manifest = Asset(path="upstream/manifest.json", sha256=prediction_sha256)
        (stage / "upstream").mkdir()
        copyfile(prediction_manifest, stage / staged_manifest.path)
        verify_file(stage / staged_manifest.path, staged_manifest.sha256)

        def work(clip: MatchEventClip) -> ClipWindows:
            return _make_clip(
                clip,
                match.root,
                prediction_manifest.parent,
                upstream[clip.clip_id],
                stage,
            )

        results = []
        with ThreadPoolExecutor(max_workers=min(workers, len(clips))) as pool:
            for index, result in enumerate(pool.map(work, clips), 1):
                results.append(result)
                print(
                    f"{index}/{len(clips)} {result.clip.clip_id} windows={len(result.windows)}",
                    flush=True,
                )
        _write_version(stage, results, staged_manifest, selected, commit, train_context, match.split_asset)
        stage.rename(output)
    manifest = output / "manifest.json"
    digest: str = sha256_file(manifest)
    print(f"{digest}  {manifest}", flush=True)
    return digest


def find_window(
    dataset: Path, manifest_sha256: str, candidate_id: str, *, for_training: bool = True
) -> Window:
    manifest = read_pinned_json(dataset / "manifest.json", manifest_sha256)
    if manifest["schema_version"] != DATASET_SCHEMA:
        raise ValueError("Unsupported Event VLM dataset manifest")
    record = next(
        asset for asset in manifest["records"] if asset["path"] == WINDOWS_JSONL
    )
    path = within(dataset, record["path"])
    verify_file(path, record["sha256"])
    with path.open(encoding="utf-8") as source:
        for line in source:
            window: Window = Window.model_validate_json(line)
            if window.candidate_id == candidate_id:
                if for_training:
                    require_training_split(window.split)
                return window
    raise ValueError(f"Candidate has no window in this dataset: {candidate_id}")
