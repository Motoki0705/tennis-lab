"""Run and rank the preregistered full-recording ball candidates on train/val."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from candidate_tracks import BASELINE, REFINER_PIN, SINGLES, BallSetting, build_chunk
from evaluate import POINT_INFERENCE_VERSION, run_condition
from replay_inputs import (
    DATASET_ID,
    REFERENCE_PINS,
    SETTINGS_PIN,
    VIDEO_ID,
    load_reference_clips,
    load_track,
    require_pin,
)

from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.clip_studio.timeline import ExportFrameGrid
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.unsegmented.ball import load_alignment, read_ball_receipt
from src.tennis_scene.unsegmented.media import (
    chunk_frame_spans,
    media_inputs_digest,
    read_media_binding,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

IMPLEMENTATION_HEADS = (
    "d77c27dda1d9fc59a244a57e3792d6924fe8b59a",
    "96d286ef7230a5bdc1fb55fabb0d1ae6c1ffbdd8",
    "e7220a07a8fb8606105a59317710efc77c64b579",
)
DETECTOR_PIN = "dc2f1a6c52cd2afe08e92147892b6e4e6bd2899eafbf0ee56b9297b5da8343e2"
MEDIA_PIN = "6a4328cdac9619b0692575d703705b1c07086d69c0a431c05332118645f8c62c"
ALIGNMENT_PIN = "3b10d430436f7730dcac678a4741a5d1b9905ad6f9f56052f60bb16427b547c2"
FAMILIES = (
    ("score-035", "score-020", "gate-off", "score-and-gate"),
    ("pair-30", "reproj-30", "reproj-40"),
    ("linear-3", "linear-6", "refiner-coordinates", "refiner-gap-3"),
)


def _changes(setting: BallSetting) -> dict[str, Any]:
    return {
        item.name: getattr(setting, item.name)
        for item in fields(setting)
        if getattr(setting, item.name) != getattr(BASELINE, item.name)
    }


def combine(left: BallSetting, right: BallSetting) -> BallSetting:
    changes = _changes(left)
    addition = _changes(right)
    if changes.keys() & addition.keys():
        raise ValueError("A combination must change distinct baseline settings")
    return replace(BASELINE, **changes, **addition)


def rank(
    result: Mapping[str, Any], setting: BallSetting, order: int
) -> tuple[int, float, int, int, int]:
    metrics = result["train_val"]
    rules = metrics["rules"]
    rate = metrics["serve_continuity"]["landing"]["continuous_rate"]
    return (
        rules["terminal_and_winner"]["correct"],
        -1.0 if rate is None else rate,
        rules["attempts"]["matched"],
        -len(_changes(setting)),
        -order,
    )


def eligibility(
    candidate: Mapping[str, Any],
    current: Mapping[str, Any],
    annotation: Mapping[str, Any],
) -> str:
    actual, baseline, reference = (
        row["train_val"]["rules"]["terminal_and_winner"]
        for row in (candidate, current, annotation)
    )
    rate = actual["false_confirmed_rate"]
    bound = reference["false_confirmed_rate"]
    if actual["correct"] <= baseline["correct"]:
        return "no_correct_count_gain"
    if rate is None or bound is None:
        return "no_scored_decisions_for_constraint"
    if rate > bound + 0.10:
        return "false_confirmation_over_limit"
    return "eligible"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Finished full-length chunks and detections",
    )
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--refiner", type=Path, required=True)
    parser.add_argument("--s3-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    began = perf_counter()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        head not in IMPLEMENTATION_HEADS
        or POINT_INFERENCE_VERSION != "analytics.point_rule.v3"
        or subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src"], text=True
        )
    ):
        raise ValueError("Use a pinned implementation checkout and the frozen C3 rule")
    if args.workers < 1:
        raise ValueError("Use at least one CPU worker")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(Path("outputs").resolve()):
        raise ValueError("Use a new versioned directory under outputs/")

    source = args.source.resolve()
    dataset = source / "chunks"
    receipt = source / "ball.json"
    require_pin(receipt, DETECTOR_PIN)
    progress = read_ball_receipt(receipt, video_id=VIDEO_ID, inputs_sha256=MEDIA_PIN)
    checkpoint = args.refiner.resolve(strict=True)
    require_pin(checkpoint, REFINER_PIN)
    alignment = load_alignment(args.alignment, ALIGNMENT_PIN)
    if alignment.geometry is None:
        raise ValueError("The fixed alignment must include camera geometry")
    cameras = alignment.geometry.cameras

    def refs(key: str) -> dict[str, Any]:
        return {node: row["reference"] for node, row in progress["clips"][key].items()}

    if args.smoke:
        key = "video_000/chunk_0119666"
        _, (chunk,) = prepare_video_inputs(dataset, VIDEO_ID, [key])
        results = build_chunk(
            chunk.media.source,
            source / "chunk-ball" / key,
            refs(key),
            cameras,
            checkpoint,
            SINGLES,
            verify_geometry=True,
        )
        chunk.inputs.snapshot.assert_unchanged()
        print(
            f"Verified the stock detector/selector and 3D baseline for {key}. "
            f"Candidates: {[(name, int(row.observed.sum()), int(row.available.sum())) for name, row in results.items()]}",
            flush=True,
        )
        return

    dataset_id, chunks = prepare_video_inputs(dataset, VIDEO_ID)
    binding, binding_digest = read_media_binding(dataset, dataset_id, VIDEO_ID, "chunk")
    dataset_digest = dual_sha256(dataset / "dataset.json")
    if media_inputs_digest(dataset_digest, binding_digest, chunks) != MEDIA_PIN:
        raise ValueError("Detector proof and current chunk inputs differ")
    spans = chunk_frame_spans(
        [load_json(chunk.inputs.manifest_path) for chunk in chunks], binding
    )
    by_key = {chunk.media.source.clip_id: chunk for chunk in chunks}
    if (
        dataset_id != DATASET_ID
        or set(spans) != set(by_key)
        or set(by_key) != set(progress["clips"])
    ):
        raise ValueError("The fixed media, detector and chunk inventories differ")
    grid = ExportFrameGrid(binding["frame_origin_sec"], binding["recording"]["fps"])
    frame_count = max(end for _, end in spans.values())
    chunk_starts = tuple(start for start, _ in spans.values())
    if (len(spans), frame_count) != (33, 116711):
        raise ValueError("Require the complete detector recording")
    time = grid.origin_sec + np.arange(frame_count) / grid.fps

    meiji = Path("data/tennis_multiview/processed/meiji_4cam")
    c1 = meiji / "point_outcome_gt"
    clips = load_reference_clips(
        meiji / "benchmarks/multiview-v5",
        Path("knowledge/runs/run-i2937-b2-ball-first-pilot/reference.json"),
        args.s3_export,
        c1 / "terminal_cause_gt.v1.json",
        c1 / "observations_v1/serves.tsv",
        pilot=False,
    )
    settings = read_settings(
        Path("knowledge/runs/run-i2937-auto-point-rule-stream/match-settings.json")
    )
    if settings.sha256 != SETTINGS_PIN:
        raise ValueError("Use the frozen C3 match settings")
    profile = resolve_profile(
        dataset_id=DATASET_ID, sport_type=settings.match.to_dict()["rules"]["type"]
    )
    output.mkdir(parents=True)
    tracks = output / "tracks"
    tracks.mkdir()
    results = {
        "annotation_ball": run_condition(clips, None, profile, settings.match_format)
    }
    settings_by_name: dict[str, BallSetting] = {}
    track_pins: dict[str, str] = {}

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:

        def run(batch: Mapping[str, BallSetting]) -> None:
            build = partial(
                build_chunk,
                cameras=cameras,
                checkpoint=checkpoint,
                settings=batch,
            )
            pending = pool.map(
                build,
                (by_key[key].media.source for key in spans),
                (source / "chunk-ball" / key for key in spans),
                (refs(key) for key in spans),
            )
            parts = []
            for key, part in zip(spans, pending, strict=True):
                by_key[key].inputs.snapshot.assert_unchanged()
                parts.append(part)
                print(
                    f"{','.join(batch)}: {key} ({len(parts)}/{len(spans)})", flush=True
                )
            for name, setting in batch.items():
                path = tracks / f"{name}.npz"
                np.savez_compressed(
                    path,
                    times=time,
                    fps=grid.fps,
                    chunk_starts=chunk_starts,
                    positions=np.concatenate([part[name].positions for part in parts]),
                    observed=np.concatenate([part[name].observed for part in parts]),
                    valid=np.concatenate([part[name].available for part in parts]),
                )
                digest = dual_sha256(path)
                segments = load_track(path, digest)
                results[name] = run_condition(
                    clips, segments, profile, settings.match_format
                )
                settings_by_name[name] = setting
                track_pins[name] = digest
                print(
                    f"{name}: {results[name]['train_val']['rules']['terminal_and_winner']}",
                    flush=True,
                )

        def eligible(name: str) -> bool:
            return (
                eligibility(
                    results[name], results["baseline"], results["annotation_ball"]
                )
                == "eligible"
            )

        def rank_name(name: str) -> tuple[int, float, int, int, int]:
            return rank(
                results[name],
                settings_by_name[name],
                list(settings_by_name).index(name),
            )

        run(SINGLES)
        score = max(
            (name for name in ("score-035", "score-020") if eligible(name)),
            key=rank_name,
            default=None,
        )
        if score is not None and eligible("gate-off"):
            run(
                {
                    "score-and-gate": combine(
                        settings_by_name[score], SINGLES["gate-off"]
                    )
                }
            )
        finalists = sorted(
            (
                winner
                for family in FAMILIES
                if (
                    winner := max(
                        (name for name in family if name in results and eligible(name)),
                        key=rank_name,
                        default=None,
                    )
                )
                is not None
            ),
            key=rank_name,
            reverse=True,
        )
        selected = finalists[0] if finalists else None
        for next_name in finalists[1:]:
            assert selected is not None
            name = f"{selected}-plus-{next_name}"
            run(
                {name: combine(settings_by_name[selected], settings_by_name[next_name])}
            )
            if eligible(name) and rank_name(name) > rank_name(selected):
                selected = name

    scripts = Path(__file__).resolve().parent
    pins = {
        **REFERENCE_PINS,
        "media": MEDIA_PIN,
        "ball_receipt": DETECTOR_PIN,
        "alignment": ALIGNMENT_PIN,
        "refiner": REFINER_PIN,
        "evaluation_plan": dual_sha256(scripts / "evaluation-plan.md"),
        "sweep_protocol": dual_sha256(scripts / "sweep-protocol.md"),
        "candidate_tracks": dual_sha256(scripts / "candidate_tracks.py"),
        "sweep": dual_sha256(scripts / "sweep.py"),
        "evaluate": dual_sha256(scripts / "evaluate.py"),
        "replay_inputs": dual_sha256(scripts / "replay_inputs.py"),
    }
    write_json_atomic(
        output / "train-val.json",
        {
            "schema": "auto_ball_coverage_sweep.v1",
            "scope": "train_val",
            "implementation_head": head,
            "point_rule": POINT_INFERENCE_VERSION,
            "inputs_sha256": pins,
            "conditions": results,
            "candidates": {
                name: {
                    "setting": asdict(setting),
                    "track_sha256": track_pins[name],
                    "eligibility": eligibility(
                        results[name], results["baseline"], results["annotation_ball"]
                    )
                    if name != "baseline"
                    else "baseline",
                    "rank": rank_name(name),
                }
                for name, setting in settings_by_name.items()
            },
            "seconds": perf_counter() - began,
        },
    )
    write_json_atomic(
        output / "selection.json",
        {
            "schema": "auto_ball_coverage_selection.v1",
            "scope": "train_val",
            "implementation_head": head,
            "comparison_sha256": dual_sha256(output / "train-val.json"),
            "inputs_sha256": pins,
            "selected": selected,
            "setting": asdict(settings_by_name[selected])
            if selected is not None
            else None,
            "track_sha256": track_pins[selected] if selected is not None else None,
        },
    )
    print(
        f"Selected {selected!r} after train/val, {perf_counter() - began:.2f} CPU wall seconds"
    )


if __name__ == "__main__":
    main()
