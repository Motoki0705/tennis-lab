"""Replay the frozen validation rows for the #2855 heading and gap follow-up."""

import argparse
import csv
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from compare_validation import D0_FILES, config_grid, sha256
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.player_motion_refinement.geometry import load_geometry
from src.tennis_scene.player_motion_refinement.v5_replay import (
    BENCHMARK_SHA256,
    EVALUATION_SHA256,
    FACES_SHA256,
    load_replay,
    read_manifest,
)
from src.utils.io import json_value, write_json_atomic
import turn2_gaps
import turn2_headings
from summarize_validation import BOOTSTRAP_SEED, REPLICATES

AUDIT = Path("knowledge/runs/run-meiji-body-placement-diagnosis/s0-audit.json")
AUDIT_SHA = "bcc346a590acba5f7671e76300bdc334a52b4e6e406c87de328deeafc78289a5"
TURN1_SUMMARY_SHA = "a70ecdb17424c63a0ef2b61c3b889f53da1c5e7e90ad7e0b9f7d204875e61abe"
TURN1_DRAFT_SHA = "22c24005f260b1ab7d21a0e85e9b966c595db811d30255d52435827d5166eaa1"


def read(path, expected=None):
    if expected is not None and sha256(path) != expected:
        raise ValueError(f"Unexpected input checksum: {path}")
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_tables(output, clips):
    jumps, gaps = [], []
    for clip in clips:
        for row in clip["heading"]["jump_windows"]:
            for name, effect in row["recovery"].items():
                jumps.append(
                    {
                        "clip_id": row["clip_id"],
                        "player": row["player"],
                        "start": row["start"],
                        "stop": row["stop"],
                        "measurement_first": row["span_for_measurement"][0],
                        "measurement_last": row["span_for_measurement"][1],
                        "settling_frame": row["settling_frame"],
                        "ambiguous": row["window_identity_ambiguous"],
                        "condition": name,
                        **{
                            k: v
                            for k, v in effect.items()
                            if k != "endpoint_errors_deg"
                        },
                        "first_reference_error_deg": effect["endpoint_errors_deg"][0],
                        "last_reference_error_deg": effect["endpoint_errors_deg"][1],
                    }
                )
        if clip["gaps"] is None:
            continue
        for kind, key in (("filled", "rows"), ("accepted_neighbour", "neighbours")):
            for row in clip["gaps"][key]:
                for name, scores in row["scores"].items():
                    gaps.append(
                        {
                            "cohort": kind,
                            "clip_id": row["clip_id"],
                            "player": row["player"],
                            "frame": row["frame"],
                            "episode": row["episode"],
                            "side": row.get("side"),
                            "condition": name,
                            "replay_reason": row.get("replay_reason"),
                            "held_endpoint": row.get("held_endpoint"),
                            **{k: v for k, v in scores.items() if k != "points_px"},
                        }
                    )
    if jumps:
        write_csv(output / "heading-jumps.csv", jumps)
    if gaps:
        write_csv(output / "gap-frame-residuals.csv", gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "benchmark", "tracks", "faces", "d0", "trace", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--clip", action="append", help="Use a validation subset to check the data join"
    )
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(2)
    previous = args.previous
    manifest_path = previous / "evaluation-manifest.json"
    benchmark = args.benchmark.resolve()
    manifest = read_manifest(benchmark, manifest_path)
    allowed = manifest["splits"]["val"]
    requested = args.clip if args.clip is not None else allowed
    if not set(requested) <= set(allowed) or len(set(requested)) != len(requested):
        raise ValueError("This follow-up opens only the frozen validation clips")

    audited = read(AUDIT, AUDIT_SHA)
    trace_summary_file = args.trace / "summary.json"
    stage_summary = read(trace_summary_file)
    if (
        stage_summary["overrides"] != {}
        or stage_summary["code_commit"] != audited["replay_code_commit"]
        or stage_summary["pin_manifest_sha256"] != audited["input_manifest_sha256"]
    ):
        raise ValueError("Expected the published v5 S0 traces from #2823")
    prior = read(previous / "comparison-summary.json", TURN1_SUMMARY_SHA)
    d0 = read(args.d0 / "episodes.json", D0_FILES["episodes.json"])
    draft = read(previous / "validation-record-draft.json", TURN1_DRAFT_SHA)
    cli_root = previous / "baseline"
    baseline_path = cli_root / "metrics.json"
    baseline = read(baseline_path)
    grid_path = previous / "grid-v2"
    grid_metrics = read(grid_path / "metrics.json")
    commit = source_commit()
    code_sha = document_digest(source_digests(Path.cwd() / "src"))
    for report in (baseline, grid_metrics):
        if (
            report["split"] != "val"
            or report["clip_ids"] != allowed
            or report["code_commit"] != commit
            or report["code_sha256"] != code_sha
            or report["evaluation_manifest_sha256"] != EVALUATION_SHA256
            or report["benchmark_manifest_sha256"] != BENCHMARK_SHA256
            or report["faces_sha256"] != FACES_SHA256
        ):
            raise ValueError(
                "Previous validation does not match current inputs and code"
            )
    grid = config_grid()
    headings = {
        "E0": grid["E0"],
        "E1": grid["E1_2Hz_beta0.7"],
        "E2": grid["E2_0.15s_1e-06"],
    }
    e5 = grid["E5_3f_0.08s"]
    for name, field, config in (
        ("E1", "one_euro", headings["E1"]),
        ("E2", "window", headings["E2"]),
        ("E5", "gp", e5),
    ):
        if (
            json_value(getattr(config, field))
            != draft["settings"]["configurations"][name][field]
        ):
            raise ValueError(f"Validated parameter not carried over: {name} {field}")

    receipts = {row["clip_id"]: row for row in baseline["clips"]}
    args.output.mkdir(parents=True, exist_ok=False)
    clips = []
    cached_model = specification = None
    for entry in manifest["clips"]:
        ident = entry["clip_id"]
        if ident not in requested:
            continue
        if entry["split"] != "val":
            raise ValueError("Evaluation entry is outside validation")
        tick = perf_counter()
        cli_path = cli_root / receipts[ident]["metrics"]
        cli = read(cli_path)
        clip = load_replay(benchmark, entry, args.tracks, commit, code_sha)
        loaded = perf_counter()
        tag = Path(ident).name
        cached_headings = grid_path / f"{tag}.npz"
        cases = [case for case in prior["d0_jumps"]["E0"] if case["clip_id"] == ident]
        with np.load(cached_headings, allow_pickle=False) as archive:
            heading = turn2_headings.measure(clip, archive, cases, headings)
        heading_finished = perf_counter()
        cached_grid = grid_path / f"{tag}.json"
        grid_clip = read(cached_grid)
        episodes = grid_clip["configurations"]["E4"]["natural"]["gap_audit"]["episodes"]
        d0_span = {(x["player"], x["start"], x["stop"]) for x in d0[ident]["gaps"]}
        gained = cli["conditions"]["E4"]["natural"]["mesh_availability"][
            "gained_mesh_frames"
        ]
        if not all(
            (row["player"], row["start"], row["stop"]) in d0_span for row in episodes
        ):
            raise ValueError("Recovered episode differs from D0")
        if sum(row["stop"] - row["start"] for row in episodes) != gained:
            raise ValueError(
                "Recovered frame counts differ between the CLI and gap audit"
            )
        gaps = None
        if episodes:
            if cached_model is None or specification != clip.body_spec:
                cached_model = load_geometry(
                    clip.body_spec,
                    args.faces.resolve(),
                    expected_faces_sha256=FACES_SHA256,
                )
                specification = clip.body_spec
            gaps = turn2_gaps.measure(
                clip,
                entry,
                cli_path.parent,
                cli,
                episodes,
                args.trace / tag / "stages.npz",
                audited["trace_files"][ident],
                audited["replay_code_commit"],
                BENCHMARK_SHA256,
                cached_model,
                e5,
            )
        result = {
            "clip_id": ident,
            "heading": heading,
            "gaps": gaps,
            "inputs": {
                "raw": json_value(clip.inputs.provenance),
                "cli_report_sha256": sha256(cli_path),
                "grid_headings_sha256": sha256(cached_headings),
                "grid_report_sha256": sha256(cached_grid),
            },
            "duration_s": {
                "verified_input": loaded - tick,
                "heading": heading_finished - loaded,
                "gap": perf_counter() - heading_finished,
            },
        }
        write_json_atomic(args.output / f"{tag}.json", result)
        print(
            f"{ident}: {heading['common_frames']} strong heading frames; "
            f"{len(gaps['rows']) if gaps else 0} recovered frames in {perf_counter() - tick:.2f} s",
            flush=True,
        )
        clips.append(result)
        del clip
    if len(clips) != len(requested):
        raise ValueError("Incomplete validation comparison")
    export_tables(args.output, clips)
    whole_split = set(requested) == set(allowed)
    write_json_atomic(
        args.output / "summary.json",
        {
            "split": "val",
            "clip_ids": [r["clip_id"] for r in clips],
            "heading": turn2_headings.summary([r["heading"] for r in clips])
            if whole_split
            else None,
            "gaps": turn2_gaps.summary(
                [r["gaps"] for r in clips if r["gaps"] is not None]
            )
            if whole_split
            else None,
            "inference": {
                "code_commit": commit,
                "code_sha256": code_sha,
                "device": "cpu",
                "torch_threads": 2,
            },
            "settings": json_value({**headings, "E4": grid["E4"], "E5": e5}),
            "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": REPLICATES},
            "checksums": {
                "evaluation_manifest_sha256": EVALUATION_SHA256,
                "benchmark_manifest_sha256": BENCHMARK_SHA256,
                "faces_sha256": FACES_SHA256,
                "d0_episodes_sha256": D0_FILES["episodes.json"],
                "turn1_summary_sha256": TURN1_SUMMARY_SHA,
                "turn1_config_draft_sha256": TURN1_DRAFT_SHA,
                "baseline_metrics_sha256": sha256(baseline_path),
                "grid_metrics_sha256": sha256(grid_path / "metrics.json"),
                "placement_audit_sha256": AUDIT_SHA,
                "placement_scan_sha256": sha256(trace_summary_file),
                "placement_replay_head": audited["replay_code_commit"],
                "sources": {
                    name: sha256(Path(__file__).with_name(name))
                    for name in (
                        Path(__file__).name,
                        "turn2_headings.py",
                        "turn2_gaps.py",
                        "validation_metrics.py",
                        "compare_validation.py",
                        "summarize_validation.py",
                    )
                },
            },
            "clips": [
                {
                    "clip_id": r["clip_id"],
                    "duration_s": r["duration_s"],
                    "inputs": r["inputs"],
                    "stage_trace_sha256": r["gaps"]["trace_sha256"]
                    if r["gaps"]
                    else None,
                    "refinement_descriptor_sha256": r["gaps"][
                        "refinement_descriptor_sha256"
                    ]
                    if r["gaps"]
                    else {},
                }
                for r in clips
            ],
            "elapsed_s": perf_counter() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    main()
