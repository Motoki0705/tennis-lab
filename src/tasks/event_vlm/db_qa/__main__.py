"""CLI for snapshotting analytics DB and generating/scoring DB-derived video QA datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

from .bundle import pack_db_qa_media_bundle
from .generator import (
    DEFAULT_CAMERAS,
    REQUIRED_SNAPSHOT_TABLES,
    generate_db_qa_records,
    load_snapshot,
)
from .sampler import sample_balanced_rounds
from .schema import RULE_VERSION, DbQaManifest, DbQaRecord
from .scoring import score_predictions
from .sft_bridge import sha256_file_stream
from .video_design import DEFAULT_TOKEN_BUDGET_MAX

# The configuration catalog reads these declarations directly from source.
PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.db_qa",
    fields=(
        BoundaryPathField(
            "snapshot",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "raw_video_dir",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "records",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "predictions",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "bundle",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "cache",
            PathRole.CACHE,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.ANY,
            required=False,
            allow_role_root=True,
        ),
    ),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    path.write_text(content, encoding="utf-8")
    return _sha256_file(path)


def _read_records(path: Path) -> list[DbQaRecord]:
    return [
        DbQaRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _snapshot_sql(ingest_run_id: int) -> str:
    """Build a single read-only transaction SQL exporting all required tables."""
    # All tables are exported in deterministic primary-key order from one snapshot.
    entries = [
        f"'{table}', COALESCE((SELECT jsonb_agg(to_jsonb(t) ORDER BY t.id) FROM {table} t), '[]'::jsonb)"
        for table in (*REQUIRED_SNAPSHOT_TABLES, "event_streams", "flight_arcs", "serve_attempts", "team_pair_assignments")
    ]
    return (
        "BEGIN TRANSACTION READ ONLY;\n"
        f"SELECT jsonb_build_object('schema_version', 'event_vlm.analytics_db_snapshot.v1', "
        f"'ingest_run_id', {ingest_run_id}, "
        + ", ".join(entries)
        + ")::text;\n"
        "COMMIT;\n"
    )


def _cmd_snapshot(args: argparse.Namespace) -> int:
    sql = _snapshot_sql(args.ingest_run_id)
    if args.docker_container:
        cmd = [
            "docker",
            "exec",
            args.docker_container,
            "psql",
            "-U",
            args.db_user,
            "-d",
            args.db_name,
            "-At",
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            sql,
        ]
    elif args.database_url:
        cmd = ["psql", args.database_url, "-At", "-v", "ON_ERROR_STOP=1", "-c", sql]
    else:
        raise ValueError("Provide either --docker-container or --database-url")

    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    json_lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if len(json_lines) != 1:
        raise RuntimeError(
            f"Expected 1 JSON snapshot line from psql, got {len(json_lines)}"
        )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json_lines[0] + "\n", encoding="utf-8")
    digest = _sha256_file(out_path)
    print(
        json.dumps(
            {
                "output": str(out_path),
                "snapshot_sha256": digest,
                "ingest_run_id": args.ingest_run_id,
            },
            indent=2,
        )
    )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    snapshot, snapshot_sha256 = load_snapshot(Path(args.snapshot))
    cameras = tuple(args.cameras.split(","))
    media_sha256_by_camera: dict[str, str] | None = None
    if args.raw_video_dir:
        raw_dir = Path(args.raw_video_dir)
        media_sha256_by_camera = {}
        for cam in cameras:
            mp4 = raw_dir / f"{cam}.mp4"
            if not mp4.is_file():
                raise FileNotFoundError(f"Missing raw camera video for hashing: {mp4}")
            media_sha256_by_camera[cam] = sha256_file_stream(mp4)

    records, selected_gt_sha = generate_db_qa_records(
        snapshot,
        snapshot_sha256=snapshot_sha256,
        camera_seed=args.camera_seed,
        min_cameras=args.min_cameras,
        max_cameras=args.max_cameras,
        available_cameras=cameras,
        token_budget_max=args.token_budget_max,
        gt_release_sha256=args.gt_release_sha256,
        media_sha256_by_camera=media_sha256_by_camera,
    )
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_split: dict[str, list[DbQaRecord]] = {"train": [], "val": []}
    for rec in records:
        by_split[rec.split].append(rec)

    files_sha256: dict[str, str] = {}
    for split_name, split_records in by_split.items():
        rel = f"{split_name}.jsonl"
        files_sha256[rel] = _write_jsonl(
            output_dir / rel, [r.model_dump(mode="json") for r in split_records]
        )

    sampled, sampling_report = sample_balanced_rounds(
        by_split["train"],
        seed=args.sample_seed,
        rounds=args.sample_rounds,
        max_per_bucket=args.max_per_bucket,
        max_per_question_type=args.max_per_question_type,
        for_training=True,
    )
    sampled_rows = [
        {
            "round_index": item.round_index,
            "source_bucket_support": item.source_bucket_support,
            "repeat_index": item.repeat_index,
            "record": item.record.model_dump(mode="json"),
        }
        for item in sampled
    ]
    files_sha256["train_balanced.jsonl"] = _write_jsonl(
        output_dir / "train_balanced.jsonl", sampled_rows
    )
    sampling_report_path = output_dir / "sampling_report.json"
    sampling_report_path.write_text(
        json.dumps(asdict(sampling_report), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    files_sha256["sampling_report.json"] = _sha256_file(sampling_report_path)

    qtype_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    tier_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    for split_name, split_records in by_split.items():
        qtype_counts[split_name] = dict(
            sorted(Counter(r.question_type for r in split_records).items())
        )
        tier_counts[split_name] = dict(
            sorted(Counter(r.provenance_tier for r in split_records).items())
        )

    cam_dist = dict(
        sorted(Counter(str(len(r.window.camera_ids)) for r in records).items())
    )
    layout_dist: dict[str, int] = {
        str(k): v for k, v in sorted(Counter(r.window.layout for r in records).items())
    }
    max_est_tokens = max((r.window.estimated_video_tokens for r in records), default=0)

    ingest = snapshot["ingest_runs"][0]
    manifest = DbQaManifest(
        rule_version=RULE_VERSION,
        dataset_id=str(ingest["dataset_id"]),
        video_id=str(ingest["video_id"]),
        ingest_run_id=int(ingest["id"]),
        snapshot_sha256=snapshot_sha256,
        v4_manifest_sha256=str(ingest["v4_manifest_sha256"]),
        gt_release_sha256=selected_gt_sha,
        camera_seed=args.camera_seed,
        min_cameras=args.min_cameras,
        max_cameras=args.max_cameras,
        total_records=len(records),
        split_counts={k: len(v) for k, v in by_split.items()},
        question_type_counts=qtype_counts,
        provenance_tier_counts=tier_counts,
        camera_count_distribution=cam_dist,
        layout_distribution=layout_dist,
        token_budget_max=args.token_budget_max,
        max_estimated_video_tokens=max_est_tokens,
        split_isolation_verified=True,
        physical_frame_isolation_verified=True,
        test_split_excluded=True,
        files_sha256=files_sha256,
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_sha = _sha256_file(manifest_path)
    out = manifest.model_dump(mode="json")
    out["manifest_sha256"] = manifest_sha
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_pack_bundle(args: argparse.Namespace) -> int:
    raw_lines = [
        line
        for line in Path(args.records).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: list[DbQaRecord] = []
    for line in raw_lines:
        obj = json.loads(line)
        rec = DbQaRecord.model_validate(obj.get("record", obj))
        records.append(rec)
    manifest = pack_db_qa_media_bundle(
        records,
        Path(args.raw_video_dir),
        Path(args.output),
        allowed_splits=(args.split,),
        jpeg_quality=args.jpeg_quality,
        verify_media_sha256=not args.skip_media_sha256,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "entries"}, indent=2))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    records = _read_records(Path(args.records))
    preds: dict[str, str] = {}
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        preds[str(row["question_id"])] = str(row["prediction"])
    report = score_predictions(records, preds)
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_vllm(args: argparse.Namespace) -> int:
    from .eval_vllm import evaluate_db_qa_vllm

    summary = evaluate_db_qa_vllm(
        model=args.model,
        cache=Path(args.cache).resolve(),
        checkpoint=Path(args.checkpoint).resolve() if args.checkpoint else None,
        val_jsonl=Path(args.records).resolve(),
        bundle_dir=Path(args.bundle).resolve(),
        bundle_sha256=args.bundle_sha256,
        output_dir=Path(args.output).resolve(),
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_thinking=args.enable_thinking,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.tasks.event_vlm.db_qa",
        description="Deterministic analytics-DB video QA snapshot, generation, and scoring CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    snap = sub.add_parser(
        "snapshot",
        help="Export all required analytics tables (incl. player_position_samples) in one read-only transaction.",
    )
    snap.add_argument("--ingest-run-id", type=int, default=1)
    snap.add_argument("--docker-container", default=None)
    snap.add_argument("--db-user", default="tennis_web_builder")
    snap.add_argument("--db-name", default="tennis_web_dev")
    snap.add_argument("--database-url", default=None)
    snap.add_argument("--output", required=True)
    snap.set_defaults(func=_cmd_snapshot)

    gen = sub.add_parser("generate", help="Generate train/val QA JSONL and balanced rounds.")
    gen.add_argument("--snapshot", required=True, help="Path to deterministic DB snapshot JSON.")
    gen.add_argument("--output", required=True, help="Output directory for dataset release.")
    gen.add_argument("--raw-video-dir", default=None, help="Optional raw MP4 dir to pin media_sha256.")
    gen.add_argument("--gt-release-sha256", default=None, help="Pin point_outcome_gt_releases.gt_sha256.")
    gen.add_argument("--camera-seed", type=int, default=3668)
    gen.add_argument("--min-cameras", type=int, default=2)
    gen.add_argument("--max-cameras", type=int, default=4)
    gen.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS))
    gen.add_argument("--token-budget-max", type=int, default=DEFAULT_TOKEN_BUDGET_MAX)
    gen.add_argument("--sample-seed", type=int, default=3668)
    gen.add_argument("--sample-rounds", type=int, default=1)
    gen.add_argument("--max-per-bucket", type=int, default=20)
    gen.add_argument("--max-per-question-type", type=int, default=80)
    gen.set_defaults(func=_cmd_generate)

    pack = sub.add_parser(
        "pack-bundle",
        help="Pack synchronized, layout-composed DB QA video payloads for GPU training/eval.",
    )
    pack.add_argument("--records", required=True, help="JSONL of DbQaRecord (or sampled records).")
    pack.add_argument("--raw-video-dir", required=True, help="Directory containing cam0..cam3 MP4s.")
    pack.add_argument("--output", required=True, help="Output directory for packed media bundle.")
    pack.add_argument("--split", choices=("train", "val"), default="train")
    pack.add_argument("--jpeg-quality", type=int, default=92)
    pack.add_argument("--skip-media-sha256", action="store_true")
    pack.set_defaults(func=_cmd_pack_bundle)

    sc = sub.add_parser("score", help="Score predictions JSONL against DbQaRecord JSONL.")
    sc.add_argument("--records", required=True)
    sc.add_argument("--predictions", required=True)
    sc.add_argument("--output", default=None)
    sc.set_defaults(func=_cmd_score)

    ev = sub.add_parser(
        "eval-vllm", help="Run deterministic vLLM inference and score DB QA val records."
    )
    ev.add_argument("--model", default="M2")
    ev.add_argument("--cache", required=True)
    ev.add_argument("--checkpoint", default=None)
    ev.add_argument("--records", required=True, help="DB QA val JSONL (split=='val').")
    ev.add_argument("--bundle", required=True, help="Packed DB QA val media bundle dir.")
    ev.add_argument("--bundle-sha256", required=True)
    ev.add_argument("--output", required=True)
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--max-length", type=int, default=8192)
    ev.add_argument("--max-new-tokens", type=int, default=256)
    ev.add_argument("--max-num-batched-tokens", type=int, default=32768)
    ev.add_argument("--enable-thinking", action="store_true")
    ev.set_defaults(func=_cmd_eval_vllm)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    raw_values = {
        key: Path(val).resolve()
        for key in (
            "snapshot",
            "raw_video_dir",
            "records",
            "predictions",
            "bundle",
            "cache",
            "checkpoint",
            "output",
        )
        if (val := getattr(args, key, None)) is not None
    }
    output_path = raw_values.get("output")
    artifact_sample = next(
        (
            raw_values[k]
            for k in ("snapshot", "records", "predictions", "bundle")
            if k in raw_values
        ),
        None,
    )
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=raw_values.get("raw_video_dir", PROJECT_ROOT),
        checkpoint_root=raw_values.get("checkpoint", PROJECT_ROOT),
        artifact_root=artifact_sample.parent if artifact_sample is not None else PROJECT_ROOT,
        output_root=output_path.parent if output_path is not None else PROJECT_ROOT,
        cache_root=raw_values.get("cache", PROJECT_ROOT),
        external_asset_root=PROJECT_ROOT,
    )
    PATH_BOUNDARY.validate(
        raw_values, resolver=PathResolver(roots), independent_artifact_inputs=True
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
