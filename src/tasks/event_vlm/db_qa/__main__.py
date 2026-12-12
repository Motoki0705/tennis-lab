"""CLI for snapshotting analytics DB and generating/scoring DB-derived video QA datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

from .bundle import pack_db_qa_media_bundle
from .generator import DEFAULT_CAMERAS, generate_db_qa_records, select_gt_release
from .sampler import sample_balanced_rounds
from .schema import QA_RECORD_ADAPTER, DbQaManifest, LedgerQaRecord, QaRecord
from .scoring import score_predictions
from .sft_bridge import sha256_file_stream
from .snapshot import export_snapshot, load_snapshot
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
            "policy",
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


def _read_records(path: Path) -> list[QaRecord]:
    with path.open(encoding="utf-8") as stream:
        return [
            QA_RECORD_ADAPTER.validate_json(line) for line in stream if line.strip()
        ]


def _cmd_snapshot(args: argparse.Namespace) -> int:
    payload = export_snapshot(args.match_context, args.owner_team)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    print(
        json.dumps(
            {
                "output": str(output),
                "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
                "match_context_id": args.match_context,
            },
            indent=2,
        )
    )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from src.tennis_scene.analytics.export import json_export_sha256
    from src.tennis_scene.analytics.facts.policy import FactPolicy
    from src.tennis_scene.analytics.facts.reader import project_facts
    from src.tennis_scene.analytics.facts.readings import ReadingMode, read_view
    from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE
    from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

    tables, scope, snapshot_sha256 = load_snapshot(args.snapshot)
    if args.snapshot_sha256 is not None and args.snapshot_sha256 != snapshot_sha256:
        raise ValueError("Snapshot SHA-256 differs from --snapshot-sha256")
    policy = FactPolicy.load(args.policy.read_bytes())
    statistics_mode = policy.statistics_mode
    requested_gt_sha = args.gt_release_sha256
    if statistics_mode == REVIEWED_SEQUENCE:
        outcome_gt = OutcomeGtPolicy.from_json(policy.training_inputs.get("outcome_gt"))
        if outcome_gt is None:
            raise ValueError("The reviewed fact policy must pin an outcome GT release")
        if requested_gt_sha is not None and requested_gt_sha != outcome_gt.gt_sha256:
            raise ValueError("GT release differs from the reviewed fact policy")
        requested_gt_sha = outcome_gt.gt_sha256
    _, selected_gt_sha = select_gt_release(tables, requested_gt_sha)
    reviewed = {
        ANNOTATED_SEQUENCE: False,
        REVIEWED_SEQUENCE: True,
    }.get(statistics_mode or "")
    ledger = project_facts(
        tables, scope, reviewed=reviewed, reviewed_gt_sha256=selected_gt_sha
    )
    reading = read_view(ledger, ReadingMode.TEACHER, policy)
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
        tables,
        ledger,
        reading,
        snapshot_sha256=snapshot_sha256,
        camera_seed=args.camera_seed,
        min_cameras=args.min_cameras,
        max_cameras=args.max_cameras,
        available_cameras=cameras,
        token_budget_max=args.token_budget_max,
        gt_release_sha256=selected_gt_sha,
        media_sha256_by_camera=media_sha256_by_camera,
    )
    output_dir = args.output
    if output_dir.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="db-qa-", dir=output_dir.parent) as temp:
        manifest = _write_dataset(
            Path(temp),
            args,
            records,
            tables["ingest_runs"][0],
            selected_gt_sha,
            scope.owner_team_id,
            scope.match_context_id,
            snapshot_sha256,
            json_export_sha256(ledger.to_record()),
            json_export_sha256(reading.to_record()),
            policy.sha256,
        )
        output_dir.mkdir()
        Path(temp).rename(output_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _write_dataset(
    output_dir: Path,
    args: argparse.Namespace,
    records: list[LedgerQaRecord],
    ingest: dict[str, Any],
    gt_sha: str | None,
    owner_team_id: int,
    match_context_id: int | None,
    snapshot_sha256: str,
    ledger_sha256: str,
    teacher_sha256: str,
    policy_sha256: str,
) -> dict[str, Any]:
    assert match_context_id is not None
    by_split: dict[str, list[LedgerQaRecord]] = {"train": [], "val": []}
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
        json.dumps(
            asdict(sampling_report), ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    files_sha256["sampling_report.json"] = _sha256_file(sampling_report_path)

    qtype_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    adoption_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    for split_name, split_records in by_split.items():
        qtype_counts[split_name] = dict(
            sorted(Counter(r.question_type for r in split_records).items())
        )
        adoption_counts[split_name] = dict(
            sorted(Counter(r.adoption_basis for r in split_records).items())
        )

    cam_dist = dict(
        sorted(Counter(str(len(r.window.camera_ids)) for r in records).items())
    )
    layout_dist: dict[str, int] = {
        str(k): v for k, v in sorted(Counter(r.window.layout for r in records).items())
    }
    max_est_tokens = max((r.window.estimated_video_tokens for r in records), default=0)

    manifest = DbQaManifest(
        dataset_id=str(ingest["dataset_id"]),
        video_id=str(ingest["video_id"]),
        ingest_run_id=int(ingest["id"]),
        owner_team_id=owner_team_id,
        match_context_id=match_context_id,
        ledger_sha256=ledger_sha256,
        teacher_sha256=teacher_sha256,
        policy_sha256=policy_sha256,
        snapshot_sha256=snapshot_sha256,
        match_manifest_sha256=str(ingest["match_manifest_sha256"]),
        gt_release_sha256=gt_sha,
        camera_seed=args.camera_seed,
        min_cameras=args.min_cameras,
        max_cameras=args.max_cameras,
        total_records=len(records),
        split_counts={k: len(v) for k, v in by_split.items()},
        question_type_counts=qtype_counts,
        adoption_basis_counts=adoption_counts,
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
        json.dumps(
            manifest.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_sha = _sha256_file(manifest_path)
    out: dict[str, Any] = manifest.model_dump(mode="json")
    out["manifest_sha256"] = manifest_sha
    return out


def _cmd_pack_bundle(args: argparse.Namespace) -> int:
    raw_lines = [
        line
        for line in Path(args.records).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: list[QaRecord] = []
    for line in raw_lines:
        obj = json.loads(line)
        rec = QA_RECORD_ADAPTER.validate_python(obj.get("record", obj))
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
    from src.tasks.event_vlm.evaluation.sampled_generation import ValSampling

    from .eval_vllm import evaluate_db_qa_vllm

    summary = evaluate_db_qa_vllm(
        model=args.model,
        cache=Path(args.cache).resolve(),
        checkpoint=Path(args.checkpoint).resolve() if args.checkpoint else None,
        expected_model_files_sha256=args.expected_model_files_sha256,
        val_jsonl=Path(args.records).resolve(),
        records_sha256=args.records_sha256,
        bundle_dir=Path(args.bundle).resolve(),
        bundle_sha256=args.bundle_sha256,
        legacy_val_bundle=args.legacy_val_bundle,
        output_dir=Path(args.output).resolve(),
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_thinking=args.enable_thinking,
        sampling=ValSampling(
            n=args.n_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        ),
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
        help="Export a scoped match from DATABASE_URL in one read-only transaction.",
    )
    snap.add_argument("--match-context", type=int, required=True)
    snap.add_argument("--owner-team", type=int)
    snap.add_argument("--output", type=Path, required=True)
    snap.set_defaults(func=_cmd_snapshot)

    gen = sub.add_parser(
        "generate", help="Generate train/val from the ledger teacher reading."
    )
    gen.add_argument("--snapshot", type=Path, required=True)
    gen.add_argument("--snapshot-sha256")
    gen.add_argument("--policy", type=Path, required=True)
    gen.add_argument(
        "--output", type=Path, required=True, help="New dataset release directory."
    )
    gen.add_argument(
        "--raw-video-dir",
        type=Path,
        help="Optional raw MP4 directory for media SHA-256.",
    )
    gen.add_argument(
        "--gt-release-sha256",
        help="Select the outcome GT release when the scope has several.",
    )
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
    pack.add_argument(
        "--records",
        type=Path,
        required=True,
        help="JSONL of DbQaRecord/LedgerQaRecord (or sampled records).",
    )
    pack.add_argument(
        "--raw-video-dir",
        type=Path,
        required=True,
        help="Directory containing cam0..cam3 MP4s.",
    )
    pack.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for packed media bundle.",
    )
    pack.add_argument("--split", choices=("train", "val"), default="train")
    pack.add_argument("--jpeg-quality", type=int, default=92)
    pack.add_argument("--skip-media-sha256", action="store_true")
    pack.set_defaults(func=_cmd_pack_bundle)

    sc = sub.add_parser(
        "score", help="Score predictions JSONL against DbQaRecord JSONL."
    )
    sc.add_argument("--records", type=Path, required=True)
    sc.add_argument("--predictions", type=Path, required=True)
    sc.add_argument("--output", type=Path)
    sc.set_defaults(func=_cmd_score)

    ev = sub.add_parser(
        "eval-vllm",
        help="Run vLLM inference and score DB QA val records.",
    )
    ev.add_argument("--model", default="M2")
    ev.add_argument("--cache", type=Path, required=True)
    ev.add_argument("--checkpoint", type=Path, default=None)
    ev.add_argument(
        "--expected-model-files-sha256",
        help="Pin the file set of a merged checkpoint without base model metadata.",
    )
    ev.add_argument(
        "--records", type=Path, required=True, help="DB QA val JSONL (split=='val')."
    )
    ev.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Packed DB QA val media bundle dir.",
    )
    ev.add_argument("--bundle-sha256", required=True)
    ev.add_argument("--records-sha256", help="Pin the bytes of the DB QA val JSONL.")
    ev.add_argument(
        "--legacy-val-bundle",
        action="store_true",
        help="Read the fixed v1 val bundle with a required --records-sha256.",
    )
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--max-length", type=int, default=8192)
    ev.add_argument("--max-new-tokens", type=int, default=256)
    ev.add_argument("--max-num-batched-tokens", type=int, default=32768)
    ev.add_argument("--enable-thinking", action="store_true")
    ev.add_argument("--n-samples", type=int, default=1)
    ev.add_argument("--temperature", type=float, default=0.0)
    ev.add_argument("--top-p", type=float, default=0.8)
    ev.add_argument("--top-k", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.set_defaults(func=_cmd_eval_vllm)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    values = {
        name: (PROJECT_ROOT / value.expanduser()).resolve()
        for name, value in vars(args).items()
        if isinstance(value, Path)
    }
    output = values.get("output")
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=values.get("raw_video_dir", PROJECT_ROOT),
        artifact_root=PROJECT_ROOT,
        output_root=output.parent if output is not None else PROJECT_ROOT,
        cache_root=values.get("cache", PROJECT_ROOT),
        checkpoint_root=values.get("checkpoint", PROJECT_ROOT),
        external_asset_root=PROJECT_ROOT,
    )
    try:
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as error:
        parser.error(str(error))
    for name in values:
        setattr(args, name, paths.declared(name).path)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
