"""CLI for generating, sampling, auditing, and scoring DB-derived video QA datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .generator import DEFAULT_CAMERAS, generate_db_qa_records, load_snapshot
from .sampler import sample_balanced_rounds
from .schema import RULE_VERSION, DbQaManifest, DbQaRecord
from .scoring import score_predictions
from .video_design import DEFAULT_TOKEN_BUDGET_MAX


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


def _cmd_generate(args: argparse.Namespace) -> int:
    snapshot, snapshot_sha256 = load_snapshot(Path(args.snapshot))
    records = generate_db_qa_records(
        snapshot,
        snapshot_sha256=snapshot_sha256,
        camera_seed=args.camera_seed,
        min_cameras=args.min_cameras,
        max_cameras=args.max_cameras,
        available_cameras=tuple(args.cameras.split(",")),
        token_budget_max=args.token_budget_max,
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
        test_split_excluded=True,
        files_sha256=files_sha256,
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.tasks.event_vlm.db_qa",
        description="Deterministic analytics-DB video QA generation and scoring CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate train/val QA JSONL and balanced rounds.")
    gen.add_argument("--snapshot", required=True, help="Path to deterministic DB snapshot JSON.")
    gen.add_argument("--output", required=True, help="Output directory for dataset release.")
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

    sc = sub.add_parser("score", help="Score predictions JSONL against DbQaRecord JSONL.")
    sc.add_argument("--records", required=True)
    sc.add_argument("--predictions", required=True)
    sc.add_argument("--output", default=None)
    sc.set_defaults(func=_cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
