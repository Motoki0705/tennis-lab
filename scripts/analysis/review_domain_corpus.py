"""Measure a saved corpus release and run blind source-grounded audits."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.tasks.event_vlm.domain_corpus.curation_jobs import publish_json
from src.tasks.event_vlm.domain_corpus.curation_release import BodyTokenizer
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import file_hash
from src.tasks.event_vlm.domain_corpus.review_judges import (
    LIMITS,
    RUBRIC,
    load_rubric,
    run_judges,
)
from src.tasks.event_vlm.domain_corpus.review_release import (
    checked_json,
    load_release,
    measure_release,
)
from src.tasks.event_vlm.domain_corpus.review_results import (
    collect_votes,
    compare_reviews,
    load_adjudication,
    summarize_review,
)
from src.tasks.event_vlm.domain_corpus.review_samples import prepare_samples
from src.tasks.event_vlm.domain_corpus.store import validate_id
from src.utils.io import load_json

PROJECT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tennis_domain_corpus"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--round-dir", required=True)
    parser.add_argument("--review-root", type=Path)
    parser.add_argument("--rubric-lock", type=Path)
    parser.add_argument("--rubric-lock-sha256")
    parser.add_argument("--rubric-design", type=Path)
    stages = parser.add_subparsers(dest="command", required=True)
    measure = stages.add_parser("measure")
    measure.add_argument("--hub-cache", type=Path, required=True)
    sample = stages.add_parser("sample")
    sample.add_argument("--seed", type=int, required=True)
    sample.add_argument("--fixed-from", type=Path)
    sample.add_argument("--fixed-from-sha256")
    sample.add_argument("--successors", type=Path)
    judge = stages.add_parser("judge")
    judge.add_argument("--sample-sha256", required=True)
    judge.add_argument("--stage", choices=("pilot", "remaining"), required=True)
    judge.add_argument("--parallel", type=int, default=2)
    judge.add_argument(
        "--token-limits", type=int, nargs=3, metavar=("INPUT", "UNCACHED", "OUTPUT")
    )
    collect = stages.add_parser("collect")
    collect.add_argument("--sample-sha256", required=True)
    collect.add_argument("--snapshot", required=True)
    report = stages.add_parser("report")
    report.add_argument("--sample-sha256", required=True)
    report.add_argument("--snapshot", required=True)
    report.add_argument("--ballots-sha256", required=True)
    report.add_argument("--adjudication-name", required=True)
    compare = stages.add_parser("compare")
    compare.add_argument("--kind", choices=("rubric", "revision"), required=True)
    compare.add_argument("--snapshot", required=True)
    compare.add_argument("--report-sha256", required=True)
    compare.add_argument("--baseline-report", type=Path, required=True)
    compare.add_argument("--baseline-sha256", required=True)
    args = parser.parse_args()
    if bool(args.rubric_lock) != bool(args.rubric_lock_sha256):
        parser.error("--rubric-lock and --rubric-lock-sha256 must be supplied together")
    if args.rubric_design and not args.rubric_lock:
        parser.error("--rubric-design requires a rubric lock")
    rubric = (
        load_rubric(
            PROJECT,
            args.rubric_lock,
            args.rubric_lock_sha256,
            design_path=args.rubric_design,
        )
        if args.rubric_lock
        else None
    )
    release = load_release(args.root.resolve(), args.version, load_json(args.pins))
    if release.is_v2 and args.review_root is None:
        parser.error("v2 reviews require --review-root outside the input corpus")
    if args.review_root and args.review_root.resolve().is_relative_to(
        args.root.resolve()
    ):
        parser.error("--review-root must be outside the input corpus")
    work = (args.review_root or release.private) / validate_id(args.round_dir)
    if not work.name.startswith("review-"):
        parser.error("--round-dir must start with review-")
    work.mkdir(mode=0o700, exist_ok=True)
    if work.is_symlink() or not work.is_dir() or work.stat().st_mode & 0o077:
        parser.error("review evidence requires an owner-only private directory")
    if args.command == "measure":
        output = work / "release-metrics.json"
        publish_json(
            output, measure_release(release, BodyTokenizer("M2", args.hub_cache))
        )
    elif args.command == "sample":
        if bool(args.fixed_from) != bool(args.fixed_from_sha256):
            parser.error(
                "--fixed-from and --fixed-from-sha256 must be supplied together"
            )
        if args.fixed_from:
            checked_json(args.fixed_from, args.fixed_from_sha256)
        samples, evidence = prepare_samples(
            release,
            seed=args.seed,
            fixed_from=args.fixed_from,
            successors=load_json(args.successors) if args.successors else {},
        )
        gate = release.layout["evaluation_gate"]
        evidence["evaluation_reference"] = {
            "known_evaluation_asset_count": release.clean["evaluation_exclusion"][
                "asset_hash_count"
            ],
            "known_exact_gt_strings": gate["gt_exact_strings"],
            "known_holdout_documents": gate["holdout_documents"],
            "release_texts_screened": gate["release_texts_screened"],
        }
        packets = work / "case-packets.json"
        publish_json(packets, evidence)
        anchors = work / "fixed-anchors.json"
        publish_json(anchors, [entry["baseline"] for entry in samples["fixed"]])
        output = work / "samples.json"
        publish_json(
            output,
            {
                **samples,
                "case_packets_sha256": file_hash(packets),
                "fixed_anchors_sha256": file_hash(anchors),
            },
        )
        print(f"fixed anchors SHA-256 {file_hash(anchors)}")
    elif args.command == "compare":
        snapshot = validate_id(args.snapshot)
        previous = checked_json(args.baseline_report, args.baseline_sha256)
        current = checked_json(work / f"review-{snapshot}.json", args.report_sha256)
        if current["release"]["manifest_sha256"] != release.pins:
            raise ValueError("report refers to a different release")
        if rubric is None or (
            current["audit"]["rubric"],
            current["audit"]["rubric_sha256"],
        ) != (rubric.id, rubric.pins):
            raise ValueError("comparison requires the pinned v2 rubric")
        output = work / f"comparison-{args.kind}-{snapshot}.json"
        publish_json(
            output,
            {
                "before_report_sha256": args.baseline_sha256,
                "after_report_sha256": args.report_sha256,
                **compare_reviews(previous, current, kind=args.kind),
            },
        )
    else:
        output = work / "samples.json"
        samples = checked_json(output, args.sample_sha256)
        if samples["manifest_sha256"] != release.pins:
            raise ValueError("sample was fixed against a different release")
        if args.command == "judge":
            if rubric is not None and args.token_limits is None:
                parser.error("rubric v2 judging requires --token-limits")
            run_judges(
                PROJECT,
                work,
                samples,
                stage=args.stage,
                parallel=args.parallel,
                rubric=rubric or load_rubric(PROJECT),
                limits=dict(zip(LIMITS, args.token_limits, strict=True))
                if args.token_limits
                else LIMITS,
            )
        else:
            snapshot = validate_id(args.snapshot)
            ballot_path = work / f"ballots-{snapshot}.json"
            if args.command == "collect":
                output = ballot_path
                publish_json(output, collect_votes(release, work, samples, rubric))
            else:
                ballots = checked_json(ballot_path, args.ballots_sha256)
                if ballots["samples_sha256"] != args.sample_sha256:
                    raise ValueError("ballots referred to a different sample")
                if ballots["rubric"] != (rubric.id if rubric else RUBRIC) or (
                    rubric is not None and ballots["rubric_sha256"] != rubric.pins
                ):
                    raise ValueError("ballots refer to a different rubric")
                packets = checked_json(
                    work / "case-packets.json", samples["case_packets_sha256"]
                )
                adjudication = work / validate_id(args.adjudication_name)
                decisions = load_adjudication(
                    adjudication, ballots, packets, args.ballots_sha256
                )
                measured = load_json(work / "release-metrics.json")
                if measured["manifest_sha256"] != release.pins:
                    raise ValueError("measurements refer to a different release")
                output = work / f"review-{snapshot}.json"
                publish_json(
                    output,
                    {
                        "release": measured,
                        "audit": summarize_review(
                            samples,
                            packets,
                            ballots,
                            decisions,
                            adjudication_sha256=file_hash(adjudication),
                        ),
                        "judge_cost": ballots["judge_cost"],
                    },
                )
    print(f"{output} SHA-256 {file_hash(output)}")


if __name__ == "__main__":
    main()
