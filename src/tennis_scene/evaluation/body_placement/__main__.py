"""Replay and score the pinned Meiji four-camera body-placement benchmark."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement.replay import geometry_asset_paths
from src.tennis_scene.evaluation.body_placement.scoring import (
    BOOTSTRAP_SEED,
    DECISION_RULE,
    REPLICATES,
    ClipPrediction,
    ClipScores,
    HeadingReference,
    decision,
    pooled_heading,
    score_clip,
    summarize,
)
from src.tennis_scene.evaluation.body_placement.v6 import (
    PINNED_MANIFESTS,
    BenchmarkClip,
    make_reference,
    open_released_clip,
    read_benchmark,
    replay_clip,
)
from src.tennis_scene.meiji_v6.inputs import FileChecks, regular_file, sha256_file
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

MODULE = "src.tennis_scene.evaluation.body_placement"
SCHEMA = "meiji_v6_body_placement_evaluation_v1"
RECEIPT = "receipt.json"
EVALUATION_MANIFEST = (
    PROJECT_ROOT / "knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json"
)
VALIDATION_REFERENCE = Path(__file__).with_name("validation_reference_sha256.json")
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.body_placement_evaluation",
    fields=(
        BoundaryPathField(
            "benchmark",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "evaluation_manifest",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "preregistration",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "body_models",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "placement_overrides",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "reference",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "baseline",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "candidate",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.ANY),
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("reference", "replay", "score"):
        op = commands.add_parser(command, allow_abbrev=False)
        op.add_argument("--benchmark", type=Path, required=True)
        op.add_argument("--evaluation-manifest", type=Path, default=EVALUATION_MANIFEST)
        op.add_argument("--split", choices=("val", "test"), default="val")
        op.add_argument("--preregistration", type=Path)
        op.add_argument("--output", type=Path, required=True)
        if command == "replay":
            op.add_argument("--body-models", type=Path, required=True)
            op.add_argument(
                "--placement-overrides",
                type=Path,
                help="JSON object of explicit solver overrides",
            )
        if command == "score":
            op.add_argument("--reference", type=Path, required=True)
            op.add_argument("--baseline", type=Path, required=True)
            op.add_argument("--candidate", type=Path, required=True)
    return parser


@dataclass(frozen=True)
class Preregistration:
    experiment_id: str
    commit: str
    sha256: str


def _preregistration(
    args: argparse.Namespace, argv: list[str], parser: argparse.ArgumentParser
) -> Preregistration | None:
    path = args.preregistration
    if path is None:
        return None
    content = path.read_bytes()
    item = json.loads(content)
    if not isinstance(item, dict):
        raise ValueError("Expected a test preregistration JSON object")
    experiment, commit, rule, command = (
        item.get(key)
        for key in ("experiment_id", "commit", "decision_rule", "evaluation_command")
    )
    if (
        not isinstance(experiment, str)
        or not experiment.strip()
        or not isinstance(commit, str)
        or len(commit) != 40
        or any(c not in "0123456789abcdef" for c in commit)
        or rule != DECISION_RULE
        or not isinstance(command, list)
        or command[:3] != ["-m", MODULE, "score"]
        or not all(isinstance(token, str) for token in command)
    ):
        raise ValueError(
            "Test preregistration requires an experiment ID, full commit, fixed decision rule and score command"
        )
    recorded = parser.parse_args(command[2:])
    if (
        recorded.split != "test"
        or recorded.preregistration is None
        or recorded.preregistration.resolve() != path.resolve()
        or recorded.benchmark.resolve() != args.benchmark.resolve()
        or recorded.evaluation_manifest.resolve() != args.evaluation_manifest.resolve()
    ):
        raise ValueError(
            "The preregistered command must use this test split, input manifests and preregistration file"
        )
    if args.command == "score" and command != ["-m", MODULE, *argv]:
        raise ValueError("The test score command differs from the preregistration")
    if (
        args.command == "reference"
        and args.output.resolve() != recorded.reference.resolve()
    ):
        raise ValueError("The test reference output differs from the preregistration")
    if args.command == "replay":
        output = args.output.resolve()
        candidate = recorded.candidate.resolve()
        if output not in (recorded.baseline.resolve(), candidate):
            raise ValueError("The test replay output differs from the preregistration")
        if output == candidate and source_commit() != commit:
            raise ValueError("Candidate checkout differs from the test preregistration")
    return Preregistration(experiment, commit, sha256(content).hexdigest())


def array_hash(array: NDArray[Any], dtype: str) -> dict[str, Any]:
    """Hash a headerless C-order array using the #2743 canonical NaN representation."""
    canonical = np.array(array, dtype=dtype, order="C", copy=True)
    if dtype == "<f8":
        canonical.view("<u8")[np.isnan(canonical)] = 0x7FF8000000000000
    return {
        "shape": list(canonical.shape),
        "dtype": canonical.dtype.str,
        "sha256": sha256(canonical.tobytes()).hexdigest(),
    }


def reference_hashes(reference: HeadingReference) -> dict[str, Any]:
    return {
        "reference_heading_rad": array_hash(reference.reference_heading_rad, "<f8"),
        "heading_score_mask": array_hash(reference.heading_score_mask, "|b1"),
    }


def _validation_pins(clips: list[BenchmarkClip]) -> dict[str, dict[str, Any]]:
    document = json.loads(VALIDATION_REFERENCE.read_bytes())
    pins: dict[str, dict[str, Any]] = document["clips"]
    if (
        document["split"] != "val"
        or any(document[key] != digest for key, digest in PINNED_MANIFESTS.items())
        or pins.keys() != {clip.clip_id for clip in clips}
    ):
        raise ValueError("Fixed validation reference disagrees with the pinned inputs")
    return pins


def _reference_evidence(
    reference: HeadingReference, clip_id: str, expected: dict[str, Any] | None
) -> dict[str, Any]:
    evidence = reference_hashes(reference)
    if (
        expected is not None
        and {
            **evidence,
            "continuous_pairs": array_hash(reference.continuous_pairs, "|b1"),
        }
        != expected
    ):
        raise ValueError(
            f"Validation reference differs from the fixed arrays: {clip_id}"
        )
    return evidence


def _scope(split: str, registration: Preregistration | None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "split": split,
        **PINNED_MANIFESTS,
        "preregistration": asdict(registration) if registration is not None else None,
    }


def _output(args: argparse.Namespace) -> Path:
    output = Path(args.output).resolve()
    if output.is_relative_to(args.benchmark.resolve()):
        raise ValueError("Evaluation output must be outside the release directory")
    return output


def _source_dirty() -> bool:
    return bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
    )


def _write_bundle(
    args: argparse.Namespace,
    clips: list[BenchmarkClip],
    scope: dict[str, Any],
    dirty: bool,
) -> None:
    output = _output(args)
    commit = source_commit()
    replay = args.command == "replay"
    pins = _validation_pins(clips) if args.split == "val" and not replay else {}
    overrides: dict[str, object] = {}
    assets: dict[str, Path] = {}
    if replay:
        torch.set_num_threads(2)
        assets = geometry_asset_paths(args.body_models)
        if args.placement_overrides is not None:
            overrides = json.loads(args.placement_overrides.read_bytes())
            if not isinstance(overrides, dict):
                raise ValueError("Placement overrides must be a JSON object")
    output.mkdir(parents=True, exist_ok=False)
    checks = FileChecks()
    rows = []
    for row in clips:
        print(f"{args.command} {row.clip_id}", flush=True)
        clip = open_released_clip(args.benchmark, row, checks)
        file = output / f"{Path(row.clip_id).name}.npz"
        evidence: dict[str, Any] = {"clip_id": row.clip_id, "file": file.name}
        if replay:
            prediction, counts, distances = replay_clip(
                args.benchmark, clip, checks, assets, overrides
            )
            np.savez_compressed(file, **vars(prediction), root_distance_m=distances)
            evidence["published_mask_and_reason_differences"] = counts
        else:
            reference = make_reference(args.benchmark, clip, checks)
            evidence.update(
                _reference_evidence(reference, row.clip_id, pins.get(row.clip_id))
            )
            np.savez_compressed(file, **vars(reference))
        rows.append({**evidence, "sha256": sha256_file(file)})
    write_json_atomic(
        output / RECEIPT,
        {
            **scope,
            "kind": args.command,
            "commit": commit,
            "source_dirty": dirty,
            "placement_overrides": overrides,
            "clips": rows,
        },
    )


@dataclass(frozen=True)
class Bundle:
    root: Path
    receipt_sha256: str
    receipt: dict[str, Any]

    @classmethod
    def read(
        cls, root: Path, kind: str, clips: list[BenchmarkClip], scope: dict[str, Any]
    ) -> Bundle:
        root = root.resolve()
        content = (root / RECEIPT).read_bytes()
        receipt = json.loads(content)
        if (
            receipt["kind"] != kind
            or any(receipt[key] != value for key, value in scope.items())
            or [row["clip_id"] for row in receipt["clips"]]
            != [clip.clip_id for clip in clips]
            or (scope["split"] == "test" and receipt["source_dirty"])
        ):
            raise ValueError(f"Bundle does not match the pinned {kind} inputs: {root}")
        return cls(root, sha256(content).hexdigest(), receipt)

    def arrays(self, index: int) -> dict[str, NDArray[Any]]:
        row = self.receipt["clips"][index]
        path = regular_file(self.root, row["file"])
        with (
            FileChecks().open(path, row["sha256"]) as stream,
            np.load(stream, allow_pickle=False) as archive,
        ):
            return dict(archive)

    def identity(self) -> dict[str, Any]:
        return {
            "commit": self.receipt["commit"],
            "source_dirty": self.receipt["source_dirty"],
            "placement_overrides": self.receipt["placement_overrides"],
            "receipt_sha256": self.receipt_sha256,
            "directory": str(self.root),
        }


def _published_difference(
    counts: dict[str, int], distance: NDArray[np.float64]
) -> dict[str, Any]:
    return {
        **counts,
        "common_valid_positions": int(distance.size),
        "position_exact_rows": int((distance == 0).sum()),
        "position_max_m": float(distance.max()) if distance.size else None,
        "position_p95_m": float(np.percentile(distance, 95)) if distance.size else None,
    }


def _score(
    args: argparse.Namespace,
    clips: list[BenchmarkClip],
    scope: dict[str, Any],
    dirty: bool,
) -> None:
    output = _output(args)
    if output.exists():
        raise FileExistsError(output)
    reference = Bundle.read(args.reference, "reference", clips, scope)
    baseline = Bundle.read(args.baseline, "replay", clips, scope)
    candidate = Bundle.read(args.candidate, "replay", clips, scope)
    registration = scope["preregistration"]
    if (
        registration is not None
        and registration["commit"] != candidate.receipt["commit"]
    ):
        raise ValueError(
            "Candidate replay commit differs from the test preregistration"
        )

    scores: list[ClipScores] = []
    distances = []
    combined_counts: dict[str, int] = {}
    details = []
    pins = _validation_pins(clips) if args.split == "val" else {}
    for i, clip in enumerate(clips):
        print(f"score {clip.clip_id}", flush=True)
        ref = HeadingReference(**reference.arrays(i))
        evidence = _reference_evidence(ref, clip.clip_id, pins.get(clip.clip_id))
        if any(
            reference.receipt["clips"][i][key] != value
            for key, value in evidence.items()
        ):
            raise ValueError(f"Canonical reference checksums differ: {clip.clip_id}")
        left, right = baseline.arrays(i), candidate.arrays(i)
        distance = left.pop("root_distance_m")
        right.pop("root_distance_m")
        scores.append(
            score_clip(
                clip.clip_id,
                clip.fps,
                ref,
                ClipPrediction(**left),
                ClipPrediction(**right),
            )
        )
        counts = baseline.receipt["clips"][i]["published_mask_and_reason_differences"]
        for name, count in counts.items():
            combined_counts[name] = combined_counts.get(name, 0) + count
        distances.append(distance)
        details.append(
            {
                **scores[-1].report(),
                "reference": evidence,
                "baseline_vs_published": _published_difference(counts, distance),
            }
        )
    statistics = summarize(scores)
    write_json_atomic(
        output,
        {
            **scope,
            "evaluation_commit": source_commit(),
            "evaluation_source_dirty": dirty,
            "reference": reference.identity(),
            "baseline": baseline.identity(),
            "candidate": candidate.identity(),
            "bootstrap": {
                "unit": "paired_clip",
                "seed": BOOTSTRAP_SEED,
                "replicates": REPLICATES,
                "percentiles": [2.5, 97.5],
            },
            "metrics": {
                name: None if stat is None else asdict(stat)
                for name, stat in statistics.items()
            },
            "pooled_heading": pooled_heading(scores),
            "decision": decision(statistics),
            "clips": details,
            "baseline_vs_published": _published_difference(
                combined_counts, np.concatenate(distances)
            ),
        },
    )


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    parser = _parser()
    args = parser.parse_args(arguments)
    if args.split == "test" and args.preregistration is None:
        parser.error("The test split requires an explicit --preregistration file")
    if args.split == "val" and args.preregistration is not None:
        parser.error("--preregistration is reserved for the test split")
    try:
        path_args = {
            name: value.expanduser().resolve()
            for name, value in vars(args).items()
            if isinstance(value, Path)
        }
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=path_args["benchmark"],
            checkpoint_root=path_args["body_models"]
            if args.command == "replay"
            else PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=path_args["output"].parent,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        validated = PATH_BOUNDARY.validate(
            path_args,
            resolver=PathResolver(roots),
            independent_artifact_inputs=True,
        )
        vars(args).update(validated)
        registration = _preregistration(args, arguments, parser)
        dirty = _source_dirty()
        if args.split == "test" and dirty:
            raise ValueError("Test evaluation requires a clean source checkout")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    clips = read_benchmark(args.benchmark, args.evaluation_manifest, args.split)
    scope = _scope(args.split, registration)
    if args.command == "score":
        _score(args, clips, scope, dirty)
    else:
        _write_bundle(args, clips, scope, dirty)


if __name__ == "__main__":
    main()
