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

from src.tennis_scene.evaluation.body_placement.preregistration import (
    Preregistration,
    canonical_overrides,
    read_preregistration,
)
from src.tennis_scene.evaluation.body_placement.publication import (
    BASELINE_HEADING_TOLERANCE_DEG,
    BASELINE_POSITION_TOLERANCE_M,
    PlacedBody,
    PublicationDifference,
)
from src.tennis_scene.evaluation.body_placement.replay import geometry_asset_paths
from src.tennis_scene.evaluation.body_placement.scoring import (
    BOOTSTRAP_SEED,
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
    read_published_body,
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
SCHEMA = "meiji_v6_body_placement_evaluation_v2"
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
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.ANY
        ),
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
        op.add_argument(
            "--preregistration-commit",
            help="Full commit containing the test registration",
        )
        op.add_argument(
            "--preregistration-path",
            help="Repository-relative path to the committed study state",
        )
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


def _registered_operation(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    checkout_commit: str,
) -> tuple[Preregistration, dict[str, object]]:
    registration, command = read_preregistration(
        PROJECT_ROOT, args.preregistration_commit, args.preregistration_path
    )
    if command[:3] != ["-m", MODULE, "score"]:
        raise ValueError("The preregistered evaluation command must invoke score")
    try:
        recorded = vars(parser.parse_args(command[2:]))
    except SystemExit as error:
        raise ValueError("The preregistered score command is invalid") from error
    recorded = {
        name: path.expanduser().resolve() if isinstance(path, Path) else path
        for name, path in recorded.items()
    }
    if (
        recorded["split"] != "test"
        or recorded["preregistration_commit"] is not None
        or recorded["preregistration_path"] is not None
        or recorded["benchmark"] != args.benchmark
        or recorded["evaluation_manifest"] != args.evaluation_manifest
    ):
        raise ValueError(
            "Register the test score command for these input manifests and pass the Git locators when invoking it"
        )
    if recorded["baseline"] == recorded["candidate"]:
        raise ValueError(
            "Preregistered baseline and candidate bundles require distinct paths"
        )
    if args.command == "score":
        actual = {
            **vars(args),
            "preregistration_commit": None,
            "preregistration_path": None,
        }
        if actual != recorded:
            raise ValueError("The test score command differs from the preregistration")
    if args.command == "reference" and args.output != recorded["reference"]:
        raise ValueError("The test reference output differs from the preregistration")
    if args.command == "replay":
        if args.output not in (recorded["baseline"], recorded["candidate"]):
            raise ValueError("The test replay output differs from the preregistration")
        if args.output == recorded["candidate"]:
            if checkout_commit != registration.commit:
                raise ValueError(
                    "Candidate checkout differs from the test preregistration"
                )
            return registration, registration.placement_overrides
    return registration, {}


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
            [
                "git",
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--ignore-submodules=none",
            ],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
    )


def _write_bundle(
    args: argparse.Namespace,
    clips: list[BenchmarkClip],
    scope: dict[str, Any],
    commit: str,
    dirty: bool,
    overrides: dict[str, object],
) -> None:
    output = _output(args)
    replay = args.command == "replay"
    pins = _validation_pins(clips) if args.split == "val" and not replay else {}
    assets: dict[str, Path] = {}
    if replay:
        torch.set_num_threads(2)
        assets = geometry_asset_paths(args.body_models)
    output.mkdir(parents=True, exist_ok=False)
    checks = FileChecks()
    rows = []
    for row in clips:
        print(f"{args.command} {row.clip_id}", flush=True)
        clip = open_released_clip(args.benchmark, row, checks)
        file = output / f"{Path(row.clip_id).name}.npz"
        evidence: dict[str, Any] = {
            "clip_id": row.clip_id,
            "file": file.name,
            "input_sha256": row.input_sha256,
        }
        if replay:
            prediction, body = replay_clip(clip, assets, overrides)
            np.savez_compressed(
                file,
                keys=prediction.keys,
                fixed_residual_px=prediction.fixed_residual_px,
                **vars(body),
            )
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
    def read(cls, root: Path, kind: str, scope: dict[str, Any]) -> Bundle:
        root = root.resolve()
        content = (root / RECEIPT).read_bytes()
        receipt = json.loads(content)
        if receipt["preregistration"] != scope["preregistration"]:
            raise ValueError(
                f"Bundle preregistration differs from the registered evaluation: {root}"
            )
        if receipt["kind"] != kind or any(
            receipt[key] != value for key, value in scope.items()
        ):
            raise ValueError(f"Bundle does not match the pinned {kind} inputs: {root}")
        if scope["split"] == "test" and receipt["source_dirty"] is not False:
            raise ValueError(f"Test bundle requires a clean checkout: {root}")
        return cls(root, sha256(content).hexdigest(), receipt)

    def verify_clips(self, clips: list[BenchmarkClip]) -> None:
        rows = self.receipt["clips"]
        if [row["clip_id"] for row in rows] != [clip.clip_id for clip in clips]:
            raise ValueError(
                f"Bundle clip inventory differs from the pinned split: {self.root}"
            )
        for row, clip in zip(rows, clips, strict=True):
            if row["input_sha256"] != clip.input_sha256:
                raise ValueError(
                    f"Bundle input hashes differ from the published clip {clip.clip_id}: {self.root}"
                )

    def arrays(self, index: int, checks: FileChecks) -> dict[str, NDArray[Any]]:
        row = self.receipt["clips"][index]
        path = regular_file(self.root, row["file"])
        with (
            checks.open(path, row["sha256"]) as stream,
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


def _prediction(arrays: dict[str, NDArray[Any]]) -> ClipPrediction:
    return ClipPrediction(
        arrays["keys"],
        arrays["mesh_valid"],
        arrays["heading_rad"],
        arrays["fixed_residual_px"],
    )


def _verify_baseline(
    root: Path,
    clip: BenchmarkClip,
    arrays: dict[str, NDArray[Any]],
    checks: FileChecks,
) -> PublicationDifference:
    ids, public = read_published_body(root, clip, checks)
    replay = PlacedBody.from_arrays(arrays)
    keys = arrays["keys"]
    if (
        keys.shape != replay.root_valid.shape
        or ids.shape != (keys.shape[0],)
        or keys.dtype.names is None
        or "raw_player_id" not in keys.dtype.names
        or not np.array_equal(
            keys["raw_player_id"], np.broadcast_to(ids[:, None], keys.shape)
        )
    ):
        raise ValueError(
            f"Baseline row keys differ from the published raw player IDs: {clip.clip_id}"
        )
    difference = PublicationDifference.compare(replay, public)
    difference.require_equivalence(clip.clip_id)
    return difference


def _score(
    args: argparse.Namespace,
    scope: dict[str, Any],
    commit: str,
    dirty: bool,
) -> None:
    output = _output(args)
    if output.exists():
        raise FileExistsError(output)
    reference = Bundle.read(args.reference, "reference", scope)
    baseline = Bundle.read(args.baseline, "replay", scope)
    candidate = Bundle.read(args.candidate, "replay", scope)
    if baseline.receipt["source_dirty"] is not False:
        raise ValueError("Baseline replay requires a clean checkout")
    if baseline.receipt["placement_overrides"] != {}:
        raise ValueError("Baseline replay requires empty placement overrides")
    registration = scope["preregistration"]
    if registration is not None:
        if registration["commit"] != candidate.receipt["commit"]:
            raise ValueError(
                "Candidate replay commit differs from the test preregistration"
            )
        if canonical_overrides(
            registration["placement_overrides"]
        ) != canonical_overrides(candidate.receipt["placement_overrides"]):
            raise ValueError(
                "Candidate replay placement overrides differ from the test preregistration"
            )

    clips = read_benchmark(args.benchmark, args.evaluation_manifest, args.split)
    for bundle in (reference, baseline, candidate):
        bundle.verify_clips(clips)
    checks = FileChecks()
    baselines = []
    for i, clip in enumerate(clips):
        print(f"verify baseline {clip.clip_id}", flush=True)
        arrays = baseline.arrays(i, checks)
        difference = _verify_baseline(args.benchmark, clip, arrays, checks)
        baselines.append((_prediction(arrays), difference))

    scores: list[ClipScores] = []
    details = []
    pins = _validation_pins(clips) if args.split == "val" else {}
    for i, (clip, (left, difference)) in enumerate(zip(clips, baselines, strict=True)):
        print(f"score {clip.clip_id}", flush=True)
        ref = HeadingReference(**reference.arrays(i, checks))
        evidence = _reference_evidence(ref, clip.clip_id, pins.get(clip.clip_id))
        if any(
            reference.receipt["clips"][i][key] != value
            for key, value in evidence.items()
        ):
            raise ValueError(f"Canonical reference checksums differ: {clip.clip_id}")
        right = _prediction(candidate.arrays(i, checks))
        scores.append(score_clip(clip.clip_id, clip.fps, ref, left, right))
        details.append(
            {
                **scores[-1].report(),
                "reference": evidence,
                "baseline_vs_published": difference.report(),
            }
        )
    statistics = summarize(scores)
    write_json_atomic(
        output,
        {
            **scope,
            "evaluation_commit": commit,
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
            "baseline_equivalence": {
                "position_tolerance_m": BASELINE_POSITION_TOLERANCE_M,
                "heading_tolerance_deg": BASELINE_HEADING_TOLERANCE_DEG,
            },
            "baseline_vs_published": PublicationDifference.combine(
                [diff for _, diff in baselines]
            ).report(),
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    locators = (args.preregistration_commit, args.preregistration_path)
    if args.split == "test":
        if None in locators:
            parser.error(
                "The test split requires --preregistration-commit and --preregistration-path"
            )
        if args.command == "replay" and args.placement_overrides is not None:
            parser.error(
                "Test replay takes placement overrides from the preregistration"
            )
    elif any(value is not None for value in locators):
        parser.error("Preregistration arguments are reserved for the test split")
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
        commit = source_commit()
        dirty = _source_dirty()
        registration = None
        overrides: dict[str, object] = {}
        if args.split == "test":
            registration, overrides = _registered_operation(args, parser, commit)
            if dirty:
                raise ValueError("Test evaluation requires a clean working tree")
        elif args.command == "replay" and args.placement_overrides is not None:
            overrides = json.loads(args.placement_overrides.read_bytes())
            canonical_overrides(overrides)

        scope = _scope(args.split, registration)
        if args.command == "score":
            _score(args, scope, commit, dirty)
        else:
            clips = read_benchmark(args.benchmark, args.evaluation_manifest, args.split)
            _write_bundle(args, clips, scope, commit, dirty, overrides)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
