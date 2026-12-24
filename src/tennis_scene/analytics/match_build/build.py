"""Run the existing analytics stages and publish receipts for a reconstructed match."""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import current_thread, main_thread
from time import monotonic
from typing import Any, Literal

from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.input_policy import SEQUENCE_MODES
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.match_manifest import (
    MatchInventory,
    match_files_stamp,
    read_match_inventory,
    register_point_review,
    verify_match_manifest,
)
from src.tennis_scene.point_outcome_review.server import (
    DEFAULT_REVIEW_PORT,
    serve_review,
)
from src.tennis_scene.point_outcomes import read_match_point_outcomes
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from .database import (
    Database,
    DatabaseSpec,
    connect_database,
    remove_database,
    start_database,
)

_DEPLOYMENT = PROJECT_ROOT / "src/tennis_web/deployment"
_STAGES = (
    "ingest-audit",
    "upgrade",
    "schema",
    "ingest",
    "hitter",
    "geometry",
    "identity",
    "body-motion",
    "outcome-gt",
    "positioning",
    "shot-pose",
    "fact-audit",
    "derive-policy",
    "statistics",
)
_REVIEWED_SOURCES = ("human_reviewed", "human_corrected")
_MISMATCHED_INGEST = """
SELECT count(*) FROM ingest_runs AS ingest
WHERE ingest.summary_json->>'sequence_rules' IS DISTINCT FROM 'bounded_single_point'
    OR ingest.summary_json->>'identity_condition' IS DISTINCT FROM 'match_default'
    OR ingest.summary_json->>'terminal_mode' IS DISTINCT FROM 'unconstrained'
    OR ingest.summary_json ? 'comparison_estimator'
    OR NOT EXISTS (
      SELECT 1 FROM match_contexts AS match
      JOIN match_sequence_runs AS sequence
        ON sequence.match_context_id = match.id AND sequence.owner_team_id = match.owner_team_id
      WHERE match.ingest_run_id = ingest.id AND match.owner_team_id = ingest.owner_team_id
        AND sequence.input_pins->>'reconstruction_manifest_sha256' = :'manifest'
    );
"""
_OWNER_TEAM = """
INSERT INTO organizations (slug, name) VALUES ('tennis-web-dev', 'Tennis Web Development')
    ON CONFLICT (slug) DO NOTHING;
INSERT INTO teams (organization_id, slug, name)
    SELECT id, :'match_id', :'match_id' FROM organizations WHERE slug = 'tennis-web-dev'
    ON CONFLICT (organization_id, slug) DO NOTHING;
SELECT teams.id FROM teams JOIN organizations ON teams.organization_id = organizations.id
    WHERE organizations.slug = 'tennis-web-dev' AND teams.slug = :'match_id';
"""
_POLICY_HELP = "Choose --derive-fact-policy, --strict, --best-estimate, or --fact-policy FILE"


class _InputWait(Exception):
    def __init__(self, stage: str, reason: str, resume: str) -> None:
        super().__init__(reason)
        self.stage = stage
        self.resume = resume


def _write_bytes(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class _Progress:
    def __init__(self, out: Path, match_id: str, mode: str, lifetime: str) -> None:
        self.path = out / "progress.json"
        identity = {"match_id": match_id, "mode": mode, "database_lifetime": lifetime}
        if self.path.is_symlink():
            raise ValueError("The analytics progress must be a physical file")
        if self.path.exists():
            self.document: dict[str, Any] = json.loads(self.path.read_bytes())
            if (
                self.document["schema_version"] != 1
                or self.document["identity"] != identity
            ):
                raise ValueError("The statistics output belongs to a different build")
        else:
            if any(out.iterdir()):
                raise ValueError("Choose an empty statistics output directory")
            self.document = {
                "schema_version": 1,
                "identity": identity,
                "stages": {name: {"status": "not_run"} for name in _STAGES},
            }
        self.stages: dict[str, dict[str, Any]] = self.document["stages"]

    def save(self) -> None:
        write_json_atomic(self.path, self.document)

    def stage(self, name: str, status: str, **details: Any) -> None:
        self.stages[name] = {"status": status, **details}
        self.save()

    def verify(self, name: str) -> None:
        # A document written before a stage existed has no receipt for it.
        stage = self.stages.get(name, {"status": "not_run"})
        if stage["status"] == "complete":
            for file, digest in stage["sha256"].items():
                path = self.path.parent / file
                if (
                    path.parent != self.path.parent
                    or path.resolve() != path
                    or dual_sha256(path) != digest
                ):
                    raise ValueError(f"Completed analytics receipt has changed: {file}")


class _Commands:
    def __init__(
        self, out: Path, progress: _Progress | None = None, *, append: bool = False
    ) -> None:
        self.out = out
        self.progress = progress
        self.env = dict(os.environ)
        self.command_log = out / "commands.sh"
        if not append:
            _write_bytes(self.command_log, b"")
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
            )
            _write_bytes(out / "implementation-head", head)

    def run(
        self,
        name: str,
        *arguments: str,
        files: tuple[Path, ...] = (),
        fields: dict[str, Any] | None = None,
        validate: Callable[[dict[str, Any]], None] | None = None,
        json_output: bool = True,
    ) -> dict[str, Any]:
        command = [sys.executable, "-m", "src.tennis_scene.analytics", *arguments]
        if self.progress is not None:
            self.progress.stage(name, "running")
        started = monotonic()
        try:
            with self.command_log.open("a", encoding="utf-8") as log:
                print(shlex.join(command), file=log)
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                env=self.env,
                stdout=subprocess.PIPE,
                check=True,
            )
            try:
                document: dict[str, Any] = (
                    json.loads(result.stdout)
                    if json_output
                    else {"stdout": result.stdout.decode("utf-8")}
                )
            except json.JSONDecodeError as error:
                raise ValueError(f"Analytics stage {name} did not emit a JSON receipt") from error
            if validate is not None:
                validate(document)
            receipt = self.out / f"{name}.json"
            if fields is not None or not json_output:
                document = {**document, **(fields or {})}
                write_json_atomic(receipt, document)
            else:
                _write_bytes(receipt, result.stdout)
            elapsed = round(monotonic() - started, 3)
            elapsed_path = self.out / f"{name}.seconds"
            _write_bytes(elapsed_path, f"{elapsed:.3f}\n".encode())
            if self.progress is not None:
                self.progress.stage(
                    name,
                    "complete",
                    seconds=elapsed,
                    sha256={
                        path.name: dual_sha256(path)
                        for path in (receipt, elapsed_path, *files)
                    },
                )
        except BaseException as error:
            reason = (
                f"Analytics stage {name} exited with status {error.returncode}"
                if isinstance(error, subprocess.CalledProcessError)
                else str(error)
            )
            if self.progress is not None:
                self.progress.stage(
                    name,
                    "failed" if isinstance(error, Exception) else "interrupted",
                    reason=reason or type(error).__name__,
                    seconds=round(monotonic() - started, 3),
                )
            if isinstance(error, subprocess.CalledProcessError):
                raise ValueError(reason) from error
            raise
        return document


@dataclass(frozen=True)
class _Sequence:
    owner_team_id: int
    match_context_id: int
    ingest_run_id: int
    manifest: str
    match: str

    @property
    def match_args(self) -> tuple[str, ...]:
        return (
            "--owner-team",
            str(self.owner_team_id),
            "--match-context",
            str(self.match_context_id),
            "--manifest-sha256",
            self.manifest,
        )

    @property
    def ingest_args(self) -> tuple[str, ...]:
        return (
            "--owner-team",
            str(self.owner_team_id),
            "--match-directory",
            self.match,
            "--manifest-sha256",
            self.manifest,
            "--ingest-run",
            str(self.ingest_run_id),
        )

    def receipt(self) -> dict[str, int]:
        return {
            "owner_team_id": self.owner_team_id,
            "match_context_id": self.match_context_id,
            "ingest_run_id": self.ingest_run_id,
        }


def _local(path: Path) -> str:
    return os.path.relpath(path, PROJECT_ROOT)


def _prepare(
    commands: _Commands,
    database: Database,
    inventory: MatchInventory,
) -> _Sequence:
    commands.env = database.environment()
    has_table = database.psql(
        "-Atqc", "SELECT to_regclass('public.ingest_runs') IS NOT NULL"
    )
    if has_table == "t" and (
        database.psql("-Atqc", "SELECT EXISTS (SELECT FROM ingest_runs)") == "t"
        and database.psql(
            "-Atq",
            "-v",
            f"manifest={inventory.manifest_sha256}",
            input_text=_MISMATCHED_INGEST,
        )
        != "0"
    ):
        raise ValueError(
            "Select an empty Web DB project and port for the selected match"
        )
    database.psql(
        "-q", "-f", "-", input_text=(_DEPLOYMENT / "init-reader.sql").read_text()
    )
    commands.run("upgrade", "db", "upgrade", json_output=False)
    commands.run("schema", "db", "check", json_output=False)
    owner = int(
        database.psql(
            "-Atq",
            "-v",
            f"match_id={inventory.layout.match_id}",
            input_text=_OWNER_TEAM,
        )
    )
    match = _local(inventory.layout.root)
    manifest = inventory.manifest_sha256
    players = commands.out / "player-observations.json"
    ingest = commands.run(
        "ingest",
        "ingest",
        "--mode",
        "annotated_sequence",
        "--owner-team",
        str(owner),
        "--match-directory",
        match,
        "--manifest-sha256",
        manifest,
        "--clip-boundaries",
        "observed",
        "--sequence-terminal-mode",
        "unconstrained",
        "--sequence-rules",
        "bounded_single_point",
        "--sequence-identity",
        "match_default",
        "--sequence-player-output",
        _local(players),
        files=(players,),
    )
    scope = _Sequence(
        owner, ingest["match_context_id"], ingest["ingest_run_id"], manifest, match
    )
    for stage in ("hitter", "geometry", "identity", "body-motion"):
        commands.run(stage, stage, *scope.ingest_args)
    return scope


def _reviewed_gt(digest: str) -> tuple[str, ...]:
    return (
        "--terminal-gt-sha256",
        digest,
        "--terminal-gt-sources",
        ",".join(_REVIEWED_SOURCES),
        "--terminal-gt-min-confidence",
        "high",
    )


@dataclass(frozen=True)
class PolicyChoice:
    selection: Literal["derive", "strict", "best_estimate", "file"]
    path: Path | None = None

    def __post_init__(self) -> None:
        if self.selection not in ("derive", "strict", "best_estimate", "file") or (
            (self.selection == "file") != (self.path is not None)
        ):
            raise ValueError("A policy file is required only for the file selection")


def _load_policy(path: Path, mode: str) -> tuple[bytes, str]:
    data = path.read_bytes()
    policy = FactPolicy.load(data)
    if policy.statistics_mode != mode:
        raise ValueError(f"Use a fact policy audited in statistics mode {mode}")
    return data, policy.sha256


def _policy_inputs(
    inventory: MatchInventory,
    mode: str,
    choice: PolicyChoice | None,
) -> tuple[PolicyChoice, tuple[bytes, str] | None]:
    if choice is None:
        raise _InputWait(
            "statistics", "The fact-policy selection is required", _POLICY_HELP
        )
    if choice.selection in ("strict", "best_estimate"):
        return choice, None
    if choice.path is not None:
        if not choice.path.is_file():
            raise _InputWait(
                "statistics",
                "The selected fact policy file is missing",
                "Save the audited file and rerun",
            )
        return choice, _load_policy(choice.path, mode)
    layout = inventory.layout
    inventory.verify_file(layout.evaluation_splits_json)
    splits, _ = read_match_splits(layout)
    if not splits.train:
        raise _InputWait(
            "fact-audit",
            "Fact policy derivation requires train clips with independent comparisons",
            f"{_POLICY_HELP}. Use a new output for a different evaluated release",
        )
    for reference in (
        layout.evaluation_player_identity_json,
        layout.evaluation_visual_hitters_json,
    ):
        if (
            layout.relative(reference) not in inventory.checksums
            or not reference.is_file()
        ):
            raise _InputWait(
                "fact-audit",
                f"Independent reference is missing: {layout.relative(reference)}",
                f"{_POLICY_HELP}. Use a new output for a different evaluated release",
            )
    return choice, None


def _select_policy(
    commands: _Commands,
    scope: _Sequence,
    inventory: MatchInventory,
    mode: str,
    terminal_gt: str | None,
    choice: PolicyChoice | None,
) -> tuple[Path | None, str | None]:
    choice, supplied = _policy_inputs(inventory, mode, choice)
    if choice.selection in ("strict", "best_estimate"):
        return None, None
    policy = commands.out / "fact-policy.json"
    if supplied is not None:
        payload, digest = supplied
        _write_bytes(policy, payload)
        return policy, digest
    if terminal_gt is None:
        raise ValueError("Fact policy derivation requires stored outcome references")
    audit = commands.run(
        "fact-audit",
        "facts",
        "audit",
        *scope.match_args,
        "--match-directory",
        scope.match,
        "--statistics-mode",
        mode,
        *_reviewed_gt(terminal_gt),
    )
    if not any(
        group["split"] == "train"
        and (group["confirmed_evaluated"] or group["held_prediction_evaluated"])
        for group in audit["groups"]
    ):
        raise _InputWait(
            "derive-policy",
            "The fact audit found no independent train comparisons",
            _POLICY_HELP,
        )
    with NamedTemporaryFile(dir=commands.out) as file:
        derived = Path(file.name)

        def publish_policy(receipt: dict[str, Any]) -> None:
            payload, digest = _load_policy(derived, mode)
            _write_bytes(policy, payload)
            receipt["fact_policy_sha256"] = digest

        receipt = commands.run(
            "derive-policy",
            "facts",
            "policy",
            "derive",
            "--audit",
            _local(commands.out / "fact-audit.json"),
            "--output",
            _local(derived),
            files=(policy,),
            validate=publish_policy,
            json_output=False,
        )
    return policy, receipt["fact_policy_sha256"]


def _statistics(
    commands: _Commands,
    scope: _Sequence,
    mode: str,
    terminal_gt: str | None,
    choice: PolicyChoice,
    policy: Path | None,
    digest: str | None,
    clip_count: int,
) -> dict[str, Any]:
    estimation = "best_estimate" if choice.selection == "best_estimate" else "strict"

    def validate(report: dict[str, Any]) -> None:
        if (
            report["mode"] != mode
            or report["estimation_mode"] != estimation
            or report["fact_policy_sha256"] != digest
            or report["clip_count"] != clip_count
            or (
                mode == REVIEWED_SEQUENCE
                and len(report["point_outcomes"]) != clip_count
            )
            or (mode != REVIEWED_SEQUENCE and report["outcome_gt_policy"] is not None)
        ):
            raise ValueError(
                "The generated statistics do not match the requested mode, policy or clip count"
            )

    gt: tuple[str, ...] = ()
    if mode == REVIEWED_SEQUENCE:
        if terminal_gt is None:
            raise ValueError("Reviewed statistics require stored outcome references")
        gt = _reviewed_gt(terminal_gt)
    policy_args: tuple[str, ...] = ("--fact-policy", _local(policy)) if policy is not None else ()
    if choice.selection == "best_estimate":
        policy_args = ("--best-estimate",)
    report = commands.run(
        "statistics",
        "metrics",
        "generate",
        "--mode",
        mode,
        *scope.match_args,
        "--identity-manifest-sha256",
        scope.manifest,
        *gt,
        *policy_args,
        files=(policy,) if policy is not None else (),
        fields={"fact_policy_selection": choice.selection},
        validate=validate,
    )
    return {
        "status": "complete",
        "mode": mode,
        "clip_count": clip_count,
        "statistics_version": report["statistics_version"],
        "estimation_mode": estimation,
        "snapshot_count": len(report["metric_snapshots"]),
        "fact_policy_selection": choice.selection,
        "fact_policy_sha256": digest,
    }


def _verify_output_location(match: Path, out: Path) -> None:
    if out.is_relative_to(match):
        raise ValueError("Keep analytics output outside the match directory")


def build_web_match(
    match: Path,
    out: Path,
    database: Database,
    *,
    policy: Path | None,
) -> dict[str, Any]:
    """Preserve the existing Web preparation and supplied policy contracts."""
    inventory = read_match_inventory(match)
    out = out.resolve()
    _verify_output_location(inventory.layout.root, out)
    out.mkdir(parents=True, exist_ok=True)
    commands = _Commands(out)
    if policy is not None:
        payload, digest = _load_policy(policy, REVIEWED_SEQUENCE)
        pinned_policy = out / "fact-policy.json"
        _write_bytes(pinned_policy, payload)
    scope = _prepare(commands, database, inventory)
    gt = commands.run("outcome-gt", "outcome-gt", "store", *scope.ingest_args)[
        "gt_sha256"
    ]
    for stage in ("positioning", "shot-pose"):
        commands.run(
            stage, stage, "--match-directory", scope.match, *scope.match_args, *_reviewed_gt(gt),
        )
    if policy is None:
        receipt = scope.receipt()
        write_json_atomic(out / "prepared-scope.json", receipt)
        return receipt
    return _statistics(
        commands,
        scope,
        REVIEWED_SEQUENCE,
        gt,
        PolicyChoice("file", policy),
        pinned_policy,
        digest,
        len(inventory.clips),
    )


@contextmanager
def _lock(directory: Path) -> Iterator[None]:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@contextmanager
def _handle_termination() -> Iterator[None]:
    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    if current_thread() is not main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _snapshot(inventory: MatchInventory, progress: _Progress) -> MatchInventory:
    layout = inventory.layout
    review = layout.point_outcome_review_json
    review_name = layout.relative(review)
    pinned = inventory.reconstruction_checksums_sha256
    previous = progress.document.get("match")
    if previous is not None and previous["sha256"] != pinned:
        raise ValueError("Match files other than the point outcome review have changed")
    review_sha = dual_sha256(review) if review.is_file() else None
    if (
        previous is not None
        and "result" in progress.document
        and previous["review_sha256"] != review_sha
    ):
        raise ValueError(
            "The completed statistics pin a different review. Choose a new output"
        )
    stamp = match_files_stamp(inventory)
    if review_sha is not None and review_sha != inventory.checksums.get(review_name):
        inventory = register_point_review(inventory)
    elif (
        previous is None
        or previous.get("verified_file_stamp") != stamp
        or previous["checksums_sha256"] != inventory.checksums_sha256
    ):
        verify_match_manifest(layout.root)
    if review_sha != inventory.checksums.get(review_name):
        raise ValueError(
            "The point outcome review is missing or changed during registration"
        )
    if (
        match_files_stamp(inventory) != stamp
        or dual_sha256(layout.checksums) != inventory.checksums_sha256
    ):
        raise ValueError("The match inventory changed during verification")
    progress.document["match"] = {
        "sha256": pinned,
        "manifest_sha256": inventory.manifest_sha256,
        "checksums_sha256": inventory.checksums_sha256,
        "review_sha256": review_sha,
        "verified_file_stamp": stamp,
    }
    progress.save()
    return inventory


def _spec(match_id: str, instance: str) -> DatabaseSpec:
    name = f"tennis-lab-analytics-{match_id}-{instance[:12]}"
    return DatabaseSpec(name, f"{name}-data", f"match-build-{instance}", instance)


def _close_database(out: Path, progress: _Progress) -> None:
    record = progress.document.get("database")
    if record is None or record["state"] == "removed":
        return
    instance = record["instance"]
    remove_database(_spec(progress.document["identity"]["match_id"], instance))
    data = out / f"pgdata-{instance}"
    if data.exists():
        shutil.rmtree(data)
    record["state"] = "removed"
    progress.save()
    write_json_atomic(out / "database.json", record)


def _prepare_outcome_reference(
    commands: _Commands,
    scope: _Sequence,
    inventory: MatchInventory,
    *,
    mode: str,
    derive: bool,
    score_audit: dict[str, Any],
    progress: _Progress,
) -> str | None:
    if mode != REVIEWED_SEQUENCE and not derive:
        progress.stage(
            "outcome-gt",
            "not_run",
            reason="Annotation-only statistics use the observed sequence",
        )
        return None
    if score_audit.get("status") == "waiting_for_input":
        raise _InputWait("outcome-gt", score_audit["reason"], score_audit["resume"])
    review = inventory.layout.relative(inventory.layout.point_outcome_review_json)
    if review not in inventory.checksums:
        raise _InputWait(
            "outcome-gt", f"{review} is missing",
            "Use the point outcome review command, then resume policy derivation",
        )
    gt = commands.run("outcome-gt", "outcome-gt", "store", *scope.ingest_args)
    digest: str = gt["gt_sha256"]
    if mode == REVIEWED_SEQUENCE:
        if not any(gt["label_source_kinds"].get(source, 0) for source in _REVIEWED_SOURCES):
            raise ValueError("The stored point outcomes do not contain the saved human reviews")
        for stage in ("positioning", "shot-pose"):
            commands.run(
                stage, stage, "--match-directory", scope.match, *scope.match_args, *_reviewed_gt(digest),
            )
    return digest


def _ingest_audit(
    inventory: MatchInventory, progress: _Progress, commands: _Commands | None = None
) -> dict[str, Any]:
    def current(document: dict[str, Any]) -> bool:
        pins: dict[str, str] = document.get("input_hashes", {})
        return (
            pins.get("match_manifest_sha256"), pins.get("match_sha256sums_sha256")
        ) == (inventory.manifest_sha256, inventory.checksums_sha256)

    def validate(document: dict[str, Any]) -> None:
        if not current(document):
            raise ValueError("The ingest audit refers to a different match inventory")

    if progress.stages["ingest-audit"]["status"] == "complete":
        receipt = progress.path.with_name("ingest-audit.json")
        saved: dict[str, Any] = json.loads(receipt.read_bytes())
        if current(saved):
            return saved
    if commands is None:
        commands = _Commands(progress.path.parent, progress, append=True)
    return commands.run(
        "ingest-audit",
        "audit",
        "--match-directory",
        _local(inventory.layout.root),
        "--manifest-sha256",
        inventory.manifest_sha256,
        "--report-score-chain-hold",
        validate=validate,
    )


def _run_managed(
    inventory: MatchInventory,
    out: Path,
    progress: _Progress,
    mode: str,
    choice: PolicyChoice | None,
    lifetime: str,
    *,
    review_port: int,
    on_review_wait: Callable[[bool], None] | None,
) -> dict[str, Any]:
    match_id = inventory.layout.match_id
    if "result" in progress.document:
        result: dict[str, Any] = progress.document["result"]
        for name in _STAGES:
            progress.verify(name)
        if (
            choice is None
            or choice.selection != result["fact_policy_selection"]
            or (
                choice.path is not None
                and _load_policy(choice.path, mode)[1] != result["fact_policy_sha256"]
            )
        ):
            raise ValueError(
                "The completed statistics pin a different policy selection. Choose a new output"
            )
        if lifetime == "cleanup":
            _close_database(out, progress)
        else:
            retained = progress.document["database"]
            connect_database(
                _spec(match_id, retained["instance"]),
                port=retained["port"],
                target=retained["container_id"],
            )
        _ingest_audit(inventory, progress)
        return result

    _close_database(out, progress)
    for name in _STAGES:
        progress.verify(name)
        if name != "ingest-audit":
            progress.stages[name] = {"status": "not_run"}
    progress.save()
    commands = _Commands(out, progress)
    score_audit = _ingest_audit(inventory, progress, commands)
    keep = False
    try:
        if mode == REVIEWED_SEQUENCE and score_audit.get("status") != "waiting_for_input":
            outcome = read_match_point_outcomes(inventory.layout, allow_missing_review=True)
            missing = outcome.unreviewed_clips()
            if missing:
                _policy_inputs(inventory, mode, choice)
                progress.stage(
                    "outcome-gt", "waiting_for_input",
                    reason="Point outcome reviews are missing for: " + ", ".join(missing),
                    resume="Open the printed URL and save the review in the browser",
                )
                serve_review(
                    inventory.layout, outcome, missing, port=review_port, on_wait=on_review_wait,
                )
                inventory = _snapshot(
                    read_match_inventory(inventory.layout.root, manifest_sha256=inventory.manifest_sha256),
                    progress,
                )
                score_audit = _ingest_audit(inventory, progress, commands)
                progress.stage("outcome-gt", "not_run")

        spec = _spec(match_id, secrets.token_hex(16))
        record: dict[str, Any] = {"instance": spec.instance, "state": "provisioning"}
        progress.document["database"] = record
        progress.save()
        database = start_database(spec, data=out / f"pgdata-{spec.instance}")
        record.update(database.receipt(), state="running")
        progress.save()
        write_json_atomic(out / "database.json", record)
        scope = _prepare(commands, database, inventory)
        terminal_gt = _prepare_outcome_reference(
            commands, scope, inventory,
            mode=mode,
            derive=choice is not None and choice.selection == "derive",
            score_audit=score_audit,
            progress=progress,
        )
        policy, digest = _select_policy(
            commands, scope, inventory, mode, terminal_gt, choice
        )
        assert choice is not None
        current = read_match_inventory(
            inventory.layout.root, manifest_sha256=inventory.manifest_sha256
        )
        if (
            current.checksums_sha256 != inventory.checksums_sha256
            or match_files_stamp(current) != progress.document["match"]["verified_file_stamp"]
        ):
            raise ValueError("The match inventory changed during the statistics build")
        review = current.layout.point_outcome_review_json
        if current.layout.relative(review) in current.checksums:
            current.verify_file(review)
        elif review.exists():
            raise ValueError("The point outcome review changed during statistics generation")
        result = _statistics(
            commands,
            scope,
            mode,
            terminal_gt,
            choice,
            policy,
            digest,
            len(inventory.clips),
        )
        if lifetime == "keep":
            record["state"] = "kept"
            write_json_atomic(out / "database.json", record)
        progress.document["result"] = result
        progress.save()
        keep = lifetime == "keep"
        return result
    except _InputWait as wait:
        progress.stage(
            wait.stage, "waiting_for_input", reason=str(wait), resume=wait.resume
        )
        return {
            "status": "waiting_for_input",
            "mode": mode,
            "stage": wait.stage,
            "reason": str(wait),
            "resume": wait.resume,
        }
    finally:
        if not keep:
            _close_database(out, progress)


def build_match_analytics(
    match: Path,
    output: Path,
    *,
    mode: str = REVIEWED_SEQUENCE,
    choice: PolicyChoice | None = None,
    database_lifetime: Literal["cleanup", "keep"],
    review_port: int = DEFAULT_REVIEW_PORT,
    on_review_wait: Callable[[bool], None] | None = None,
) -> dict[str, Any]:
    """Run or resume the analytics half of a match build."""
    if mode not in SEQUENCE_MODES or database_lifetime not in ("cleanup", "keep"):
        raise ValueError("Choose a supported statistics mode and database lifetime")
    output = output.resolve()
    match = match.resolve(strict=True)
    folder = f"{mode}_best_estimate" if choice and choice.selection == "best_estimate" else mode
    out = output / folder
    _verify_output_location(match, out)
    if out.is_symlink():
        raise ValueError("The statistics mode directory must be a physical directory")
    out.mkdir(parents=True, exist_ok=True)
    with _handle_termination(), _lock(out):
        inventory = read_match_inventory(match)
        progress = _Progress(out, inventory.layout.match_id, mode, database_lifetime)
        inventory = _snapshot(inventory, progress)
        return _run_managed(
            inventory, out, progress, mode, choice, database_lifetime,
            review_port=review_port, on_review_wait=on_review_wait,
        )
