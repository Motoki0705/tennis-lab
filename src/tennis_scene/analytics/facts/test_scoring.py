"""Reserve the one test comparison before any test judgments are computed."""

from __future__ import annotations

import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.tennis_scene.analytics.export import Record, json_export_bytes
from src.tennis_scene.analytics.facts.policy import FactPolicy


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class TestScoringReceipt:
    path: Path
    reservation: Record

    @classmethod
    def reserve(
        cls, policy: FactPolicy, requested_sha256: str, scope: Record, inputs: Record
    ) -> TestScoringReceipt:
        if requested_sha256 != policy.sha256:
            raise ValueError(
                "--score-test SHA-256 differs from the supplied policy file"
            )
        if (scope, inputs) != (policy.training_scope, policy.training_inputs):
            raise ValueError(
                "Test scoring requires the scope and inputs pinned by the policy"
            )
        benchmark = inputs["ingest"]["benchmark_sha256"]
        key = sha256(f"{benchmark}\n{policy.input_mode}".encode()).hexdigest()
        state_home = Path(
            os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
        )
        path = state_home / "tennis-lab" / "fact-test-scores" / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": "analytics_fact_test_scoring.v1",
            "status": "reserved",
            "policy_sha256": policy.sha256,
            "scope": scope,
            "inputs": inputs,
        }
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise ValueError(
                f"Test scoring has already been reserved or completed at {path}"
            ) from exc
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(json_export_bytes(record))
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(path.parent)
        return cls(path, record)

    def complete(self, audit: Record, comparison: Record, audit_sha256: str) -> None:
        result = {
            **self.reservation,
            "status": "completed",
            "results": {
                "audit_sha256": audit_sha256,
                "audit_groups": [
                    row for row in audit["groups"] if row["split"] == "test"
                ],
                "held_prediction_groups": [
                    row
                    for row in audit["held_prediction_groups"]
                    if row["split"] == "test"
                ],
                "readings": [
                    row for row in comparison["groups"] if row["split"] == "test"
                ],
            },
        }
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(json_export_bytes(result))
                stream.flush()
                os.fsync(stream.fileno())
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)
        _sync_directory(self.path.parent)
