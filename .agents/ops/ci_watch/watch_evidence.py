"""Read individual pytest results from an attempt's existing evidence."""

from __future__ import annotations

import io
import json
import re
import zipfile
import zlib
from datetime import datetime, timedelta
from typing import Any

from lib.ci_log import SECTION, SUMMARY_SECTION, output_lines

from .collect import job_log
from .github import FetchError, positive_int, required
from .incidents import CPU_SHARD, utc
from .watch_source import WatchGitHub

SIZE_LIMIT = 64 * 1024 * 1024
MAX_NEW_PROOFS = 6
SYSTEM_JOB = "System dependency tests"
POSTGRES_JOB = "PostgreSQL analytics integration tests"
SUMMARY_PASS = re.compile(r"PASSED (.+\.py::.+)")
VERBOSE_PASS = re.compile(r"(.+\.py::.+) PASSED\s+\[\s*\d+%\]")


def _log_nodes(log: str, *, verbose: bool) -> dict[str, int]:
    nodes: dict[str, int] = {}
    summary = False
    for number, line in enumerate(output_lines(log), 1):
        if section := SECTION.fullmatch(line):
            summary = section[1] == SUMMARY_SECTION
        elif (summary and (match := SUMMARY_PASS.fullmatch(line))) or (
            verbose and (match := VERBOSE_PASS.fullmatch(line))
        ):
            nodes.setdefault(match[1], number)
    return nodes


def _archive_file(archive: zipfile.ZipFile, name: str) -> str:
    matches = [row for row in archive.infolist() if row.filename == name]
    if len(matches) != 1 or matches[0].file_size > SIZE_LIMIT:
        raise ValueError(f"expected one bounded {name} in the measurement ZIP")
    return archive.read(matches[0]).decode("utf-8")


class RecoveryEvidence:
    def __init__(
        self, api: WatchGitHub, now: datetime, errors: list[dict[str, str]]
    ) -> None:
        self.api = api
        self.now = now
        self.errors = errors
        self.inventories: dict[int, list[dict[str, Any]]] = {}
        self.memo: dict[int, dict[str, Any] | None] = {}
        self.remaining = MAX_NEW_PROOFS

    def job(
        self, attempt: dict[str, Any], job: dict[str, Any]
    ) -> dict[str, Any] | None:
        job_id = job["id"]
        if job_id in self.memo:
            return self.memo[job_id]
        store = self.api.watch_store
        key = str(job_id)
        proof = store.get("pytest_evidence", key)
        pending = store.get("pytest_evidence_retry", key)
        if (
            proof is None
            and self.remaining
            and (pending is None or utc(pending["retry_at"]) <= self.now)
        ):
            self.remaining -= 1
            try:
                proof = self._read(attempt, job)
            except FetchError as exc:
                error = {**exc.record(), "job_id": job_id}
                self.errors.append(exc.record())
                with store.db:
                    store.put(
                        "pytest_evidence_retry",
                        key,
                        {
                            **error,
                            "retry_at": (self.now + timedelta(minutes=4)).isoformat(),
                        },
                    )
            else:
                with store.db:
                    store.put("pytest_evidence", key, proof)
                    store.remove("pytest_evidence_retry", key)
        self.memo[job_id] = proof
        return proof

    def _read(self, attempt: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        shard = CPU_SHARD.fullmatch(job["name"])
        if attempt["workflow"] == "ci.yml" and (shard or job["name"] == SYSTEM_JOB):
            return self._artifact(attempt, int(shard[1]) if shard else None)
        log, source = job_log(self.api, job["id"])
        nodes = _log_nodes(
            log,
            verbose=job["name"] == POSTGRES_JOB and job["conclusion"] == "success",
        )
        return {
            "kind": "job_log",
            "source": source,
            "nodes": nodes,
            "collected": {nodeid.split("::", 1)[0]: nodeid for nodeid in nodes},
        }

    def _artifact(self, attempt: dict[str, Any], shard: int | None) -> dict[str, Any]:
        api = self.api
        run_id = attempt["run_id"]
        path = f"actions/runs/{run_id}/artifacts"
        endpoint = f"{api.prefix}/{path}"
        try:
            if run_id not in self.inventories:
                self.inventories[run_id], _ = api.pages(path, "artifacts")
            prefix = f"cpu-test-measurements-{run_id}-shard-"
            ordinary = {
                int(match[1])
                for job in attempt["jobs"]
                if (match := CPU_SHARD.fullmatch(job["name"]))
            }
            matches = []
            for row in self.inventories[run_id]:
                required(row, "name", "expired", "size_in_bytes")
                if not row["name"].startswith(prefix) or row["expired"] is not False:
                    continue
                index = int(row["name"].removeprefix(prefix))
                if index == shard or (shard is None and index not in ordinary):
                    matches.append((row, index))
            if len(matches) != 1:
                raise ValueError("expected exactly one live CPU measurement artifact")
            row, index = matches[0]
            if positive_int(row["size_in_bytes"]) > SIZE_LIMIT:
                raise ValueError("CPU measurement archive exceeds size limit")
            artifact_id = positive_int(row["id"])
            endpoint = f"{api.prefix}/actions/artifacts/{artifact_id}/zip"
            body = api.download(endpoint)
            if len(body) > SIZE_LIMIT:
                raise ValueError("CPU measurement archive exceeds size limit")
            with zipfile.ZipFile(io.BytesIO(body)) as archive:
                environment = json.loads(
                    _archive_file(archive, "tests/environment.json")
                )
                context = environment["environment"]
                count = positive_int(environment["shard"]["count"])
                if (
                    environment["source"]["commit"] != attempt["sha"]
                    or environment["source"]["status"]
                    or context["GITHUB_SHA"] != attempt["sha"]
                    or context["GITHUB_RUN_ID"] != str(run_id)
                    or context["GITHUB_RUN_ATTEMPT"] != str(attempt["attempt"])
                    or context["GITHUB_JOB"]
                    != ("tests" if shard is not None else "system-deps")
                    or environment["shard"]["index"] != index
                    or not (0 <= index < count if shard is not None else index == count)
                ):
                    raise ValueError(
                        "CPU measurement SHA/run/attempt/job/shard mismatch"
                    )
                raw = _archive_file(archive, "tests/results.json")
            return _artifact_results(raw, endpoint, artifact_id, api)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            zipfile.BadZipFile,
            NotImplementedError,
            RuntimeError,
            zlib.error,
        ) as exc:
            if isinstance(exc, FetchError):
                raise
            raise FetchError(endpoint, str(exc)) from exc


def _artifact_results(
    raw: str, endpoint: str, artifact: int, api: WatchGitHub
) -> dict[str, Any]:
    results = json.loads(raw)
    if not isinstance(results, list):
        raise ValueError("CPU measurement results must be a list")
    passed: dict[str, None] = {}
    collected: dict[str, str] = {}
    seen: set[str] = set()
    for row in results:
        required(row, "nodeid", "status", "phase_outcomes")
        node = row["nodeid"]
        if not isinstance(node, str) or node in seen or "::" not in node:
            raise ValueError("invalid or duplicate CPU measurement node")
        seen.add(node)
        phases = row["phase_outcomes"]
        if row["status"] == "passed":
            if phases != dict.fromkeys(("setup", "call", "teardown"), "passed"):
                raise ValueError("passed CPU node lacks complete successful phases")
            passed[node] = None
        if isinstance(phases, dict) and "setup" in phases:
            collected.setdefault(node.split("::", 1)[0], node)
    return {
        "kind": "cpu_measurement",
        "source": {"endpoint": endpoint, "object": api.store.put_object(raw)},
        "artifact_id": artifact,
        "nodes": passed,
        "collected": collected,
    }
