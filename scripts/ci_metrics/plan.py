"""Read historical CPU coverage evidence and render saved lane plans."""

from __future__ import annotations

import io
import json
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

from .lanes import digest


def _api(endpoint: str) -> bytes:
    return subprocess.check_output(
        ["gh", "api", endpoint],
        stderr=subprocess.PIPE,
        timeout=30,
    )


def main_successes(
    root: Path, repo: str, ancestor: str, registry: dict[str, Any]
) -> dict[str, Any]:
    """A green job alone is insufficient: require the full, audited main artifact.

    Search is bounded. Expired/missing/incompatible evidence remains unknown;
    neither a skipped suite nor another attempt's artifact establishes success.
    """
    missing = {suite["id"] for suite in registry["suites"]}
    found: dict[str, Any] = {}
    problems: list[str] = []
    if not missing:
        return found
    deadline = time.monotonic() + 90
    try:
        runs = json.loads(
            _api(
                f"repos/{repo}/actions/workflows/ci.yml/runs?branch=main&event=push&status=success&per_page=30"
            )
        )["workflow_runs"]
        for run in runs:
            if not missing:
                break
            if time.monotonic() >= deadline:
                problems.append("main success lookup exceeded its 90-second budget")
                break
            if (
                run["event"] != "push"
                or run["head_branch"] != "main"
                or run["conclusion"] != "success"
            ):
                continue
            ancestry = subprocess.run(
                ["git", "merge-base", "--is-ancestor", run["head_sha"], ancestor],
                cwd=root,
                capture_output=True,
                timeout=10,
            )
            if ancestry.returncode != 0:
                if ancestry.returncode != 1:
                    problems.append(f"cannot verify main ancestor {run['head_sha']}")
                continue
            artifacts = json.loads(
                _api(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100")
            )["artifacts"]
            name = f"cpu-test-coverage-{run['id']}-{run['run_attempt']}"
            matching = [a for a in artifacts if a["name"] == name and not a["expired"]]
            if len(matching) != 1:
                continue
            with zipfile.ZipFile(
                io.BytesIO(
                    _api(f"repos/{repo}/actions/artifacts/{matching[0]['id']}/zip")
                )
            ) as archive:
                coverage = json.loads(archive.read("coverage.json"))
            if (
                coverage.get("success") is not True
                or coverage.get("full_cpu_success") is not True
                or coverage.get("source_sha") != run["head_sha"]
                or str(coverage.get("run_id")) != str(run["id"])
                or str(coverage.get("attempt")) != str(run["run_attempt"])
                or coverage.get("event") != "push"
                or coverage.get("ref") != "refs/heads/main"
                or coverage.get("policy_sha256") != digest(registry)
            ):
                continue
            for suite in sorted(missing):
                result = coverage.get("suite_results", {}).get(suite, {})
                if (
                    result.get("verified_success") is True
                    and result.get("counts", {}).get("passed", 0) > 0
                ):
                    found[suite] = {
                        "commit": run["head_sha"],
                        "run_id": str(run["id"]),
                        "attempt": str(run["run_attempt"]),
                        "url": run["html_url"],
                        "counts": result["counts"],
                        "policy_sha256": digest(registry),
                    }
            missing.difference_update(found)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
    ) as error:
        problems.append(
            f"main success evidence unavailable: {type(error).__name__}: {error}"
        )
    reason = (
        "; ".join(problems)
        if problems
        else "no compatible full success artifact in the latest 30 successful main runs (missing/expired/unverified)"
    )
    return {
        **found,
        **{suite: {"commit": None, "reason": reason} for suite in sorted(missing)},
    }


def markdown(plan: dict[str, Any]) -> str:
    lines = [
        "## CPU lane plan",
        "",
        f"Scope: **{plan['scope']}**.",
        "Reasons: " + "; ".join(plan["reasons"]),
        f"Requested path suites: {', '.join(plan['requested_suites']) or '(none)'}.",
        "Unregistered tests and system_deps cases always run. Runtime markers override file deferral for those cases only.",
        "",
        "| Deferred suite | Owner | Reason | Last verified full main success |",
        "|---|---|---|---|",
    ]
    for suite in plan["registry"]["suites"]:
        if suite["id"] not in plan["deferred_suites"]:
            continue
        previous = plan["main_successes"].get(suite["id"], {})
        evidence = (
            f"[{previous['commit']}]({previous['url']})"
            if previous.get("commit")
            else "unknown: " + previous.get("reason", "no verified main evidence")
        )
        lines.append(
            f"| {suite['id']} | {suite['owner']} | {suite['reason']} | {evidence} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(
        "scripts.ci_metrics.plan was retired. CI runs spin test --unit-ci "
        "without a lane plan. Use python -m scripts.ci_metrics.prepush --list "
        "to preview local checks."
    )
