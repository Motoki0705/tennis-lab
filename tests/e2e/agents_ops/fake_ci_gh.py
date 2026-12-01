"""REST-only fake gh for ci_watch; unsupported operations fail closed."""

from __future__ import annotations

import json
import os
import re
import signal
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit


def response(endpoint: str, state: dict[str, Any]) -> Any:
    parsed = urlsplit(endpoint)
    path, query = parsed.path, parse_qs(parsed.query)
    if endpoint in state["overrides"]:
        return state["overrides"][endpoint]

    def page(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        assert query["per_page"] == ["100"]
        index = int(query["page"][0])
        return {"total_count": len(rows), key: rows[(index - 1) * 100 : index * 100]}

    if path == "repos/o/r/git/ref/heads/main":
        return {
            "ref": "refs/heads/main",
            "object": {"type": "commit", "sha": state["head"]},
        }
    if match := re.fullmatch(r"repos/o/r/commits/([a-f0-9]{40})/pulls", path):
        return state.get("pulls", {}).get(match[1], [])
    if match := re.fullmatch(r"repos/o/r/commits/([a-f0-9]{40})", path):
        return state["commits"][match[1]]
    if match := re.fullmatch(r"repos/o/r/actions/workflows/([^/]+)/runs", path):
        assert query["branch"] == ["main"]
        if "head_sha" in query:
            rows = state["runs"].get(query["head_sha"][0], {}).get(match[1], [])
        else:
            assert query["event"] == ["push"]
            created = query["created"][0]
            rows = [
                row
                for workflows in state["runs"].values()
                for row in workflows.get(match[1], [])
                if (
                    row["created_at"] >= created[2:]
                    if created.startswith(">=")
                    else row["created_at"].startswith(created)
                )
            ]
        return page(rows, "workflow_runs")
    if match := re.fullmatch(r"repos/o/r/actions/runs/(\d+)/artifacts", path):
        return page(state.get("artifacts", {}).get(match[1], []), "artifacts")
    if match := re.fullmatch(r"repos/o/r/actions/runs/(\d+)", path):
        return next(
            row
            for workflows in state["runs"].values()
            for runs in workflows.values()
            for row in runs
            if row["id"] == int(match[1])
        )
    if match := re.fullmatch(
        r"repos/o/r/actions/runs/(\d+)/attempts/(\d+)(/jobs)?", path
    ):
        key = f"{match[1]}/{match[2]}"
        return page(state["jobs"][key], "jobs") if match[3] else state["attempts"][key]
    if match := re.fullmatch(r"repos/o/r/actions/jobs/(\d+)/logs", path):
        return state["logs"][match[1]]
    raise ValueError(f"unsupported endpoint {endpoint}")


def serve() -> int:
    args = sys.argv[1:]
    with Path(os.environ["FAKE_CI_CALLS"]).open("a") as fh:
        fh.write(json.dumps(args) + "\n")
    if len(args) != 6 or args[:5] != [
        "api",
        "--hostname",
        "github.com",
        "--method",
        "GET",
    ]:
        print(f"unsupported gh arguments: {args}", file=sys.stderr)
        return 2
    endpoint = args[-1]
    state = json.loads(Path(os.environ["FAKE_CI_STATE"]).read_text())
    parsed = urlsplit(endpoint)
    path = parsed.path
    if endpoint == os.environ.get("FAKE_CI_INTERRUPT"):
        os.kill(os.getppid(), signal.SIGINT)
        return 1
    error = state["errors"].get(endpoint, state["errors"].get(path))
    if error:
        print(error, file=sys.stderr)
        return 1
    try:
        result = response(endpoint, state)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if path.endswith("/logs"):
        print(result, end="")
    else:
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
