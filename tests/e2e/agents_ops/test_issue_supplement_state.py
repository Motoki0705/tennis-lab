"""The shared state API and real gh HTTP adapter, with offline responses."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
ENABLED = "2026-10-30T12:00:00Z"
PARENT = ["issue:parent"]


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("issues.supplement_state")


@pytest.mark.parametrize("status", ["done", "failed", "skipped"])
def test_legacy_labels_cannot_silently_become_pending(api: Any, status: str) -> None:
    with pytest.raises(ValueError, match="must be migrated"):
        api.supplement_state(PARENT + ["rewrite:" + status], ENABLED, ENABLED)
    assert (
        api.supplement_state(
            PARENT + ["rewrite:" + status], "2026-10-30T11:59:59Z", ENABLED
        )
        == "not_target"
    )


@pytest.mark.parametrize(
    ("labels", "created", "enabled", "expected"),
    [
        (PARENT, ENABLED, None, "not_target"),
        ([], ENABLED, ENABLED, "not_target"),
        (["issue:child"], ENABLED, ENABLED, "not_target"),
        (PARENT, "2026-10-30T11:59:59Z", ENABLED, "not_target"),
        (PARENT, ENABLED, ENABLED, "pending"),
        (PARENT, "2026-10-30T12:00:01Z", ENABLED, "pending"),
        (PARENT + ["supplement:done"], ENABLED, ENABLED, "done"),
        (PARENT + ["supplement:failed"], ENABLED, ENABLED, "failed"),
        (PARENT + ["supplement:skipped"], ENABLED, ENABLED, "skipped"),
        (PARENT + ["issue:child", "enhancement"], ENABLED, ENABLED, "pending"),
        (["supplement:done"], ENABLED, ENABLED, "not_target"),
        (PARENT + ["supplement:failed"], ENABLED, None, "not_target"),
        (PARENT + ["supplement:done"], "2026-10-30T11:59:59Z", ENABLED, "not_target"),
    ],
)
def test_supplement_state_boundaries(
    api: Any, labels: list[str], created: str, enabled: str | None, expected: str
) -> None:
    assert api.supplement_state(labels, created, enabled) == expected


@pytest.mark.parametrize(
    "labels",
    [
        ["supplement:done", "supplement:failed"],
        ["supplement:done", "supplement:skipped"],
        ["supplement:failed", "supplement:skipped"],
        ["supplement:done", "supplement:failed", "supplement:skipped"],
    ],
)
def test_conflicting_final_labels_are_always_errors(
    api: Any, labels: list[str]
) -> None:
    with pytest.raises(ValueError, match="conflicting"):
        api.supplement_state(labels, ENABLED, None)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "2026-10-30",
        "2026-10-30T12:00:00+00:00",
        "2026-10-30T12:00:00.000Z",
        "2026-02-30T12:00:00Z",
        "2026-10-30T24:00:00Z",
    ],
)
def test_invalid_timestamps_do_not_disable_supplement(api: Any, value: str) -> None:
    with pytest.raises(ValueError):
        api.supplement_state(PARENT, ENABLED, value)
    with pytest.raises(ValueError):
        api.supplement_state(PARENT, value, ENABLED)


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (200, {"name": "ISSUE_SUPPLEMENT_ENABLED_SINCE", "value": ENABLED}, ENABLED),
        (404, {"message": "Not Found"}, None),
        (403, {"message": "Forbidden"}, "error"),
        (500, {"message": "Server Error"}, "error"),
        (200, {"name": "ISSUE_SUPPLEMENT_ENABLED_SINCE", "value": ""}, "error"),
        (200, {"name": "ISSUE_SUPPLEMENT_ENABLED_SINCE", "value": None}, "error"),
        (200, {"name": "other", "value": ENABLED}, "error"),
    ],
)
def test_enabled_since_uses_http_status_and_validates_response(
    api: Any,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    payload: Any,
    expected: str | None,
) -> None:
    client = importlib.import_module("issues.github").GitHub("o/r")
    calls = []

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(
            args,
            0 if status == 200 else 1,
            f"HTTP/2.0 {status} response\n\n{json.dumps(payload)}",
            "HTTP failure" if status != 200 else "",
        )

    monkeypatch.setattr(client, "_run", run)
    if expected == "error":
        with pytest.raises(ValueError):
            api.read_enabled_since(client)
    else:
        assert api.read_enabled_since(client) == expected
    assert len(calls) == 1
    assert calls[0][-1] == "repos/o/r/actions/variables/ISSUE_SUPPLEMENT_ENABLED_SINCE"
    assert calls[0][:4] == ("api", "--include", "--method", "GET")


def test_network_failure_without_http_status_is_not_disabled(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = importlib.import_module("issues.github").GitHub("o/r")
    monkeypatch.setattr(
        client,
        "_run",
        lambda *a: subprocess.CompletedProcess(
            a, 1, "", "network failure (404 in proxy text)"
        ),
    )
    with pytest.raises(ValueError, match="missing HTTP response"):
        api.read_enabled_since(client)


def test_package_exports_module_and_workflow_constants(api: Any) -> None:
    package = importlib.import_module("issues")
    assert package.supplement_state is api
    assert package.read_enabled_since is api.read_enabled_since
    assert {
        "supplement:done",
        "supplement:failed",
        "supplement:skipped",
    } == api.SUPPLEMENT_FINAL_LABELS


EXTRACTION = "<!-- parent-improvement-extraction:v1 parent=2 proposal=3 candidates=I-2-a,I-2-b -->"


@pytest.mark.parametrize(
    "body",
    [
        "\n" + EXTRACTION,
        "前文\r\n" + EXTRACTION,
        "  " + EXTRACTION,
        EXTRACTION + "\n" + EXTRACTION,
        EXTRACTION.replace("v1", "v2"),
        EXTRACTION.replace("I-2-b", "I-3-b"),
        EXTRACTION.replace("I-2-b", "I-2-a"),
        EXTRACTION.replace("I-2-b", "I-2-0"),
    ],
)
def test_invalid_extraction_markers_stop_classification(api: Any, body: str) -> None:
    with pytest.raises(ValueError, match="improvement"):
        api.supplement_state(PARENT, ENABLED, ENABLED, body=body)


def test_extraction_marker_examples_do_not_exclude_an_ordinary_issue(api: Any) -> None:
    assert (
        api.supplement_state(PARENT, ENABLED, ENABLED, body=EXTRACTION) == "not_target"
    )
    for example in (
        f"~~~\n{EXTRACTION}\n~~~",
        f"<!--\n{EXTRACTION}",
        f"> {EXTRACTION}",
    ):
        assert api.supplement_state(PARENT, ENABLED, ENABLED, body=example) == "pending"
