"""Feedback's period, comment projection, and CLI mutations without GitHub."""

from __future__ import annotations

import fcntl
import importlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e.agents_ops.test_dispatcher_judgement import FakeGitHub, issue

FIRST = "2026-12-04T00:00:00+09:00"
SECOND = "2026-12-07T00:00:00+09:00"
THIRD = "2026-12-10T00:00:00+09:00"
FIRST_PERIOD = {"period_start": FIRST, "period_end": SECOND}
ISSUE_URL = "https://github.com/o/r/issues/10"
OBSERVATION = {
    "summary": "予約が重複する",
    "area": "dispatcher",
    "observation": "待機から再開すると既存の予約を再発行した。",
    "evidence": ["https://github.com/o/r/issues/1#issuecomment-12"],
    "impact": "同じIssueで二つの実装が進む。",
}
EMPATHY = {
    "evidence": ["https://github.com/o/r/pull/42"],
    "note": "別の再開でも再現した。",
}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / ".agents/ops")
    )
    return importlib.import_module("issues.feedback")


@pytest.mark.parametrize(
    "instant,start,end",
    [
        ("2026-12-03T15:00:00Z", FIRST, SECOND),
        ("2026-12-06T14:59:59.999999Z", FIRST, SECOND),
        ("2026-12-06T14:00:00-01:00", SECOND, "2026-12-10T00:00:00+09:00"),
        (
            "2027-01-02T22:00:00-08:00",
            "2027-01-03T00:00:00+09:00",
            "2027-01-06T00:00:00+09:00",
        ),
    ],
)
def test_periods_use_fixed_jst_boundaries(
    api: Any, instant: str, start: str, end: str
) -> None:
    assert api.period_at(datetime.fromisoformat(instant)).fields() == {
        "period_start": start,
        "period_end": end,
    }


@pytest.mark.parametrize("instant", ["2026-12-03T14:59:59Z", "2026-12-04T00:00:00"])
def test_period_rejects_pre_epoch_and_naive_time(api: Any, instant: str) -> None:
    with pytest.raises(ValueError):
        api.period_at(datetime.fromisoformat(instant))


def event(cid: int, kind: str, parent: int, **data: object) -> dict[str, Any]:
    payload = json.dumps({"kind": kind, "parent": parent, **data})
    return {
        "id": cid,
        "body": f"<!-- parent-feedback-event:v1 {payload} -->\n\n本文",
        "user": {"login": "operator"},
    }


def test_projection_keeps_distinct_observations_and_all_destinations(api: Any) -> None:
    rows = [
        event(12, "item", 6, spec={**OBSERVATION, "summary": "古い表示が残る"}),
        event(50, "item", 22, spec=OBSERVATION),
        event(52, "empathize", 21, item=50, spec=EMPATHY),
        event(
            53, "empathize", 21, item=50, spec={**EMPATHY, "evidence": ["duplicate"]}
        ),
        event(54, "empathize", 22, item=50, spec=EMPATHY),
        event(
            56,
            "empathize",
            30,
            item=50,
            spec={**EMPATHY, "evidence": ["https://github.com/o/r/issues/30"]},
        ),
        event(57, "empathize", 10, item=404, spec=EMPATHY),
        event(58, "take", 41, items=[50]),
        event(59, "take", 32, items=[50, 12]),
        {
            **event(60, "empathize", 31, item=50, spec=EMPATHY),
            "user": {"login": "unrelated"},
        },
        {
            "id": 61,
            "body": "<!-- parent-feedback-event:v1 {broken} -->",
            "user": {"login": "operator"},
        },
    ]
    view = api.project(reversed(rows), issue_url=ISSUE_URL, publisher="operator")
    assert [item["id"] for item in view.ranked()] == [50, 12]
    first = view.items[50]
    assert first["empathy_count"] == 2
    assert first["observed_parents"] == [21, 22, 30]
    assert first["taken_by"] == [32, 41]
    assert first["evidence"] == OBSERVATION["evidence"]
    assert [(e["parent"], e["evidence"], e["url"]) for e in first["empathies"]] == [
        (21, EMPATHY["evidence"], f"{ISSUE_URL}#issuecomment-52"),
        (30, ["https://github.com/o/r/issues/30"], f"{ISSUE_URL}#issuecomment-56"),
    ]
    assert {p["comment_id"] for p in view.problems} == {54, 57, 60, 61}
    assert view == api.project(rows, issue_url=ISSUE_URL, publisher="operator")


def test_snapshot_changes_for_observations_and_period_but_not_take(api: Any) -> None:
    def snapshot(rows: list[dict[str, Any]], instant: str = FIRST) -> str:
        view = api.project(rows, issue_url=ISSUE_URL, publisher="operator")
        return str(view.snapshot("o/r", api.period_at(datetime.fromisoformat(instant))))

    item = event(50, "item", 22, spec=OBSERVATION)
    empathy = event(52, "empathize", 21, item=50, spec=EMPATHY)
    take = event(58, "take", 41, items=[50])
    assert snapshot([item]) != snapshot([])
    assert snapshot([item, empathy]) != snapshot([item])
    assert snapshot([item, empathy, take]) == snapshot([empathy, item])
    assert snapshot([]) != snapshot([], SECOND)


def test_marker_keeps_quoted_html_inside_json(api: Any) -> None:
    spec = {**OBSERVATION, "observation": "入力に <!-- sample --> を含む。"}
    body = api.render_event("item", 22, {"spec": spec})
    assert body.splitlines()[0].count("-->") == 1
    view = api.project(
        [{"id": 50, "body": body, "user": {"login": "operator"}}],
        issue_url=ISSUE_URL,
        publisher="operator",
    )
    assert view.items[50]["observation"] == spec["observation"]


def aggregate(
    n: int = 10, *, state: str = "open", label: bool = True
) -> dict[str, Any]:
    return {
        **issue(
            n,
            body=f"<!-- parent-feedback:v1 {json.dumps(FIRST_PERIOD)} -->\n\n古い一覧",
            state=state,
            reason="completed" if state == "closed" else None,
            labels=("parent-feedback",) if label else (),
        ),
        "user": {"login": "operator"},
    }


class FeedbackGitHub(FakeGitHub):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_issues: set[int] = set()
        self.hidden_comments: set[int] = set()

    def get(self, endpoint: str, *, missing_parent: bool = False) -> object:
        if endpoint == "repos/o/r/labels/parent-feedback":
            return {"name": "parent-feedback"}
        value = super().get(endpoint, missing_parent=missing_parent)
        if isinstance(value, list):
            if endpoint.startswith("repos/o/r/issues?"):
                return [row for row in value if row["number"] not in self.hidden_issues]
            if endpoint.partition("?")[0].endswith("/comments"):
                return [row for row in value if row["id"] not in self.hidden_comments]
        return value


@pytest.fixture
def entry(
    api: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> SimpleNamespace:
    cli = importlib.import_module("parent.cli_impl")
    feedback = importlib.import_module("parent.feedback")
    registry = importlib.import_module("parent.state")
    directory = tmp_path / "state"
    shared_state = tmp_path / "xdg" / "tennis-lab-agents"
    monkeypatch.setenv("XDG_STATE_HOME", str(shared_state.parent))
    gh = FeedbackGitHub()
    for parent in (1, 2):
        gh.issues[parent] = issue(parent, labels=("issue:parent",))
    monkeypatch.setattr(cli, "GitHub", lambda *_args, **_kwargs: gh)
    monkeypatch.setattr(feedback, "now", lambda: datetime.fromisoformat(FIRST))
    for name in (
        "CLAUDE_CODE_SESSION_ID",
        "CODEX_SESSION_ID",
        "CODEX_THREAD_ID",
        "ANTIGRAVITY_CONVERSATION_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    def assign(
        parents: tuple[int, ...] = (1, 2), *, state_dir: Path = directory
    ) -> None:
        with registry.Store(state_dir).locked() as store:
            for n in parents:
                manual = n == 1
                store.parents[f"o/r#{n}"] = registry.start_fresh_assignment(
                    {},
                    f"codex:owner-{n}",
                    1,
                    origin="register" if manual else "dispatcher",
                    owner_mode="manual" if manual else "autonomous",
                )
            store.save()

    def invoke(
        *args: str,
        parent: int | None = None,
        identity: str = "",
        spec: dict[str, Any] | None = None,
        expected: int = 0,
        state_dir: Path = directory,
    ) -> Any:
        with monkeypatch.context() as env:
            if identity:
                env.setenv("CODEX_SESSION_ID", identity)
            if spec is not None:
                env.setattr(
                    sys,
                    "stdin",
                    io.TextIOWrapper(io.BytesIO(json.dumps(spec).encode())),
                )
            common = ["--repo", "o/r", "--state-dir", str(state_dir)]
            if parent is not None:
                common += ["--parent", str(parent)]
            result = cli.main([*common, *args])
        capture = capsys.readouterr()
        assert result == expected, capture.err
        return json.loads(capture.out) if capture.out else capture.err

    return SimpleNamespace(
        gh=gh, invoke=invoke, assign=assign, shared_state=shared_state
    )


def test_rotate_closes_old_issue_with_unprocessed_items_and_creates_one(
    entry: Any,
) -> None:
    gh = entry.gh
    gh.issues[10] = aggregate(label=False)
    gh.comment_rows[10] = [event(50, "item", 22, spec=OBSERVATION)]
    rotate = ("feedback-rotate", "--now", SECOND)

    preview = entry.invoke(*rotate, "--dry-run")
    assert preview["would_close"] == [10]
    assert preview["would_create"]["period_start"] == SECOND
    assert gh.writes == []

    result = entry.invoke(*rotate)
    assert result["closed"] == [10]
    created = result["created"]
    assert gh.issues[10]["state_reason"] == "completed"
    assert OBSERVATION["summary"] in gh.issues[10]["body"]
    assert (
        gh.issues[created]["title"] == "[親運用フィードバック] 2026-12-07〜2026-12-09"
    )
    assert gh.issues[created]["labels"] == [{"name": "parent-feedback"}]
    assert gh.issues[created]["body"].splitlines()[0] == (
        '<!-- parent-feedback:v1 {"period_start":"2026-12-07T00:00:00+09:00",'
        '"period_end":"2026-12-10T00:00:00+09:00"} -->'
    )
    assert gh.issues[10]["state"] == "closed"
    assert "parent-feedback-closed:v1 " in gh.comment_rows[10][-1]["body"]
    assert [call["endpoint"] for call in gh.writes] == [
        "repos/o/r/issues/10",
        "repos/o/r/issues/10/comments",
        "repos/o/r/issues/10",
        "repos/o/r/issues",
    ]
    assert entry.invoke(*rotate)["skipped"] == {"issue": created, "state": "open"}
    gh.issues[created].update(state="closed", state_reason="completed")
    assert entry.invoke(*rotate)["skipped"] == {"issue": created, "state": "closed"}
    assert len(gh.writes) == 4
    periods = entry.invoke("feedback", "periods")["periods"]
    assert [(row["issue"], row["item_count"]) for row in periods] == [
        (created, 0),
        (10, 1),
    ]


@pytest.mark.parametrize("lost_notice_response", [False, True])
def test_rotate_recovers_failed_close_with_one_end_comment(
    entry: Any, monkeypatch: pytest.MonkeyPatch, lost_notice_response: bool
) -> None:
    gh = entry.gh
    gh.issues[10] = aggregate()
    original = gh.write

    def interrupted(method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        if payload.get("state") == "closed":
            raise OSError("close interrupted")
        row = original(method, endpoint, payload)
        if lost_notice_response and endpoint.endswith("/comments"):
            raise OSError("notice response lost")
        return row

    with monkeypatch.context() as fault:
        fault.setattr(gh, "write", interrupted)
        first = entry.invoke("feedback-rotate", "--now", SECOND, expected=2)
    assert first["errors"][-1] == {
        "issue": 10,
        "operation": "close",
        "reason": "close interrupted",
    }
    if lost_notice_response:
        assert first["errors"][0]["operation"] == "close-notice"
    assert gh.issues[10]["state"] == "open"
    [notice] = gh.comment_rows[10]
    gh.hidden_comments.add(notice["id"])
    recovered = entry.invoke(
        "feedback-rotate", "--now", SECOND, expected=2 if lost_notice_response else 0
    )
    assert recovered["closed"] == [10]
    assert recovered["skipped"]["issue"] == first["created"]
    assert gh.comment_rows[10] == [notice]


def test_feedback_ignores_other_publishers_without_blocking_rotation(
    api: Any, entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    feedback = importlib.import_module("parent.feedback")
    monkeypatch.setattr(feedback, "now", lambda: datetime.fromisoformat(SECOND))
    gh.issues[10] = {**aggregate(), "user": {"login": "OPERATOR"}}
    gh.issues[11] = {**aggregate(11), "user": {"login": "other"}}
    gh.issues[12] = {
        **aggregate(12, label=False),
        "body": api.issue_draft("o/r", api.period_at(datetime.fromisoformat(SECOND)))[
            "body"
        ],
        "user": {"login": "other"},
    }
    gh.comment_rows[10] = [
        event(50, "item", 1, spec=OBSERVATION),
        {**event(51, "item", 2, spec=OBSERVATION), "user": {"login": "other"}},
    ]
    periods = entry.invoke("feedback", "periods")
    assert [(row["issue"], row["item_count"]) for row in periods["periods"]] == [
        (10, 1)
    ]
    listing = entry.invoke("feedback", "list")
    assert listing["issue"] is None and listing["items"] == []
    denied = entry.invoke("feedback", "list", "--issue", "12")
    assert denied["issue"] is None and denied["snapshot"] is None
    assert denied["items"] == [] and [p["issue"] for p in denied["problems"]] == [12]
    trusted = entry.invoke("feedback", "list", "--issue", "10")
    assert [item["id"] for item in trusted["items"]] == [50]
    assert [p["comment_id"] for p in trusted["problems"]] == [51]
    preview = entry.invoke("feedback-rotate", "--dry-run")
    assert preview["would_close"] == [10]
    assert preview["would_create"]["period_start"] == SECOND
    assert gh.writes == []
    result = entry.invoke("feedback-rotate")
    assert result["closed"] == [10] and result["created"] not in {None, 11, 12}
    assert [gh.issues[n]["state"] for n in (11, 12)] == ["open", "open"]
    for output in (periods, listing, preview, result):
        assert {p["issue"] for p in output["problems"] if "comment_id" not in p} == {
            11,
            12,
        }


def test_rotate_bounds_the_rendered_preview_and_preserves_all_comments(
    entry: Any,
) -> None:
    gh = entry.gh
    gh.issues[10] = aggregate()
    comments = [
        event(
            cid,
            "item",
            1,
            spec={**OBSERVATION, "summary": f"項目{cid} " + "長<|" * 1800},
        )
        for cid in range(51, 59)
    ] + [event(60, "empathize", 2, item=58, spec=EMPATHY)]
    gh.comment_rows[10] = list(comments)

    result = entry.invoke("feedback-rotate", "--now", SECOND)
    assert result["closed"] == [10]
    body = gh.issues[10]["body"]
    body_bytes = len(body.encode("utf-8"))
    assert body_bytes <= 48_000
    assert body.index("#issuecomment-58") < body.index("#issuecomment-51")
    shown = body.count("#issuecomment-")
    assert 1 < shown < 8 and f"{8 - shown}件" in body and "feedback list" in body
    assert gh.comment_rows[10][:-1] == comments
    listing = entry.invoke("feedback", "list", "--issue", "10")
    assert [item["id"] for item in listing["items"]] == [58, *range(51, 58)]
    assert listing["items"][0]["empathies"][0]["evidence"] == EMPATHY["evidence"]


@pytest.mark.parametrize("operation", ["list-comments", "refresh-body", "close-notice"])
def test_rotate_closes_and_creates_even_when_comment_or_body_operation_fails(
    entry: Any, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    gh = entry.gh
    gh.issues[10] = aggregate()
    gh.comment_rows[10] = [event(50, "item", 1, spec=OBSERVATION)]
    get = gh.get
    write = gh.write
    message = f"{operation} rejected by GitHub"

    def deny_get(endpoint: str, *, missing_parent: bool = False) -> object:
        if operation == "list-comments" and endpoint.partition("?")[0].endswith(
            "/10/comments"
        ):
            error_type = importlib.import_module("issues.cli").GitHubHTTPError
            raise error_type(endpoint, 503, message)
        return get(endpoint, missing_parent=missing_parent)

    def reject_write(method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        if (
            operation == "refresh-body" and method == "PATCH" and "body" in payload
        ) or (
            operation == "close-notice"
            and method == "POST"
            and endpoint.endswith("/comments")
        ):
            error_type = importlib.import_module("parent.github").GitHubWriteError
            raise error_type(message, status=422)
        return write(method, endpoint, payload)

    monkeypatch.setattr(gh, "get", deny_get)
    monkeypatch.setattr(gh, "write", reject_write)
    result = entry.invoke("feedback-rotate", "--now", SECOND, expected=2)
    assert result["closed"] == [10] and gh.issues[10]["state"] == "closed"
    assert gh.issues[10]["state_reason"] == "completed"
    [error] = result["errors"]
    assert error["issue"] == 10 and error["operation"] == operation
    assert message in error["reason"]
    assert gh.issues[result["created"]]["state"] == "open"
    assert gh.comment_rows[10][0]["id"] == 50
    assert len(gh.comment_rows[10]) == (2 if operation == "refresh-body" else 1)


@pytest.mark.parametrize("current_exists", [False, True])
def test_invalid_trusted_period_blocks_current_writes_but_known_issues_close(
    api: Any, entry: Any, monkeypatch: pytest.MonkeyPatch, current_exists: bool
) -> None:
    gh = entry.gh
    feedback = importlib.import_module("parent.feedback")
    monkeypatch.setattr(feedback, "now", lambda: datetime.fromisoformat(THIRD))
    entry.assign()
    gh.issues[10] = aggregate()
    if current_exists:
        gh.issues[12] = {
            **aggregate(12),
            "body": api.issue_draft(
                "o/r", api.period_at(datetime.fromisoformat(THIRD))
            )["body"],
        }
        gh.comment_rows[12] = [event(50, "item", 2, spec=OBSERVATION)]
    old_snapshot = entry.invoke("feedback", "list")["snapshot"]
    gh.issues[11] = {
        **aggregate(11, state="closed"),
        "body": "<!-- parent-feedback:v1 {broken} -->",
    }

    periods = entry.invoke("feedback", "periods")
    assert [period["issue"] for period in periods["periods"]] == (
        [12, 10] if current_exists else [10]
    )
    listing = entry.invoke("feedback", "list")
    assert listing["issue"] == (12 if current_exists else None)
    assert listing["snapshot"] is None
    invalid = entry.invoke("feedback", "list", "--issue", "11")
    assert invalid["snapshot"] is None and invalid["problems"] == listing["problems"]
    preview = entry.invoke("feedback-rotate", "--dry-run")
    assert preview["would_close"] == [10] and preview["would_create"] is None
    error = entry.invoke(
        "feedback",
        "add",
        "--snapshot",
        old_snapshot,
        "--spec",
        "-",
        parent=1,
        identity="owner-1",
        spec=OBSERVATION,
        expected=2,
    )
    assert "#11" in error and "current period" in error
    if current_exists:
        error = entry.invoke(
            "feedback",
            "empathize",
            "--issue",
            "12",
            "--item",
            "50",
            "--spec",
            "-",
            parent=1,
            identity="owner-1",
            spec=EMPATHY,
            expected=2,
        )
        assert "#11" in error and "current period" in error
    assert gh.writes == []

    result = entry.invoke("feedback-rotate", expected=2)
    assert result["closed"] == [10] and result["created"] is None
    assert gh.issues[10]["state"] == "closed"
    assert result["skipped"]["reason"] == "current_period_unconfirmed"
    for output in (periods, listing, preview, result):
        [problem] = output["problems"]
        assert problem["issue"] == 11 and problem["reason"]
    gh.issues[11]["body"] = api.issue_draft(
        "o/r", api.period_at(datetime.fromisoformat(SECOND))
    )["body"]
    ready = entry.invoke("feedback", "list")
    assert ready["snapshot"] is not None and ready["problems"] == []
    resumed = entry.invoke("feedback-rotate")
    if current_exists:
        assert resumed["skipped"]["issue"] == 12
    else:
        assert gh.issues[resumed["created"]]["state"] == "open"


def test_malformed_issue_in_creation_receipt_does_not_block_closing(
    entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    feedback = importlib.import_module("parent.feedback")
    monkeypatch.setattr(feedback, "now", lambda: datetime.fromisoformat(SECOND))
    created = entry.invoke("feedback-rotate")["created"]
    gh.issues[10] = aggregate()
    gh.issues[created]["body"] = "壊れた期間マーカー"
    gh.hidden_issues.add(created)
    result = entry.invoke("feedback-rotate", expected=2)
    assert result["closed"] == [10] and result["created"] is None
    assert result["problems"][0]["issue"] == created
    assert gh.issues[created]["state"] == "open"
    listing = entry.invoke("feedback", "list")
    assert listing["snapshot"] is None and listing["problems"] == result["problems"]


def test_duplicate_period_is_an_error_across_labels_and_states(entry: Any) -> None:
    entry.gh.issues.update(
        {10: aggregate(), 11: aggregate(11, state="closed", label=False)}
    )
    error = entry.invoke("feedback-rotate", "--now", SECOND, expected=2)
    assert "duplicate feedback period" in error and "#10 and #11" in error
    assert entry.gh.writes == []


def test_missing_period_is_not_recreated_after_an_ambiguous_post(
    entry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    original = gh.write
    unseen = {}

    def lose_response(method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        row = original(method, endpoint, payload)
        unseen.update(row)
        del gh.issues[row["number"]]
        raise OSError("creation response lost")

    parent_registry = tmp_path / "parent-registry"
    entry.assign(state_dir=parent_registry)
    snapshot = entry.invoke("feedback", "list")["snapshot"]
    with monkeypatch.context() as fault:
        fault.setattr(gh, "write", lose_response)
        result = entry.invoke("feedback-rotate", expected=2)
    error = entry.invoke(
        "feedback",
        "add",
        "--snapshot",
        snapshot,
        "--spec",
        "-",
        parent=1,
        identity="owner-1",
        spec=OBSERVATION,
        expected=2,
        state_dir=parent_registry,
    )
    assert "outcome is unknown" in error
    assert result["errors"][0]["reason"] == "creation response lost"
    assert entry.invoke("feedback-rotate", "--dry-run")["would_create"] is None
    gh.issues[unseen["number"]] = unseen
    assert entry.invoke("feedback-rotate")["skipped"]["issue"] == unseen["number"]
    assert len(gh.writes) == 1


def test_timer_and_add_share_lock_and_receipt_across_registries(
    entry: Any, tmp_path: Path
) -> None:
    gh = entry.gh
    parent_registry = tmp_path / "parent-registry"
    entry.assign(state_dir=parent_registry)
    snapshot = entry.invoke("feedback", "list", state_dir=parent_registry)["snapshot"]
    observed_locks: list[Path] = []

    def check_locked(endpoint: str) -> None:
        if endpoint.startswith("repos/o/r/issues?"):
            [lock] = list((entry.shared_state / "parent-feedback").glob("*/*.lock"))
            with lock.open("rb") as stream, pytest.raises(BlockingIOError):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            observed_locks.append(lock)

    gh.on_get = check_locked
    created = entry.invoke("feedback-rotate")["created"]
    gh.hidden_issues.add(created)  # The issue is accessible by ID before listing it.
    posted = entry.invoke(
        "feedback",
        "add",
        "--snapshot",
        snapshot,
        "--spec",
        "-",
        parent=1,
        identity="owner-1",
        spec=OBSERVATION,
        state_dir=parent_registry,
    )
    assert len(observed_locks) == 2 and observed_locks[0] == observed_locks[1]
    assert posted["issue"] == created
    assert sum(call["endpoint"] == "repos/o/r/issues" for call in gh.writes) == 1


@pytest.mark.parametrize(
    "args,spec",
    [
        (("add", "--snapshot", "old", "--spec", "-"), OBSERVATION),
        (("empathize", "--issue", "10", "--item", "50", "--spec", "-"), EMPATHY),
        (("take", "--issue", "10", "--items", "50"), None),
    ],
)
def test_feedback_writes_require_assigned_session(
    entry: Any, args: tuple[str, ...], spec: dict[str, Any] | None
) -> None:
    entry.gh.issues[10] = aggregate()
    entry.assign()
    error = entry.invoke(
        "feedback", *args, parent=1, identity="other-session", spec=spec, expected=2
    )
    assert "別セッション" in error
    assert entry.gh.writes == []


def test_invalid_evidence_is_rejected_before_creation(entry: Any) -> None:
    entry.assign()
    available = entry.invoke("feedback", "list")
    error = entry.invoke(
        "feedback",
        "add",
        "--snapshot",
        available["snapshot"],
        "--spec",
        "-",
        parent=1,
        identity="owner-1",
        spec={**OBSERVATION, "evidence": []},
        expected=2,
    )
    assert "evidence must be a nonempty list" in error
    assert entry.gh.writes == []


def test_manual_and_autonomous_feedback_share_snapshot_and_parent_numbers(
    entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry.assign()
    feedback = importlib.import_module("parent.feedback")
    monkeypatch.setattr(feedback, "now", lambda: datetime.fromisoformat(SECOND))
    entry.gh.issues[9] = aggregate(9)
    present = entry.invoke("feedback", "list")
    assert present["issue"] is None and present["items"] == []
    add = ("feedback", "add", "--snapshot", present["snapshot"], "--spec", "-")
    posted = entry.invoke(*add, parent=1, identity="owner-1", spec=OBSERVATION)
    issue_number, cid = posted["issue"], posted["comment_id"]
    assert entry.gh.issues[9]["state"] == "open"  # Only rotate closes expired periods.
    error = entry.invoke(
        *add, parent=2, identity="owner-2", spec=OBSERVATION, expected=2
    )
    assert "feedback snapshot changed" in error
    empathize = (
        "feedback",
        "empathize",
        "--issue",
        str(issue_number),
        "--item",
        str(cid),
        "--spec",
        "-",
    )
    error = entry.invoke(
        *empathize, parent=1, identity="owner-1", spec=EMPATHY, expected=2
    )
    assert posted["url"] in error

    before = entry.invoke("feedback", "list")["snapshot"]
    second = entry.invoke(*empathize, parent=2, identity="owner-2", spec=EMPATHY)
    error = entry.invoke(
        *empathize, parent=2, identity="owner-2", spec=EMPATHY, expected=2
    )
    assert second["url"] in error
    listing = entry.invoke("feedback", "list")
    [item] = listing["items"]
    assert item["empathy_count"] == 1 and item["observed_parents"] == [1, 2]
    assert item["empathies"][0]["evidence"] == EMPATHY["evidence"]
    assert listing["snapshot"] != before
    assert "| 1 | #1, #2 |" in entry.gh.issues[issue_number]["body"]
    assert len(entry.gh.comment_rows[issue_number]) == 2


@pytest.mark.parametrize("kind", ["add", "empathize", "take"])
def test_prior_comment_missing_from_listing_blocks_writes_and_snapshot(
    entry: Any, tmp_path: Path, kind: str
) -> None:
    gh = entry.gh
    other_registry = tmp_path / "autonomous-registry"
    entry.assign((1,))
    entry.assign((2,), state_dir=other_registry)
    gh.issues[10] = aggregate()
    gh.comment_rows[10] = [event(50, "item", 2, spec=OBSERVATION)]
    old = entry.invoke("feedback", "list")["snapshot"]
    add = ("add", "--snapshot", old, "--spec", "-")
    args, spec = {
        "add": (add, OBSERVATION),
        "empathize": (
            ("empathize", "--issue", "10", "--item", "50", "--spec", "-"),
            EMPATHY,
        ),
        "take": (("take", "--issue", "10", "--items", "50"), None),
    }[kind]
    gh.hidden_comments.add(51)
    posted = entry.invoke("feedback", *args, parent=1, identity="owner-1", spec=spec)
    assert posted["comment_id"] == 51
    listing = entry.invoke("feedback", "list", state_dir=other_registry)
    writes_before = list(gh.writes)
    for operation, input_spec in ((add, OBSERVATION), (args, spec)):
        error = entry.invoke(
            "feedback",
            *operation,
            parent=2,
            identity="owner-2",
            spec=input_spec,
            state_dir=other_registry,
            expected=2,
        )
        assert "feedback list" in error and "51" in error
    assert gh.writes == writes_before
    assert listing["pending_comment_ids"] == [51] and listing["snapshot"] is None

    gh.hidden_comments.clear()
    ready = entry.invoke("feedback", "list", state_dir=other_registry)
    assert ready["pending_comment_ids"] == []
    assert (old == ready["snapshot"]) == (kind == "take")
    assert ready["snapshot"] is not None
    assert (
        entry.invoke(
            "feedback",
            "add",
            "--snapshot",
            ready["snapshot"],
            "--spec",
            "-",
            parent=2,
            identity="owner-2",
            spec=OBSERVATION,
            state_dir=other_registry,
        )["comment_id"]
        == 52
    )


def test_lost_feedback_post_response_blocks_all_writes_until_reconciled(
    entry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    other_registry = tmp_path / "autonomous-registry"
    entry.assign((1,))
    entry.assign((2,), state_dir=other_registry)
    gh.issues[10] = aggregate()
    gh.comment_rows[10] = [event(50, "item", 1, spec=OBSERVATION)]
    old_snapshot = entry.invoke("feedback", "list")["snapshot"]
    add = ("add", "--snapshot", old_snapshot, "--spec", "-")
    new_spec = {**OBSERVATION, "summary": "応答が失われた観測"}
    original = gh.write

    def lose_response(method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        row = original(method, endpoint, payload)
        if endpoint.endswith("/comments"):
            gh.hidden_comments.add(row["id"])
            raise OSError("event response lost")
        return row

    with monkeypatch.context() as fault:
        fault.setattr(gh, "write", lose_response)
        error = entry.invoke(
            "feedback",
            *add,
            parent=1,
            identity="owner-1",
            spec=new_spec,
            expected=2,
        )
    assert "event response lost" in error
    posted = gh.comment_rows[10][-1]
    gh.comment_rows[10].append({**posted, "id": 52, "user": {"login": "other"}})

    for args, parent, state_dir, spec in (
        (add, 1, None, new_spec),
        (add, 2, other_registry, new_spec),
        (
            ("empathize", "--issue", "10", "--item", "50", "--spec", "-"),
            2,
            other_registry,
            EMPATHY,
        ),
        (("take", "--issue", "10", "--items", "50"), 2, other_registry, None),
    ):
        error = entry.invoke(
            "feedback",
            *args,
            parent=parent,
            identity=f"owner-{parent}",
            spec=spec,
            expected=2,
            **({"state_dir": state_dir} if state_dir else {}),
        )
        assert "outcome is unknown" in error and "feedback list" in error
    assert len(gh.writes) == 1
    pending = entry.invoke("feedback", "list", state_dir=other_registry)
    assert pending["snapshot"] is None and pending["pending_comment_ids"] == []
    payload = json.loads(
        posted["body"]
        .splitlines()[0]
        .removeprefix("<!-- parent-feedback-event:v1 ")
        .removesuffix(" -->")
    )
    nonce = payload["nonce"]
    assert len(nonce) == 32 and pending["pending_comment_nonce"] == nonce

    gh.hidden_comments.clear()
    ready = entry.invoke("feedback", "list", state_dir=other_registry)
    assert ready["pending_comment_nonce"] is None and [
        i["id"] for i in ready["items"]
    ] == [50, 51]
    assert ready["snapshot"] != old_snapshot
    error = entry.invoke(
        "feedback", *add, parent=1, identity="owner-1", spec=new_spec, expected=2
    )
    assert "snapshot changed" in error and len(gh.writes) == 1

    gh.hidden_comments.add(51)
    delayed_again = entry.invoke("feedback", "list")
    assert delayed_again["pending_comment_ids"] == [51]
    assert delayed_again["pending_comment_nonce"] is None
    gh.hidden_comments.clear()
    resumed = entry.invoke(
        "feedback",
        "add",
        "--snapshot",
        ready["snapshot"],
        "--spec",
        "-",
        parent=2,
        identity="owner-2",
        state_dir=other_registry,
        spec={**OBSERVATION, "summary": "別の観測"},
    )
    assert resumed["comment_id"] == 53
    assert [item["id"] for item in entry.invoke("feedback", "list")["items"]] == [
        50,
        51,
        53,
    ]


def test_definitive_feedback_post_rejection_releases_the_attempt(
    entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    gh.issues[10] = aggregate()
    entry.assign((1,))
    snapshot = entry.invoke("feedback", "list")["snapshot"]
    add = ("feedback", "add", "--snapshot", snapshot, "--spec", "-")

    def reject(_method: str, _endpoint: str, _payload: dict[str, Any]) -> Any:
        error_type = importlib.import_module("parent.github").GitHubWriteError
        raise error_type("comment rejected", status=422)

    with monkeypatch.context() as fault:
        fault.setattr(gh, "write", reject)
        error = entry.invoke(
            *add, parent=1, identity="owner-1", spec=OBSERVATION, expected=2
        )
    assert "comment rejected" in error and gh.comment_rows == {}
    assert entry.invoke("feedback", "list")["snapshot"] == snapshot
    assert (
        entry.invoke(*add, parent=1, identity="owner-1", spec=OBSERVATION)["comment_id"]
        == 1
    )


def test_empathize_rejects_expired_aggregate_before_timer_close(
    entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    feedback = importlib.import_module("parent.feedback")
    monkeypatch.setattr(feedback, "now", lambda: datetime.fromisoformat(SECOND))
    entry.assign()
    entry.gh.issues[10] = aggregate()
    entry.gh.comment_rows[10] = [event(50, "item", 22, spec=OBSERVATION)]
    error = entry.invoke(
        "feedback",
        "empathize",
        "--issue",
        "10",
        "--item",
        "50",
        "--spec",
        "-",
        parent=1,
        identity="owner-1",
        spec=EMPATHY,
        expected=2,
    )
    assert "current open feedback issue" in error
    assert entry.gh.writes == []


@pytest.mark.parametrize("state", ["open", "closed"])
def test_take_keeps_both_destinations_on_open_or_closed_aggregate(
    entry: Any, state: str
) -> None:
    entry.assign()
    entry.gh.issues[10] = aggregate(state=state)
    entry.gh.comment_rows[10] = [event(50, "item", 22, spec=OBSERVATION)]
    take = ("feedback", "take", "--issue", "10", "--items", "50")
    entry.invoke(*take, parent=1, identity="owner-1")
    assert entry.invoke(*take, parent=1, identity="owner-1")["reused"]
    entry.invoke(*take, parent=2, identity="owner-2")
    view = entry.invoke("feedback", "list", "--issue", "10")
    assert view["items"][0]["taken_by"] == [1, 2]
    assert "| #1, #2 |" in entry.gh.issues[10]["body"]
    assert entry.gh.issues[10]["state"] == state
    assert len(entry.gh.comment_rows[10]) == 3


def test_consistency_reports_feedback_role_and_relationship_collisions(
    api: Any,
) -> None:
    consistency = importlib.import_module("issues.consistency")
    clean = consistency.Issue(
        10,
        "[親運用フィードバック] 2026-12-04〜2026-12-06",
        aggregate()["body"],
        frozenset({"parent-feedback"}),
    )
    assert consistency.check_consistency({10: clean}) == ()
    mislabelled = consistency.Issue(
        10, clean.title, clean.body, frozenset({"issue:child"}), parent=20
    )
    codes = {
        problem.code for problem in consistency.check_consistency({10: mislabelled})
    }
    assert {"label.feedback", "relationship.feedback"} <= codes
    assert "label.child" not in codes and "body" not in codes
