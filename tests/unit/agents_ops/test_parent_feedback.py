"""Feedback's period, comment projection, and CLI mutations without GitHub."""

from __future__ import annotations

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
    def get(self, endpoint: str, *, missing_parent: bool = False) -> object:
        if endpoint == "repos/o/r/labels/parent-feedback":
            return {"name": "parent-feedback"}
        return super().get(endpoint, missing_parent=missing_parent)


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

    def assign(parents: tuple[int, ...] = (1, 2)) -> None:
        with registry.Store(directory).locked() as store:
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
            common = ["--repo", "o/r", "--state-dir", str(directory)]
            if parent is not None:
                common += ["--parent", str(parent)]
            result = cli.main([*common, *args])
        capture = capsys.readouterr()
        assert result == expected, capture.err
        return json.loads(capture.out) if expected == 0 else capture.err

    return SimpleNamespace(gh=gh, invoke=invoke, assign=assign)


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


def test_rotate_recovers_failed_close_with_one_end_comment(
    entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    gh.issues[10] = aggregate()
    original = gh.write

    def interrupted(method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        if payload.get("state") == "closed":
            raise OSError("close interrupted")
        return original(method, endpoint, payload)

    with monkeypatch.context() as fault:
        fault.setattr(gh, "write", interrupted)
        assert "close interrupted" in entry.invoke(
            "feedback-rotate", "--now", SECOND, expected=2
        )
    assert gh.issues[10]["state"] == "open"
    assert entry.invoke("feedback-rotate", "--now", SECOND)["closed"] == [10]
    assert len(gh.comment_rows[10]) == 1


def test_duplicate_period_is_an_error_across_labels_and_states(entry: Any) -> None:
    entry.gh.issues.update(
        {10: aggregate(), 11: aggregate(11, state="closed", label=False)}
    )
    error = entry.invoke("feedback-rotate", "--now", SECOND, expected=2)
    assert "duplicate feedback period" in error and "#10 and #11" in error
    assert entry.gh.writes == []


def test_missing_period_is_not_recreated_after_an_ambiguous_post(
    entry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = entry.gh
    original = gh.write
    unseen = {}

    def lose_response(method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        row = original(method, endpoint, payload)
        unseen.update(row)
        del gh.issues[row["number"]]
        raise OSError("creation response lost")

    with monkeypatch.context() as fault:
        fault.setattr(gh, "write", lose_response)
        assert "creation response lost" in entry.invoke("feedback-rotate", expected=2)
    assert "outcome is unknown" in entry.invoke("feedback-rotate", expected=2)
    assert entry.invoke("feedback-rotate", "--dry-run")["would_create"] is None
    gh.issues[unseen["number"]] = unseen
    assert entry.invoke("feedback-rotate")["skipped"]["issue"] == unseen["number"]
    assert len(gh.writes) == 1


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
