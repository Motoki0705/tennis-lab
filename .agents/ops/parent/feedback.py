"""Publish and rotate feedback aggregates under a repository operation lock."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from issues.cli import GitHubHTTPError
from issues.creation import create_issue_once
from issues.evidence import FEEDBACK_LABEL, is_feedback_issue
from issues.feedback import (
    Period,
    Projection,
    empathy_spec,
    issue_draft,
    item_spec,
    marker,
    parse_period,
    period_at,
    project,
    render_event,
    render_issue,
)
from issues.format import PARENT_LABEL
from worker_logs.journal import atomic, decode

from .github import GitHubWriteError
from .policy import digest, nonempty, number, object_value

if TYPE_CHECKING:
    from .github import GitHub
    from .session import ParentSession

CLOSED_PREFIX = "<!-- parent-feedback-closed:v1 "


def lock_key(repo: str) -> str:
    return f"parent-feedback:{repo.casefold()}"


def now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Aggregate:
    period: Period
    number: int
    state: str
    body: str
    url: str
    publisher: str

    def fields(self) -> dict[str, Any]:
        return {
            "issue": self.number,
            "state": self.state,
            "url": self.url,
            **self.period.fields(),
        }


class Feedback:
    def __init__(self, gh: GitHub, directory: Path) -> None:
        self.gh = gh
        self.endpoint = f"repos/{gh.repo}/issues"
        self.receipts: Path = directory / FEEDBACK_LABEL / digest(gh.repo.casefold())

    def _aggregate(self, row: dict[str, Any]) -> Aggregate:
        issue = self.gh.identity(row)
        try:
            if not is_feedback_issue(row):
                raise ValueError("expected a parent feedback issue")
            body = row.get("body")
            if not isinstance(body, str):
                raise ValueError("feedback issue body must be text")
            period = parse_period(body)
            if row["state"] not in {"open", "closed"}:
                raise ValueError("unknown feedback issue state")
            publisher = nonempty(
                object_value(row.get("user")).get("login"), "feedback publisher"
            )
            return Aggregate(
                period,
                issue,
                row["state"],
                body,
                f"https://github.com/{self.gh.repo.casefold()}/issues/{issue}",
                publisher,
            )
        except ValueError as exc:
            raise ValueError(f"issue #{issue}: {exc}") from exc

    def _get(self, issue: int) -> Aggregate:
        found = self._aggregate(object_value(self.gh.get(f"{self.endpoint}/{issue}")))
        if found.number != issue:
            raise ValueError("feedback issue identity changed")
        return found

    def _index(self) -> dict[Period, Aggregate]:
        index: dict[Period, Aggregate] = {}
        # REST pagination covers closed issues and issues whose label was removed.
        for row in self.gh.rows(f"{self.endpoint}?state=all"):
            if "pull_request" in row or not is_feedback_issue(row):
                continue
            issue = self._aggregate(row)
            if issue.period in index:
                other = index[issue.period]
                raise ValueError(
                    f"duplicate feedback period {issue.period.start.isoformat()}: "
                    f"#{other.number} and #{issue.number}"
                )
            index[issue.period] = issue
        return index

    def _receipt_path(self, period: Period) -> Path:
        return self.receipts / f"{period.start.date()}.json"

    def _current(
        self, index: dict[Period, Aggregate], period: Period
    ) -> tuple[Aggregate | None, dict[str, Any]]:
        path = self._receipt_path(period)
        if path.is_symlink():
            raise ValueError("feedback receipt must not be a symlink")
        try:
            receipt = decode(path.read_bytes())
        except FileNotFoundError:
            receipt = {"draft": None, "attempted": False, "number": None}
        issue = index.get(period)
        if receipt["number"] is not None:
            known = number(receipt["number"])
            issue = issue or self._get(known)  # The all-issue listing can lag a POST.
            if issue.number != known or issue.period != period:
                raise ValueError(
                    "feedback issue no longer matches its creation receipt"
                )
        return issue, receipt

    def _create(
        self, period: Period, receipt: dict[str, Any], existing: Aggregate | None = None
    ) -> Aggregate:
        draft = receipt["draft"]
        if draft is None:
            draft = issue_draft(self.gh.repo, period)
        elif parse_period(draft["body"]) != period or draft["labels"] != [
            FEEDBACK_LABEL
        ]:
            raise ValueError("feedback creation receipt provenance mismatch")
        if existing is None and not receipt["attempted"]:
            detail = (
                f"{FEEDBACK_LABEL} label must be provisioned from .github/labels.yml"
            )
            try:
                label = object_value(
                    self.gh.get(f"repos/{self.gh.repo}/labels/{FEEDBACK_LABEL}")
                )
            except GitHubHTTPError as exc:
                if exc.status != 404:
                    raise
                raise ValueError(detail) from exc
            if label.get("name") != FEEDBACK_LABEL:
                raise ValueError(detail)
        path = self._receipt_path(period)
        try:
            response = create_issue_once(
                self.gh,
                draft=draft,
                receipt=receipt,
                matches=[{"number": existing.number}] if existing else [],
                save=lambda: atomic(path, receipt),
            )
        except GitHubWriteError as exc:
            if exc.creation_rejected:
                path.unlink()
            raise
        if existing is not None:
            return existing
        created = self._aggregate(response)
        if (
            created.period != period
            or created.state != "open"
            or {entry["name"] for entry in response["labels"]} != {FEEDBACK_LABEL}
        ):
            raise ValueError(
                "GitHub returned an unexpected feedback issue. Reconcile its receipt."
            )
        return created

    def _comments(self, issue: Aggregate) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = self.gh.rows(
            f"{self.endpoint}/{issue.number}/comments"
        )
        return rows

    @staticmethod
    def _project(issue: Aggregate, comments: list[dict[str, Any]]) -> Projection:
        return project(comments, issue_url=issue.url, publisher=issue.publisher)

    @staticmethod
    def _require_publisher(issue: Aggregate, login: str) -> None:
        if issue.publisher.casefold() != login.casefold():
            raise ValueError(
                f"feedback issue #{issue.number} was published by a different account"
            )

    def _refresh(self, issue: Aggregate, view: Projection) -> None:
        body = render_issue(self.gh.repo, issue.period, view.ranked())
        if body != issue.body:
            self.gh.write("PATCH", f"{self.endpoint}/{issue.number}", {"body": body})

    def _close(self, issue: Aggregate, login: str) -> None:
        self._require_publisher(issue, login)
        base = f"{self.endpoint}/{issue.number}"
        comments = self._comments(issue)
        self._refresh(issue, self._project(issue, comments))
        line = marker(CLOSED_PREFIX, issue.period.fields())
        if not any(
            (c.get("body") or "").partition("\n")[0] == line
            and ((c.get("user") or {}).get("login") or "").casefold()
            == login.casefold()
            for c in comments
        ):
            self.gh.write(
                "POST",
                f"{base}/comments",
                {
                    "body": line
                    + "\n\n集約期間が終了しました。記録した項目は引き続き取り組みの対象にできます。"
                },
            )
        self.gh.write("PATCH", base, {"state": "closed", "state_reason": "completed"})

    def rotate(
        self,
        current: datetime,
        *,
        dry_run: bool,
        close_expired: bool = True,
        index: dict[Period, Aggregate] | None = None,
    ) -> dict[str, Any]:
        period = period_at(current)
        index = self._index() if index is None else index
        expired = (
            [
                issue
                for _, issue in sorted(index.items())
                if issue.state == "open" and issue.period.end <= current
            ]
            if close_expired
            else []
        )
        issue, receipt = self._current(index, period)
        result: dict[str, Any] = {
            "closed": [],
            "created": None,
            "skipped": None
            if issue is None
            else {"issue": issue.number, "state": issue.state},
            "dry_run": dry_run,
        }
        if dry_run:
            uncertain = issue is None and receipt["attempted"]
            if uncertain:
                result["skipped"] = {"reason": "creation_outcome_unknown"}
            return {
                **result,
                "would_close": [old.number for old in expired],
                "would_create": period.fields()
                if issue is None and not uncertain
                else None,
            }
        if expired:
            login = self.gh.authenticated_login()
            for old in expired:
                self._close(old, login)
                result["closed"].append(old.number)
        if issue is None:
            result["created"] = self._create(period, receipt).number
        elif receipt["attempted"] and receipt["number"] is None:
            self._create(period, receipt, issue)
        return result

    def periods(self) -> dict[str, Any]:
        return {
            "periods": [
                {
                    **issue.fields(),
                    "item_count": len(
                        self._project(issue, self._comments(issue)).items
                    ),
                }
                for _, issue in sorted(self._index().items(), reverse=True)
            ]
        }

    def listing(self, issue: int | None = None) -> dict[str, Any]:
        selected: Aggregate | None
        if issue is not None:
            selected = self._get(issue)
            period = selected.period
        else:
            index = self._index()
            period = period_at(now())
            selected, _ = self._current(index, period)
            if selected is not None and selected.state != "open":
                raise ValueError(
                    f"Current feedback issue #{selected.number} is closed. Use feedback list --issue {selected.number}."
                )
        view = (
            self._project(selected, self._comments(selected))
            if selected
            else Projection({}, [])
        )
        return {
            **(selected.fields() if selected else {**period.fields(), "issue": None}),
            "snapshot": view.snapshot(self.gh.repo, period),
            "items": view.ranked(),
            "problems": view.problems,
        }

    @staticmethod
    def _require_open(issue: Aggregate, current: datetime) -> None:
        if issue.state != "open" or issue.period != period_at(current):
            raise ValueError(
                "only the current open feedback issue accepts observations"
            )

    @staticmethod
    def _item(view: Projection, item: int) -> dict[str, Any]:
        if item not in view.items:
            raise ValueError(f"Unknown feedback item {item}. Run feedback list again.")
        return view.items[item]

    def _append(
        self, session: ParentSession, issue: Aggregate, kind: str, data: dict[str, Any]
    ) -> dict[str, Any]:
        self._require_publisher(issue, session.login)
        body = render_event(kind, session.parent, data)
        session.public(body)
        if kind != "take":
            self._require_open(issue, now())
        session.owner()
        posted = self.gh.write(
            "POST", f"{self.endpoint}/{issue.number}/comments", {"body": body}
        )
        cid = number(posted.get("id"))
        # Include the acknowledged comment even when the list has not caught up.
        comments = [
            comment for comment in self._comments(issue) if comment["id"] != cid
        ]
        comments.append(posted)
        self._refresh(issue, self._project(issue, comments))
        return {
            "issue": issue.number,
            "comment_id": cid,
            "url": f"{issue.url}#issuecomment-{cid}",
        }

    def add(
        self, session: ParentSession, snapshot: str, value: object
    ) -> dict[str, Any]:
        spec = item_spec(value)
        session.public(spec)
        index = self._index()
        current = now()
        period = period_at(current)
        issue, _ = self._current(index, period)
        if issue:
            issue = self._get(issue.number)
            self._require_open(issue, current)
        view = (
            self._project(issue, self._comments(issue)) if issue else Projection({}, [])
        )
        if snapshot != view.snapshot(self.gh.repo, period):
            raise ValueError(
                "feedback snapshot changed. Run feedback list and compare the items again."
            )
        if issue is None:
            if period != period_at(now()):
                raise ValueError("Feedback period changed. Run feedback list again.")
            session.owner()
            created = self.rotate(
                current, dry_run=False, close_expired=False, index=index
            )["created"]
            issue = self._get(number(created))
        return self._append(session, issue, "item", {"spec": spec})

    def empathize(
        self, session: ParentSession, issue: int, item: int, value: object
    ) -> dict[str, Any]:
        spec = empathy_spec(value)
        selected = self._get(issue)
        self._require_open(selected, now())
        target = self._item(self._project(selected, self._comments(selected)), item)
        if session.parent == target["parent"]:
            raise ValueError(
                f"the reporting parent cannot empathize with its own item: {target['url']}"
            )
        for empathy in target["empathies"]:
            if empathy["parent"] == session.parent:
                raise ValueError(f"this parent already empathized: {empathy['url']}")
        return self._append(
            session, selected, "empathize", {"item": item, "spec": spec}
        )

    def take(
        self, session: ParentSession, issue: int, items: list[int]
    ) -> dict[str, Any]:
        parent = session.gh.issue(session.parent)
        if PARENT_LABEL not in {label["name"] for label in parent["labels"]}:
            raise ValueError(f"take requires {PARENT_LABEL} on the destination issue")
        selected = self._get(issue)
        view = self._project(selected, self._comments(selected))
        pending = [
            item
            for item in sorted(set(items))
            if session.parent not in self._item(view, item)["taken_by"]
        ]
        if not pending:
            self._require_publisher(selected, session.login)
            session.owner()
            self._refresh(selected, view)
            return {
                "issue": issue,
                "taken_by": session.parent,
                "items": items,
                "reused": True,
            }
        result = self._append(session, selected, "take", {"items": pending})
        return {**result, "taken_by": session.parent, "items": items}
