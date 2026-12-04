"""Publish and rotate feedback aggregates under a repository operation lock."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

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
from lib.state_files import read_state_text, state_root
from worker_logs.journal import atomic, decode, locked

from .feedback_comments import CommentReceipt, PendingComment
from .github import GitHubWriteError
from .policy import digest, number, object_value

if TYPE_CHECKING:
    from .github import GitHub
    from .session import ParentSession

CLOSED_PREFIX = "<!-- parent-feedback-closed:v1 "


class PublisherMismatch(ValueError):
    """A feedback candidate did not come from the authenticated account."""


class InvalidPeriodMarker(ValueError):
    def __init__(self, issue: int, reason: str) -> None:
        self.issue = issue
        super().__init__(f"issue #{issue}: invalid feedback period marker ({reason})")


def _from_publisher(row: dict[str, Any], publisher: str) -> bool:
    user = row.get("user")
    login = user.get("login") if isinstance(user, dict) else None
    return isinstance(login, str) and login.casefold() == publisher


def _comment_marker(row: dict[str, Any]) -> str:
    body = row.get("body")
    return body.partition("\n")[0] if isinstance(body, str) else ""


def now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Aggregate:
    period: Period
    number: int
    state: str
    body: str
    url: str

    def fields(self) -> dict[str, Any]:
        return {
            "issue": self.number,
            "state": self.state,
            "url": self.url,
            **self.period.fields(),
        }


@dataclass
class PeriodIndex:
    issues: dict[Period, Aggregate] = field(default_factory=dict)
    problems: list[dict[str, Any]] = field(default_factory=list)
    unresolved_issues: set[int] = field(default_factory=set)

    def record_invalid_period(self, exc: InvalidPeriodMarker) -> None:
        self.unresolved_issues.add(exc.issue)
        self.problems.append({"issue": exc.issue, "reason": str(exc)})

    def current_error(self) -> str:
        issues = ", ".join(f"#{issue}" for issue in sorted(self.unresolved_issues))
        return (
            "Cannot confirm a unique current period. Reconcile the period markers "
            f"on {issues}. Run feedback periods for details."
        )


class Feedback:
    def __init__(self, gh: GitHub) -> None:
        self.gh = gh
        self.endpoint = f"repos/{gh.repo}/issues"
        self.directory = state_root() / FEEDBACK_LABEL / digest(gh.repo.casefold())

    def operation(self) -> AbstractContextManager[None]:
        return locked(self.directory / "operation.lock")

    @cached_property
    def publisher(self) -> str:
        return self.gh.authenticated_login().casefold()

    def _aggregate(self, row: dict[str, Any], publisher: str) -> Aggregate:
        issue = self.gh.identity(row)
        if not is_feedback_issue(row):
            raise ValueError(f"issue #{issue}: expected a parent feedback issue")
        if not _from_publisher(row, publisher):
            raise PublisherMismatch(
                f"feedback issue #{issue} was published by a different account"
            )
        try:
            body = row.get("body")
            if not isinstance(body, str):
                raise ValueError("feedback issue body must be text")
            period = parse_period(body)
        except (ValueError, OverflowError, RecursionError) as exc:
            raise InvalidPeriodMarker(issue, str(exc)) from exc
        if row["state"] not in {"open", "closed"}:
            raise ValueError(f"issue #{issue}: unknown feedback issue state")
        return Aggregate(
            period,
            issue,
            row["state"],
            body,
            f"https://github.com/{self.gh.repo.casefold()}/issues/{issue}",
        )

    def _get(self, issue: int) -> Aggregate:
        row = object_value(self.gh.get(f"{self.endpoint}/{issue}"))
        found = self._aggregate(row, self.publisher)
        if found.number != issue:
            raise ValueError("feedback issue identity changed")
        return found

    def _index(self) -> PeriodIndex:
        publisher = self.publisher
        index = PeriodIndex()
        # REST pagination covers closed issues and issues whose label was removed.
        for row in self.gh.rows(f"{self.endpoint}?state=all"):
            if "pull_request" in row or not is_feedback_issue(row):
                continue
            try:
                issue = self._aggregate(row, publisher)
            except PublisherMismatch as exc:
                index.problems.append({"issue": row["number"], "reason": str(exc)})
                continue
            except InvalidPeriodMarker as exc:
                index.record_invalid_period(exc)
                continue
            if issue.period in index.issues:
                other = index.issues[issue.period]
                raise ValueError(
                    f"duplicate feedback period {issue.period.start.isoformat()}: "
                    f"#{other.number} and #{issue.number}"
                )
            index.issues[issue.period] = issue
        return index

    def _receipt_path(self, period: Period) -> Path:
        return self.directory / f"{period.start.date()}.json"

    def _current(
        self, index: PeriodIndex, period: Period
    ) -> tuple[Aggregate | None, dict[str, Any] | None]:
        issue = index.issues.get(period)
        # Neither a label nor an open/closed state establishes the period.
        if index.unresolved_issues:
            return issue, None
        path = self._receipt_path(period)
        try:
            receipt = decode(read_state_text(path))
        except FileNotFoundError:
            receipt = {"draft": None, "attempted": False, "number": None}
        if receipt["number"] is not None:
            known = number(receipt["number"])
            try:
                # The all-issue listing can lag a POST.
                issue = issue or self._get(known)
            except InvalidPeriodMarker as exc:
                index.record_invalid_period(exc)
                return None, None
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
        created = self._aggregate(response, self.publisher)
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

    def _project(self, issue: Aggregate, comments: list[dict[str, Any]]) -> Projection:
        return project(comments, issue_url=issue.url, publisher=self.publisher)

    def _comment_receipt(self, issue: Aggregate) -> CommentReceipt:
        return CommentReceipt.read(self.directory / f"comments-{issue.number}.json")

    def _reconcile_comments(
        self, issue: Aggregate, comments: list[dict[str, Any]]
    ) -> CommentReceipt:
        receipt = self._comment_receipt(issue)
        pending = receipt.pending
        if pending is not None:
            matches = [
                comment
                for comment in comments
                if _from_publisher(comment, self.publisher)
                and digest(_comment_marker(comment)) == pending.marker_digest
            ]
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple comments on issue #{issue.number} match the pending feedback post."
                )
            if matches:
                receipt.confirm(number(matches[0].get("id")))
        return receipt

    @staticmethod
    def _missing_comments(
        receipt: CommentReceipt, comments: list[dict[str, Any]]
    ) -> list[int]:
        return sorted(receipt.ids - {row.get("id") for row in comments})

    def _require_visible(
        self, issue: Aggregate, comments: list[dict[str, Any]]
    ) -> None:
        receipt = self._reconcile_comments(issue, comments)
        if receipt.pending is not None:
            raise ValueError(
                f"Feedback comment outcome is unknown on issue #{issue.number} "
                f"(nonce {receipt.pending.nonce}). Run feedback list to reconcile the post."
            )
        missing = self._missing_comments(receipt, comments)
        if missing:
            raise ValueError(
                f"Feedback comments {missing} are missing from issue #{issue.number}'s listing. "
                "Run feedback list again and compare the items before writing."
            )

    def _refresh(self, issue: Aggregate, view: Projection) -> None:
        body = render_issue(self.gh.repo, issue.period, view.ranked())
        if body != issue.body:
            self.gh.write("PATCH", f"{self.endpoint}/{issue.number}", {"body": body})

    def _post_closing_notice(
        self, issue: Aggregate, comments: list[dict[str, Any]]
    ) -> None:
        receipt = self._comment_receipt(issue)
        if receipt.notice == "posted":
            return
        line = marker(CLOSED_PREFIX, issue.period.fields())
        if any(
            _comment_marker(c) == line and _from_publisher(c, self.publisher)
            for c in comments
        ):
            receipt.notice = "posted"
            receipt.save()
            return
        if receipt.notice == "pending":
            raise ValueError("prior feedback closing notice outcome is unknown")
        receipt.notice = "pending"
        receipt.save()
        try:
            posted = self.gh.write(
                "POST",
                f"{self.endpoint}/{issue.number}/comments",
                {
                    "body": line
                    + "\n\n集約期間が終了しました。記録した項目は引き続き取り組みの対象にできます。"
                },
            )
        except GitHubWriteError as exc:
            if exc.creation_rejected:
                receipt.notice = "unposted"
                receipt.save()
            raise
        if _comment_marker(posted) != line or not _from_publisher(
            posted, self.publisher
        ):
            raise ValueError("feedback closing notice response does not match the post")
        receipt.notice = "posted"
        receipt.save()

    def _close(self, issue: Aggregate, errors: list[dict[str, Any]]) -> None:
        # These are best-effort updates. A failed read cannot authorize a notice
        # POST, but none of these steps may keep the expired issue open.
        try:
            comments = self._comments(issue)
        except Exception as exc:
            errors.append(
                {
                    "issue": issue.number,
                    "operation": "list-comments",
                    "reason": str(exc),
                }
            )
        else:
            try:
                self._require_visible(issue, comments)
                self._refresh(issue, self._project(issue, comments))
            except Exception as exc:
                errors.append(
                    {
                        "issue": issue.number,
                        "operation": "refresh-body",
                        "reason": str(exc),
                    }
                )
            try:
                self._post_closing_notice(issue, comments)
            except Exception as exc:
                errors.append(
                    {
                        "issue": issue.number,
                        "operation": "close-notice",
                        "reason": str(exc),
                    }
                )
        self.gh.write(
            "PATCH",
            f"{self.endpoint}/{issue.number}",
            {"state": "closed", "state_reason": "completed"},
        )

    def rotate(
        self,
        current: datetime,
        *,
        dry_run: bool,
    ) -> dict[str, Any]:
        period = period_at(current)
        index = self._index()
        expired = [
            issue
            for _, issue in sorted(index.issues.items())
            if issue.state == "open" and issue.period.end <= current
        ]
        closed: list[int] = []
        errors: list[dict[str, Any]] = []
        result: dict[str, Any] = {
            "closed": closed,
            "created": None,
            "skipped": None,
            "dry_run": dry_run,
            "problems": index.problems,
            "errors": errors,
        }
        if dry_run:
            result.update(
                would_close=[old.number for old in expired], would_create=None
            )
        else:
            for old in expired:
                try:
                    self._close(old, errors)
                except Exception as exc:
                    errors.append(
                        {"issue": old.number, "operation": "close", "reason": str(exc)}
                    )
                else:
                    closed.append(old.number)
        try:
            issue, receipt = self._current(index, period)
        except (ValueError, OSError) as exc:
            errors.append(
                {**period.fields(), "operation": "resolve-current", "reason": str(exc)}
            )
            return result
        if receipt is None:
            result["skipped"] = {
                "reason": "current_period_unconfirmed",
                "issues": sorted(index.unresolved_issues),
            }
            if not dry_run:
                errors.append(
                    {
                        **period.fields(),
                        "operation": "resolve-current",
                        "reason": index.current_error(),
                    }
                )
            return result
        if issue is not None:
            result["skipped"] = {"issue": issue.number, "state": issue.state}
        if dry_run:
            if issue is None:
                if receipt["attempted"]:
                    result["skipped"] = {"reason": "creation_outcome_unknown"}
                else:
                    result["would_create"] = period.fields()
            return result
        try:
            if issue is None:
                result["created"] = self._create(period, receipt).number
            elif receipt["attempted"] and receipt["number"] is None:
                self._create(period, receipt, issue)
        except (ValueError, OSError) as exc:
            errors.append(
                {
                    **period.fields(),
                    "operation": "create" if issue is None else "reconcile-creation",
                    "reason": str(exc),
                }
            )
        return result

    def periods(self) -> dict[str, Any]:
        index = self._index()
        periods = []
        for _, issue in sorted(index.issues.items(), reverse=True):
            view = self._project(issue, self._comments(issue))
            periods.append({**issue.fields(), "item_count": len(view.items)})
            index.problems.extend({"issue": issue.number, **p} for p in view.problems)
        return {"periods": periods, "problems": index.problems}

    def listing(self, issue: int | None = None) -> dict[str, Any]:
        selected: Aggregate | None
        problems: list[dict[str, Any]] = []
        current_unconfirmed = False
        if issue is not None:
            try:
                selected = self._get(issue)
            except (PublisherMismatch, InvalidPeriodMarker) as exc:
                return {
                    "issue": None,
                    "snapshot": None,
                    "items": [],
                    "problems": [{"issue": issue, "reason": str(exc)}],
                    "pending_comment_ids": [],
                    "pending_comment_nonce": None,
                }
            period = selected.period
        else:
            index = self._index()
            period = period_at(now())
            selected, creation_receipt = self._current(index, period)
            problems = index.problems
            current_unconfirmed = creation_receipt is None
            if (
                selected is not None
                and selected.state != "open"
                and not current_unconfirmed
            ):
                raise ValueError(
                    f"Current feedback issue #{selected.number} is closed. Use feedback list --issue {selected.number}."
                )
        comments = self._comments(selected) if selected else []
        view = self._project(selected, comments) if selected else Projection({}, [])
        pending_ids: list[int] = []
        pending_nonce = None
        if selected is not None:
            receipt = self._comment_receipt(selected)
            if receipt.pending is not None:
                with self.operation():
                    receipt = self._reconcile_comments(selected, comments)
            pending_ids = self._missing_comments(receipt, comments)
            if receipt.pending is not None:
                pending_nonce = receipt.pending.nonce
        return {
            **(selected.fields() if selected else {**period.fields(), "issue": None}),
            "snapshot": None
            if current_unconfirmed or pending_ids or pending_nonce
            else view.snapshot(self.gh.repo, period),
            "items": view.ranked(),
            "problems": [*problems, *view.problems],
            "pending_comment_ids": pending_ids,
            "pending_comment_nonce": pending_nonce,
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
        self,
        session: ParentSession,
        issue: Aggregate,
        comments: list[dict[str, Any]],
        kind: str,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        nonce = uuid4().hex
        body = render_event(kind, session.parent, data, nonce=nonce)
        session.public(body)
        if kind != "take":
            self._require_open(issue, now())
        session.owner()
        receipt = self._comment_receipt(issue)
        # Keep the marker identity across a lost response or an interrupted save.
        pending = PendingComment(nonce, digest(body.partition("\n")[0]))
        receipt.pending = pending
        receipt.save()
        try:
            posted = self.gh.write(
                "POST", f"{self.endpoint}/{issue.number}/comments", {"body": body}
            )
        except GitHubWriteError as exc:
            if exc.creation_rejected:
                receipt.pending = None
                receipt.save()
            raise
        if (
            not _from_publisher(posted, self.publisher)
            or digest(_comment_marker(posted)) != pending.marker_digest
        ):
            raise ValueError("feedback comment response does not match the post")
        cid = number(posted.get("id"))
        receipt.confirm(cid)
        self._refresh(issue, self._project(issue, [*comments, posted]))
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
        issue, receipt = self._current(index, period)
        if receipt is None:
            raise ValueError(index.current_error())
        comments = []
        if issue:
            issue = self._get(issue.number)
            self._require_open(issue, current)
            comments = self._comments(issue)
            self._require_visible(issue, comments)
        view = self._project(issue, comments) if issue else Projection({}, [])
        if snapshot != view.snapshot(self.gh.repo, period):
            raise ValueError(
                "feedback snapshot changed. Run feedback list and compare the items again."
            )
        if issue is None:
            if period != period_at(now()):
                raise ValueError("Feedback period changed. Run feedback list again.")
            session.owner()
            issue = self._create(period, receipt)
        return self._append(session, issue, comments, "item", {"spec": spec})

    def empathize(
        self, session: ParentSession, issue: int, item: int, value: object
    ) -> dict[str, Any]:
        spec = empathy_spec(value)
        selected = self._get(issue)
        self._require_open(selected, now())
        index = self._index()
        current, receipt = self._current(index, selected.period)
        if receipt is None:
            raise ValueError(index.current_error())
        if current is not None and current.number != selected.number:
            raise ValueError("feedback issue differs from the current period's issue")
        comments = self._comments(selected)
        self._require_visible(selected, comments)
        target = self._item(self._project(selected, comments), item)
        if session.parent == target["parent"]:
            raise ValueError(
                f"the reporting parent cannot empathize with its own item: {target['url']}"
            )
        for empathy in target["empathies"]:
            if empathy["parent"] == session.parent:
                raise ValueError(f"this parent already empathized: {empathy['url']}")
        return self._append(
            session, selected, comments, "empathize", {"item": item, "spec": spec}
        )

    def take(
        self, session: ParentSession, issue: int, items: list[int]
    ) -> dict[str, Any]:
        parent = session.gh.issue(session.parent)
        if PARENT_LABEL not in {label["name"] for label in parent["labels"]}:
            raise ValueError(f"take requires {PARENT_LABEL} on the destination issue")
        selected = self._get(issue)
        comments = self._comments(selected)
        self._require_visible(selected, comments)
        view = self._project(selected, comments)
        pending = [
            item
            for item in sorted(set(items))
            if session.parent not in self._item(view, item)["taken_by"]
        ]
        if not pending:
            session.owner()
            self._refresh(selected, view)
            return {
                "issue": issue,
                "taken_by": session.parent,
                "items": items,
                "reused": True,
            }
        result = self._append(session, selected, comments, "take", {"items": pending})
        return {**result, "taken_by": session.parent, "items": items}
