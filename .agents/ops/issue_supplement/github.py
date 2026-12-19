"""GitHub snapshot, existing execution-record parsing, and edit-history checks."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from issues.evidence import EVIDENCE_LABEL, EVIDENCE_PREFIX, is_evidence_issue
from issues.github import GitHub as IssueClient
from lib.json_values import digest, nonempty, object_value
from lib.json_values import number as issue_number

from .archive import (
    judgement_record,
    other_record,
    read_json,
    record_key,
    session_record,
)
from .archive_improvements import validate_chains
from .archive_notices import validate_links


class HistoryValidationError(ValueError):
    """The workflow cannot safely infer that the Issue is still editable."""


HISTORY_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $after: String) {
  viewer { login }
  repository(owner: $owner, name: $name) {
    issue(number: $number) {
      body
      createdAt
      author { __typename login }
      includesCreatedEdit
      userContentEdits(first: 100, after: $after) {
        nodes { id editedAt deletedAt editor { __typename login } }
        totalCount
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""


def has_execution_record(
    comments: list[dict[str, Any]], publisher: str, repo: str, number: int
) -> bool:
    # A valid earlier decision must not mask a later corrupt owner record.
    recorded = False
    seen: dict[str, tuple[bool, str]] = {}
    ids: set[int] = set()
    records: dict[str, tuple[int, dict[str, Any]]] = {}
    improvements: list[tuple[int, dict[str, Any]]] = []
    bound = None
    try:
        for comment in comments:
            cid = issue_number(comment["id"])
            if cid in ids:
                raise ValueError("duplicate comment ID")
            ids.add(cid)
            source = comment.get("_parent_record_source")
            location = issue_number(comment.get("_parent_record_issue", number))
            evidence = source == "evidence_issue"
            if evidence:
                if location == number or bound not in (None, location):
                    raise ValueError("inconsistent evidence issue")
                bound = location
            elif source not in (None, "legacy_parent_comment") or location != number:
                raise ValueError("inconsistent comment origin")
            body = comment.get("body") or ""
            if not isinstance(body, str):
                raise ValueError("invalid comment body")
            author = object_value(comment["user"])["login"]
            nonempty(author, "publisher")
            if author != publisher:
                if evidence:
                    raise ValueError("untrusted evidence publisher")
                continue
            first = body.partition("\n")[0].rstrip("\r")
            if first.startswith("<!-- parent-session:"):
                data = session_record(body, repo, number)
                recorded |= data["event"] in {
                    "agreed",
                    "proposal_agreed",
                    "execution_basis",
                }
            elif first.startswith("<!-- issue-start-judgement:"):
                data = judgement_record(comment, publisher, repo, number)
                recorded |= data["detail"]["disposition"] == "startable"
            else:
                other = other_record(body, number)
                if other is None:
                    if evidence:
                        raise ValueError("unmarked evidence comment")
                    continue
                data = other
            url = f"https://github.com/{repo}/issues/{location}#issuecomment-{cid}"
            records[url] = (cid, data)
            if first.startswith("<!-- parent-review:") or data.get("event") == "review":
                continue  # Multiple review updates can share the same identity.
            if first.startswith("<!-- parent-improvement:"):
                improvements.append((cid, data))
                key = digest(["improvement", data["id"]])
            else:
                key = record_key(data)
            value = evidence, digest(data)
            if seen.setdefault(key, value) != value:
                raise ValueError("conflict or duplicate across evidence locations")
        validate_links(records)
        validate_chains(improvements)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise HistoryValidationError("invalid execution record") from exc
    return recorded


def actor_login(value: Any) -> str:
    """Normalize a typed GraphQL actor to the REST/viewer login format."""
    actor = object_value(value)
    kind = nonempty(actor.get("__typename"), "actor type")
    login = nonempty(actor.get("login"), "actor login")
    if kind == "Bot":
        return login + "[bot]"
    if kind == "User":
        return login
    raise ValueError("unsupported_edit_history_actor_type")


def editor_matches_login(editor: Any, login: str) -> bool:
    """Match an edit actor to a viewer/author login using its GraphQL type."""
    return editor is not None and actor_login(editor) == login


class GitHub(IssueClient):
    def __init__(self, repo: str, *, enabled_since: str | None) -> None:
        super().__init__(repo)
        # Workflow vars are available without granting Variables API permission.
        # No permission-error fallback to an environment value is performed.
        self.enabled_since = enabled_since

    def _rows(self, endpoint: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        seen: set[int] = set()
        page = 1
        separator = "&" if "?" in endpoint else "?"
        while True:
            rows = self.get(
                f"repos/{self.repo}/{endpoint}{separator}per_page=100&page={page}"
            )
            if not isinstance(rows, list) or len(rows) > 100:
                raise ValueError("invalid GitHub page")
            for raw in rows:
                row = object_value(raw)
                key = issue_number(row.get("id", row.get("number")))
                if key in seen:
                    raise HistoryValidationError("duplicate GitHub record")
                result.append(row)
                seen.add(key)
            if len(rows) < 100:
                return result
            page += 1

    def execution_comments(self, number: int, publisher: str) -> list[dict[str, Any]]:
        """Protect existing comments in both historical storage locations."""
        rows = self._rows(f"issues?state=all&labels={EVIDENCE_LABEL}")
        bound = None
        # Keep transport failures separate from malformed records. Only a failed
        # integrity check permits the failure job to finalize an unchanged issue.
        try:
            for row in rows:
                if "pull_request" in row or not is_evidence_issue(row):
                    continue
                evidence = self.identity(row)
                body = row["body"]
                line = body.partition("\n")[0].rstrip("\r")
                if (
                    not line.startswith(EVIDENCE_PREFIX)
                    or not line.endswith(" -->")
                    or body.count("<!-- parent-evidence:") != 1
                ):
                    raise ValueError("invalid evidence marker")
                binding = object_value(read_json(line[len(EVIDENCE_PREFIX) : -4]))
                parent = issue_number(binding["parent"])
                url = f"https://github.com/{self.repo}/issues/{evidence}"
                if (
                    parent == evidence
                    or binding != {"parent": parent, "repo": self.repo.casefold()}
                    or row["user"]["login"] != publisher
                    or {v["name"] for v in row["labels"]} != {EVIDENCE_LABEL}
                    or row["state"] not in {"open", "closed"}
                    or row.get("html_url", url).casefold() != url.casefold()
                ):
                    raise ValueError("unverified evidence binding")
                if parent == number:
                    if bound is not None:
                        raise ValueError("duplicate evidence issue")
                    bound = evidence
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HistoryValidationError("invalid evidence binding") from exc
        comments = [
            {
                **row,
                "_parent_record_source": "legacy_parent_comment",
                "_parent_record_issue": number,
            }
            for row in self._rows(f"issues/{number}/comments")
        ]
        if bound is not None:
            comments.extend(
                {
                    **row,
                    "_parent_record_source": "evidence_issue",
                    "_parent_record_issue": bound,
                }
                for row in self._rows(f"issues/{bound}/comments")
            )
        return comments

    def request(self, method: str, endpoint: str, payload: dict[str, Any]) -> Any:
        result = subprocess.run(
            ["gh", "api", "--method", method, endpoint, "--input", "-"],
            input=json.dumps(payload, ensure_ascii=False, allow_nan=False),
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if result.returncode:
            # Raw stderr may include body fragments or credentials.
            raise ValueError("github_request_failed")
        return read_json(result.stdout) if result.stdout.strip() else None

    def history(self, number: int) -> dict[str, Any]:
        owner, name = self.repo.split("/")
        after = None
        seen_cursors: set[str] = set()
        edits: dict[str, Any] = {}
        pinned: tuple[Any, ...] | None = None
        while True:
            response = object_value(
                self.request(
                    "POST",
                    "graphql",
                    {
                        "query": HISTORY_QUERY,
                        "variables": {
                            "owner": owner,
                            "name": name,
                            "number": number,
                            "after": after,
                        },
                    },
                )
            )
            if response.get("errors"):
                raise ValueError("edit_history_graphql_error")
            data = object_value(response["data"])
            viewer = nonempty(object_value(data["viewer"])["login"], "viewer")
            issue = object_value(object_value(data["repository"])["issue"])
            body = issue["body"]
            created_at = nonempty(issue["createdAt"], "issue creation time")
            author = actor_login(issue.get("author"))
            includes_created = issue["includesCreatedEdit"]
            connection = object_value(issue["userContentEdits"])
            total = connection["totalCount"]
            if (
                not isinstance(body, str)
                or type(includes_created) is not bool
                or type(total) is not int
                or total < 0
            ):
                raise ValueError("invalid_edit_history")
            current = (body, viewer, total, created_at, author, includes_created)
            if pinned is not None and current != pinned:
                raise ValueError("edit_history_changed_during_pagination")
            pinned = current
            nodes = connection["nodes"]
            if not isinstance(nodes, list) or len(nodes) > 100:
                raise ValueError("invalid_edit_history_nodes")
            for node in nodes:
                item = object_value(node)
                identity = nonempty(item["id"], "edit id")
                if identity in edits:
                    raise ValueError("duplicate_edit_history")
                nonempty(item["editedAt"], "edit time")
                if item["deletedAt"] is not None:
                    nonempty(item["deletedAt"], "deleted time")
                # Validate every editor, including edits predating our PATCH.
                editor_matches_login(item["editor"], viewer)
                edits[identity] = {
                    key: item[key] for key in ("id", "editedAt", "deletedAt", "editor")
                }
            page = object_value(connection["pageInfo"])
            if type(page["hasNextPage"]) is not bool:
                raise ValueError("invalid_edit_history_page")
            if not page["hasNextPage"]:
                if len(edits) != total:
                    raise ValueError("incomplete_edit_history")
                return {
                    "body": body,
                    "viewer": viewer,
                    "edits": edits,
                    "created_at": created_at,
                    "author": author,
                    "includes_created_edit": includes_created,
                }
            after = nonempty(page["endCursor"], "history cursor")
            if after in seen_cursors or not nodes:
                raise ValueError("invalid_edit_history_cursor")
            seen_cursors.add(after)


def new_edits(
    before: dict[str, Any], after: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """Return added edits excluding creation; None means histories cannot be compared."""
    if any(before[key] != after[key] for key in ("viewer", "created_at", "author")):
        return None
    old, new = before["edits"], after["edits"]
    if any(new.get(identity) != edit for identity, edit in old.items()):
        return None
    added = new.keys() - old.keys()
    if not before["includes_created_edit"] and after["includes_created_edit"]:
        # GitHub materializes the original creation version on the first edit.
        # Accept only this explicit transition with a unique creation record.
        creation = {
            identity
            for identity in added
            if new[identity]["editedAt"] == before["created_at"]
            and editor_matches_login(new[identity]["editor"], before["author"])
            and new[identity]["deletedAt"] is None
        }
        if old or len(creation) != 1:
            return None
        added -= creation
    elif before["includes_created_edit"] != after["includes_created_edit"]:
        return None
    return [new[identity] for identity in added]


def uninterrupted(
    before: dict[str, Any], after: dict[str, Any], candidate: str
) -> bool:
    """Exactly our one new edit; same-publisher ABA edits also count as interference."""
    if after["body"] != candidate:
        return False
    added = new_edits(before, after)
    if added is None or len(added) != 1:
        return False
    edit = added[0]
    return edit["deletedAt"] is None and editor_matches_login(
        edit["editor"], after["viewer"]
    )
