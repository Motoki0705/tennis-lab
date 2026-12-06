"""The Tennis Web CI scope: which app jobs an event's Git diff must run."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT

pytestmark = pytest.mark.unit

SCRIPT = PROJECT_ROOT / ".github/scripts/tennis-web-scope.sh"
FRONTEND_JA = "src/tennis_web/frontend/src/app/試合/page.tsx"
SITE_JA = "src/tennis_web/site/src/app/選手/page.tsx"
SEED = (
    FRONTEND_JA,
    SITE_JA,
    "src/tennis_web/frontend/a.ts",
    "src/tennis_web/backend/openapi.json",
    "src/tennis_web/site/b.ts",
    ".github/workflows/tennis-web.yml",
    ".github/scripts/tennis-web-scope.sh",
    "docs/note.md",
)
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.test",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.test",
    # A user's global core.quotePath=false would hide the quoting this guards against.
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "-q", "-b", "main")
        self.git("config", "core.quotePath", "true")
        self.base = self.commit("base", *SEED)

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            env={**os.environ, **_GIT_ENV},
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, message: str, *paths: str) -> str:
        for path in paths:
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("a", encoding="utf-8") as handle:
                handle.write(f"{message}\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def pull_request(self, name: str, *paths: str) -> str:
        """Check out a merge commit of a topic branch into main, as Actions does."""
        self.git("checkout", "-q", "-b", name, self.base)
        topic = self.commit(name, *paths)
        self.git("checkout", "-q", "--detach", self.base)
        self.git("merge", "-q", "--no-ff", "-m", f"Merge {name}", topic)
        return topic

    def scope(
        self, event: str, *, before: str = "", pr_head: str = ""
    ) -> tuple[dict[str, str], str]:
        output = self.root.parent / "github_output"
        output.write_text("")
        result = subprocess.run(
            ["bash", str(SCRIPT)],
            cwd=self.root,
            env={
                **os.environ,
                **_GIT_ENV,
                "EVENT": event,
                "PUSH_BEFORE": before,
                "PR_HEAD": pr_head,
                # A local path keeps a failed fetch offline and fast.
                "REPOSITORY_URL": str(self.root),
                "GITHUB_OUTPUT": str(output),
            },
            check=True,
            capture_output=True,
            text=True,
        )
        pairs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        return pairs, result.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    root = tmp_path / "repo"
    root.mkdir()
    return Repo(root)


def _apps(frontend: bool, site: bool) -> dict[str, str]:
    return {"frontend": str(frontend).lower(), "site": str(site).lower()}


@pytest.mark.parametrize(
    ("path", "expected"),
    [(FRONTEND_JA, _apps(True, False)), (SITE_JA, _apps(False, True))],
)
def test_a_change_to_only_a_non_ascii_file_name_runs_its_app(
    repo: Repo, path: str, expected: dict[str, str]
) -> None:
    topic = repo.pull_request("ja", path)
    # Without -z Git quotes the name, which a path pattern cannot match.
    assert repo.git("diff", "--name-only", "HEAD^1", "HEAD").startswith('"')

    assert repo.scope("pull_request", pr_head=topic)[0] == expected

    repo.git("checkout", "-q", "main")
    before = repo.git("rev-parse", "HEAD")
    repo.commit("push", path)
    assert repo.scope("push", before=before)[0] == expected


def test_a_name_with_quotes_and_spaces_still_matches(repo: Repo) -> None:
    topic = repo.pull_request("odd", 'src/tennis_web/site/a "quoted"\tname.ts')
    assert repo.scope("pull_request", pr_head=topic)[0] == _apps(False, True)


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (("src/tennis_web/frontend/a.ts",), _apps(True, False)),
        (("src/tennis_web/backend/openapi.json",), _apps(True, False)),
        (("src/tennis_web/site/b.ts",), _apps(False, True)),
        (
            ("src/tennis_web/frontend/a.ts", "src/tennis_web/site/b.ts"),
            _apps(True, True),
        ),
        (("docs/note.md",), _apps(False, False)),
    ],
)
def test_a_pull_request_runs_the_apps_its_merge_changes(
    repo: Repo, paths: tuple[str, ...], expected: dict[str, str]
) -> None:
    topic = repo.pull_request("topic", *paths)
    outputs, log = repo.scope("pull_request", pr_head=topic)
    assert outputs == expected
    assert f"Changed since {repo.base}" in log


def test_moving_a_file_out_of_an_app_runs_that_app(repo: Repo) -> None:
    repo.git("checkout", "-q", "-b", "move", repo.base)
    repo.git("mv", "src/tennis_web/frontend/a.ts", "docs/a.ts")
    repo.git("commit", "-q", "-m", "move")
    topic = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "--detach", repo.base)
    repo.git("merge", "-q", "--no-ff", "-m", "Merge move", topic)
    assert repo.scope("pull_request", pr_head=topic)[0] == _apps(True, False)


@pytest.mark.parametrize(
    "path", [".github/workflows/tennis-web.yml", ".github/scripts/tennis-web-scope.sh"]
)
def test_a_change_to_the_workflow_or_this_script_runs_both(
    repo: Repo, path: str
) -> None:
    topic = repo.pull_request("ci", path)
    outputs, log = repo.scope("pull_request", pr_head=topic)
    assert outputs == _apps(True, True)
    assert f"{path} changed" in log


def test_a_push_compares_against_the_previous_main_commit(repo: Repo) -> None:
    repo.commit("one", "src/tennis_web/frontend/a.ts")
    repo.commit("two", "docs/note.md")
    assert repo.scope("push", before=repo.base)[0] == _apps(True, False)


@pytest.mark.parametrize(
    ("event", "before", "reason"),
    [
        ("push", "0" * 40, "the push has no previous commit"),
        ("push", "not-a-sha", "the push has no previous commit"),
        ("push", "1" * 40, "could not be fetched"),
        ("workflow_dispatch", "", "a workflow_dispatch event has no diff to compare"),
    ],
)
def test_an_event_without_a_diff_runs_both_and_says_why(
    repo: Repo, event: str, before: str, reason: str
) -> None:
    outputs, log = repo.scope(event, before=before)
    assert outputs == _apps(True, True)
    assert reason in log


def test_a_checkout_that_is_not_the_pull_requests_merge_runs_both(repo: Repo) -> None:
    repo.pull_request("topic", "src/tennis_web/site/b.ts")
    outputs, log = repo.scope("pull_request", pr_head=repo.base)
    assert outputs == _apps(True, True)
    assert "not this pull request's merge commit" in log
