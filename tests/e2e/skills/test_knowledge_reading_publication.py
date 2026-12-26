"""Registration, validation and recovery with real Git and a fake GitHub API."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(".agents/skills/knowledge-control/scripts")
PUBLISH = ROOT / SCRIPTS / "kg_publish_reading.py"
FAKE_REMOTE = ROOT / "tests/support/agents_ops/reading_publish_remote.py"
LIBRARY = "knowledge/reading_library"
PAPER = "paper-2024-fixture"
DOI = "10.5555/fixture"
SAS_URL = "https://reader.example.test/private/reference.pdf?sp=r&sr=b&sv=2024-11-04&sig=fixture%2Bvalue%3D"
LOCK_BRANCH = "reading-library/lock"


@dataclass
class Repository:
    main: Path
    bare: Path
    env: dict[str, str]

    def git(self, *args: str, bare: bool = False) -> str:
        location = ["--git-dir", str(self.bare)] if bare else ["-C", str(self.main)]
        return subprocess.check_output(
            ["git", *location, *args], env=self.env, text=True, timeout=120
        ).strip()

    def start(
        self, *args: str, control: str = "", cwd: Path | None = None
    ) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, str(PUBLISH), *args],
            cwd=cwd or self.main,
            env={**self.env, "READING_TEST_CONTROL": control},
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def call(
        self,
        *args: str,
        control: str = "",
        expected: int = 0,
        cwd: Path | None = None,
        input_text: str | None = None,
    ) -> dict[str, Any]:
        with self.start(*args, control=control, cwd=cwd) as process:
            return result(process, expected, input_text=input_text)

    def seed_change(self, path: str) -> None:
        self.git("add", "--", path)
        self.git("commit", "-qm", "Change fixture main")
        self.git("push", "-q", "origin", "main")

    def pr_log(self) -> dict[str, Any]:
        path = self.bare / "fake-github.json"
        return json.loads(path.read_text()) if path.exists() else {"prs": {}, "put": []}

    def refs(self) -> list[str]:
        return self.git(
            "for-each-ref", "--format=%(refname:short)", "refs/heads", bare=True
        ).splitlines()

    def notes(self) -> list[str]:
        return self.git(
            "ls-tree", "--name-only", "main", f"{LIBRARY}/notes/", bare=True
        ).splitlines()


def result(
    process: subprocess.Popen[str], expected: int = 0, *, input_text: str | None = None
) -> dict[str, Any]:
    try:
        out, err = process.communicate(input_text, timeout=25)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise
    assert process.returncode == expected, (out, err)
    assert not err
    payload = json.loads(out)
    assert isinstance(payload, dict)
    return payload


def note(body: str = "読書中に確認した内容を記録する。") -> tuple[str, ...]:
    return (
        "add-note",
        "--paper",
        PAPER,
        "--author",
        "user",
        "--edited-by-ai",
        "--body",
        body,
    )


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    main, bare = tmp_path / "project", tmp_path / "remote.git"
    main.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(f"#!{sys.executable}\n" + FAKE_REMOTE.read_text(encoding="utf-8"))
    gh.chmod(0o700)
    env = {
        **os.environ,
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_SSH_COMMAND": shlex.join([sys.executable, str(FAKE_REMOTE)]),
        "GIT_SSH_VARIANT": "simple",
        "GIT_AUTHOR_NAME": "Fixture User",
        "GIT_AUTHOR_EMAIL": "fixture@example.test",
        "GIT_COMMITTER_NAME": "Fixture User",
        "GIT_COMMITTER_EMAIL": "fixture@example.test",
        "READING_TEST_REMOTE": str(bare),
        "READING_TEST_CONTROL": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    repo = Repository(main, bare, env)
    repo.git("init", "-q", "-b", "main")
    subprocess.run(
        ["git", "init", "-q", "--bare", "-b", "main", str(bare)],
        env=env,
        check=True,
        timeout=120,
    )
    receive_hook = bare / "hooks/pre-receive"
    receive_hook.write_text(
        "#!/bin/sh\n"
        'if [ "$READING_TEST_CONTROL" = reject-push ]; then\n'
        "  while read -r old new ref; do\n"
        '    case "$ref" in\n'
        "      refs/heads/reading-library/lock) ;;\n"
        "      refs/heads/reading-library/*) exit 1 ;;\n"
        "    esac\n"
        "  done\n"
        "fi\n"
    )
    receive_hook.chmod(0o700)
    repo.git("remote", "add", "origin", "git@github.com:test-owner/reading-library.git")

    (main / ".gitignore").write_text(".claude/worktrees/\n__pycache__/\n")
    (main / "knowledge/nodes").mkdir(parents=True)
    (main / "knowledge/nodes/.gitkeep").touch()
    (main / "knowledge/summary.md").write_text(
        "Research evidence for the reading-library fixture.\n"
    )
    registry = main / "knowledge/registry"
    registry.mkdir()
    (registry / "tasks.yaml").write_text(
        "schema_version: 1\ntasks:\n  fixture:\n    status: active\n    note: Fixture topic\n"
    )
    (registry / "deployments.yaml").write_text(
        "schema_version: 1\nconfigs: []\ndeployments: []\n"
    )
    shutil.copyfile(
        ROOT / "knowledge/registry/relations.yaml", registry / "relations.yaml"
    )
    shutil.copytree(
        ROOT / SCRIPTS, main / SCRIPTS, ignore=shutil.ignore_patterns("__pycache__")
    )
    literature = Path(".agents/skills/research-session/scripts/lit_search.py")
    (main / literature).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / literature, main / literature)
    registration = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "kg_reading.py"),
            "add-paper",
            DOI,
            "--id",
            PAPER,
            "--title",
            "Fixture paper",
            "--year",
            "2024",
            "--authors",
            "Fixture author",
            "--summary",
            "Initial summary",
        ],
        cwd=main,
        env={**env, "KNOWLEDGE_DIR": str(main / "knowledge")},
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert registration.returncode == 0, (registration.stdout, registration.stderr)
    assert json.loads(registration.stdout)["id"] == PAPER
    repo.git("add", ".")
    repo.git("commit", "-qm", "Seed temporary library")
    repo.git("push", "-qu", "origin", "main")
    return repo


def test_main_worktree_is_untouched_and_note_is_merged(repository: Repository) -> None:
    repo = repository
    (repo.main / "local.txt").write_text("staged\n")
    repo.git("add", "local.txt")
    (repo.main / "local.txt").write_text("unstaged\n")
    (repo.main / "untracked.txt").write_text("untracked\n")
    before = repo.git("status", "--porcelain=v1", "--branch")
    base = repo.git("rev-parse", "HEAD")
    repo.env["KNOWLEDGE_DIR"] = str(repo.main / "knowledge")

    published = repo.call(*note(), cwd=repo.main / "knowledge")

    assert published["merge_status"] == "merged" and published["pr"] == 1
    assert repo.git("status", "--porcelain=v1", "--branch") == before
    assert repo.git("rev-parse", "HEAD") == base
    assert not (repo.main / f"{LIBRARY}/notes").exists()
    assert (repo.main / "local.txt").read_text() == "unstaged\n"
    assert repo.git("show", ":local.txt") == "staged"
    path = f"{LIBRARY}/notes/{published['record_ids'][0]}.md"
    assert repo.notes() == [path]
    assert "読書中に確認した内容を記録する。" in repo.git(
        "show", f"main:{path}", bare=True
    )
    assert repo.git("rev-parse", "main", bare=True) == published["merge_commit"]
    assert repo.git("show", "-s", "--format=%ae %ce", "main^2", bare=True) == (
        "reading-library@users.noreply.github.com reading-library@users.noreply.github.com"
    )
    assert published["worktree"] is None and not published["cleanup_pending"]


def test_batch_merges_card_reading_note_and_two_relations_in_one_pr(
    repository: Repository,
    tmp_path: Path,
) -> None:
    repo = repository
    base = repo.git("rev-parse", "main", bare=True)
    request = tmp_path / "reading-request.json"
    note_body = "小さいバッチでは、学習が速くなったように見えた。"
    request.write_text(
        json.dumps(
            [
                [
                    "add-paper",
                    "10.5555/batch",
                    "--preferred-slug",
                    "latent-mix",
                    "--title",
                    "A Controlled Comparison of Latent Feature Mixtures across Batch Sizes",
                    "--year",
                    "2024",
                    "--authors",
                    "Fixture author",
                    "--summary",
                    "Batch paper summary",
                ],
                [
                    "record-reading",
                    {"id_from": 1},
                    "--status",
                    "read",
                    "--author",
                    "user",
                    "--date",
                    "2026-12-04",
                    "--method",
                    "full",
                ],
                [
                    "add-note",
                    "--paper",
                    {"id_from": 1},
                    "--author",
                    "user",
                    "--edited-by-ai",
                    "--body",
                    note_body,
                ],
                [
                    "add-relation",
                    "--from",
                    {"endpoint_from": 3},
                    "--to",
                    f"paper:{PAPER}",
                    "--kind",
                    "related",
                    "--author",
                    "ai",
                    "--evidence",
                    "会話で、以前の論文の手法をこの実験の比較対象にしたと確認した。",
                ],
                [
                    "add-relation",
                    "--from",
                    {"endpoint_from": 1},
                    "--to",
                    "issue:42",
                    "--kind",
                    "related",
                    "--author",
                    "ai",
                    "--evidence",
                    "関連する検討事項",
                ],
            ]
        )
    )

    published = repo.call("--batch", str(request))

    assert published["pr"] == 1 and published["merge_status"] == "merged"
    paper, saved_note, note_relation, issue_relation = published["record_ids"]
    assert paper == "paper-2024-latent-mix"
    assert note_relation != issue_relation
    expected_paths = {
        f"papers/{paper}.md",
        f"notes/{saved_note}.md",
        f"relations/{note_relation}.md",
        f"relations/{issue_relation}.md",
    }
    assert set(
        repo.git("diff", "--name-status", base, "main", bare=True).splitlines()
    ) == {f"A\t{LIBRARY}/{path}" for path in expected_paths}
    records = {
        path: yaml.safe_load(
            repo.git("show", f"main:{LIBRARY}/{path}", bare=True).split("---", 2)[1]
        )
        for path in expected_paths
    }
    assert records[f"papers/{paper}.md"]["reading"][-1] == {
        "author": "user",
        "status": "read",
        "date": "2026-12-04",
        "method": "full",
    }
    saved = records[f"notes/{saved_note}.md"]
    assert (saved["papers"], saved["author"], saved["edited_by_ai"]) == ([paper], "user", True)
    assert repo.git("show", f"main:{LIBRARY}/notes/{saved_note}.md", bare=True).split("---", 2)[2].strip() == note_body
    assert records[f"relations/{note_relation}.md"]["from"] == {
        "type": "note",
        "id": saved_note,
    }
    assert records[f"relations/{note_relation}.md"]["to"] == {
        "type": "paper",
        "id": PAPER,
    }
    assert records[f"relations/{issue_relation}.md"]["from"] == {
        "type": "paper",
        "id": paper,
    }
    assert records[f"relations/{issue_relation}.md"]["to"] == {
        "type": "issue",
        "id": 42,
    }
    assert all(records[f"relations/{identity}.md"]["author"] == "ai" for identity in (note_relation, issue_relation))
    assert repo.git("rev-parse", "main", bare=True) == published["merge_commit"]
    assert list(repo.pr_log()["prs"]) == ["1"] and len(repo.pr_log()["put"]) == 1


@pytest.mark.parametrize(
    ("second", "stage", "operation", "error"),
    [
        (
            [
                "record-reading",
                "paper-2024-missing",
                "--status",
                "read",
                "--author",
                "user",
            ],
            "register",
            2,
            "register_failed",
        ),
        (
            list(note("Contact reader&#64;example.test")),
            "privacy",
            None,
            "email_address",
        ),
        (
            list(note(SAS_URL.replace("&sig=", "&amp;s%69g="))),
            "privacy",
            None,
            "credential",
        ),
    ],
)
def test_batch_failure_leaves_all_changes_local(
    repository: Repository,
    second: list[str],
    stage: str,
    operation: int | None,
    error: str,
) -> None:
    repo = repository
    base = repo.git("rev-parse", "main", bare=True)

    blocked = repo.call(
        "--batch",
        "-",
        input_text=json.dumps([list(note()), second]),
        expected=2,
    )

    assert (blocked["stage"], blocked["operation"], blocked["error"]) == (
        stage,
        operation,
        error,
    )
    assert list((Path(blocked["worktree"]) / f"{LIBRARY}/notes").glob("*.md"))
    assert repo.git("rev-parse", "main", bare=True) == base
    assert repo.refs() == ["main"] and repo.pr_log()["prs"] == {}


def test_batch_retry_keeps_generated_ids_when_regenerating(
    repository: Repository,
) -> None:
    repo = repository
    blocked = repo.call(
        "--batch",
        "-",
        input_text=json.dumps([list(note()), list(note("別の観察"))]),
        control="reject-merge",
        expected=2,
    )
    assert blocked["stage"] == "merge" and blocked["pr"] == 1
    assert len(set(blocked["record_ids"])) == 2
    worktree = Path(blocked["worktree"])
    paths = [f"{LIBRARY}/notes/{record_id}.md" for record_id in blocked["record_ids"]]
    originals = {path: (worktree / path).read_text().strip() for path in paths}
    repo.git("worktree", "remove", str(worktree))

    published = repo.call(*blocked["retry"])

    assert published["pr"] == 1 and published["merge_status"] == "merged"
    assert published["record_ids"] == blocked["record_ids"]
    assert set(repo.notes()) == set(paths)
    assert {
        path: repo.git("show", f"main:{path}", bare=True) for path in paths
    } == originals
    assert list(repo.pr_log()["prs"]) == ["1"] and len(repo.pr_log()["put"]) == 2


def test_batch_cannot_publish_more_than_twenty_changed_files(
    repository: Repository,
) -> None:
    operations = [list(note(f"Observation {number}")) for number in range(21)]

    blocked = repository.call(
        "--batch", "-", input_text=json.dumps(operations), expected=2
    )

    assert (blocked["stage"], blocked["operation"], blocked["error"]) == (
        "scope",
        21,
        "too_many_changed_files",
    )
    assert repository.refs() == ["main"] and repository.pr_log()["prs"] == {}


def test_local_scope_gate_rejects_registration_with_extra_file(
    repository: Repository,
) -> None:
    repo = repository
    script = SCRIPTS / "kg_reading.py"
    source = (repo.main / script).read_text()
    (repo.main / script).write_text(
        source.replace(
            "    sys.exit(main())",
            '    Path("outside.md").write_text("extra")\n    sys.exit(main())',
        )
    )
    repo.seed_change(str(script))

    blocked = repo.call(*note(), expected=2)

    assert (blocked["stage"], blocked["error"]) == ("scope", "unsafe_diff")
    assert (Path(blocked["worktree"]) / "outside.md").is_file()
    assert repo.refs() == ["main"] and repo.pr_log()["prs"] == {}


def test_knowledge_validator_prevents_push(repository: Repository) -> None:
    blocked = repository.call(*note("[欠けている根拠](missing.md)"), expected=2)

    assert (blocked["stage"], blocked["error"]) == ("validate", "validate_failed")
    diagnostic = Path(blocked["request_file"]).with_name("failure.json")
    assert "broken link missing.md" in diagnostic.read_text()
    assert repository.refs() == ["main"] and repository.pr_log()["prs"] == {}


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("下書きは /home/reader/draft.md に置いた。", "absolute_path"),
        ("Contact reading&#64;example.test.", "email_address"),
        ("Copied token ghp_" + ("T" * 31), "credential"),
        (f"[補足資料]({SAS_URL})", "credential"),
    ],
)
def test_private_content_never_leaves_worktree(
    repository: Repository, body: str, error: str
) -> None:
    blocked = repository.call(*note(body), expected=2)

    assert (blocked["stage"], blocked["error"]) == ("privacy", error)
    assert any((Path(blocked["worktree"]) / f"{LIBRARY}/notes").glob("*.md"))
    assert repository.refs() == ["main"] and repository.pr_log()["prs"] == {}


@pytest.mark.parametrize(
    ("control", "error"),
    [("extra-pr-file", "pr_diff_mismatch"), ("other-pr", "pr_identity_changed")],
)
def test_pr_diff_and_provenance_are_checked_again_before_merge(
    repository: Repository,
    control: str,
    error: str,
) -> None:
    blocked = repository.call(*note(), control=control, expected=2)

    assert (blocked["stage"], blocked["error"], blocked["pr"]) == ("pr", error, 1)
    assert repository.pr_log()["put"] == [] and repository.notes() == []


def test_overlapping_registrations_both_update_the_same_paper(
    repository: Repository,
) -> None:
    repo = repository
    tree = repo.main / ".claude/worktrees/caller"
    repo.git("worktree", "add", "-q", "--detach", str(tree), "main")
    with (
        repo.start("add-paper", DOI, "--summary", "First new summary") as first,
        repo.start(
            "add-paper", DOI, "--summary", "Second new summary", cwd=tree
        ) as second,
    ):
        published = [result(first), result(second)]
    assert {row["pr"] for row in published} == {1, 2}
    assert all(
        row["merge_status"] == "merged" and row["record_ids"] == [PAPER]
        for row in published
    )
    meta = yaml.safe_load(
        repo.git("show", f"main:{LIBRARY}/papers/{PAPER}.md", bare=True).split("---")[1]
    )
    assert sorted(meta["summaries"]) == [
        "First new summary",
        "Initial summary",
        "Second new summary",
    ]
    ordered = sorted(published, key=lambda row: row["pr"])
    assert repo.pr_log()["put"][1]["base"] == ordered[0]["merge_commit"]


def test_independent_clones_revalidate_before_merging_same_doi(
    repository: Repository,
    tmp_path: Path,
) -> None:
    repo = repository
    clone = tmp_path / "second-clone"
    repo.git("clone", "-q", str(repo.bare), str(clone))
    second = Repository(clone, repo.bare, dict(repo.env))
    second.git(
        "remote", "set-url", "origin", "git@github.com:test-owner/reading-library.git"
    )
    proxy_bin = tmp_path / "proxy-bin"
    proxy_bin.mkdir()
    proxy = proxy_bin / "git"
    real_git = shutil.which("git")
    assert real_git
    command = shlex.join([sys.executable, str(FAKE_REMOTE), "git-proxy"])
    proxy.write_text(
        "#!/bin/sh\n"
        f'if [ "$#" = 4 ] && [ "$1" = ls-remote ] && [ "$4" = refs/heads/{LOCK_BRANCH} ]; then\n'
        f'  exec {command} "$@"\n'
        "fi\n"
        f'exec {shlex.quote(real_git)} "$@"\n'
    )
    proxy.chmod(0o700)
    second.env.update(
        PATH=str(proxy_bin) + os.pathsep + repo.env["PATH"],
        READING_TEST_REAL_GIT=real_git,
        READING_TEST_OBSERVATION=str(tmp_path / "second-seen"),
    )
    args = (
        "add-paper",
        "10.5555/concurrent",
        "--title",
        "Concurrent card",
        "--year",
        "2024",
        "--authors",
        "Fixture Author",
    )
    with socket.create_server(("127.0.0.1", 0)) as barrier:
        barrier.settimeout(120)
        port = str(barrier.getsockname()[1])
        repo.env["READING_TEST_MERGE_PORT"] = second.env["READING_TEST_MERGE_PORT"] = (
            port
        )
        with repo.start(
            *args,
            "--id",
            "paper-2024-first",
            "--summary",
            "First registration",
            control="hold-first",
        ) as first:
            first_channel, _ = barrier.accept()
            with first_channel, first_channel.makefile("rb") as events:
                assert events.readline().strip() == b"first-ready-to-merge"
                with second.start(
                    *args,
                    "--id",
                    "paper-2024-second",
                    "--summary",
                    "Second registration",
                    control="observe-second",
                ) as later:
                    second_channel, _ = barrier.accept()
                    with second_channel, second_channel.makefile("rb") as later_events:
                        observed = later_events.readline().strip()
                        first_channel.sendall(b"1")
                        initial = result(first)
                        second_channel.sendall(b"1")
                    subsequent = result(later)
    assert observed == b"second-saw-lock"
    assert initial["merge_status"] == subsequent["merge_status"] == "merged"
    assert initial["record_ids"] == subsequent["record_ids"] == ["paper-2024-first"]
    assert repo.pr_log()["put"][1]["base"] == initial["merge_commit"]
    assert LOCK_BRANCH not in repo.refs()
    assert f"{LIBRARY}/papers/paper-2024-second.md" not in repo.git(
        "ls-tree", "-r", "--name-only", "main", bare=True
    )
    card = repo.git("show", f"main:{LIBRARY}/papers/paper-2024-first.md", bare=True)
    assert "First registration" in card and "Second registration" in card


@pytest.mark.parametrize(
    ("control", "stage", "pr"),
    [
        ("reject-push", "push", None),
        ("lose-create", "pr", None),
        ("reject-merge", "merge", 1),
        ("lose-merge", "merge", 1),
    ],
)
def test_retry_keeps_one_note_and_at_most_one_pr(
    repository: Repository,
    control: str,
    stage: str,
    pr: int | None,
) -> None:
    repo = repository
    blocked = repo.call(*note(), control=control, expected=2)
    assert blocked["stage"] == stage and blocked["pr"] == pr
    assert (
        Path(blocked["worktree"]).is_dir() and Path(blocked["request_file"]).is_file()
    )
    assert blocked["retry"] == ["--retry", blocked["request_id"]]
    if control != "lose-merge":
        assert repo.notes() == []
        assert LOCK_BRANCH not in repo.refs()
    else:
        assert blocked["publication_lock_pending"] and LOCK_BRANCH in repo.refs()

    published = repo.call(*blocked["retry"])

    assert published["pr"] == 1 and published["merge_status"] == "merged"
    assert published["record_ids"] == blocked["record_ids"]
    assert repo.notes() == [f"{LIBRARY}/notes/{published['record_ids'][0]}.md"]
    assert list(repo.pr_log()["prs"]) == ["1"]
    assert LOCK_BRANCH not in repo.refs()
    assert len(repo.pr_log()["put"]) == (2 if control == "reject-merge" else 1)
    assert repo.call(*blocked["retry"]) == published


def test_pending_pr_replays_on_new_main(repository: Repository) -> None:
    repo = repository
    blocked = repo.call(
        "add-paper",
        DOI,
        "--summary",
        "Pending summary",
        control="reject-merge",
        expected=2,
    )
    intervening = repo.call("add-paper", DOI, "--summary", "New main summary")

    retried = repo.call(*blocked["retry"])

    assert retried["pr"] == blocked["pr"] == 1 and retried["merge_status"] == "merged"
    assert repo.pr_log()["put"][-1]["base"] == intervening["merge_commit"]
    text = repo.git("show", f"main:{LIBRARY}/papers/{PAPER}.md", bare=True)
    assert "New main summary" in text and text.count("Pending summary") == 1


def test_replayed_batch_allocates_colliding_preferred_slug_and_relinks_records(
    repository: Repository,
) -> None:
    repo = repository
    slug = "motion-transfer"
    first_id = f"paper-2024-{slug}"
    later_id = f"{first_id}-2"
    later_doi = "10.5555/motion-other"
    later = [
        ["add-paper", later_doi, "--preferred-slug", slug, "--title", "Second Motion Paper",
         "--year", "2024", "--authors", "Fixture Author", "--summary", "Second registration"],
        ["record-reading", {"id_from": 1}, "--status", "read", "--author", "user"],
        ["add-note", "--paper", {"id_from": 1}, "--author", "user", "--edited-by-ai",
         "--body", "Second paper's reading note"],
        ["add-relation", "--from", {"endpoint_from": 1}, "--to", f"paper:{PAPER}",
         "--kind", "related", "--author", "ai", "--evidence", "Comparison mentioned in conversation"],
    ]
    pending = repo.call("--batch", "-", input_text=json.dumps(later), control="reject-push", expected=2)
    assert pending["stage"] == "push" and pending["record_ids"][0] == first_id
    first = repo.call(
        "add-paper", "10.5555/motion-first", "--preferred-slug", slug, "--title", "First Motion Paper",
        "--year", "2024", "--authors", "Fixture Author", "--summary", "First registration",
    )
    assert first["merge_status"] == "merged" and first["record_ids"] == [first_id]

    published = repo.call(*pending["retry"])

    assert published["merge_status"] == "merged" and published["pr"] == 2
    actual, saved_note, saved_relation = published["record_ids"]
    assert actual == later_id and [saved_note, saved_relation] == pending["record_ids"][1:]
    assert repo.git("rev-parse", "main", bare=True) == published["merge_commit"]

    def fields(path: str) -> dict[str, Any]:
        source = repo.git("show", f"main:{LIBRARY}/{path}", bare=True)
        return dict(yaml.safe_load(source.split("---", 2)[1]))

    earlier = fields(f"papers/{first_id}.md")
    assert earlier["external_ids"]["doi"] == "10.5555/motion-first"
    assert earlier["reading"][-1]["status"] == "unverified"
    card = fields(f"papers/{later_id}.md")
    assert card["external_ids"]["doi"] == later_doi
    assert card["reading"][-1] == {"status": "read", "author": "user"}
    assert fields(f"notes/{saved_note}.md")["papers"] == [later_id]
    assert fields(f"relations/{saved_relation}.md")["from"] == {"type": "paper", "id": later_id}


def test_retry_revalidates_after_main_changes(repository: Repository) -> None:
    repo = repository
    blocked = repo.call(*note(), control="reject-merge", expected=2)
    (repo.main / "knowledge/summary.md").write_text("# Empty summary\n")
    repo.seed_change("knowledge/summary.md")

    invalid = repo.call(*blocked["retry"], expected=2)

    assert invalid["stage"] == "validate" and invalid["pr"] == blocked["pr"]
    assert len(repo.pr_log()["put"]) == 1 and repo.notes() == []


def test_retry_can_recreate_an_expired_worktree(repository: Repository) -> None:
    repo = repository
    blocked = repo.call(*note(), control="reject-merge", expected=2)
    repo.git("worktree", "remove", blocked["worktree"])

    published = repo.call(*blocked["retry"])

    assert published["record_ids"] == blocked["record_ids"]
    assert published["pr"] == blocked["pr"] and published["merge_status"] == "merged"
    assert len(repo.notes()) == 1


def test_unchanged_record_needs_no_pr(repository: Repository) -> None:
    outcome = repository.call("add-paper", DOI, "--summary", "Initial summary")

    assert outcome["merge_status"] == "unchanged" and outcome["pr"] is None
    assert outcome["record_ids"] == [PAPER]
    assert repository.refs() == ["main"]


def test_stop_file_blocks_pending_pr_until_removed(repository: Repository) -> None:
    repo = repository
    blocked = repo.call(*note(), control="reject-merge", expected=2)
    common = Path(repo.git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    stop_file = common / "reading-library-publication.disabled"
    stop_file.touch()

    stopped = repo.call(*blocked["retry"], expected=2)

    assert stopped["error"] == "publication_disabled" and stopped["pr"] == 1
    assert len(repo.pr_log()["put"]) == 1
    assert repo.notes() == []
    stop_file.unlink()
    assert repo.call(*blocked["retry"])["merge_status"] == "merged"
