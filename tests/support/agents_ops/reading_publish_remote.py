"""Local SSH and GitHub REST stand-ins for reading-library publication tests."""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Never
from urllib.parse import parse_qs, urlsplit

REPO = "test-owner/reading-library"
BARE = Path(os.environ["READING_TEST_REMOTE"])
STATE = BARE / "fake-github.json"
LOCK_REF = "refs/heads/reading-library/lock"


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "--git-dir", str(BARE), *args], text=True
    ).strip()


def reply(value: Any, *, status: int | None = None) -> Never:
    if status is not None:
        print(f"HTTP/2 {status}\n")
    print(json.dumps(value))
    raise SystemExit(1 if status and status >= 400 else 0)


def synchronize(event: str) -> None:
    port = int(os.environ["READING_TEST_MERGE_PORT"])
    with socket.create_connection(("127.0.0.1", port), timeout=15) as channel:
        channel.sendall((event + "\n").encode())
        assert channel.recv(1) == b"1"


def first_observation() -> bool:
    path = Path(os.environ["READING_TEST_OBSERVATION"])
    try:
        path.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def git_proxy(argv: list[str]) -> None:
    command = [os.environ["READING_TEST_REAL_GIT"], *argv]
    if argv == ["ls-remote", "--refs", "origin", LOCK_REF]:
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode == 0 and result.stdout and first_observation():
            synchronize("second-saw-lock")
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        raise SystemExit(result.returncode)
    os.execv(command[0], command)


def github(argv: list[str]) -> None:
    method = argv[argv.index("--method") + 1]
    raw = argv[argv.index("--method") + 2]
    url = urlsplit(raw)
    prefix = f"repos/{REPO}/pulls"
    assert url.path == prefix or url.path.startswith(prefix + "/")
    suffix = url.path.removeprefix(prefix).strip("/")
    control = os.environ.get("READING_TEST_CONTROL", "")
    if method == "PUT" and control == "hold-first":
        synchronize("first-ready-to-merge")
    if method == "PUT" and control == "observe-second" and first_observation():
        synchronize("second-ready-to-merge")
    state = json.loads(STATE.read_text()) if STATE.exists() else {"prs": {}, "put": []}
    pulls = state["prs"]
    main = git("rev-parse", "refs/heads/main")

    def save() -> None:
        STATE.write_text(json.dumps(state))

    def snapshot(pr: dict[str, Any]) -> dict[str, Any]:
        branch = pr["branch"]
        return {
            **pr,
            "draft": False,
            "base": {"ref": "main", "sha": main, "repo": {"full_name": REPO}},
            "head": {
                "ref": branch,
                "sha": git("rev-parse", f"refs/heads/{branch}"),
                "repo": {"full_name": REPO},
            },
        }

    if not suffix:
        if method == "GET":
            query = parse_qs(url.query)
            assert query["state"] == ["all"]
            head = query["head"][0]
            reply(
                [
                    snapshot(row)
                    for row in pulls.values()
                    if head == f"test-owner:{row['branch']}"
                ]
            )
        assert method == "POST"
        creation = json.load(sys.stdin)
        assert creation["base"] == "main"
        assert not any(row["branch"] == creation["head"] for row in pulls.values())
        number = len(pulls) + 1
        pr = {
            "number": number,
            "title": creation["title"],
            "body": creation["body"],
            "branch": creation["head"],
            "state": "open",
            "merged": False,
        }
        pulls[str(number)] = pr
        save()
        if control == "lose-create":
            raise SystemExit("simulated lost PR creation response")
        reply(snapshot(pr))

    pr_key, _, action = suffix.partition("/")
    pr = pulls[pr_key]
    current = snapshot(pr)
    head = current["head"]["sha"]
    if method == "GET":
        if action == "files":
            lines = git("diff", "--name-status", f"{main}...{head}").splitlines()
            files = [
                {"filename": name, "status": {"A": "added", "M": "modified"}[status]}
                for status, name in (line.split("\t") for line in lines)
            ]
            if control == "extra-pr-file":
                files.append({"filename": "outside.md", "status": "modified"})
            reply(files)
        assert not action
        if control == "other-pr":
            current["body"] = "PR authored by another process"
        reply(current)

    assert method == "PUT" and action == "merge" and "--include" in argv
    request = json.load(sys.stdin)
    assert request == {"merge_method": "merge", "sha": head}
    state["put"].append({"pr": int(pr_key), "base": main, "head": head})
    save()
    if control == "reject-merge":
        reply({"message": "simulated merge refusal"}, status=405)
    merged_tree = git("merge-tree", "--write-tree", main, head)
    merge = git(
        "commit-tree",
        merged_tree,
        "-p",
        main,
        "-p",
        head,
        "-m",
        "Merge reading registration",
    )
    git("update-ref", "refs/heads/main", merge, main)
    pr.update(state="closed", merged=True, merge_commit_sha=merge)
    save()
    if control == "lose-merge":
        raise SystemExit("simulated lost merge response")
    reply({"merged": True, "sha": merge}, status=200)


def main() -> None:
    if sys.argv[1] == "api":
        github(sys.argv[2:])
        return
    if sys.argv[1] == "git-proxy":
        git_proxy(sys.argv[2:])
        return
    command, repository = shlex.split(sys.argv[-1])
    assert repository == REPO + ".git"
    assert command in {"git-upload-pack", "git-receive-pack"}
    os.execvp(command, [command, str(BARE)])


if __name__ == "__main__":
    main()
