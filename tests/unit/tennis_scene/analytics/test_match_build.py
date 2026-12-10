"""Exercise the analytics receipt workflow without requiring PostgreSQL."""

from __future__ import annotations

import json
import re
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import uvicorn

from src.tennis_scene import point_outcome_review
from src.tennis_scene.analytics.__main__ import main as analytics_main
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.match_build import build
from src.tennis_scene.analytics.match_build.build import (
    PolicyChoice,
    build_match_analytics,
)
from src.tennis_scene.analytics.match_build.database import DatabaseSpec
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    annotated_clip_timeline,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import (
    generate_match_manifest,
    read_match_inventory,
    verify_match_manifest,
)
from src.tennis_scene.point_outcome_review import server as review_server
from src.tennis_scene.point_outcomes import (
    read_match_point_outcomes,
    review_input_sha256,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from tests.support.tennis_scene.analytics_identity import make_identity_fixture
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture


@pytest.fixture
def match(tmp_path: Path) -> MatchLayout:
    inputs = make_ingest_fixture(tmp_path)
    point: dict[str, Any] = {
        "created_by": "fixture", "protocol": "test", "terminal_cause": "unknown",
        "undetermined_reason": "Occluded", "cause_detail": None, "winner_side": None,
        "point_key": "point", "match_point_key": None, "winner_team": None,
        "terminal_event_id": None, "terminal_frame": None, "terminal_time_s": None,
        "deciding_contact_event_id": None, "deciding_contact_side": None,
        "confidence": "low", "winner_consistency": "consistent", "rationale": "Fixture",
        "evidence": {"cameras": ["cam0"], "frames": [1]}, "serve_attempts": [],
    }
    layout = MatchLayout(make_identity_fixture(
        inputs, point_outcomes={row["clip_id"]: point for row in inputs.clips},
    ))
    write_json_atomic(
        layout.point_outcome_review_json,
        {
            "schema_version": 1,
            "match_id": layout.match_id,
            "created_by": "human",
            "rounds": [],
        },
    )
    splits = json.loads(layout.evaluation_splits_json.read_bytes())
    splits["splits"] = {"train": [], "val": [], "test": list(layout.clip_names())}
    write_json_atomic(layout.evaluation_splits_json, splits)
    generate_match_manifest(layout.root)
    return layout


@pytest.fixture
def calls(match: MatchLayout, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    log: list[str] = []

    def start(spec: DatabaseSpec, *, data: Path) -> SimpleNamespace:
        log.append("start-database")
        data.mkdir()
        return SimpleNamespace(
            receipt=lambda: {"instance": spec.instance, "container": spec.container},
            environment=dict,
            psql=lambda *args, **kwargs: (
                "7" if kwargs.get("input_text") == build._OWNER_TEAM else "f"
            ),
        )

    def remove(spec: DatabaseSpec) -> None:
        assert spec.instance is not None
        log.append("remove-database")

    run_system = subprocess.run

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if argv[1:3] != ["-m", "src.tennis_scene.analytics"]:
            return run_system(argv, **kwargs)
        _, _, _, command, *args = argv
        log.append(command)
        if command == "audit":
            with redirect_stdout(StringIO()) as capture:
                code = analytics_main([command, *args])
            return subprocess.CompletedProcess(argv, code, capture.getvalue().encode(), b"")
        if command == "db":
            stdout = (
                b"" if args == ["upgrade"] else b"No new upgrade operations detected.\n"
            )
            return subprocess.CompletedProcess(argv, 0, stdout, b"")
        receipt: dict[str, Any] = {}
        if command == "ingest":
            players = (
                Path(kwargs["cwd"]) / args[args.index("--sequence-player-output") + 1]
            )
            write_json_atomic(players, {"observations": []})
            receipt = {"match_context_id": 23, "ingest_run_id": 31}
        if command == "outcome-gt":
            reviewed = bool(
                read_match_point_outcomes(match).review.rounds
            )
            receipt = {
                "gt_sha256": "f" * 64,
                "label_source_kinds": {"human_reviewed": 1, "ai_draft": 2}
                if reviewed
                else {"ai_draft": 3},
            }
        if command == "metrics":
            mode = args[args.index("--mode") + 1]
            reviewed = "--terminal-gt-sha256" in args
            assert reviewed == (mode == "reviewed_sequence")
            assert "--fact-policy" not in args
            receipt = {
                "mode": mode,
                "clip_count": 3,
                "fact_policy_sha256": None,
                "statistics_version": "fixture",
                "outcome_gt_policy": {"sources": ["human_reviewed", "human_corrected"]}
                if reviewed
                else None,
                "point_outcomes": [{}] * 3 if reviewed else [],
                "metric_snapshots": [{"status": "unavailable"}],
            }
        return subprocess.CompletedProcess(argv, 0, json.dumps(receipt).encode(), b"")

    monkeypatch.setattr(build, "start_database", start)
    monkeypatch.setattr(build, "remove_database", remove)
    monkeypatch.setattr(build.subprocess, "run", run)
    return log


def _review_payload(layout: MatchLayout, names: tuple[str, ...]) -> dict[str, Any]:
    outcome = read_match_point_outcomes(layout)
    result: dict[str, Any] = outcome.review.model_dump(mode="json")
    digests = outcome.annotation_digests()
    points: list[dict[str, Any]] = []
    for name in names:
        clip_id = layout.clip_id(name)
        points.append({
            "clip_name": name,
            "input_sha256": review_input_sha256(outcome.points[clip_id], digests[clip_id]),
            "provenance": "human_reviewed",
            "changes": {},
            "reviewed": None,
            "note": None,
        })
    result["rounds"].append({
        "date": "2026-12-09",
        "reviewer": {"kind": "human", "role": "human"},
        "points": points,
    })
    return result


def _save_review(layout: MatchLayout) -> None:
    write_json_atomic(layout.point_outcome_review_json, _review_payload(layout, layout.clip_names()))


def _save_timed_correction(layout: MatchLayout, name: str) -> None:
    review = _review_payload(layout, (name,))
    review["rounds"][0]["points"][0].update(
        provenance="human_corrected",
        changes={"terminal_frame": 30, "terminal_time_s": 1.0},
    )
    write_json_atomic(layout.point_outcome_review_json, review)


def test_reconfirming_a_clip_preserves_the_original_correction(
    match: MatchLayout,
) -> None:
    name = match.clip_names()[0]
    _save_timed_correction(match, name)
    prior = read_match_point_outcomes(match)
    release = read_annotated_match(match.root)
    timelines = tuple(annotated_clip_timeline(clip) for clip in release.clips)
    new_round = _review_payload(match, (name,))["rounds"][-1]
    review_path = match.point_outcome_review_json
    original_bytes = review_path.read_bytes()

    new_round["date"] = "2026-12-08"
    with pytest.raises(ValueError, match="Point review rounds must follow the review dates"):
        review_server._save_review(
            match, prior, timelines, (name,), json.dumps(new_round).encode(),
        )
    assert review_path.read_bytes() == original_bytes

    new_round["date"] = "2026-12-10"
    review_server._save_review(
        match, prior, timelines, (name,), json.dumps(new_round).encode(),
    )
    saved = read_match_point_outcomes(match)
    assert len(saved.review.rounds) == 2
    assert saved.review.rounds[0].canonical_bytes() == prior.review.rounds[0].canonical_bytes()
    assert type(saved.review.rounds[0].points[0].changes["terminal_time_s"]) is float
    assert saved.review.rounds[1].model_dump(mode="json") == new_round
    assert saved.points[match.clip_id(name)]["provenance"] == "human_reviewed"


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        url + "review", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Origin": url.rstrip("/")},
    )
    with urlopen(request, timeout=5) as response:
        result: dict[str, Any] = json.load(response)
        return result


def test_reviewed_http_save_continues_and_pins_completed_statistics(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "statistics"
    folder = output / "reviewed_sequence"
    strict = PolicyChoice("strict")
    argv = [
        "match-build",
        "run",
        str(match.root),
        "--output",
        str(output),
        "--database",
        "cleanup",
        "--strict",
        "--review-port",
        "0",
    ]
    # The synthetic ingest fixture has byte stubs for media. The video encoder
    # has its own real FFmpeg fixture in the match pipeline integration test.
    monkeypatch.setattr(
        point_outcome_review, "_review_video",
        lambda _clip, _layout, _start, _stop, dst: dst.write_bytes(b"review video"),
    )
    path = match.point_outcome_review_json
    names = match.clip_names()
    _save_timed_correction(match, names[0])
    prior = read_match_point_outcomes(match)
    prior_clip_id = match.clip_id(names[0])
    prior_hash = review_input_sha256(
        prior.points[prior_clip_id], prior.annotation_digests()[prior_clip_id],
    )
    generate_match_manifest(match.root)
    work_review = tmp_path / "work-review.json"
    work_review.hardlink_to(path)
    before = path.read_bytes()
    inventory = read_match_inventory(match.root)

    def interrupt(server: uvicorn.Server, *, sockets: list[socket.socket]) -> None:
        assert sockets[0].getsockname()[0] == "127.0.0.1"
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(uvicorn.Server, "run", interrupt)
        assert analytics_main(argv) == 130
    assert "http://localhost:" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert path.samefile(work_review)
    assert calls == ["audit"]
    assert json.loads((folder / "progress.json").read_bytes())["stages"]["outcome-gt"]["status"] == "waiting_for_input"
    audit = folder / "ingest-audit.json"
    before_review = audit.read_bytes()
    assert (
        json.loads(before_review)["input_hashes"]["match_sha256sums_sha256"]
        == inventory.checksums_sha256
    )

    run_server = uvicorn.Server.run
    servers: list[uvicorn.Server] = []

    def remember(server: uvicorn.Server, *, sockets: list[socket.socket]) -> None:
        servers.append(server)
        run_server(server, sockets)

    monkeypatch.setattr(uvicorn.Server, "run", remember)
    with ThreadPoolExecutor(max_workers=1) as pool:
        command = pool.submit(analytics_main, argv)
        try:
            deadline = monotonic() + 5
            stderr = ""
            while (url_match := re.search(r"http://localhost:\d+/", stderr)) is None:
                assert not command.done(), command.exception()
                assert monotonic() < deadline, stderr
                stderr += capsys.readouterr().err
                sleep(0.01)
            url = url_match[0]
            with urlopen(url, timeout=5) as response:
                page = response.read().decode()
            data_match = re.search(
                r'<script id="review-data" type="application/json">(.*?)</script>', page
            )
            assert data_match is not None
            data = json.loads(data_match[1])
            assert "レビューを保存" in page
            assert data["latest_review_date"] == "2026-12-09"
            assert "review" not in data
            assert [row["name"] for row in data["rows"]] == list(names[1:])
            with urlopen(Request(url + f"{names[1]}.mp4", headers={"Range": "bytes=0-5"}), timeout=5) as response:
                assert response.status == 206
                assert response.read() == b"review"

            payload = _review_payload(match, names[1:])["rounds"][-1]
            edits = payload["points"]
            for edit, row in zip(edits, data["rows"], strict=True):
                assert edit["input_sha256"] == row["input_sha256"]
            last = edits.pop()
            with pytest.raises(HTTPError, match="400") as missing:
                _post(url, payload)
            with missing.value as response:
                assert names[-1] in json.load(response)["detail"]
            edits.append(last)
            first = edits[0].copy()
            edits[0]["input_sha256"] = "0" * 64
            with pytest.raises(HTTPError, match="400") as stale:
                _post(url, payload)
            with stale.value as response:
                assert "different input" in json.load(response)["detail"]
            edits[0] = {
                **first, "provenance": "human_corrected", "changes": {"terminal_cause": "invalid"},
            }
            with pytest.raises(HTTPError, match="400") as invalid:
                _post(url, payload)
            with invalid.value as response:
                assert "Invalid terminal cause" in json.load(response)["detail"]
            assert path.samefile(work_review)
            assert path.read_bytes() == before
            assert not command.done()
            assert not (folder / "statistics.json").exists()
            assert calls == ["audit"]
            edits[0] = {
                **first, "provenance": "human_corrected",
                "changes": {"terminal_cause": "net_error", "undetermined_reason": None, "rationale": "Visible net error"},
            }
            assert "保存しました" in _post(url, payload)["message"]
            assert command.result(timeout=5) == 0
        finally:
            for server in servers:
                server.should_exit = True

    assert not path.samefile(work_review)
    assert work_review.read_bytes() == before
    saved = read_match_point_outcomes(match)
    assert len(saved.review.rounds) == 2
    assert saved.review.rounds[0].canonical_bytes() == prior.review.rounds[0].canonical_bytes()
    assert saved.review.rounds[1].model_dump(mode="json") == payload
    assert review_input_sha256(
        saved.points[prior_clip_id], saved.annotation_digests()[prior_clip_id],
    ) == prior_hash
    published = read_match_inventory(match.root)
    assert published.manifest_sha256 == inventory.manifest_sha256
    assert published.reconstruction_checksums_sha256 == inventory.reconstruction_checksums_sha256
    published.verify_file(path)
    assert json.loads((folder / "upgrade.json").read_bytes())["stdout"] == ""
    assert (
        "No new upgrade operations"
        in json.loads((folder / "schema.json").read_bytes())["stdout"]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "complete"
    assert calls.count("audit") == 2
    assert calls[-3:] == ["positioning", "metrics", "remove-database"]
    state = json.loads((folder / "progress.json").read_bytes())
    new_checksums = json.loads(audit.read_bytes())["input_hashes"]["match_sha256sums_sha256"]
    assert new_checksums == state["match"]["checksums_sha256"] == dual_sha256(match.checksums)
    assert before_review != audit.read_bytes()
    receipt = folder / "statistics.json"
    report = json.loads(receipt.read_bytes())
    assert report["mode"] == "reviewed_sequence"
    assert report["outcome_gt_policy"]["sources"] == [
        "human_reviewed",
        "human_corrected",
    ]
    assert report["fact_policy_selection"] == "strict"
    assert report["fact_policy_sha256"] is None
    verify_match_manifest(match.root)

    # Reopen a completed receipt produced by the old resume path, which pinned
    # the pre-review audit even after rebuilding the database with the new review.
    audit.write_bytes(before_review)
    state["stages"]["ingest-audit"]["sha256"][audit.name] = dual_sha256(audit)
    write_json_atomic(folder / "progress.json", state)
    commands = (folder / "commands.sh").read_bytes()
    calls.clear()
    assert build_match_analytics(
        match.root, output, choice=strict, database_lifetime="cleanup"
    ) == result
    assert calls == ["audit"]
    assert json.loads(audit.read_bytes())["input_hashes"]["match_sha256sums_sha256"] == new_checksums
    assert (folder / "commands.sh").read_bytes().startswith(commands)

    calls.clear()
    assert (
        build_match_analytics(
            match.root, output, choice=strict, database_lifetime="cleanup"
        )
        == result
    )
    assert not calls
    assert len(servers) == 1
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="Completed analytics receipt has changed"):
        build_match_analytics(
            match.root, output, choice=strict, database_lifetime="cleanup"
        )


def test_occupied_review_port_stops_without_saving(
    match: MatchLayout, tmp_path: Path, calls: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    review = match.point_outcome_review_json
    before = review.read_bytes()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        argv = [
            "match-build", "run", str(match.root), "--output", str(tmp_path / "statistics"),
            "--database", "cleanup", "--strict", "--review-port", str(port),
        ]
        assert analytics_main(argv) == 1
    error = capsys.readouterr().err
    assert f"127.0.0.1:{port}" in error
    assert "Choose --review-port" in error
    assert review.read_bytes() == before
    assert calls == ["audit"]


@pytest.mark.parametrize(
    ("choice", "stage"), [(None, "statistics"), (PolicyChoice("derive"), "fact-audit")],
)
def test_policy_input_waits_do_not_open_a_review(
    match: MatchLayout, tmp_path: Path, calls: list[str],
    choice: PolicyChoice | None, stage: str,
) -> None:
    result = build_match_analytics(
        match.root, tmp_path / "statistics", choice=choice, database_lifetime="cleanup",
        on_review_wait=lambda _: pytest.fail("Opened review before checking policy inputs"),
    )
    assert (result["status"], result["stage"]) == ("waiting_for_input", stage)
    assert "--strict" in result["resume"]
    assert calls == ["audit"]


def test_annotation_only_requires_an_explicit_policy_and_does_not_use_reviewed_sources(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
) -> None:
    output = tmp_path / "statistics"
    folder = output / "annotated_sequence"
    mode = "annotated_sequence"
    missing = build_match_analytics(
        match.root, output, mode=mode, database_lifetime="cleanup"
    )
    assert missing["status"] == "waiting_for_input"
    assert "--strict" in missing["resume"]
    derive = build_match_analytics(
        match.root,
        output,
        mode=mode,
        choice=PolicyChoice("derive"),
        database_lifetime="cleanup",
    )
    assert derive["stage"] == "fact-audit"
    assert "train" in derive["reason"]
    assert not (folder / "statistics.json").exists()
    assert "metrics" not in calls

    result = build_match_analytics(
        match.root,
        output,
        mode=mode,
        choice=PolicyChoice("strict"),
        database_lifetime="cleanup",
    )
    assert result["status"] == "complete"
    report = json.loads((folder / "statistics.json").read_bytes())
    assert report["mode"] == "annotated_sequence"
    assert report["outcome_gt_policy"] is None
    assert report["fact_policy_selection"] == "strict"
    assert not (output / "reviewed_sequence").exists()
    assert "positioning" not in calls


def test_score_gap_holds_reviewed_build_and_leaves_annotated_sequence_available(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    document = json.loads(match.score_json.read_bytes())
    document["scores"]["clip_030"]["before"]["points"] = [2, 1]
    write_json_atomic(match.score_json, document)
    generate_match_manifest(match.root)
    audit = ["audit", "--match-directory", str(match.root)]
    assert analytics_main(audit) == 1
    assert "clip_030: score chain or server order" in capsys.readouterr().err

    output = tmp_path / "statistics"
    strict = PolicyChoice("strict")
    reviewed = build_match_analytics(
        match.root, output, choice=strict, database_lifetime="cleanup"
    )
    folder = output / "reviewed_sequence"
    audit_receipt = json.loads((folder / "ingest-audit.json").read_bytes())
    assert reviewed["status"] == "waiting_for_input"
    assert reviewed["stage"] == "outcome-gt"
    assert reviewed["reason"] == audit_receipt["reason"]
    assert "Publish the corrected inputs" in reviewed["resume"]
    assert audit_receipt["reason_code"] == "human_score_chain_mismatch"
    assert audit_receipt["clip_id"] == "match_001/clip_030"
    state = json.loads((folder / "progress.json").read_bytes())
    assert state["stages"]["identity"]["status"] == "complete"
    assert state["stages"]["statistics"]["status"] == "not_run"
    assert not (folder / "statistics.json").exists()
    assert "outcome-gt" not in calls

    annotated = build_match_analytics(
        match.root,
        output,
        mode="annotated_sequence",
        choice=strict,
        database_lifetime="cleanup",
    )
    folder = output / "annotated_sequence"
    assert annotated["status"] == "complete"
    assert json.loads((folder / "ingest-audit.json").read_bytes()) == audit_receipt
    state = json.loads((folder / "progress.json").read_bytes())
    assert state["stages"]["outcome-gt"]["status"] == "not_run"
    report = json.loads((folder / "statistics.json").read_bytes())
    assert report["mode"] == "annotated_sequence"
    assert report["outcome_gt_policy"] is None
    assert "outcome-gt" not in calls


def test_analytics_refuses_mutated_match_files_before_resuming(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
) -> None:
    output = tmp_path / "statistics"
    strict = PolicyChoice("strict")
    _save_review(match)
    build_match_analytics(
        match.root, output, choice=strict, database_lifetime="cleanup"
    )
    calls.clear()
    match.score_json.write_bytes(match.score_json.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256SUMS disagrees"):
        build_match_analytics(
            match.root, output, choice=strict, database_lifetime="cleanup"
        )
    assert not calls


def test_first_annotated_build_refuses_replaced_synchronized_media(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "statistics"
    media = match.clip_video("clip_009", "cam0")
    media.write_bytes(b"replacement synchronized video")
    argv = [
        "match-build", "run", str(match.root), "--output", str(output),
        "--mode", "annotated_sequence", "--database", "cleanup", "--strict",
    ]
    assert analytics_main(argv) == 1
    error = capsys.readouterr().err
    assert "clip_009: stale scene media or clip metadata" in error
    assert not (output / "annotated_sequence" / "statistics.json").exists()
    assert not calls


def test_shared_database_names_are_rejected_for_both_resources() -> None:
    for container, volume in (
        ("tennis-web-dev-match", "data"),
        ("temporary-db", "tennis-lab-3714-data"),
    ):
        with pytest.raises(ValueError, match="Shared databases are refused"):
            DatabaseSpec(container, volume, "test-owner")
