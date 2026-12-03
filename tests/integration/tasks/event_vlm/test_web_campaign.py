"""Run the distinct review stages on a six-frame retained JPEG store."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from textwrap import dedent

import pytest

from src.tasks.annotation.migration.legacy_format.contracts import (
    read_json,
    sha256_file,
)
from src.tasks.annotation.migration.legacy_format.layout import video_path
from src.tasks.ball_detection.data.store import BallFrameStore
from src.tasks.ball_detection.generate_dataset.frame_store.builder import build_dataset
from src.tasks.base.annotation.media import probe_video
from src.tasks.event_vlm.web_events import __main__ as entrypoint
from src.tasks.event_vlm.web_events import campaign as campaign_module
from src.tasks.event_vlm.web_events.campaign import Campaign
from src.tasks.event_vlm.web_events.finalize import finalize_stopped
from src.tasks.event_vlm.web_events.inventory import (
    InputClip,
    inventory_document,
    read_inventory,
)
from src.tasks.event_vlm.web_events.labels import read_labels
from src.tasks.event_vlm.web_events.prompts import Stage
from src.tasks.event_vlm.web_events.retry import RetryPolicy
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.frame_sources import (
    CHAT_SOURCE,
    SourceRoots,
    write_chat,
)


def _install_fake_runner(repo: Path, *, retry_audit: bool = True) -> None:
    relative = Path("knowledge/runs/run-i2733-meiji-event-labels-v4/README.md")
    (repo / relative).parent.mkdir(parents=True)
    (repo / relative).write_bytes((PROJECT_ROOT / relative).read_bytes())
    runtime = repo / ".agents/ops/lib"
    runtime.mkdir(parents=True)
    (runtime / "agents.conf").write_text('CODEX_MODEL="fixture"\n')
    runner = runtime / "agent_exec.sh"
    runner.write_text(
        f"#!/usr/bin/env python3\nretry_audit = {retry_audit!r}\n"
        + dedent(
            """
            import hashlib
            import json
            import re
            import sys
            from pathlib import Path

            args = sys.argv[1:]
            run = Path(args[args.index("--run-dir") + 1])
            schema = Path(args[args.index("--json-schema") + 1])
            evidence = Path(args[args.index("--read-dir") + 1])
            prompt = sys.stdin.read()
            stage = run.parent.name
            assert (evidence / "overview-01.jpg").is_file()
            assert "CUE_ONLY_PRIMARY" not in prompt
            run.mkdir()
            (run / "prompt.md").write_text(prompt)
            (run / "output-schema.json").write_bytes(schema.read_bytes())
            failure = None
            if retry_audit and stage == "audit":
                failure = {"attempt-0001": "cli_error", "attempt-0002": "usage_limit"}.get(run.name)
            result = {
                "result": "failed" if failure else "completed",
                "turn_end_reason": failure if failure else "completed",
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "contract": {
                    "json_schema_sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
                    "settings": {"selected": {"model": "fixture"}},
                },
                "runtime": {
                    "session_id": stage,
                    "usage": {"value": {"input_tokens": 20, "output_tokens": 5}},
                    "runtime_errors": [{"message": "HTTP 429 Too Many Requests"}] if failure == "usage_limit" else [],
                },
                "started_at": 10,
                "finished_at": 12,
            }
            (run / "result.json").write_text(json.dumps(result))
            if failure:
                sys.exit(1)
            frame = 2 if stage == "audit" else 1
            review = {
                "clip_id": re.search(r"^Clip ID: (.+)$", prompt, re.M)[1],
                "events": [{
                    "frame": frame, "kind": "net", "subtype": "net_fault",
                    "frame_uncertainty": 0, "status": "certain", "confidence": "high",
                    "player_hint": "near" if stage == "primary" else None,
                    "ambiguous": False, "evidence": "The ball stopped at the net",
                    "frame_window_checked": [0, 3],
                }],
                "notes": "CUE_ONLY_PRIMARY" if stage == "primary" else "",
                "excluded_events": [],
                "unlabelable": [],
            }
            if stage == "adjudication":
                assert "Read the adjudication comparison at " in prompt
                comparison = json.loads((run.parents[1] / "comparison.json").read_text())
                assert comparison["primary"]["notes"] == "CUE_ONLY_PRIMARY"
                review = {"review": review, "rationale": "The ball hits the net at frame 1."}
            (run / "final.md").write_text(json.dumps(review))
            """
        ),
    )
    runner.chmod(0o700)


def _fixture_inputs(tmp_path: Path) -> tuple[Path, BallFrameStore, InputClip]:
    roots = SourceRoots(tmp_path)
    root = roots.outputs / "chat_annotation"
    prepared = write_chat(root)
    prepared.source.youtube_id = prepared.source.source_id
    path = root / "_preparation/src_a/run/clips/f000-006/clip_manifest.json"
    write_json_atomic(path, prepared.model_dump())
    write_json_atomic(
        root / "_preparation/src_a/run/ready/f000-006.json",
        {"files": {path.name: sha256_file(path), prepared.filename: prepared.sha256}},
    )
    write_json_atomic(
        root / "selection.json",
        {
            "channels": [
                {
                    "slug": "fixture",
                    "channel_name": "Fixture Tennis",
                    "channel_id": "channel-a",
                    "videos": [{"id": "src_a"}],
                }
            ],
        },
    )
    store = BallFrameStore(
        build_dataset(roots.config({"chat_annotation": CHAT_SOURCE}))
    )
    # Reproduce a retired MP4 with the source receipt and JPEG shard still present.
    video_path(root, prepared).unlink()
    (clip,) = read_inventory(root, store)
    return root, store, clip


def test_blind_review_is_retryable_and_publishes_with_pts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, clip = _fixture_inputs(tmp_path)
    clips = [clip]
    inventory = tmp_path / "inventory.json"
    write_json_atomic(inventory, inventory_document(root, store, clips))
    inputs = {
        clip.ball_path: sha256_file(clip.ball_path),
        clip.media_path: sha256_file(clip.media_path),
    }
    assert read_json(inventory)["media_kind"] == {"ball_store_jpeg": 1}
    assert read_json(inventory)["split_videos"] == {"train": 1}
    repo = tmp_path / "fake-repo"
    _install_fake_runner(repo)
    output = tmp_path / "campaign"
    cache = tmp_path / "image-evidence"
    campaign = Campaign(repo, output, "test-v1", 1, 30, evidence_cache=cache)
    with pytest.raises(ValueError, match="clip reviews failed"):
        campaign.run(clips, store, inventory)
    assert not (output / "manifest.json").exists()
    assert read_json(output / "report.json")["attempt_count"] == 2

    original_plan = sha256_file(output / "plan.json")
    original_prompt = campaign_module.review_prompt

    def revised_prompt(
        stage: Stage, *, clip_id: str, frames: int, evidence: Path, guide: str
    ) -> str:
        prompt: str = original_prompt(
            stage, clip_id=clip_id, frames=frames, evidence=evidence, guide=guide
        )
        return prompt + "\nUse one batch for overviews.\n"

    monkeypatch.setattr(campaign_module, "review_prompt", revised_prompt)
    sleeps: list[float] = []
    monkeypatch.setattr(campaign_module, "sleep", sleeps.append)
    recovered = replace(
        campaign,
        timeout=45,
        retry_reason="fixture recovered",
        retry=RetryPolicy(retries=2),
    )
    report = recovered.run(clips, store, inventory)
    assert report["attempt_count"] == 5
    assert report["event_disagreement_rate"] == 1.0
    assert report["tokens"] == {"input_tokens": 100, "output_tokens": 25}
    manifest = read_json(output / "manifest.json")
    entry = manifest["clips"][0]
    revision = read_json(output / manifest["execution_revision"]["path"])
    assert revision["initial_plan"]["sha256"] == original_plan
    assert sha256_file(output / "plan.json") == original_plan
    assert revision["plan"]["timeout_seconds"] == 45
    assert "/primary/attempt-0001/" in entry["primary"]["path"]
    assert "/audit/attempt-0003/" in entry["audit"]["path"]
    retry = read_json(output / "clips" / clip.clip_id / "audit/attempt-0003-retry.json")
    assert retry["automatic"] and retry["prior_attempt"] == "attempt-0002"
    assert 30 <= retry["delay_seconds"] <= 60
    assert len([seconds for seconds in sleeps if seconds > 0]) == 1
    latest = read_json(output / "clips" / clip.clip_id / "audit/state.json")
    assert latest["state"] == "completed" and latest["attempt"] == "attempt-0003"
    evidence = read_json(output / entry["evidence"]["path"])
    assert Path(evidence["path"]) == cache / clip.clip_id / "receipt.json"
    assert sha256_file(Path(evidence["path"])) == evidence["sha256"]
    assert entry["adjudication_rationale"] == "The ball hits the net at frame 1."
    normalized = read_json(output / entry["normalization"][0]["path"])
    assert normalized["stage"] == "primary"
    assert normalized["response_sha256"] == entry["primary"]["sha256"]
    assert normalized["omitted_nonshot_player_hints"] == [
        {"frame": 1, "kind": "net", "value": "near"}
    ]
    assert (
        read_json(output / entry["primary"]["path"])["events"][0]["player_hint"]
        == "near"
    )
    labels = read_labels(read_json(output / entry["labels"]["path"]), clip)
    assert [
        (row.frame, row.sport, row.subtype, row.player_hint) for row in labels.events
    ] == [(1, "tennis", "net_fault", None)]
    overlay = probe_video(output / entry["overlay"]["path"])
    assert [point * overlay.time_base for point in overlay.pts] == [
        Fraction(i, 30) for i in range(6)
    ]
    assert sha256_file(output / entry["overlay"]["path"]) == entry["overlay"]["sha256"]
    assert {path: sha256_file(path) for path in inputs} == inputs
    assert (
        replace(recovered, retry_reason=None).run(clips, store, inventory)[
            "attempt_count"
        ]
        == 5
    )


def test_stopped_publication_checks_saved_review_and_isolates_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, original = _fixture_inputs(tmp_path)
    confirmed = replace(
        original, store_record=replace(original.store_record, split="test")
    )
    interrupted, failed, unstarted = [
        replace(
            original,
            clip_id=key,
            store_record=replace(original.store_record, group_id=key),
        )
        for key in ("interrupted", "failed", "unstarted")
    ]
    clips = [confirmed, interrupted, failed, unstarted]
    repo = tmp_path / "fake-repo"
    _install_fake_runner(repo, retry_audit=False)
    output = tmp_path / "campaign"
    dataset = tmp_path / "data" / "partial-v1"
    inventory = output / "inventory.json"
    document = inventory_document(root, store, clips)
    write_json_atomic(inventory, document)
    campaign = Campaign(
        repo, output, dataset.name, 1, 30, evidence_cache=tmp_path / "evidence"
    )
    campaign.run([confirmed], store, inventory)
    (output / "manifest.json").unlink()
    plan = read_json(output / "plan.json")
    write_json_atomic(
        output / "plan.json", {**plan, "clip_ids": [clip.clip_id for clip in clips]}
    )
    clip_root = output / "clips" / confirmed.clip_id
    labels = clip_root / "labels.json"
    label_hash = sha256_file(labels)
    (clip_root / "result.json").unlink()
    overlay = clip_root / "review.mp4"
    overlay.unlink()
    interrupted_video = clip_root / ".review.partial.mp4"
    interrupted_video.write_bytes(b"saved interrupted encode")
    stopped = datetime.now(UTC)
    for clip, stage, state in (
        (interrupted, "audit", "running"),
        (failed, "primary", "failed"),
    ):
        write_json_atomic(
            output / "clips" / clip.clip_id / stage / "state.json",
            {
                "clip_id": clip.clip_id,
                "stage": stage,
                "state": state,
                "attempt": "attempt-0001",
                "updated_at": stopped.timestamp(),
            },
        )
    write_json_atomic(
        output / "launch-job.json",
        {
            "unit": "fixture",
            "started_at": (stopped - timedelta(seconds=100)).isoformat(),
        },
    )
    write_json_atomic(
        output / "stopped-by-parent.json",
        {
            "unit": "fixture.service",
            "stopped_at_utc": stopped.isoformat(),
            "annotation_codex_processes_after": 0,
            "clip_dirs": 3,
            "labels_json": 1,
            "result_json": 0,
        },
    )

    def forbidden(*_args: object) -> None:
        pytest.fail("a stopped campaign invoked a reviewer")

    monkeypatch.setattr(Campaign, "_invoke", forbidden)
    with pytest.raises(ValueError, match="stopped campaign is sealed"):
        campaign.run(clips, store, inventory)
    monkeypatch.setattr(entrypoint, "PROJECT_ROOT", repo)
    monkeypatch.setattr(entrypoint, "read_inventory", lambda *_args: clips)
    args = entrypoint._parser().parse_args(
        [
            "--source-root",
            str(root),
            "--ball-store",
            str(store.directory),
            "finalize",
            "--campaign",
            str(output),
            "--dataset",
            str(dataset),
        ]
    )
    result = entrypoint._execute(args)
    assert result["completed_clips"] == 1 and result["partial"]
    assert result == finalize_stopped(repo, output, dataset, clips, document)
    manifest = read_json(dataset / "manifest.json")
    report = read_json(dataset / manifest["report"]["path"])
    assert manifest["target_clips"] == 4
    assert {row["clip_id"]: row["state"] for row in manifest["exclusions"]} == {
        "interrupted": "interrupted",
        "failed": "failed_or_held",
        "unstarted": "unstarted",
    }
    assert report["clip_states"][1]["stages"]["audit"]["state"] == "running"
    assert report["class_by_split"]["test"]["net_fault"] == 1
    assert report["class_by_split"]["train"]["net_fault"] == 0
    assert report["attempt_count"] == 3
    assert report["run_wall_seconds"] == pytest.approx(100)
    assert report["completed_labels_without_result_at_stop"] == [confirmed.clip_id]
    assert (clip_root / "result.json").is_file()
    assert probe_video(overlay).pts
    assert interrupted_video.read_bytes() == b"saved interrupted encode"
    assert list((dataset / "sft").rglob("labels.json")) == []
    evaluation = dataset / "evaluation" / "test"
    partition = read_json(evaluation / "manifest.json")
    assert partition["use"] == "evaluation_only"
    [entry] = partition["clips"]
    assert (
        sha256_file(evaluation / entry["labels"]["path"])
        == label_hash
        == sha256_file(labels)
    )

    # The already published overlay and result must not bypass evidence checks.
    assert campaign.evidence_cache is not None
    jpeg = campaign.evidence_cache / confirmed.clip_id / "frames" / "00000.jpg"
    saved_jpeg = jpeg.read_bytes()
    jpeg.write_bytes(saved_jpeg + b"replacement")
    with pytest.raises(ValueError, match="saved visual evidence changed"):
        finalize_stopped(repo, output, dataset, clips, document)
    jpeg.unlink()
    with pytest.raises(ValueError, match="saved visual evidence changed"):
        finalize_stopped(repo, output, dataset, clips, document)
    jpeg.write_bytes(saved_jpeg)

    with overlay.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(
        ValueError, match="saved artifact differs|fixed campaign input differs"
    ):
        finalize_stopped(repo, output, dataset, clips, document)
    assert sha256_file(evaluation / entry["labels"]["path"]) == label_hash
