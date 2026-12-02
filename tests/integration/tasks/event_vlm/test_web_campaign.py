"""Run the distinct review stages on a six-frame retained JPEG store."""

from dataclasses import replace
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
from src.tasks.event_vlm.web_events import campaign as campaign_module
from src.tasks.event_vlm.web_events.campaign import Campaign
from src.tasks.event_vlm.web_events.inventory import inventory_document, read_inventory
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


def _install_fake_runner(repo: Path) -> None:
    relative = Path("knowledge/runs/run-i2733-meiji-event-labels-v4/README.md")
    (repo / relative).parent.mkdir(parents=True)
    (repo / relative).write_bytes((PROJECT_ROOT / relative).read_bytes())
    runtime = repo / ".agents/ops/lib"
    runtime.mkdir(parents=True)
    (runtime / "agents.conf").write_text('CODEX_MODEL="fixture"\n')
    runner = runtime / "agent_exec.sh"
    runner.write_text(
        "#!/usr/bin/env python3\n"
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
            failure = None
            if stage == "audit":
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


def test_blind_review_is_retryable_and_publishes_with_pts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    clips = read_inventory(root, store)
    (clip,) = clips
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
