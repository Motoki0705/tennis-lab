import json
from pathlib import Path
from typing import Any

import av
import pytest
from PIL import Image

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.dataset import DATASET_SCHEMA
from src.tasks.event_vlm.inputs import InputSettings, derive_input, render_frame_sheets
from src.tasks.event_vlm.media import video_clock
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    ExcludedContact,
    GroundTruth,
    TargetView,
    UpstreamPeak,
    Window,
    WindowView,
)
from src.tasks.event_vlm.teacher import __main__ as teacher_cli
from src.tasks.event_vlm.teacher.campaign import (
    Campaign,
    Case,
    _run_campaign,
    prepare_sheets,
)
from src.tasks.event_vlm.teacher.codex import Codex, CodexSettings
from src.tasks.event_vlm.teacher.planning import (
    TrainInput,
    load_train,
    select_pilot,
    target_for,
)
from src.tasks.event_vlm.teacher.report import _verify
from src.utils.io import load_json, write_json_atomic, write_jsonl

FPS = (10, 1)
SIZE = (80, 48)
SETTINGS = InputSettings(
    camera_ids=("side",), before_s=0.1, after_s=0.1, sample_fps=FPS, size=SIZE
)
LABELS = {
    "bounce": ("bounce", "bounce"),
    "underhand": ("shot", "serve_underhand"),
    "let": ("net", "service_let"),
}


def _input(dataset: Path) -> str:
    dataset.mkdir()
    clip_cases = (*LABELS, "false-positive", "excluded", "validation", "testing")
    video = dataset / "test-video.mp4"
    with av.open(str(video), "w") as writer:
        stream = writer.add_stream("libx264", rate=10)
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        for frame in range(12):
            picture = av.VideoFrame.from_image(
                Image.new("RGB", SIZE, (frame * 10, 25, 50))
            )
            writer.mux(stream.encode(picture))
        writer.mux(stream.encode())
    with av.open(str(video)) as reader:
        clock = video_clock(reader.streams.video[0], FPS, SIZE, 12)
    asset = Asset(path=video.name, sha256=sha256_file(video))
    missing = Asset(path="held-out.mp4", sha256="a" * 64)
    cameras = ("side", "baseline")
    target_views = tuple(
        TargetView(camera_id=camera, pts=clock.pts(5), time_base=clock.time_base)
        for camera in cameras
    )
    candidates, windows = [], []
    clips = {}
    for name in clip_cases:
        split = (
            "val" if name == "validation" else "test" if name == "testing" else "train"
        )
        source = (
            "upstream_pred" if name in ("false-positive", "excluded") else "oracle_gt"
        )
        kind, subtype = LABELS.get(name, ("bounce", "bounce"))
        truth = GroundTruth(
            event_id=f"private-annotation-{name}",
            original_frame=5,
            kind=kind,
            subtype=subtype,
            annotation_status="certain",
        )
        excluded = (
            (ExcludedContact(event_id="outside", original_frame=5, old_kind="bounce"),)
            if name == "excluded"
            else ()
        )
        candidate = Candidate(
            candidate_id=name,
            clip_id=name,
            split=split,
            source=source,
            original_frame=5,
            original_fps=FPS,
            camera_views=target_views,
            ground_truth=truth if source == "oracle_gt" else None,
            upstream=UpstreamPeak(kind="bounce", coverage=True)
            if source == "upstream_pred"
            else None,
            match="unscored"
            if excluded
            else "fp"
            if source == "upstream_pred"
            else None,
            score_clip_outcome="fp" if source == "upstream_pred" else None,
            annotation_coverage=True,
            ignored_reason="excluded_v4_contact" if excluded else None,
            excluded_event_id="outside" if excluded else None,
            nearby_excluded_contacts=excluded,
        )
        media = asset if split == "train" else missing
        window = Window(
            candidate_id=name,
            clip_id=name,
            split=split,
            original_fps=FPS,
            clip_frames=12,
            source_start=0,
            source_stop=12,
            target_frame=5,
            camera_views=tuple(
                WindowView(
                    camera_id=camera,
                    source=media,
                    video=media,
                    source_clock=clock,
                    window_clock=clock,
                    size=SIZE,
                )
                for camera in cameras
            ),
        )
        clips[name] = {"split": split}
        candidates.append(candidate.model_dump(mode="json"))
        windows.append(window.model_dump(mode="json"))
    records = [
        write_jsonl(dataset / "candidates.jsonl", candidates),
        write_jsonl(dataset / "windows.jsonl", windows),
    ]
    manifest = dataset / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": DATASET_SCHEMA,
            "max_window": {"before_s": 0.4, "after_s": 0.6},
            "clips": clips,
            "records": [
                {"path": path.name, "sha256": sha256_file(path)} for path in records
            ],
        },
    )
    pin: str = sha256_file(manifest)
    return pin


def _draft(name: str, stage: str) -> dict[str, Any]:
    kind, subtype = LABELS.get(name, (None, None))
    if stage == "blind" and name in ("underhand", "let"):
        kind = subtype = None
    status = (
        "resolved" if kind else "no_event" if name == "false-positive" else "unresolved"
    )
    return {
        "status": status,
        "kind": kind,
        "subtype": subtype,
        "rationale": "The trajectory changes along the court plane."
        if stage == "repair"
        else "The target interpretation uses the visible ball path.",
        "observations": [
            {
                "observation_id": "o1",
                "camera_id": "side",
                "source_frame": 5,
                "text": "The ball is near the court markings.",
            }
        ],
        "temporal_order": ["o1"],
        "evidence": ["o1"],
    }


def test_campaign_resumes_and_only_publishes_independently_audited_train_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, work, output = (tmp_path / name for name in ("input", "work", "release"))
    manifest = _input(dataset)
    train = load_train(dataset, manifest)
    selected = select_pilot(train.candidates.values(), 5, 14)
    settings = CodexSettings("fake", "max", "default", "test")

    def execute(destination: Path, *, replay_only: bool = False) -> None:
        _run_campaign(
            dataset,
            manifest,
            work,
            destination,
            train,
            selected,
            SETTINGS,
            14,
            Codex(settings, "test-commit", replay_only=replay_only),
            1,
        )

    invocations: list[tuple[str, str]] = []
    delays: list[int] = []

    def invoke(
        self: Codex,
        path: Path,
        prompt: str,
        images: tuple[Path, ...],
        schema: dict[str, Any],
    ) -> tuple[int, str | None]:
        request = load_json(path / "started.json")
        name, stage = request["candidate_id"], request["stage"]
        assert name not in ("validation", "testing")
        invocations.append((name, stage))
        assert all(path.exists() for path in images)
        events: list[dict[str, Any]] = [
            {"type": "thread.started", "thread_id": f"session-{len(invocations)}"},
            {"type": "turn.started"},
        ]
        if (
            name == "bounce"
            and stage == "blind"
            and invocations.count(("bounce", "blind")) == 1
        ):
            events.append(
                {"type": "turn.failed", "error": {"message": "429 Too Many Requests"}}
            )
            (path / "events.jsonl").write_text(
                "\n".join(map(json.dumps, events)), encoding="utf-8"
            )
            return 1, "rate limited"
        if stage == "blind":
            assert (
                "private-annotation-" not in prompt
                and "expected decision:" not in prompt
            )
        elif stage == "adjudicate":
            assert len(images) > 1 and prompt.count("all saved cameras") == 1
            if (
                name == "underhand"
                and invocations.count(("underhand", "adjudicate")) == 1
            ):
                return 1, "simulated local interruption"
        else:
            assert "private-annotation-" not in prompt and len(images) == 1

        if stage in ("blind", "conditioned", "repair"):
            value = _draft(name, stage)
            if stage == "conditioned":
                assert "expected decision:" in prompt and name == "underhand"
        elif stage == "adjudicate":
            verdict = {
                "underhand": "confirm",
                "let": "label_issue",
                "excluded": "exclude",
            }[name]
            value = {
                "verdict": verdict,
                "reason": "Compared both visual contexts at side f5.",
            }
        else:
            rejected = stage == "audit" and name == "bounce"
            value = {
                "verdict": "fail" if rejected else "pass",
                "reason": "The contact claim is unsupported."
                if rejected
                else "Evidence checked against side f5.",
                "issues": ["unsupported"] if rejected else [],
            }
        write_json_atomic(path / "response.json", value)
        events.append(
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": (path / "response.json").read_text(),
                },
            }
        )
        events.append(
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 25,
                    "cached_input_tokens": 10,
                    "output_tokens": 3,
                },
            }
        )
        (path / "events.jsonl").write_text(
            "\n".join(map(json.dumps, events)), encoding="utf-8"
        )
        return 0, None

    monkeypatch.setattr(Codex, "_invoke", invoke)
    monkeypatch.setattr("src.tasks.event_vlm.teacher.codex.time.sleep", delays.append)
    with pytest.raises(RuntimeError, match="simulated local interruption"):
        execute(output)
    assert not output.exists()
    assert delays == [10]
    blind_attempts = [name for name, stage in invocations if stage == "blind"]
    assert len(blind_attempts) == 6
    execute(output)
    assert [name for name, stage in invocations if stage == "blind"] == blind_attempts
    assert _verify(train, output, None) == {
        "cases": 5,
        "teachers": 3,
        "attempts": 16,
    }
    teachers = {
        row["candidate_id"]: row
        for line in (output / "teachers.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    assert set(teachers) == {"bounce", "underhand", "false-positive"}
    assert teachers["bounce"]["revision_of_sha256"] is not None
    assert (
        teachers["bounce"]["rationale"]
        == "The trajectory changes along the court plane."
    )
    assert teachers["underhand"]["label_conditioned"] is True
    assert teachers["false-positive"]["status"] == "no_event"
    assert all(
        teacher["teacher_context_sha256"] is None for teacher in teachers.values()
    )
    report = load_json(output / "report.json")
    assert report["first_audit"] == {"fail": 1, "pass": 2}
    assert report["reaudit"] == {"pass": 1}
    assert report["blind_agreement"]["matches"] == 2
    assert report["dispositions"] == {"accepted": 3, "excluded": 1, "label_issue": 1}
    assert report["cost"]["observed"]["uncached_input_tokens"] == 210
    assert report["cost"]["missing_attempts"]["input_tokens"] == 2
    assert (work / "examples/index.html").read_text().count("<article>") == 5

    completed_invocations = len(invocations)
    execute(output, replay_only=True)
    assert len(invocations) == completed_invocations
    _reject_reshashed_teacher_changes(output, train)
    (output / "teachers.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verify(train, output, None)


def _reject_reshashed_teacher_changes(output: Path, train: TrainInput) -> None:
    teachers_path, manifest_path = output / "teachers.jsonl", output / "manifest.json"
    original = teachers_path.read_bytes()
    manifest = manifest_path.read_bytes()
    for field, value in (
        ("rationale", "Edited after review."),
        ("label_conditioned", False),
    ):
        rows = [json.loads(line) for line in original.splitlines()]
        # This draft was generated by conditioning on the annotation.
        next(row for row in rows if row["candidate_id"] == "underhand")[field] = value
        write_jsonl(teachers_path, rows)
        updated = json.loads(manifest)
        next(row for row in updated["files"] if row["path"] == "teachers.jsonl")[
            "sha256"
        ] = sha256_file(teachers_path)
        write_json_atomic(manifest_path, updated)
        with pytest.raises(
            ValueError,
            match="Released teacher differs from the audited response or provenance",
        ):
            _verify(train, output, None)
    teachers_path.write_bytes(original)
    manifest_path.write_bytes(manifest)


def test_blind_rejects_teacher_only_sheets_with_forged_shared_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "dataset"
    train = load_train(dataset, _input(dataset))
    key = "bounce"
    window = train.windows[key]
    shared = derive_input(window, SETTINGS)
    extended = derive_input(
        window,
        InputSettings(
            before_s=0.4,
            after_s=0.6,
            sample_fps=FPS,
            camera_ids=("side", "baseline"),
            size=SIZE,
            context="teacher_only",
        ),
    )
    case_dir = tmp_path / "case"
    cache = case_dir / "shared"
    render_frame_sheets(extended, dataset, cache)
    manifest = load_json(cache / "manifest.json")
    manifest.update(input_sha256=shared.sha256, input=shared.descriptor())
    write_json_atomic(cache / "manifest.json", manifest)

    def unexpected_codex(*args: object, **kwargs: object) -> None:
        pytest.fail("A different input was passed to Codex")

    monkeypatch.setattr(Codex, "call", unexpected_codex)
    candidate = train.candidates[key]
    codex = Codex(CodexSettings("fake", "max", "default", "test"), "test")
    campaign = Campaign(dataset, SETTINGS, train.before_s, train.after_s, codex)
    with pytest.raises(
        ValueError, match="Saved frame sheets differ from the pinned plan"
    ):
        campaign.blind_generate(
            Case(candidate, window, case_dir, target_for(candidate))
        )


@pytest.mark.parametrize("split", ["val", "test"])
def test_existing_sheet_cache_does_not_bypass_train_guard(
    tmp_path: Path, split: str
) -> None:
    dataset = tmp_path / "dataset"
    train = load_train(dataset, _input(dataset))
    window = train.windows["bounce"].model_copy(update={"split": split})
    cache = tmp_path / "already-rendered"
    cache.mkdir()
    with pytest.raises(
        ValueError, match=f"Training input requires the train split, received {split}"
    ):
        prepare_sheets(derive_input(window, SETTINGS), dataset, cache)


def test_cli_validates_archive_path_before_rebuild(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    output = tmp_path / "release"
    work = tmp_path / "work"
    with pytest.raises(SystemExit) as error:
        teacher_cli.main(
            [
                "run",
                "--dataset",
                str(dataset),
                "--manifest-sha256",
                "a" * 64,
                "--scope",
                "pilot",
                "--output",
                str(output),
                "--work",
                str(work),
            ]
        )
    assert error.value.code == 2
    assert "event_vlm.teacher.work" in capsys.readouterr().err
    assert not output.exists() and not work.exists()


@pytest.mark.parametrize(
    "scope, extra", [("full", []), ("pilot", ["--pilot-size", "41"])]
)
def test_teacher_cli_rejects_scope_expansion(scope: str, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        teacher_cli.main(
            [
                "run",
                "--dataset",
                "data/event_vlm/meiji-v4-short-windows-v2",
                "--manifest-sha256",
                "a" * 64,
                "--scope",
                scope,
                *extra,
            ]
        )
    assert error.value.code == 2
