import json
import tarfile
from pathlib import Path

import pytest

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    Split,
    TargetView,
    UpstreamPeak,
    Window,
    WindowView,
)
from src.tasks.event_vlm.sft import INPUT_PINS, V4_VERSION, VERSION
from src.tasks.event_vlm.sft.chat import Example, make_example, prepare_chat
from src.tasks.event_vlm.sft.isolation import ClipOrigin, check_isolation
from src.tasks.event_vlm.sft.release import SCHEMA, Release
from src.tasks.event_vlm.sft.training import bundle
from src.tasks.event_vlm.sources import SourceSpan
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.utils.io import write_json_atomic, write_jsonl


def _example(split: Split = "train", *, has_truth: bool = True) -> Example:
    clip = f"video/clip_{split}"
    candidate = Candidate(
        clip_id=clip,
        candidate_id=f"{clip}/upstream_pred/11-shot",
        split=split,
        source="upstream_pred",
        original_frame=11,
        original_fps=(20, 1),
        camera_views=(TargetView(camera_id="cam0", pts=111, time_base=(1, 20)),),
        upstream=UpstreamPeak(kind="shot", score=0.8),
        match="misclassified" if has_truth else "fp",
        ground_truth=(
            GroundTruth(
                event_id="e001",
                original_frame=11,
                kind="bounce",
                subtype="bounce",
                annotation_status="certain",
            )
            if has_truth
            else None
        ),
        score_clip_outcome="fp",
        annotation_coverage=True,
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=clip,
        split=split,
        original_fps=(20, 1),
        clip_frames=31,
        source_start=0,
        source_stop=31,
        target_frame=11,
        camera_views=(
            WindowView(
                camera_id="cam0",
                source=Asset(path=f"{clip}/cam0.mp4", sha256="e" * 64),
                video=Asset(path=f"{clip}/window.mp4", sha256="f" * 64),
                size=(80, 48),
                source_clock=FrameClock(time_base=(1, 20), first_pts=100, pts_step=1),
                window_clock=FrameClock(time_base=(1, 20), first_pts=0, pts_step=1),
            ),
        ),
    )
    return make_example(candidate, window)


def test_a1_keeps_the_reference_label_and_puts_only_optional_kind_in_prompt() -> None:
    row = _example()
    settings = InputSettings(
        before_s=0.5, after_s=0.5, sample_fps=(4, 1), camera_ids=("cam0",)
    )
    plain = prepare_chat(row, "a1", for_training=True, settings=settings)
    hinted = prepare_chat(
        row, "a1", for_training=True, settings=settings, show_upstream_kind=True
    )
    assert "0.500000 s from the first displayed frame (sample 3 of 5)" in plain.question
    assert "upstream detector" not in plain.question
    assert hinted.question.endswith("The upstream detector proposed shot.")
    assert hinted.assistant_text == plain.assistant_text
    assert json.loads(plain.assistant_text or "") == {
        "status": "resolved",
        "kind": "bounce",
        "subtype": "bounce",
    }
    with pytest.raises(ValueError, match="adopted pilot teacher"):
        prepare_chat(row, "a2", for_training=True, settings=settings)


def test_unverified_fp_is_unresolved_and_eval_chat_has_no_answer() -> None:
    row = _example("test", has_truth=False)
    assert row.label.status == "unresolved"
    assert row.unresolved_reason == "no_event_not_verified"
    settings = InputSettings(
        before_s=0.5, after_s=0.5, sample_fps=(4, 1), camera_ids=("cam0",)
    )
    chat = prepare_chat(row, "a1", for_training=False, settings=settings)
    assert chat.assistant_text is None
    assert [turn["role"] for turn in chat.messages()] == ["user"]
    with pytest.raises(ValueError, match="Training input requires the train split"):
        prepare_chat(row, "a1", for_training=True, settings=settings)


def test_training_loader_opens_only_train_and_rejects_a_mispartitioned_row(
    tmp_path: Path,
) -> None:
    train = _example()
    held_out = _example("test")
    path = tmp_path / "train" / "examples.jsonl"

    def load(row: Example) -> Release:
        write_jsonl(path, [row.model_dump(mode="json")])
        manifest = tmp_path / "manifest.json"
        write_json_atomic(
            manifest,
            {
                "schema_version": SCHEMA,
                "version": VERSION,
                "inputs": INPUT_PINS,
                "partitions": {
                    "train": {
                        "use": SPLIT_USES["train"],
                        "examples": {
                            "path": "train/examples.jsonl",
                            "sha256": sha256_file(path),
                        },
                    },
                    "test": {"use": SPLIT_USES["test"], "examples": None},
                },
            },
        )
        return Release.load(tmp_path, tmp_path, sha256_file(manifest))

    assert load(train).training("a1") == [train]
    assert load(train).training("a2") == []
    with pytest.raises(ValueError, match="outside its declared train partition"):
        load(held_out).training("a1")


def test_bundle_transports_only_the_verified_train_partition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "data"
    train = _example()
    view = train.window.camera_views[0]
    video = source / V4_VERSION / view.video.path
    video.parent.mkdir(parents=True)
    video.write_bytes(b"the verified train media")
    updated_view = view.model_copy(
        update={"video": view.video.model_copy(update={"sha256": sha256_file(video)})}
    )
    train = train.model_copy(
        update={
            "window": train.window.model_copy(update={"camera_views": (updated_view,)})
        }
    )
    examples = source / VERSION / "train/examples.jsonl"
    write_jsonl(examples, [train.model_dump(mode="json")])
    manifest = source / VERSION / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": SCHEMA,
            "version": VERSION,
            "inputs": INPUT_PINS,
            "partitions": {
                "train": {
                    "use": SPLIT_USES["train"],
                    "examples": {
                        "path": "train/examples.jsonl",
                        "sha256": sha256_file(examples),
                    },
                },
                "val": {},
                "test": {},
            },
        },
    )
    write_json_atomic(source / VERSION / "test/sentinel.json", {"never": "transport"})
    monkeypatch.setattr(bundle, "SOURCE_SHA256", sha256_file(manifest))
    monkeypatch.setattr(bundle, "TRAIN_COUNT", 1)
    output = tmp_path / "upload"
    receipt = bundle.pack_train(source, output)
    archive = output / "bundle/train.tar"
    with tarfile.open(archive) as handle:
        assert set(handle.getnames()) == {
            f"{VERSION}/manifest.json",
            f"{VERSION}/train/examples.jsonl",
            video.relative_to(source).as_posix(),
        }
    extracted = tmp_path / "extracted"
    bundle.unpack_train(
        archive,
        extracted,
        str(receipt["archive_sha256"]),
        str(receipt["train_manifest_sha256"]),
    )
    assert (
        extracted / video.relative_to(source)
    ).read_bytes() == b"the verified train media"
    assert bundle.load_train_release(
        extracted, str(receipt["train_manifest_sha256"])
    ).training("a1") == [train]

    video.write_bytes(b"replaced")
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.pack_train(source, failed)
    assert not failed.exists()


def test_isolation_rejects_original_recording_aliases_and_web_split_overlap() -> None:
    with pytest.raises(ValueError, match="original recording bytes"):
        check_isolation(
            {},
            {
                "meiji": ClipOrigin("train", ("a" * 64,)),
                "web": ClipOrigin("test", ("a" * 64,), youtube_id="youtube"),
            },
            set(),
        )
    with pytest.raises(ValueError, match="YouTube recording crosses splits"):
        check_isolation(
            {},
            {
                "web1": ClipOrigin("train", ("a" * 64,), youtube_id="youtube"),
                "web2": ClipOrigin("val", ("b" * 64,), youtube_id="youtube"),
            },
            set(),
        )


def test_isolation_checks_source_spans_and_duplicate_media_independently() -> None:
    train = _example()
    val = _example("val")
    train_id, val_id = train.candidate.clip_id, val.candidate.clip_id
    origin_train = ClipOrigin(
        "train", ("a" * 64,), (SourceSpan("match/cam0", train_id, "train", 0, 31),)
    )
    overlaps = ClipOrigin(
        "val", ("a" * 64,), (SourceSpan("match/cam0", val_id, "val", 30, 61),)
    )
    with pytest.raises(ValueError, match="Physical source frames overlap"):
        check_isolation({}, {train_id: origin_train, val_id: overlaps}, set())
    touches = ClipOrigin(
        "val", ("a" * 64,), (SourceSpan("match/cam0", val_id, "val", 31, 62),)
    )
    with pytest.raises(ValueError, match="Identical clip or window bytes cross splits"):
        check_isolation(
            {"train": [train], "val": [val]},
            {train_id: origin_train, val_id: touches},
            set(),
        )
