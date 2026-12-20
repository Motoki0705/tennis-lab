from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from src.tasks.ball_detection.data.datasets.contracts import Split, WebClip, clip_paths
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.visualization.presentation.annotation_correction_config import (
    build_runtime_config,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_frames import (
    open_frame_input,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_inputs import (
    rank_clips,
)
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.correction import (
    Inputs,
    _ball,
    _comparison,
    _config,
    _peak,
    _save,
)
from tests.support.tasks.ball_detection.correction import inputs as inputs


def test_selected_material_defaults_are_reproducible(inputs: Inputs) -> None:
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"),
    ):
        config = compose(
            config_name="visualize_annotation_correction",
            overrides=[
                f"paths.campaign_dir={inputs.campaign}",
                f"paths.data_root={inputs.root.parent / 'data'}",
                f"paths.output_root={inputs.root.parent / 'runs'}",
            ],
        )
    runtime = build_runtime_config(config)
    assert runtime.mode == "render"
    assert runtime.clip_id == "csu_MWYHS8k__3b250a3c0ef22d47__f000002998-000003776"
    assert runtime.frame_range == (217, 517)
    assert runtime.frame_source == "dataset"
    assert runtime.dataset_dir == inputs.root.parent / "data/ball_detection/web"
    assert (runtime.width, runtime.height) == (1920, 1080)
    assert runtime.hold_on_change_frames == 0


@pytest.mark.parametrize(
    "case,match",
    [
        ("schema", "schema"),
        ("proposals", "proposals_only"),
        ("identity", "identity"),
        ("order", "descending"),
        ("missing", "every manifest frame"),
        ("extra_frame", "every manifest frame"),
        ("outside", "outside image"),
        ("nonfinite", "finite"),
    ],
)
def test_candidate_validation_rejects_bad_inputs(
    inputs: Inputs, case: str, match: str
) -> None:
    data = json.loads(inputs.cache_path.read_text())
    if case == "schema":
        data["schema"] = "unknown.v1"
    elif case == "proposals":
        data["proposals_only"] = False
    elif case == "identity":
        data["identity"]["video_sha256"] = "f" * 64
    elif case == "order":
        data["frames"]["1"]["candidates"].reverse()
    elif case == "missing":
        del data["frames"]["1"]
    elif case == "extra_frame":
        data["frames"]["8"] = {"candidates": []}
    elif case == "outside":
        data["frames"]["0"]["candidates"][0]["center_px"] = [160, 0]
    elif case == "nonfinite":
        data["frames"]["0"]["candidates"][0]["score"] = float("nan")
    _save(inputs.cache_path, data)
    with pytest.raises(ValueError, match=match):
        _comparison(inputs)


@pytest.mark.parametrize(
    "case",
    ["width", "height", "frame_count", "clip_id", "sparse", "track_ids", "schema"],
)
def test_annotation_validation_rejects_bad_inputs(inputs: Inputs, case: str) -> None:
    from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
        _seal_fixture_change,
    )

    if case in ("width", "height", "frame_count", "clip_id", "schema"):
        path = inputs.manifest_path
        meta = json.loads(path.read_bytes())
        if case in ("width", "height"):
            meta["native_size"][int(case == "height")] = 0
        elif case == "frame_count":
            meta[case] += 1
        elif case == "clip_id":
            meta[case] = "other"
        else:
            meta["schema_version"] = "retired"
        _save(path, meta)
    else:
        path = inputs.annotation_path
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if case == "sparse":
            del rows[1]
        else:
            rows[0]["balls"] *= 2
        path.write_text("\n".join(json.dumps(row) for row in rows))
    _seal_fixture_change(inputs.root, path)
    with pytest.raises(ValueError):
        _comparison(inputs)


def test_ranking_prioritizes_class_coverage_then_ratio(inputs: Inputs) -> None:
    original = _comparison(inputs)
    with dataset_writer(inputs.root, "web", base=original.dataset) as writer:
        records: list[tuple[WebClip, Split]] = [(original.metadata, "train")]
        for name in ("more_changes", "only_moved"):
            clip_id = f"chat_annotation/video__{name}"
            shard, index = clip_paths(clip_id)
            meta = original.metadata.model_copy(
                update=dict(
                    clip_id=clip_id,
                    shard=shard,
                    image_index=index,
                    annotation=f"annotations/video__{name}.jsonl",
                )
            )
            rows = list(original.frames)
            cache = json.loads(inputs.cache_path.read_bytes())
            if name == "more_changes":
                cache["frames"]["5"]["candidates"] = [_peak(10, 10).model_dump()]
                rows[6] = rows[6].model_copy(update={"reviewed": True})
            else:
                for i, row in enumerate(rows):
                    cache["frames"][str(i)]["candidates"] = [_peak(10, 10).model_dump()]
                    rows[i] = row.model_copy(
                        update={"balls": (_ball([90, 60]),), "reviewed": True}
                    )
            _save(inputs.cache_path.with_name(f"video__{name}.json"), cache)
            writer.encode_clip(
                meta, ((row, np.zeros((45, 80, 3), np.uint8)) for row in rows)
            )
            records.append((meta, "train"))
        writer.publish(records)
    rows = rank_clips(BallDataset(inputs.root, "web"), inputs.campaign, radius_px=8)
    assert [row["clip_id"] for row in rows] == [
        "video__more_changes",
        "video__testclip",
        "video__only_moved",
    ]
    assert [row["changed_ratio"] for row in rows] == [0.75, 0.5, 1.0]
    assert rows[0]["class_counts"] == {
        "unreviewed": 0,
        "agree": 1,
        "rerank": 1,
        "moved": 2,
        "added": 1,
        "removed": 2,
        "both_none": 1,
    }


@pytest.mark.parametrize("fault", ["media", "pts", "fps", "width", "shard", "missing"])
def test_rgb_and_timing_checks(inputs: Inputs, fault: str) -> None:
    clip = _comparison(inputs)
    if fault == "shard":
        path = inputs.root / clip.metadata.shard
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        with pytest.raises(ValueError, match="SHA-256"):
            open_frame_input(clip, source="dataset", video=None)
        return
    if fault == "media":
        inputs.video.write_bytes(b"wrong")
    elif fault == "missing":
        inputs.video.unlink()
    elif fault == "pts":
        rows = list(clip.clip.rows)
        rows[1] = rows[1].model_copy(update={"pts": rows[1].pts + 1})
        clip.clip.rows = tuple(rows)
    elif fault == "fps":
        clip.clip.fps = Fraction(12)
    else:
        clip = replace(
            clip, metadata=clip.metadata.model_copy(update={"native_size": (320, 180)})
        )
    with pytest.raises((ValueError, FileNotFoundError)):
        open_frame_input(clip, source="video", video=inputs.video)


@pytest.mark.parametrize(
    "overrides",
    [
        ["radius_px=0"],
        ["radius_px=.nan"],
        ["playback.hold_on_change_frames=-1"],
        ["mode=bad"],
        ["resolution.width=961"],
        ["gif.fps=0"],
        ["mode=render", "clip_id=video__testclip", "frames.range=8:8"],
        ["mode=render", "clip_id=../escape", "frames.range=0:8"],
        ["clip_id=video__testclip"],
        ["dataset_dir=/absolute"],
        ["frames.source=video"],
        ["frames.video=path.mp4"],
        ["frames.source=unknown"],
        ["+playback.unknown=1"],
    ],
)
def test_configuration_rejects_invalid_or_ignored_options(
    inputs: Inputs, overrides: list[str]
) -> None:
    with pytest.raises(ValueError):
        build_runtime_config(_config(inputs, overrides=overrides))


def test_video_source_uses_the_pinned_media(inputs: Inputs) -> None:
    clip = _comparison(inputs)
    frames = open_frame_input(clip, source="video", video=inputs.video)
    assert frames.rate == Fraction(10)
    assert list(frames.decode(2, 3))[0].shape == (90, 160, 3)
