from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.visualization.annotation_comparison import load_annotations
from src.tennis_scene.visualization.annotation_comparison.__main__ import main
from src.tennis_scene.visualization.annotation_comparison.render import (
    FrameRenderer,
    _zoom_view,
)
from tests.support.tennis_scene.annotation_comparison import (
    _CLIP,
    _cli_args,
)
from tests.support.tennis_scene.annotation_comparison import (
    match_inputs as match_inputs,
)


def test_native_zoom_positions_and_separate_event_and_missing_lanes(
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    match, layouts = match_inputs
    clip = ClipManifest.load(match.clip_dir(_CLIP))
    renderer = FrameRenderer(clip, "cam0", load_annotations(clip, layouts))
    image: np.ndarray = np.zeros((120, 160, 3), np.uint8)
    image[50, 88] = (31, 172, 109)
    colors = ((66, 228, 240), (233, 180, 86), (0, 159, 230), (167, 121, 204))
    positions = ((179.5, 196.5), (191.5, 212.5), (231.5, 224.5), (251.5, 252.5))
    for frame, centers in ((0, positions), (1, ((215.5, 224.5),) * 4)):
        zoom = renderer.draw(image, frame)[44:494, 832:1264]
        for color, center in zip(colors, centers, strict=True):
            ys, xs = np.nonzero((zoom == color).all(axis=-1))
            assert len(xs) > 10
            assert (
                (xs.max() + xs.min()) / 2,
                (ys.max() + ys.min()) / 2,
            ) == pytest.approx(center, abs=2)
    assert zoom[224, 280].tolist() == [31, 172, 109]

    text: dict[str, int] = {}
    put_text = cv2.putText

    def capture_text(
        image: np.ndarray, label: str, origin: tuple[int, int], *args: Any
    ) -> np.ndarray:
        text[label] = origin[1]
        put_text(image, label, origin, *args)
        return image

    monkeypatch.setattr(cv2, "putText", capture_text)
    renderer.draw(image, 2)
    assert "Frame 2 / 4" in text
    assert (
        text["observed"]
        < text["no_active_ball"]
        < text["in_frame / occluded"]
        < text["out_of_frame"]
    )
    assert (
        text["shot / serve_overhead  @ 0"]
        < text["shot / smash  @ 1"]
        < text["No events"]
        < text["bounce / bounce  @ 2"]
    )
    assert text["bounce / bounce  @ 2"] < text["net / net_fault  @ 2"]
    renderer.draw(image, 4)
    assert "outside_image / observed" in text
    assert "unknown / out_of_frame" in text


def test_shared_zoom_keeps_each_stroke_with_nearby_centers() -> None:
    image: np.ndarray = np.zeros((140, 160, 3), np.uint8)
    positions = ((100, 100), (100, 98.25), (97, 96.75), (97, 105.5))
    canvas, label = _zoom_view(
        image, [(i, np.array(xy, dtype=np.float64)) for i, xy in enumerate(positions)]
    )
    assert label == "Ball detail / 4.0x"
    for color in ((66, 228, 240), (233, 180, 86), (0, 159, 230), (167, 121, 204)):
        assert np.count_nonzero((canvas == color).all(axis=-1)) > 30


def test_reused_marker_has_a_numbered_native_crop_for_each_source(
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    match, layouts = match_inputs
    clip = ClipManifest.load(match.clip_dir(_CLIP))
    (source,) = load_annotations(clip, layouts[:1])
    labels: dict[str, int] = {}
    put_text = cv2.putText

    def capture_text(
        image: np.ndarray, label: str, origin: tuple[int, int], *args: Any
    ) -> np.ndarray:
        labels[label] = origin[1]
        put_text(image, label, origin, *args)
        return image

    monkeypatch.setattr(cv2, "putText", capture_text)
    sources = [replace(source, name=f"source-{i}") for i in range(1, 18)]
    renderer = FrameRenderer(clip, "cam0", sources)
    image: np.ndarray = np.zeros((120, 160, 3), np.uint8)
    image[52, 80] = (31, 172, 109)
    frame = renderer.draw(image, 1)
    first, last = labels["1. source-1"] - 16, labels["17. source-17"] - 16
    assert first < last
    for y in (first, last):
        crop = frame[y : y + 38, 244:326]
        assert crop[26, 72].tolist() == [31, 172, 109]
        assert np.count_nonzero((crop == (66, 228, 240)).all(axis=-1)) > 10


@pytest.mark.parametrize("route", ["outside", "symlink", "parent"])
def test_cli_rejects_output_outside_the_checkout_outputs(
    route: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    public = tmp_path / "knowledge" / "runs"
    public.mkdir(parents=True)
    (outputs / "link").symlink_to(public, target_is_directory=True)
    targets = {
        "outside": public,
        "symlink": outputs / "link",
        "parent": outputs / ".." / "knowledge" / "runs",
    }
    with pytest.raises(SystemExit) as error:
        main(_cli_args(*match_inputs, targets[route] / "annotation-comparison"))
    assert error.value.code == 1
    assert "Resolved output path is outside its root" in capsys.readouterr().err
    assert not list(public.iterdir())
