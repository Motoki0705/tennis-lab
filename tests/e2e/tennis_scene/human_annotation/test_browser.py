"""The annotation page in a real browser, served by the documented commands.

Needs Node and Playwright with Chromium: ``PLAYWRIGHT_MODULE`` names the module,
``CHROMIUM_PATH`` optionally another browser. The matches are disposable.
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import av
import numpy as np
import pytest

from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.score_chain import set_clip_score, set_match
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_rules import ScoringRules
from tests.support.tennis_scene.human_annotation import synthetic_match
from tests.support.tennis_scene.human_annotation.audio_sync_inputs import HITS_SEC
from tests.support.time_limit import time_limit

HERE = Path(__file__).parent
ADDRESS = re.compile(r"http://127\.0\.0\.1:\d+")
STARTS_SEC = (0.0, -2.35, 1.2)  # when each camera of the edited match was started


class Server:
    """One of the documented commands, running until Ctrl+C."""

    def __init__(self, *command: str) -> None:
        self.command = [sys.executable, "-m", *command]
        self.output = ""
        self.address = ""
        self.process: subprocess.Popen[str] | None = None

    def start(self) -> None:
        self.process = subprocess.Popen(
            self.command,
            cwd=PROJECT_ROOT,
            # The exports neither take the GPU nor wait for somebody else's.
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # A test run in the background ignores Ctrl+C; a person's terminal does not.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
        )
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.output += line
            if found := ADDRESS.search(line):
                self.address = found[0]
                return
        pytest.fail(f"the server did not start:\n{self.output}")

    def stop(self) -> None:
        """Press Ctrl+C although a page is still streaming the videos."""
        assert self.process is not None
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        rest, _ = self.process.communicate(timeout=30)
        self.output += rest
        self.process = None


@pytest.fixture
def server() -> Iterator[Callable[..., Server]]:
    started: list[Server] = []

    def start(*command: str) -> Server:
        started.append(Server(*command))
        started[-1].start()
        return started[-1]

    yield start
    for running in started:
        if running.process is not None:
            running.process.kill()
            running.process.communicate()


def browse(
    script: str, address: str, requests: Mapping[str, Callable[[], None]] | None = None
) -> str:
    """Run one browser script and return its last line.

    A script that prints the name of a request waits until it has been done.
    """
    picture = {
        "rows": synthetic_match.ROWS,
        "left": synthetic_match.LEFT,
        "block": synthetic_match.BLOCK,
        "bits": synthetic_match.BITS,
        "width": synthetic_match.WIDTH,
        "height": synthetic_match.HEIGHT,
    }
    facts = {
        "picture": picture,
        "hits": HITS_SEC,
        # The shared clock starts with the last camera.
        "zero": max(STARTS_SEC),
        "offsets": [max(STARTS_SEC) - start for start in STARTS_SEC],
    }
    environment = {
        "HUMAN_ANNOTATION_TEST_URL": address,
        "SYNTHETIC_MATCH": json.dumps(facts),
    }
    process = subprocess.Popen(
        ["node", str(HERE / script)],
        cwd=PROJECT_ROOT,
        env={**os.environ, **environment},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None
    last = ""
    try:
        with time_limit(400):
            for line in process.stdout:
                last = line.strip()
                if requests is not None and last in requests:
                    requests[last]()
                    process.stdin.write("done\n")
                    process.stdin.flush()
            assert process.wait() == 0, f"{script} failed; its messages are above"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return last


def test_annotating_a_match_from_the_raw_videos_to_the_finished_clips(
    tmp_path: Path, rng: np.random.Generator, server: Callable[..., Server]
) -> None:
    layout = MatchLayout.under(tmp_path / "data", "match_900")
    layout.raw_dir.mkdir(parents=True)
    for camera, start_sec in enumerate(STARTS_SEC):
        synthetic_match.write_recording(
            layout.raw_video(f"cam{camera}"), start_sec=start_sec, duration_sec=36.0, rng=rng
        )
    command = (
        "src.tennis_scene.scripts.human_annotation",
        "match_id=match_900",
        *(
            f"paths.{name}_root={tmp_path / name}"
            for name in ("data", "output", "cache")
        ),
    )
    editor = server(*command)

    # Starting the same match again points to the page that is already open.
    again = subprocess.run(
        editor.command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60
    )
    assert again.returncode != 0
    assert editor.address in again.stderr and "Traceback" not in again.stderr

    # A restart continues on the same address.
    editor.command.append(f"gui.port={editor.address.rpartition(':')[2]}")
    result = json.loads(
        browse(
            "editor_browser.mjs",
            editor.address,
            {"stop": editor.stop, "start": editor.start},
        )
    )
    editor.stop()
    assert "Traceback" not in editor.output, editor.output

    # The finished videos begin with the very pictures the page showed for the clip.
    clip = result["clip"]
    manifest = json.loads(layout.clip_json(clip["clip_key"]).read_text())
    assert manifest["num_frames"] == round(
        (clip["end_sec"] - clip["start_sec"]) * float(synthetic_match.FPS)
    )
    assert sorted(result["opening"]) == ["cam0", "cam1", "cam2"]
    for camera_id, shown in result["opening"].items():
        video = layout.clip_video(clip["clip_key"], camera_id)
        with av.open(str(video)) as container:
            pictures = [
                synthetic_match.read_number(frame.to_ndarray(format="rgb24"), "frame")
                for frame in container.decode(video=0)
            ]
        assert pictures == list(range(shown, shown + manifest["num_frames"]))


def test_reviewing_a_saved_match_changes_nothing(
    tmp_path: Path, rng: np.random.Generator, server: Callable[..., Server]
) -> None:
    layout = MatchLayout.under(tmp_path / "data", "match_901")
    layout.raw_dir.mkdir(parents=True)
    for camera in range(2):
        synthetic_match.write_recording(
            layout.raw_video(f"cam{camera}"),
            start_sec=float(camera),
            duration_sec=12.0,
            rng=rng,
        )
    project = HumanAnnotationProject(
        match_id="match_901",
        sources=[
            ClipSource(layout.raw_video("cam0"), "cam0", 0.0),
            ClipSource(layout.raw_video("cam1"), "cam1", -1.0),
        ],
        clips=[Clip("clip_000", 2.0, 4.0), Clip("clip_001", 5.0, 6.0)],
    )
    set_match(
        project, MatchSettings("青ペア", "赤ペア", ScoringRules.soft_tennis(7), "A")
    )
    # The second count was typed and does not follow from the first (3-1).
    for name, points in (("clip_000", [2, 1]), ("clip_001", [1, 1])):
        set_clip_score(
            project,
            name,
            {
                "status": "confirmed",
                "before": {"games": [0, 0], "points": points},
                "before_source": "anchor",
                "server": None,
                "server_source": "auto",
                "winner": "A",
                "note": "",
            },
        )
    save_annotation(layout, project)
    files = {path: path.read_bytes() for path in layout.annotation_files}
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    review = server(
        "src.tennis_scene.human_annotation",
        *("--data-root", str(tmp_path / "data")),
        *("--match-id", "match_901"),
        *("--port", str(port)),
    )
    browse("review_browser.mjs", review.address)
    review.stop()
    assert "Traceback" not in review.output, review.output
    assert {path: path.read_bytes() for path in layout.annotation_files} == files
    assert sorted(path.name for path in layout.root.iterdir()) == [
        "human_annotation", "match.json", "raw",
    ]
