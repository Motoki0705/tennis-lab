"""Publication is transactional even when replacing an existing annotated clip."""

import pytest

from src.tennis_scene.human_annotation import export
from src.tennis_scene.human_annotation.export import (
    ExportSettings,
    plan_clip_export,
    publish_export,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    match_layout as match_layout,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    path_resolver as path_resolver,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_infos as two_camera_infos,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_project as two_camera_project,
)


def test_failed_directory_exchange_keeps_existing_clip(
    two_camera_project, two_camera_infos, tmp_path, match_layout, monkeypatch
):
    settings = ExportSettings(match_layout.root, 30, 64, 36, 17, True)
    plan = plan_clip_export(
        two_camera_project, two_camera_infos, two_camera_project.clips[0], settings
    )
    destination = match_layout.clip_dir(plan.clip_name)
    destination.mkdir(parents=True)
    (destination / "annotation.txt").write_text("existing annotation")
    staging = tmp_path / "staging"
    staged_clip = staging / plan.clip_name
    (staged_clip / "media").mkdir(parents=True)
    (staged_clip / "clip.json").write_text("{}")
    (staged_clip / "media/cam0.mp4").write_bytes(b"new video")

    def fail_exchange(source, target, *, flags):
        assert (source, target, flags) == (staged_clip, destination, export.RENAME_EXCHANGE)
        raise OSError("publish rename failed")

    monkeypatch.setattr(export, "renameat2", fail_exchange)
    with pytest.raises(OSError, match="publish rename failed"):
        publish_export(staged_clip, plan, overwrite=True)
    assert (destination / "annotation.txt").read_text() == "existing annotation"
    assert not (destination / "media").exists()
    assert (staged_clip / "media/cam0.mp4").read_bytes() == b"new video"
    with pytest.raises(ValueError, match="already contains files"):
        publish_export(staged_clip, plan, overwrite=False)
    assert (destination / "annotation.txt").is_file()


def ignored(*_) -> None:
    pass


def test_final_worker_message_arriving_during_exit_check_is_drained(
    two_camera_project, two_camera_infos, tmp_path, match_layout, monkeypatch
):
    import threading

    from src.tennis_scene.human_annotation.web.exporting import export_interruptibly

    settings = ExportSettings(match_layout.root, 30, 64, 36, 17, False)
    plan = plan_clip_export(
        two_camera_project, two_camera_infos, two_camera_project.clips[0], settings
    )

    class Receiver:
        checks = 0
        received = False

        def poll(self, timeout=0):
            self.checks += 1
            return self.checks > 1  # final send races the first timeout

        def recv(self):
            if self.received:
                raise EOFError
            self.received = True
            return ("done",)

        def close(self):
            pass

    class Sender:
        def close(self):
            pass

    class Process:
        exitcode = 0

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

        def close(self):
            pass

    receiver = Receiver()

    class Context:
        def Pipe(self, duplex=False):
            return receiver, Sender()

        def Process(self, **kwargs):
            return Process()

    published = []
    monkeypatch.setattr(
        "src.tennis_scene.human_annotation.web.exporting.multiprocessing.get_context",
        lambda _: Context(),
    )
    monkeypatch.setattr(
        "src.tennis_scene.human_annotation.web.exporting.publish_export",
        lambda *args, **kwargs: published.append(True),
    )
    export_interruptibly(plan, settings, threading.Event(), ignored, ignored)
    assert receiver.received
    assert published == [True]


def test_successful_worker_waits_for_delayed_shutdown(
    two_camera_project, two_camera_infos, tmp_path, match_layout, monkeypatch
):
    import threading

    from src.tennis_scene.human_annotation.web.exporting import export_interruptibly

    settings = ExportSettings(match_layout.root, 30, 64, 36, 17, False)
    plan = plan_clip_export(
        two_camera_project, two_camera_infos, two_camera_project.clips[0], settings
    )

    class Receiver:
        messages = iter(
            (
                ("cpu", "no GPU"),
                ("frames", 3, 8),
                ("news of a later version", 5),
                ("done",),
            )
        )

        def poll(self, timeout=0):
            return True

        def recv(self):
            try:
                return next(self.messages)
            except StopIteration as error:
                raise EOFError from error

        def close(self):
            pass

    class Sender:
        def close(self):
            pass

    class Process:
        exitcode = None
        joins = 0

        def start(self):
            pass

        def is_alive(self):
            return self.exitcode is None

        def join(self, timeout=None):
            assert timeout == 0.1
            self.joins += 1
            if self.joins == 3:
                self.exitcode = 0

        def close(self):
            pass

    receiver = Receiver()
    process = Process()

    class Context:
        def Pipe(self, duplex=False):
            return receiver, Sender()

        def Process(self, **kwargs):
            return process

    published = []
    monkeypatch.setattr(
        "src.tennis_scene.human_annotation.web.exporting.multiprocessing.get_context",
        lambda _: Context(),
    )
    monkeypatch.setattr(
        "src.tennis_scene.human_annotation.web.exporting.publish_export",
        lambda *args, **kwargs: published.append(True),
    )
    frames: list[tuple[int, int]] = []
    reasons: list[str] = []
    export_interruptibly(
        plan,
        settings,
        threading.Event(),
        lambda completed, total: frames.append((completed, total)),
        reasons.append,
    )
    assert frames == [(3, 8)] and reasons == ["no GPU"]
    assert process.joins == 3
    assert published == [True]
