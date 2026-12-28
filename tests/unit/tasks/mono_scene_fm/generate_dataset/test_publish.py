"""A stage appears complete or not at all, and a bad disk is found before the work."""

import errno
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.generate_dataset import dataset
from src.utils.atomic_rename import AtomicPublicationUnavailableError


@pytest.mark.parametrize("file", [False, True])
def test_a_disk_without_the_rename_stops_before_the_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file: bool
) -> None:
    def refuse(source: Path, destination: Path, *, flags: int) -> None:
        assert source.exists() and source.parent == destination.parent
        raise AtomicPublicationUnavailableError(errno.EINVAL, "no such rename")

    monkeypatch.setattr(dataset, "renameat2", refuse)
    worked = False
    with (
        pytest.raises(AtomicPublicationUnavailableError),
        dataset.publish(tmp_path / "stage", file=file),
    ):
        worked = True
    assert not worked and not list(tmp_path.iterdir())


def test_only_a_finished_stage_gets_its_name(tmp_path: Path) -> None:
    target = tmp_path / "stage"
    with pytest.raises(RuntimeError), dataset.publish(target) as pending:
        (pending / "a.npz").write_bytes(b"half")
        raise RuntimeError
    assert not list(tmp_path.iterdir())
    with dataset.publish(target) as pending:
        assert [p.name for p in pending.parent.iterdir()] == ["stage"]
        (pending / "a.npz").write_bytes(b"done")
        assert not target.exists()
    assert [p.name for p in target.iterdir()] == ["a.npz"]
    assert list(tmp_path.iterdir()) == [target]
    with pytest.raises(FileExistsError), dataset.publish(target):
        pass


def test_a_shared_disk_never_replaces_what_has_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFS has no renameat2. Another writer may finish the same example first."""

    def refuse(source: Path, destination: Path, *, flags: int) -> None:
        raise AtomicPublicationUnavailableError(errno.EINVAL, "no such rename")

    monkeypatch.setattr(dataset, "renameat2", refuse)
    stage, single = tmp_path / "stage", tmp_path / "version.json"
    with dataset.publish(stage, shared=True) as pending:
        (pending / "a.npz").write_bytes(b"done")
        assert not stage.exists()
    with dataset.publish(single, file=True, shared=True) as pending:
        pending.write_bytes(b"done")
    for target, file in ((stage, False), (single, True)):
        with pytest.raises(FileExistsError), dataset.publish(target, shared=True):
            pass
        held = tmp_path / f"{target.name}-2"
        with (
            pytest.raises(OSError),
            dataset.publish(held, file=file, shared=True) as pending,
        ):
            (pending if file else pending / "a.npz").write_bytes(b"late")
            if file:
                held.write_bytes(b"first")
            else:
                held.mkdir()
                (held / "a.npz").write_bytes(b"first")
        assert (held if file else held / "a.npz").read_bytes() == b"first"
    assert single.read_bytes() == (stage / "a.npz").read_bytes() == b"done"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("tmp")]
