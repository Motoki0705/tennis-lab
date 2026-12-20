from __future__ import annotations

import io
import tarfile
from types import SimpleNamespace

import pytest

from src.synthetic_data_generation.dataset.court.scale import durable_storage
from src.utils.data.image_record_store import file_sha256


@pytest.mark.parametrize("kind", ["parent", "symlink", "duplicate", "extra"])
def test_restore_rejects_unsafe_or_undeclared_archive_members(tmp_path, kind):
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w") as stream:
        names = ["../escape"] if kind == "parent" else ["expected"]
        if kind == "duplicate":
            names.append("expected")
        if kind == "extra":
            names.append("unexpected")
        for name in names:
            info = tarfile.TarInfo(name)
            if kind == "symlink":
                info.type, info.linkname = tarfile.SYMTYPE, "../escape"
            stream.addfile(info)
    archive = tmp_path / "source.tar"
    archive.write_bytes(content.getvalue())
    remote = SimpleNamespace(
        get=lambda relative, local: local.write_bytes(content.getvalue())
    )
    root = tmp_path / "consumer"
    store = durable_storage.BundleStore(root, remote)
    sha = file_sha256(archive)
    with pytest.raises(ValueError, match="relative POSIX|unexpected files"):
        store.restore(
            {
                "schema": "court_scale_durable_bundle_v1",
                "archive_path": f"objects/{sha}.tar",
                "archive_sha256": sha,
                "archive_bytes": archive.stat().st_size,
                "files": ["../escape"] if kind == "parent" else ["expected"],
            }
        )
    assert not (tmp_path / "escape").exists()
    assert not (root / "expected").exists()
