"""The one-off release script preserves inference state and reproducible bytes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.support.utils.detector_weight_export_fixtures import exporter as exporter


def test_untrusted_source_is_rejected_before_deserialization(
    tmp_path: Path,
    exporter: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "untrusted.ckpt"
    source.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(
        torch, "load", lambda *args, **kwargs: pytest.fail("must not deserialize")
    )
    with pytest.raises(ValueError, match="Source SHA-256 mismatch"):
        exporter(source, tmp_path / "out.ckpt", "0" * 64)
    assert not (tmp_path / "out.ckpt").exists()
