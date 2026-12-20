from pathlib import Path

import numpy as np
import pytest

from src.utils.data.float32_store import read_float32, write_float32


def test_bitwise_roundtrip_and_noncontiguous(tmp_path: Path) -> None:
    bits = np.array(
        [0, 0x80000000, 0x7FC00001, 0x7F800000, 0x00000001, 0x3F800000], dtype=np.uint32
    )
    value = bits.view(np.float32).reshape(2, 3).T
    path = tmp_path / "value.f32.npz"
    write_float32(path, value)
    assert read_float32(path).tobytes() == value.tobytes()
    with pytest.raises(FileExistsError):
        write_float32(path, value)
