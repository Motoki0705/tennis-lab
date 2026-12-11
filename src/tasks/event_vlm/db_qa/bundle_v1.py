"""Read JPEG byte arrays written by the original DB QA val bundler."""

from __future__ import annotations

import pickle
from typing import IO, Any

from numpy.lib.format import read_array_header_1_0, read_magic


class _ObjectDtype:
    """Inert replacement for the only dtype serialized in v1 JPEG arrays."""

    def __init__(self, name: str, align: bool, copy: bool) -> None:
        if (name, align, copy) != ("O8", False, True):
            raise ValueError("Invalid v1 JPEG array dtype")

    def __setstate__(self, state: tuple[object, ...]) -> None:
        if state != (3, "|", None, None, None, -1, -1, 63):
            raise ValueError("Invalid v1 JPEG array dtype state")


class _JpegArray:
    def __init__(self) -> None:
        self.jpegs: list[bytes] = []

    def __setstate__(
        self, state: tuple[int, tuple[int, ...], _ObjectDtype, bool, list[bytes]]
    ) -> None:
        version, shape, dtype, fortran, jpegs = state
        if (
            version != 1
            or not isinstance(dtype, _ObjectDtype)
            or fortran is not False
            or not isinstance(jpegs, list)
            or shape != (len(jpegs),)
            or any(type(jpeg) is not bytes or not jpeg for jpeg in jpegs)
        ):
            raise ValueError("Invalid v1 JPEG array state")
        self.jpegs = jpegs


def _reconstruct_array(
    cls: type[_JpegArray], shape: tuple[int, ...], prototype: bytes
) -> _JpegArray:
    if cls is not _JpegArray or shape != (0,) or prototype != b"b":
        raise ValueError("Invalid v1 JPEG array constructor")
    return _JpegArray()


class _JpegArrayReader(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        # Resolve NumPy's pickle references to inert local objects. Loading the
        # bundle never resolves any module or class named by the file itself.
        if name == "_reconstruct" and module in (
            "numpy._core.multiarray",
            "numpy.core.multiarray",
        ):
            return _reconstruct_array
        if (module, name) == ("numpy", "ndarray"):
            return _JpegArray
        if (module, name) == ("numpy", "dtype"):
            return _ObjectDtype
        raise ValueError(f"Unsupported global in v1 JPEG array: {module}.{name}")


def read_legacy_jpegs(stream: IO[bytes], frame_count: int) -> list[bytes]:
    if read_magic(stream) != (1, 0):
        raise ValueError("Expected a v1 NPY JPEG array")
    shape, fortran, dtype = read_array_header_1_0(stream)
    if shape != (frame_count,) or fortran or dtype.kind != "O":
        raise ValueError("V1 JPEG array header disagrees with the video record")
    array = _JpegArrayReader(stream).load()
    if (
        not isinstance(array, _JpegArray)
        or len(array.jpegs) != frame_count
        or stream.read(1)
    ):
        raise ValueError("V1 JPEG array payload disagrees with its header")
    return array.jpegs
