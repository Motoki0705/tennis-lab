"""Point parent CLI processes at the profiling fake GitHub; optionally cProfile.

``PARENT_PROFILE_GITHUB_URL`` replaces the REST base and token of
``issues.transport`` when that module is first imported. With
``PARENT_PROFILE_CPROFILE`` set to a directory, the whole interpreter run after
site initialization is profiled and dumped there as ``<pid>.prof``.
``PARENT_PROFILE_CLOCK`` names the profiler clock and is required with it:
``cpu`` (``time.thread_time``: the main thread's CPU, so waits on HTTP, locks
and children count almost nothing; component CPU shares use these) or ``wall``
(``time.perf_counter``: where the elapsed time goes, waits included).
"""

import os
import sys

if "TENNIS_TEST_D_CAPACITY_BYTES_FILE" in os.environ:
    import runpy
    from pathlib import Path

    runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "fake_d_capacity/sitecustomize.py"),
        run_name="sitecustomize",
    )

if (
    os.environ.get("PARENT_PROFILE_GITHUB_URL")
    and sys.argv[0].rpartition("/")[2] != "gh"
):
    import importlib.abc
    import importlib.machinery
    from typing import Any

    class _Loader(importlib.abc.Loader):
        def __init__(self, loader: Any) -> None:
            self.loader = loader

        def create_module(self, spec: Any) -> Any:
            return self.loader.create_module(spec)

        def exec_module(self, module: Any) -> None:
            self.loader.exec_module(module)
            module._API_URL = os.environ["PARENT_PROFILE_GITHUB_URL"]
            module._token = lambda: "parent-profile-token"

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            if fullname != "issues.transport":
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
    os.environ["NO_PROXY"] = ",".join(
        filter(None, [os.environ.get("NO_PROXY"), "127.0.0.1"])
    )

if os.environ.get("PARENT_PROFILE_CPROFILE") and sys.argv[0].rpartition("/")[2] != "gh":
    import atexit
    import cProfile
    import time

    _clocks = {"cpu": time.thread_time, "wall": time.perf_counter}
    _clock = os.environ.get("PARENT_PROFILE_CLOCK", "")
    if _clock not in _clocks:
        raise SystemExit(f"PARENT_PROFILE_CLOCK must be cpu or wall, not {_clock!r}")
    _profile = cProfile.Profile(_clocks[_clock])
    _directory = os.environ["PARENT_PROFILE_CPROFILE"]

    def _dump() -> None:
        _profile.disable()
        _profile.dump_stats(os.path.join(_directory, f"{os.getpid()}.prof"))

    # Registered first, so it runs after every handler the CLI registers.
    atexit.register(_dump)
    _profile.enable()
