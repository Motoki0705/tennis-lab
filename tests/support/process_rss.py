"""Read and reset Linux process RSS counters in isolated tests."""

from pathlib import Path
from types import ModuleType, SimpleNamespace


def rss_kib(field: str) -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1])
    raise RuntimeError(f"Missing {field} in /proc/self/status")


def reset_rss_peak() -> None:
    """Reset VmHWM to the current RSS in a disposable process."""
    Path("/proc/self/clear_refs").write_text("5\n", encoding="ascii")


def resource_with_vmhwm(resource: ModuleType) -> SimpleNamespace:
    """Supply the resettable peak to a budget that reads resource.getrusage."""

    def getrusage(who: int) -> SimpleNamespace:
        assert who == resource.RUSAGE_SELF
        # ru_maxrss can retain the peak from before an exec.
        return SimpleNamespace(ru_maxrss=rss_kib("VmHWM"))

    return SimpleNamespace(RUSAGE_SELF=resource.RUSAGE_SELF, getrusage=getrusage)
