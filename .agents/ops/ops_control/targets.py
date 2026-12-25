"""Declarative unit, start, stop and verification contracts for operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FAILURE_NOTIFY_PREFIX = "tennis-lab-failure-notify@"


def failure_notify_instance(unit: str) -> str:
    return f"{FAILURE_NOTIFY_PREFIX}{unit}.service"


@dataclass(frozen=True)
class Target:
    name: str
    kind: Literal["service", "timer"]
    units: tuple[str, ...]
    enable_units: tuple[str, ...]
    # systemctl --user argument lists, run in order when the target is turned off.
    off_steps: tuple[tuple[str, ...], ...]
    run_unit: str | None = None
    status_file: str | None = None
    skip_exit_statuses: tuple[str, ...] = ()
    failure_notify_for: str | None = None

    @property
    def install_units(self) -> tuple[str, ...]:
        if self.failure_notify_for is None:
            return self.units
        return (*self.units, f"{FAILURE_NOTIFY_PREFIX}.service")

    @property
    def journal_units(self) -> tuple[str, ...]:
        if self.failure_notify_for is None:
            return self.units
        return (*self.units, failure_notify_instance(self.failure_notify_for))


def service_target(name: str, stem: str) -> Target:
    unit = f"{stem}.service"
    return Target(
        name=name,
        kind="service",
        units=(unit,),
        enable_units=(unit,),
        off_steps=(("disable", "--now", unit),),
    )


def timer_target(
    name: str,
    stem: str,
    *,
    status_file: str | None = None,
    skip_exit_statuses: tuple[str, ...] = (),
    notify_on_failure: bool = False,
) -> Target:
    timer, service = f"{stem}.timer", f"{stem}.service"
    return Target(
        name=name,
        kind="timer",
        units=(timer, service),
        enable_units=(timer,),
        off_steps=(("disable", "--now", timer), ("stop", service)),
        run_unit=service,
        status_file=status_file,
        skip_exit_statuses=skip_exit_statuses,
        failure_notify_for=service if notify_on_failure else None,
    )


TARGETS = {
    # Existing merged-branch pruning. This is separate from worktree expiration.
    "cleanup": timer_target("cleanup", "tennis-lab-cleanup"),
    "git-sync": timer_target(
        "git-sync",
        "tennis-lab-git-sync",
        status_file="git-sync/status.json",
        skip_exit_statuses=("75",),
    ),
    "worktree-cleanup": timer_target("worktree-cleanup", "tennis-lab-worktree-cleanup"),
    "storage-tier": timer_target(
        "storage-tier", "tennis-lab-storage-tier", notify_on_failure=True
    ),
    "web-backup": timer_target(
        "web-backup", "tennis-lab-web-backup", notify_on_failure=True
    ),
    "d-capacity": service_target("d-capacity", "tennis-lab-d-capacity"),
    # Runs the queue script of the main checkout, not a tl entry: its jobs last
    # longer than runtime generations.
    "training-queue": service_target("training-queue", "tennis-lab-gpu-queue"),
}


def select(name: str | None) -> tuple[Target, ...]:
    """One named target, or every registered target."""
    return (TARGETS[name],) if name else tuple(TARGETS.values())
