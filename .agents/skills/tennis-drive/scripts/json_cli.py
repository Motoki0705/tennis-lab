"""Command-line behaviour shared by the Drive and Colab skills."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import FrameType
from typing import Any, NoReturn

from drive_core import DEFAULT_CONFIG, DEFAULT_REMOTE_ROOT


class UsageError(Exception):
    """A command line that does not fit; carries the usage of the command meant."""

    def __init__(self, message: str, usage: str) -> None:
        super().__init__(message)
        self.usage = " ".join(usage.removeprefix("usage: ").split())


class CommandParser(argparse.ArgumentParser):
    """Raise mistakes instead of printing them, so they are reported as JSON."""

    commands: Mapping[str, argparse.ArgumentParser] = {}

    def error(self, message: str) -> NoReturn:
        raise UsageError(message, self.format_usage())

    def parse_args(self, args: Any = None, namespace: Any = None) -> Any:
        values, extra = self.parse_known_args(args, namespace)
        if extra:
            self.commands[values.command].error(
                f"unrecognized arguments: {' '.join(extra)}"
            )
        return values


@dataclass(frozen=True)
class SharedOption:
    """An option that every command accepts, before or after its name."""

    flag: str
    help: str
    default: Any
    convert: Callable[[str], Any] = str
    environment: str = ""


DRIVE_OPTIONS = (
    SharedOption(
        "--rclone-config", "Drive login", DEFAULT_CONFIG, environment="RCLONE_CONFIG"
    ),
    SharedOption(
        "--remote-root",
        "Project folder on Drive",
        DEFAULT_REMOTE_ROOT,
        environment="TENNIS_LAB_DRIVE_REMOTE",
    ),
    SharedOption(
        "--rclone-bin", "rclone executable", "rclone", environment="RCLONE_BIN"
    ),
)


def add_shared_options(
    parser: argparse.ArgumentParser, options: Iterable[SharedOption], *, shown: bool
) -> None:
    """Add options that only the main parser shows and gives a default."""
    for option in options:
        value: Any = argparse.SUPPRESS
        text = argparse.SUPPRESS
        if shown:
            value = os.environ.get(option.environment) or option.default
            source = f"${option.environment}, else " if option.environment else ""
            text = f"{option.help} (default: {source}{option.default})."
        parser.add_argument(option.flag, type=option.convert, default=value, help=text)


def positive_int(value: str) -> int:
    """Convert an option that has to be at least 1."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def print_json(payload: Mapping[str, Any]) -> None:
    """Print one operation result."""
    print(json.dumps({"schema_version": 1, **payload}, ensure_ascii=False, indent=2))


def interrupt(number: int, frame: FrameType | None) -> None:
    """Handle a termination signal like Ctrl-C, so that it is reported as JSON."""
    raise KeyboardInterrupt
