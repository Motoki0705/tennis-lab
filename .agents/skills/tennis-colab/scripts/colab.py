#!/usr/bin/env python3
"""Run tennis-lab work on Google Colab GPUs and keep its results on Google Drive.

logs prints text. Every other result, and every failure, is JSON. Only start
allocates a GPU; it is billed until stop.
"""

from __future__ import annotations

import argparse
import signal
import sys
from collections.abc import Callable
from pathlib import Path

from colab_core import (
    COLAB_BIN,
    STATE_ROOT,
    ColabError,
    Session,
)

# The command line and the Drive access are the same as in the tennis-drive skill.
sys.path.append(str(Path(__file__).resolve().parents[2] / "tennis-drive/scripts"))

from colab_jobs import (  # noqa: E402
    cancel,
    download,
    execute,
    logs,
    recover,
    save,
    status,
    upload,
    wait,
)
from colab_session import (  # noqa: E402
    REPO,
    Handler,
    Result,
    diff,
    doctor,
    install,
    login,
    setup,
    start,
    stop,
)
from drive_core import (  # noqa: E402
    DriveToolError,
)
from json_cli import (  # noqa: E402
    DRIVE_OPTIONS,
    CommandParser,
    SharedOption,
    UsageError,
    add_shared_options,
    interrupt,
    positive_int,
    print_json,
)

GPUS = ("L4", "T4", "A100", "H100", "G4")
LOCAL: dict[str, Callable[[argparse.Namespace], Result | int]] = {
    "doctor": doctor,
    "install": install,
    "login": login,
}
REMOTE: dict[str, Handler] = {
    "start": start,
    "setup": setup,
    "exec": execute,
    "wait": wait,
    "status": status,
    "logs": logs,
    "cancel": cancel,
    "recover": recover,
    "save": save,
    "upload": upload,
    "download": download,
    "diff": diff,
    "stop": stop,
}
SHARED_OPTIONS = (
    *DRIVE_OPTIONS,
    SharedOption("--state-dir", "Local records of the sessions", STATE_ROOT, Path),
    SharedOption(
        "--colab-bin",
        "Official Colab CLI",
        COLAB_BIN,
        Path,
        environment="TENNIS_LAB_COLAB_BIN",
    ),
)


def build_parser() -> CommandParser:
    """Build the Colab skill's command-line parser."""
    parser = CommandParser(
        prog="colab.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_shared_options(parser, SHARED_OPTIONS, shown=True)
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    parser.commands = subparsers.choices
    commands: dict[str, CommandParser] = {}
    for name, handler in {**LOCAL, **REMOTE}.items():
        summary = (handler.__doc__ or "").strip()
        added = subparsers.add_parser(name, help=summary, description=summary)
        add_shared_options(added, SHARED_OPTIONS, shown=False)
        commands[name] = added
        if name in REMOTE:
            added.add_argument("session", metavar="SESSION")

    for name in ("start", "setup"):
        commands[name].add_argument(
            "--repo", default=str(REPO), metavar="DIR", help="Local checkout to read."
        )
    commands["start"].add_argument(
        "--ref", default="HEAD", help="Pushed commit to run (default: HEAD)."
    )
    commands["start"].add_argument("--gpu", choices=GPUS, default="L4")
    origin = commands["start"].add_mutually_exclusive_group()
    origin.add_argument(
        "--wait",
        type=positive_int,
        default=0,
        metavar="SECONDS",
        help="Keep trying this long while no GPU is free.",
    )
    origin.add_argument(
        "--vm", help="Take over this running VM, such as one of a browser notebook."
    )
    commands["start"].add_argument(
        "--dry-run", action="store_true", help="Only check; allocate nothing."
    )
    commands["setup"].add_argument(
        "--ref", help="Move the checkout on the VM to this pushed commit."
    )

    added = commands["exec"]
    added.usage = (
        "%(prog)s SESSION [--job NAME] [--persist DIR]... [--runner-output DIR]... "
        "[--cwd DIR] [--wait [SECONDS]] (-- COMMAND [ARG ...] | --script FILE [-- ARG ...])"
    )
    added.add_argument("--job", metavar="NAME", help="Name of the new job.")
    added.add_argument(
        "--persist",
        action="append",
        default=[],
        metavar="DIR",
        help="Output folder in the checkout, copied to the same Drive path every minute.",
    )
    added.add_argument(
        "--runner-output",
        action="append",
        default=[],
        metavar="DIR",
        help="Output folder that the training runner itself saves during the run.",
    )
    added.add_argument("--cwd", metavar="DIR", help="Default: the checkout.")
    added.add_argument(
        "--script",
        metavar="FILE",
        help="Run this local bash script (- reads stdin); it stops at the first error.",
    )
    added.add_argument(
        "--wait",
        nargs="?",
        type=positive_int,
        const=0,
        metavar="SECONDS",
        help="Return the result like `wait`, instead of only starting the command.",
    )

    for name in ("wait", "status", "logs", "cancel", "recover", "save"):
        described = "every job" if name == "status" else "the latest job"
        commands[name].add_argument(
            "job", nargs="?", metavar="JOB", help=f"Default: {described}."
        )
    commands["wait"].add_argument(
        "--timeout", type=positive_int, metavar="SECONDS", help="Default: no limit."
    )
    commands["logs"].add_argument("--lines", type=positive_int, default=80, metavar="N")
    remote_help = "A relative path starts at the checkout."
    commands["upload"].add_argument("local_file", metavar="LOCAL_FILE")
    commands["upload"].add_argument(
        "remote_file", metavar="REMOTE_FILE", help=remote_help
    )
    commands["download"].add_argument(
        "remote_file", metavar="REMOTE_FILE", help=remote_help
    )
    commands["download"].add_argument("local_file", metavar="LOCAL_FILE")
    commands["diff"].add_argument("folder", type=Path, metavar="NEW_FOLDER")
    commands["stop"].add_argument(
        "--discard",
        action="store_true",
        help="Release without saving; what is only on the VM is lost.",
    )
    return parser


def parse_command_line(words: list[str]) -> argparse.Namespace:
    """Separate the remote command first, so that its options stay its own."""
    cut = words.index("--") if "--" in words else len(words)
    parser = build_parser()
    args: argparse.Namespace = parser.parse_args(words[:cut])
    args.argv = words[cut + 1 :]
    command = parser.commands[args.command]
    if args.command != "exec" and cut < len(words):
        command.error("only exec takes a command after --")
    if args.command == "exec" and not args.argv and args.script is None:
        command.error("write the command after --, or use --script")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the exit code of this process."""
    try:
        args = parse_command_line(sys.argv[1:] if argv is None else argv)
    except UsageError as error:
        print_json({"ok": False, "error": str(error), "usage": error.usage})
        return 2
    failure: Result = {"ok": False, "command": args.command}
    result: Result | int
    try:
        args.state_dir, args.colab_bin = (
            path.expanduser().resolve() for path in (args.state_dir, args.colab_bin)
        )
        if args.command in LOCAL:
            result = LOCAL[args.command](args)
        else:
            session = Session(
                args.session, state_root=args.state_dir, colab_bin=args.colab_bin
            )
            if args.command not in {"start", "stop"}:
                session.state()  # Report an unknown name before anything is created.
            result = REMOTE[args.command](args, session)
    except (ColabError, DriveToolError, OSError, ValueError) as error:
        failure["error"] = str(error)
        if next_step := getattr(error, "next_step", ""):
            failure["next_step"] = next_step
        print_json(failure)
        return getattr(error, "exit_code", 1)
    except KeyboardInterrupt:
        advice = "A started job or VM is still there. Check with: colab.py doctor"
        print_json({**failure, "error": "Interrupted", "next_step": advice})
        return 130
    if isinstance(result, int):
        return result
    if args.command == "logs":
        print(result["text"])
        return 0
    code = int(result.pop("exit_code", 0))
    print_json({"ok": code == 0, **result})
    return code


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
