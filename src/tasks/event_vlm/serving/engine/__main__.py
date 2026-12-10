"""Dispatch the serving CLI and the CPU reference renderer."""

import sys
from pathlib import Path


def _dispatch() -> None:
    action = sys.argv[1] if len(sys.argv) > 1 else None
    if action == "_offline":
        from .offline import render_reference

        _, _, snapshot, max_model_len = sys.argv
        render_reference(Path(snapshot), int(max_model_len))
    else:
        from .launch import main

        main()


if __name__ == "__main__":
    _dispatch()
