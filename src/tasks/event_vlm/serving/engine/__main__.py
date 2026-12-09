"""Dispatch the serving CLI and its vLLM subprocesses."""

import sys


def _dispatch() -> None:
    action = sys.argv[1] if len(sys.argv) > 1 else None
    if action == "_vllm":
        from .runtime import main

        del sys.argv[1]
        main()
    elif action == "_offline":
        from .offline import main

        del sys.argv[1]
        main()
    else:
        from .launch import main

        main()


if __name__ == "__main__":
    _dispatch()
