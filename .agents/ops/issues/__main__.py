"""Run with tl issues."""

from .cli import main

if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())
