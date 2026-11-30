#!/usr/bin/env python3
"""Ops report / daily triage entry point. See README.md in this directory."""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parents[1]))

if __name__ == "__main__":
    from lib.checkout_lock import require_checkout_job

    require_checkout_job()

from opsreport.cli import main

if __name__ == "__main__":
    sys.exit(main())
