"""Owned import path for ops review code, independent of other review packages."""

from runtime.context import ops_root

# Keep the existing CLI/source directory and Python's normal import locking.
__path__ = [str(ops_root() / "review")]
