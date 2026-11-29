"""Expose the ops-report package on the launcher Python path."""

from runtime.context import ops_root

__path__ = [str(ops_root() / "ops-report/opsreport")]
