"""Validate the tl launch before loading the CLI implementation."""

from runtime.entry import run

if __name__ == "__main__":
    run("lib.ops_review.evaluation.cli_impl")
