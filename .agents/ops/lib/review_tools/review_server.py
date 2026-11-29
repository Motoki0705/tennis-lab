"""Validate the tl launch before loading the CLI implementation."""

from runtime.entry import run

if __name__ == "__main__":
    run("lib.review_tools.review_server_impl")
