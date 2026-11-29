"""Validate the tl launch before loading the CLI implementation."""

from runtime.entry import run

if __name__ == "__main__":
    run("opsreport.reproduction_server_impl")
