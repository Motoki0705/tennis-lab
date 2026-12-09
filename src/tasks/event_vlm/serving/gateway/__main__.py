"""Run the gateway over loopback."""

import sys

from ..engine.launch import main

if __name__ == "__main__":
    main(["gateway", *sys.argv[1:]])
