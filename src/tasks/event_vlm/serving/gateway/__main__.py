"""Run the gateway over loopback."""

import argparse
from pathlib import Path

import uvicorn

from ..engine.profile import HOST
from .config import GatewayConfig, load_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = GatewayConfig.load(parser.parse_args().config)
    uvicorn.run(load_app(config), host=HOST, port=config.port, proxy_headers=False)


if __name__ == "__main__":
    main()
