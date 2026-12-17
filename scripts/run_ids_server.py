"""CLI entrypoint to launch the live R-MoE IDS FastAPI backend server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from rmoe.api.app import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the R-MoE Live IDS monitoring server.")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(runtime_config_path=args.config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
