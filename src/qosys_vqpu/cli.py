"""Command-line entry point for the G2 virtual-QPU path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .controller import VirtualQPUController


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = VirtualQPUController().execute_file(args.request, args.output)
    print(json.dumps({"status": result["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
