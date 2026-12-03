"""Module entrypoint for `py -m qosys_vqpu`."""

from __future__ import annotations

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
