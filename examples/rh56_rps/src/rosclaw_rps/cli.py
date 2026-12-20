"""Compatibility entrypoint for the software-only Practice example."""

from .rosclaw_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
