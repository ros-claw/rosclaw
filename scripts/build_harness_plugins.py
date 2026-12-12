"""Compatibility launcher for building host plugins in a source checkout."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rosclaw.agent.plugins import build_harness_plugins as build_harness_plugins
from rosclaw.agent.plugins import configure_plugins_parser, run_plugins


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    configure_plugins_parser(parser, checkout=True)
    return run_plugins(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
