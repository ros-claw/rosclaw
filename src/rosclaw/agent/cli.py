"""Shared argument registration for host setup and diagnostics."""

import argparse

from rosclaw.agent.doctor import add_doctor_parser
from rosclaw.agent.init_claude_code import add_init_parser
from rosclaw.agent.install import add_install_parser
from rosclaw.agent.plugins import configure_plugins_parser
from rosclaw.agent.test_claude_code import add_test_parser


def configure_agent_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="agent_command")
    configure_plugins_parser(
        commands.add_parser("plugins", help="Build Codex and Claude Code plugins")
    )
    add_install_parser(commands)
    add_init_parser(commands)
    add_doctor_parser(commands)
    add_test_parser(commands)


def dispatch_agent_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw agent")
    configure_agent_parser(parser)
    args = parser.parse_args(argv[1:])
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args))
