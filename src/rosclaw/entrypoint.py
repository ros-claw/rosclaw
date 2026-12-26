"""Console entrypoint with a lightweight product-command fast path."""

from __future__ import annotations

import os
import sys
from importlib import import_module


def main() -> int:
    """Dispatch product workflows without importing the full legacy CLI."""

    # 0902 R3-a（§6.2）：Ctrl-C 安静退出返回 130——traceback 只进
    # debug 日志（ROSCLAW_DEBUG=1 时原样抛出便于诊断），不打终端。
    try:
        return _dispatch(sys.argv[1:])
    except KeyboardInterrupt:
        if os.environ.get("ROSCLAW_DEBUG"):
            raise
        print("\n已取消（Ctrl-C）", file=sys.stderr)
        return 130


def _dispatch(argv: list[str]) -> int:
    """命令分派（main 的 Ctrl-C 防护外壳之下的真实路由）。"""
    # 0902 R3-a（§6.2）：`rosclaw open <artifact-id>` 最短主入口——
    # 重写为 artifact open（同一 handler，不允许第二条实现）。
    if argv and argv[0] == "open":
        argv = ["artifact", "open", *argv[1:]]

    # NA-FIX-8：root CLI 产品化——精简 help / commands --json / topic 指引
    # （命中即返回；未命中走既有 dispatcher，行为不变）。
    from rosclaw.root_cli import dispatch_root_cli

    _help_all = argv == ["help", "--all"]
    root = dispatch_root_cli(argv if not _help_all else ["commands", "--help-all"])
    if root is not None:
        return root

    if argv[:2] in (["sandbox", "check"], ["firewall", "check"]):
        import argparse

        from rosclaw.runtime.profile_check import cmd_sandbox_check, configure_check

        parser = argparse.ArgumentParser(prog=f"rosclaw {argv[0]} check", allow_abbrev=False)
        configure_check(parser, argv[0])
        return cmd_sandbox_check(parser.parse_args(argv[2:]))

    if argv[:1] == ["acp"]:
        print(
            "The Native ACP server was retired. Run `rosclaw agent install --skip-secrets` "
            "to connect an external host through MCP.",
            file=sys.stderr,
        )
        return 2

    if argv[:1] == ["migrate"]:
        from rosclaw.native_archive import dispatch_migration_argv

        return dispatch_migration_argv(argv)

    if argv[:2] == ["sandbox", "validate-evidence"]:
        from rosclaw.sandbox.validation import dispatch_validation_argv

        return dispatch_validation_argv(argv[2:])

    if (
        len(argv) > 1
        and argv[0] == "memory"
        and argv[1]
        in {
            "action-receipt",
            "powercontext-plugins",
            "powercontext-ready",
            "physical",
            "procedure",
        }
    ):
        from rosclaw.memory.physical_cli import dispatch_physical_memory_argv

        return dispatch_physical_memory_argv(argv[1:])

    if argv[:2] == ["practice", "run"]:
        import argparse

        from rosclaw.practice.camera import configure_run_parser, run_capture

        parser = argparse.ArgumentParser(prog="rosclaw practice run", allow_abbrev=False)
        configure_run_parser(parser)
        return run_capture(parser.parse_args(argv[2:]))

    if argv[:2] == ["practice", "record-scan"]:
        import argparse

        from rosclaw.practice.diagnostics import configure_scan_parser, run_scan

        parser = argparse.ArgumentParser(prog="rosclaw practice record-scan")
        configure_scan_parser(parser)
        return run_scan(parser.parse_args(argv[2:]))

    for module_name, handler_name in _routes(argv):
        result = getattr(import_module(module_name), handler_name)(argv)
        if result is not None:
            return int(result)

    if _help_all:
        sys.argv = [sys.argv[0], "--help"]
    from rosclaw.cli import main as legacy_main

    return legacy_main()


_PRODUCT = ("rosclaw.product.cli", "dispatch_product_argv")
_GOALFORGE = ("rosclaw.simforge.phase4_cli", "dispatch_phase4_argv")
_SIMFORGE_RESEARCH = ("rosclaw.simforge.phase3_cli", "dispatch_phase3_argv")
_DOMAIN_HANDLERS = {
    "acceptance": (("rosclaw.evolution.hardware.cli", "dispatch_acceptance_argv"),),
    **dict.fromkeys(
        ("doctor", "firstboot", "config", "profile", "init"),
        (("rosclaw.firstboot.cli", "dispatch_workspace_argv"),),
    ),
    "mcp": (("rosclaw.mcp.cli", "dispatch_mcp_argv"),),
    "db": (("rosclaw.storage.cli", "dispatch_db_argv"),),
    "agent": (("rosclaw.agent.cli", "dispatch_agent_argv"),),
    "inspect": (("rosclaw.cognition.inspect_cli", "dispatch_inspect_argv"),),
    "sim": (("rosclaw.sim.cli", "dispatch_sim_argv"),),
    "operator": (("rosclaw.operator.cli", "dispatch_operator_argv"),),
    "artifact": (("rosclaw.task_kernel.artifact_cli", "dispatch_artifact_argv"),),
    "setup": (("rosclaw.setup_cli", "dispatch_setup_argv"),),
    **dict.fromkeys(
        ("daemon", "run", "start", "stop", "restart", "runtime"),
        (("rosclaw.daemon.cli", "dispatch_daemon_argv"),),
    ),
    "fleet": (("rosclaw.daemon.fleet_cli", "dispatch_fleet_argv"),),
    "bench": (("rosclaw.bench.realsense", "dispatch_bench_argv"),),
    "operatord": (("rosclaw.operatord.cli", "dispatch_operatord_argv"),),
    "release": (("rosclaw.release_verify", "dispatch_release_argv"),),
    "know": (("rosclaw.knowledge.cli", "dispatch_knowledge_argv"),),
    "how": (("rosclaw.knowledge.cli", "dispatch_knowledge_argv"),),
    "evidence": (("rosclaw.evidence_verify", "dispatch_evidence_argv"),),
    "skill": (("rosclaw.skill.operations", "dispatch"),),
    "test": (("rosclaw.skill.builtins.realsense_capture_rgbd.cli", "dispatch"),),
    "robot": (("rosclaw.robot_pack.cli", "dispatch_robot_pack_argv"),),
    "app": (("rosclaw.app.cli", "dispatch_app_argv"),),
    "collective": (("rosclaw.collective.cli", "dispatch_collective_argv"),),
    "dream": (("rosclaw.dream.cli", "dispatch_dream_argv"),),
    "continual": (("rosclaw.continual.cli", "dispatch_continual_argv"),),
    "demo": (_PRODUCT,),
    "status": (_PRODUCT,),
    "explain": (_PRODUCT,),
    "goalforge": (
        ("rosclaw.simforge.g1_muscle_memory_cli", "dispatch_muscle_memory_argv"),
        ("rosclaw.simforge.g1_hat_trick_cli", "dispatch_hat_trick_argv"),
    ),
    "simforge": (_GOALFORGE, ("rosclaw.simforge.cli", "dispatch_simforge_argv")),
    "proof": (_GOALFORGE, _SIMFORGE_RESEARCH),
    "evolution": (_GOALFORGE, _SIMFORGE_RESEARCH),
    "chaos": (_GOALFORGE, _SIMFORGE_RESEARCH),
    "promotion": (_GOALFORGE,),
    "practice": (_GOALFORGE,),
    "twin": (_GOALFORGE,),
}


def _routes(argv: list[str]) -> tuple[tuple[str, str], ...]:
    if argv[:3] == ["demo", "run", "failure-to-success"]:
        return (_SIMFORGE_RESEARCH,)
    if argv[:3] == ["demo", "run", "g1-goalforge"]:
        return (_GOALFORGE,)
    return _DOMAIN_HANDLERS.get(argv[0], ()) if argv else ()


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
