"""Console entrypoint with a lightweight product-command fast path."""

from __future__ import annotations

import os
import sys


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

    if argv[:2] == ["mcp", "serve"]:
        from rosclaw.mcp.server import main as serve_mcp

        return serve_mcp(argv[2:])

    if argv[:2] == ["sandbox", "validate-evidence"]:
        from rosclaw.sandbox.validation import dispatch_validation_argv

        return dispatch_validation_argv(argv[2:])

    if (
        len(argv) > 1
        and argv[0] == "memory"
        and argv[1]
        in {
            "action-receipt",
            "physical",
            "procedure",
        }
    ):
        from rosclaw.memory.physical_cli import dispatch_physical_memory_argv

        return dispatch_physical_memory_argv(argv[1:])

    if argv[:2] in (["db", "practice-recordings"], ["db", "practice-recording"]):
        from rosclaw.storage.practice_recording_facts import dispatch_practice_recordings_argv

        return dispatch_practice_recordings_argv(argv[1:])

    if argv[:2] in (["db", "physical-backup"], ["db", "physical-restore"]):
        from rosclaw.storage.physical_backup import dispatch_physical_backup_argv

        return dispatch_physical_backup_argv(argv[1:])

    # PR-N3：inspect self/robot/capability/asset（生态索引自检）。
    from rosclaw.cognition.inspect_cli import dispatch_inspect_argv

    inspected = dispatch_inspect_argv(argv)
    if inspected is not None:
        return inspected

    # MH11：`rosclaw sim`——SimulationRuntime 的 JSON CLI 投影
    # （Agent/脚本/operator 的仿真触达面，与 MCP sim_* 同一权威）。
    from rosclaw.sim.cli import dispatch_sim_argv

    sim_result = dispatch_sim_argv(argv)
    if sim_result is not None:
        return sim_result

    from rosclaw.operator.cli import dispatch_operator_argv

    result = dispatch_operator_argv(argv)
    if result is not None:
        return result

    # 0901 P0-1：artifact 交付面挂进 `rosclaw` 入口（实证事故：
    # TerminalPresenter 给的 `rosclaw artifact open <id>` 此前落到
    # legacy parser 打顶层帮助——dispatch 链缺失，不是版本漂移）。
    if argv[:1] == ["artifact"]:
        from rosclaw.task_kernel.artifact_cli import dispatch_artifact_argv

        result = dispatch_artifact_argv(argv)
        if result is not None:
            return result

    # P0-CLI-01：统一 setup 向导（model/body/operator/worker/integration）
    # 先于 legacy parser——legacy 的 setup 只有 lerobot，契约失真。
    from rosclaw.setup_cli import dispatch_setup_argv

    result = dispatch_setup_argv(argv)
    if result is not None:
        return result

    from rosclaw.daemon.cli import dispatch_daemon_argv

    result = dispatch_daemon_argv(argv)
    if result is not None:
        return result

    from rosclaw.operatord.cli import dispatch_operatord_argv

    result = dispatch_operatord_argv(argv)
    if result is not None:
        return result

    from rosclaw.release_verify import dispatch_release_argv

    result = dispatch_release_argv(argv)
    if result is not None:
        return result

    from rosclaw.knowledge.cli import dispatch_knowledge_argv

    result = dispatch_knowledge_argv(argv)
    if result is not None:
        return result

    from rosclaw.evidence_verify import dispatch_evidence_argv

    result = dispatch_evidence_argv(argv)
    if result is not None:
        return result

    from rosclaw.robot_pack.cli import dispatch_robot_pack_argv

    result = dispatch_robot_pack_argv(argv)
    if result is not None:
        return result

    from rosclaw.app.cli import dispatch_app_argv

    result = dispatch_app_argv(argv)
    if result is not None:
        return result

    from rosclaw.collective.cli import dispatch_collective_argv

    result = dispatch_collective_argv(argv)
    if result is not None:
        return result

    from rosclaw.dream.cli import dispatch_dream_argv

    result = dispatch_dream_argv(argv)
    if result is not None:
        return result

    from rosclaw.continual.cli import dispatch_continual_argv

    result = dispatch_continual_argv(argv)
    if result is not None:
        return result

    from rosclaw.simforge.g1_muscle_memory_cli import dispatch_muscle_memory_argv

    result = dispatch_muscle_memory_argv(argv)
    if result is not None:
        return result

    from rosclaw.simforge.g1_hat_trick_cli import dispatch_hat_trick_argv

    result = dispatch_hat_trick_argv(argv)
    if result is not None:
        return result

    from rosclaw.simforge.phase4_cli import dispatch_phase4_argv

    result = dispatch_phase4_argv(argv)
    if result is not None:
        return result

    from rosclaw.simforge.phase3_cli import dispatch_phase3_argv

    result = dispatch_phase3_argv(argv)
    if result is not None:
        return result

    from rosclaw.product.cli import dispatch_product_argv

    result = dispatch_product_argv(argv)
    if result is not None:
        return result

    from rosclaw.simforge.cli import dispatch_simforge_argv

    result = dispatch_simforge_argv(argv)
    if result is not None:
        return result

    if _help_all:
        sys.argv = [sys.argv[0], "--help"]
    from rosclaw.cli import main as legacy_main

    return legacy_main()


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
