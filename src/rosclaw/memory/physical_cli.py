"""CLI for exact physical memory and verified procedural releases."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.firstboot.config import load_rosclaw_yaml
from rosclaw.firstboot.workspace import resolve_home
from rosclaw.memory.runtime_retrieval import build_retrieval_facade

if TYPE_CHECKING:
    from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
    from rosclaw.simforge.champion_registry import SimulationChampionRegistry


def _emit(payload: Any, **options: Any) -> None:
    print(json.dumps(payload, **options), flush=True)


def _read_current_body(*, timeout_sec: float) -> dict[str, Any]:
    from rosclaw.daemon.client import DaemonClient, DaemonClientError

    try:
        inventory = DaemonClient(timeout_sec=timeout_sec).get_capability_inventory()
        body = inventory["body"]
        observation = inventory["observation"]
        if inventory.get("inventory_owner") == "rosclawd" and body.get("configured") is True:
            # Older or unscoped daemons can still describe the body, but cannot
            # establish that its observation belongs to this site's history.
            scope = inventory.get("receipt_feed_scope")
            # Sense does not classify live ROS sources by execution domain.
            return {
                **({"scope_id": scope} if scope is not None else {"observation_comparable": False}),
                "body_id": body.get("instance_id"),
                "body_snapshot_hash": body.get("body_snapshot_hash"),
                "evidence_domain": "REPLAY" if observation["state"] == "replay" else None,
                "observation_state": observation["state"],
                "age_ms": observation.get("age_ms"),
                "is_stale": observation.get("is_stale"),
                "binding_current": body.get("binding_current"),
                "source": observation.get("source"),
                "daemon_instance_id": inventory.get("daemon_instance_id"),
            }
    except (DaemonClientError, OSError, KeyError, TypeError):
        pass
    return {}


def cmd_memory_action_receipt(args: argparse.Namespace) -> int:
    from pymysql import Error as SQLError

    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    url = os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL")
    if not scope or not url:
        print(json.dumps({"status": "HISTORY_CONNECTION_NOT_CONFIGURED"}))
        return 2

    store = None
    try:
        store = SeekDBSQLStore(url, pool_size=1, connect_timeout=2, read_timeout=2)
        facade = build_retrieval_facade()
        query = {
            "trusted_scope_id": scope,
            "body_id": args.body,
            "action_id": args.action_id,
            "expected_fact_sha256": getattr(args, "expected_fact_sha256", None),
            "evidence_domain": args.domain,
        }
        if getattr(args, "compare_current_body", False):
            result = facade.compare_body_history(
                store, live_body_state=_read_current_body(timeout_sec=2), **query
            )
        else:
            result = facade.retrieve_action_receipt(store, **query)
    except ValueError:
        result = {"status": "HISTORY_QUERY_INVALID"}
    except (SQLError, OSError):
        result = {"status": "HISTORY_UNAVAILABLE"}
    finally:
        if store is not None:
            store.disconnect()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "FOUND" else 1


def cmd_memory_physical(args: argparse.Namespace) -> int:
    from rosclaw.contracts.physical_memory import (
        EpisodeSearch,
        PhysicalMemoryQuery,
        ProcedureSelector,
        RecordingSearch,
        RecordingStreams,
        RecordingWindow,
    )

    try:
        query = PhysicalMemoryQuery(
            body_id=args.body,
            allowed_domains=args.domain,
            purpose=args.purpose,
            action_id=args.action_id,
            expected_fact_sha256=getattr(args, "expected_fact_sha256", None),
            include_powercontext=args.include_powercontext,
            episode_search=(
                EpisodeSearch.model_validate_json(args.episode_search)
                if getattr(args, "episode_search", None) is not None
                else None
            ),
            recent_recordings=getattr(args, "recent_recordings", False),
            practice_id=getattr(args, "practice_id", None),
            recording_id=args.recording_id,
            expected_recording_fact_sha256=getattr(args, "expected_recording_fact_sha256", None),
            recording_streams=(
                RecordingStreams.model_validate_json(args.recording_streams)
                if getattr(args, "recording_streams", None) is not None
                else None
            ),
            recording_window=(
                RecordingWindow.model_validate_json(args.recording_window)
                if args.recording_window is not None
                else None
            ),
            recording_search=(
                RecordingSearch.model_validate_json(args.recording_search)
                if args.recording_search is not None
                else None
            ),
            procedure=ProcedureSelector(
                skill_id=args.skill_id,
                body_snapshot_hash=args.body_snapshot_hash,
            )
            if args.skill_id is not None or args.body_snapshot_hash is not None
            else None,
            compare_current_body=args.compare_current_body,
            max_experts=args.max_experts,
            max_bytes=args.max_bytes,
            top_k=args.top_k,
            timeout_ms=args.timeout_ms,
        )
        result = query_configured_physical_memory(query)
    except ValueError:
        _emit({"status": "PHYSICAL_MEMORY_QUERY_INVALID"})
        return 2
    _emit(result, ensure_ascii=False)
    if result["status"] == "MEMORY_SCOPE_NOT_CONFIGURED":
        return 2
    return 0 if result["status"] in {"FOUND", "PARTIAL"} else 1


def query_configured_physical_memory(query: PhysicalMemoryQuery) -> dict[str, Any]:
    """Use operator-bound scope and read-only sources for CLI and local MCP."""
    from math import ceil

    from rosclaw.memory.runtime_retrieval.powercontext import configured_lookup
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    if not scope:
        return {"status": "MEMORY_SCOPE_NOT_CONFIGURED"}
    url = os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL")
    recordings_root = os.environ.get("ROSCLAW_PRACTICE_DATA_ROOT")

    timeout_sec = ceil(query.timeout_ms / 1000)

    class ReadOnlySQL:
        def __init__(self, url: str) -> None:
            self.url = url

        # Each bounded reader closes its own connection even when the response deadline passed.
        @contextlib.contextmanager
        def _connection(self) -> Iterator[SeekDBSQLStore]:
            store = SeekDBSQLStore(
                self.url,
                pool_size=1,
                connect_timeout=timeout_sec,
                read_timeout=timeout_sec,
                write_timeout=timeout_sec,
            )
            try:
                yield store
            finally:
                store.disconnect()

        def read_receipt_facts(self, filters: dict[str, str]) -> list[dict[str, Any]]:
            with self._connection() as store:
                return store.read_receipt_facts(filters)

        def recent_recordings(
            self, *, scope_id: str, body_id: str, limit: int, domains: tuple[str, ...]
        ) -> list[dict[str, Any]]:
            with self._connection() as store:
                return store.recent_recordings(
                    scope_id=scope_id, body_id=body_id, limit=limit, domains=domains
                )

        def find_practice_recordings(
            self, *, scope_id: str, body_id: str, practice_id: str, domains: tuple[str, ...]
        ) -> list[dict[str, Any]]:
            with self._connection() as store:
                return store.find_practice_recordings(
                    scope_id=scope_id, body_id=body_id, practice_id=practice_id, domains=domains
                )

        def read_practice_recording_fact(
            self, *, scope_id: str, fact_id: str
        ) -> dict[str, Any] | None:
            with self._connection() as store:
                return store.read_practice_recording_fact(scope_id=scope_id, fact_id=fact_id)

        def search_receipt_facts(
            self,
            filters: dict[str, str],
            *,
            not_before: str | None,
            limit: int,
            before: str | None = None,
        ) -> list[dict[str, Any]]:
            with self._connection() as store:
                return store.search_receipt_facts(
                    filters, not_before=not_before, before=before, limit=limit
                )

    result = build_retrieval_facade().retrieve_physical(
        query,
        trusted_scope_id=scope,
        store=ReadOnlySQL(url) if url else None,
        current_body=lambda: _read_current_body(timeout_sec=query.timeout_ms / 1000),
        recordings_root=Path(recordings_root) if recordings_root else None,
        procedure_registry=_configured_release_registry,
        artifact_lookup=configured_lookup() if query.include_powercontext else None,
    )

    return result


def _configured_release_registry() -> SimulationChampionRegistry | None:
    home = resolve_home()
    config = load_rosclaw_yaml(home)
    memory = config.get("memory") if isinstance(config, dict) else None
    release_config = memory.get("procedural_release") if isinstance(memory, dict) else None
    required = ("registry", "reviewer_public_key", "holdout_public_key", "stress_public_key")
    if not isinstance(release_config, dict) or any(
        not isinstance(release_config.get(key), str) or not release_config[key].strip()
        for key in required
    ):
        return None

    from rosclaw.simforge.champion_registry import SimulationChampionRegistry
    from rosclaw.simforge.release_approval import read_release_text

    paths = {key: home / "config" / Path(release_config[key]).expanduser() for key in required}
    return SimulationChampionRegistry(
        root=paths["registry"],
        source_checkout=Path(__file__).resolve().parents[3],
        reviewer_public_key=read_release_text(paths["reviewer_public_key"]),
        holdout_public_key=read_release_text(paths["holdout_public_key"]),
        stress_public_key_path=paths["stress_public_key"],
        create=False,
    )


def cmd_memory_procedure(args: argparse.Namespace) -> int:
    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    unavailable = {"authorization_granted": False, "usable_for_real_execution": False}
    try:
        registry = _configured_release_registry() if scope else None
        if not scope or registry is None:
            _emit({**unavailable, "status": "RELEASE_CONNECTION_NOT_CONFIGURED"})
            return 2
        result = build_retrieval_facade().retrieve_active_procedure(
            registry,
            trusted_scope_id=scope,
            skill_id=args.skill_id,
            body_id=args.body,
            body_snapshot_hash=args.body_snapshot_hash,
            evidence_domain=args.domain,
        )
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        result = {**unavailable, "status": "RELEASE_UNAVAILABLE"}
    _emit(result, indent=2 if args.json else None)
    return 0 if result["status"] == "FOUND" else 1


def cmd_powercontext_plugins(args: argparse.Namespace) -> int:
    """Locate declarations or stage a self-contained PowerContext plugin tree."""
    import shutil
    import sys

    import rosclaw_receipts

    core = Path(__file__).resolve().parents[1]
    root = core / "powercontext_data"
    if not root.exists() and core.parent.name == "src":
        root = core.parents[1] / "plugins" / "powercontext-physical"
    names = ("rosclaw-physical-source", "rosclaw-physical-memory")
    for name in names:
        if not (root / name / "plugin.py").is_file():
            print("Incomplete PowerContext plugin bundle. Reinstall ROSClaw.", file=sys.stderr)
            return 2
    if args.export is not None:
        target = args.export.absolute()
        contracts = Path(rosclaw_receipts.__file__).parent
        try:
            target.mkdir(mode=0o700)
        except OSError:
            print("Provide a new plugin directory in a writable parent.", file=sys.stderr)
            return 2
        try:
            for name in names:
                package = target / name / "rosclaw_receipts"
                package.mkdir(parents=True)
                shutil.copyfile(root / name / "plugin.py", package.parent / "plugin.py")
                for module in rosclaw_receipts.CONTRACT_FILES:
                    shutil.copyfile(contracts / module, package / module)
        except OSError:
            shutil.rmtree(target, ignore_errors=True)
            print("Cannot export the PowerContext plugin bundle.", file=sys.stderr)
            return 2
        root = target
    print(root)
    return 0


def add_physical_memory_parsers(memory_subparsers: Any) -> None:
    from rosclaw.kernel.contracts import EvidenceDomain

    p = memory_subparsers.add_parser(
        "powercontext-plugins",
        help="Print the bundled physical Source and Artifact plugin directory",
    )
    p.add_argument(
        "--export",
        type=Path,
        metavar="DIR",
        help="Export both plugins and their portable contracts to a new directory",
    )
    p.set_defaults(v2=True, v2_handler=cmd_powercontext_plugins)

    from rosclaw.memory.powercontext_probe import configure_probe

    configure_probe(
        memory_subparsers.add_parser(
            "powercontext-ready",
            help="Verify a known receipt and measure PowerContext viewer and search readiness",
            allow_abbrev=False,
        )
    )

    p = memory_subparsers.add_parser(
        "action-receipt", help="Read a scoped historical action receipt"
    )
    p.add_argument("action_id")
    pin_help = "Select the exact indexed action using evidence.digest_sha256 from a history hit"
    p.add_argument("--expected-fact-sha256", help=pin_help)
    p.add_argument("--body", required=True)
    p.add_argument("--domain", choices=list(EvidenceDomain), required=True)
    p.add_argument(
        "--compare-current-body",
        action="store_true",
        help="Compare the receipt's body revision with the current daemon inventory",
    )
    p.set_defaults(v2_handler=cmd_memory_action_receipt)

    p = memory_subparsers.add_parser("physical", help="Find physical evidence within a scope")
    p.add_argument("--body", required=True)
    p.add_argument("--domain", action="append", choices=[*EvidenceDomain, "UNKNOWN"], required=True)
    p.add_argument("--purpose", choices=["DIAGNOSIS", "HISTORY", "PLAN"], default="DIAGNOSIS")
    p.add_argument("--action-id")
    p.add_argument("--expected-fact-sha256", help=pin_help)
    pc = p.add_mutually_exclusive_group()
    pc.add_argument(
        "--require-powercontext",
        dest="include_powercontext",
        action="store_const",
        const="required",
        default=False,
        help="Withhold unverified hits. Use --action-id or --episode-search --top-k 1 alone",
    )
    pc.add_argument(
        "--include-powercontext",
        action="store_true",
        help="Verify a PowerContext artifact for --action-id or the first returned --episode-search hit",
    )
    p.add_argument(
        "--episode-search",
        help="JSON search by capability_id, final_state, fault_code and [not_before, before)",
    )
    p.add_argument(
        "--recent-recordings",
        action="store_true",
        help="Find recording IDs with --domain UNKNOWN or FIXTURE",
    )
    p.add_argument(
        "--recording-id", help="Sealed Practice fact ID, requiring --domain UNKNOWN or FIXTURE"
    )
    p.add_argument(
        "--practice-id", help="Exact capture batch name, requiring --domain UNKNOWN or FIXTURE"
    )
    p.add_argument(
        "--expected-recording-fact-sha256",
        help="Require the hit's evidence.digest_sha256 with --recording-id or --practice-id",
    )
    p.add_argument(
        "--recording-streams",
        nargs="?",
        const="{}",
        help='List verified recording windows. To page backwards supply {"end_ns":"..."}',
    )
    p.add_argument("--recording-window", help="JSON selector for an exact MCAP window")
    p.add_argument(
        "--recording-search", help="JSON selector for spatial, visual or motion-contact events"
    )
    p.add_argument("--skill-id", help="Exact signed simulation procedure, requiring --purpose PLAN")
    p.add_argument("--body-snapshot-hash", help="Body digest of the signed simulation procedure")
    p.add_argument("--compare-current-body", action="store_true")
    p.add_argument("--max-experts", type=int, default=3)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-bytes", type=int, default=16000)
    p.add_argument("--timeout-ms", type=int, default=1500)
    p.set_defaults(v2=True, v2_handler=cmd_memory_physical)

    p = memory_subparsers.add_parser(
        "procedure",
        help="Read a verified active procedure for an exact simulation body",
        description="Read the active ContactPush simulation release and its signed provenance.",
        epilog=(
            "Set ROSCLAW_MEMORY_SCOPE to simforge:<approved registry ID>. Configure registry, "
            "reviewer_public_key, holdout_public_key, and stress_public_key in "
            "memory.procedural_release in the ROSClaw home config/rosclaw.yaml."
        ),
    )
    p.add_argument("skill_id", help="Published skill identifier, currently contact_push_v3")
    p.add_argument("--body", required=True, help="Exact simulation body identifier")
    p.add_argument("--body-snapshot-hash", required=True, help="Exact simulation body digest")
    p.add_argument("--domain", choices=list(EvidenceDomain), required=True)
    p.add_argument("--json", action="store_true", help="Pretty-print the JSON result")
    p.set_defaults(v2=True, v2_handler=cmd_memory_procedure)


def dispatch_physical_memory_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw memory")
    add_physical_memory_parsers(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.v2_handler
    return handler(args)
