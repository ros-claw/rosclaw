"""``rosclaw how decide`` / ``rosclaw how selective-metrics`` (v4 §15)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rosclaw.memory.models import practice_source_uri
from rosclaw.memory.regime import (
    ApplicabilityStore,
    CurrentRegimeBuilder,
    MatcherConfig,
    RegimeMatcher,
    load_thresholds,
)
from rosclaw.memory.regime.cli import _DEFAULT_DATA_ROOT
from rosclaw.memory.regime.session_samples import (
    builder_identity,
    latest_session_dir,
    recorded_regime_inputs,
)
from rosclaw.memory.runtime_retrieval import build_retrieval_facade
from rosclaw.memory.seekdb_client import SeekDBSQLStore
from rosclaw.storage.factory import StoreFactory
from rosclaw.storage.seekdb_native import SeekDBRetrievalStore
from rosclaw_receipts.states import EvidenceDomain

from .metrics import SelectiveRiskLedger
from .pipeline import SelectiveInterventionPipeline

# ADR-0010 compat (PR-DF-01): keep the pre-rename module attribute
StorageFactory = StoreFactory
SeekDBNativeStore = SeekDBRetrievalStore

_DEFAULT_REGIME_CONFIG = "configs/regimes/rh56_rps_v1.yaml"
_DEFAULT_CONTRACT = "configs/choreography/rh56_rps_v1.yaml"


def _emit(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    sys.stdout.flush()


def _open_knowledge(args: argparse.Namespace) -> tuple[Any, str]:
    from rosclaw.storage.factory import open_memory_store

    client, meta = open_memory_store(args)
    return client, meta["store"]


def cmd_how_decide(args: argparse.Namespace) -> int:
    """Reconstruct one recorded decision without claiming a live observation."""
    body = getattr(args, "body", None)
    try:
        directory = latest_session_dir(getattr(args, "data_root", None) or _DEFAULT_DATA_ROOT)
        scope, events, samples = recorded_regime_inputs(
            directory,
            hand="left" if body == "rh56_left_01" else "right",
            body_id=body,
            robot_id=getattr(args, "robot_id", None),
            task_id=getattr(args, "task_id", None),
        )
        choreography = None
        timing_model = None
        contract_path = getattr(args, "choreography_contract", None) or _DEFAULT_CONTRACT
        if Path(contract_path).is_file():
            from rosclaw.how.choreography import ChoreographyValidator, load_contract
            from rosclaw.how.choreography.cli import _rounds_from_events
            from rosclaw.how.choreography.timing import build_timing_model

            contract = load_contract(contract_path)
            if scope["task_id"] != contract.task_id or (
                contract.skill_id and scope["skill_id"] != contract.skill_id
            ):
                raise ValueError("recording does not match choreography contract")
            choreography = ChoreographyValidator(contract)
            timing_model = build_timing_model(
                contract, _rounds_from_events(events), current_parameters={}
            )
    except (ValueError, OSError) as exc:
        _emit({"ok": False, "action": "ABSTAIN", "error": str(exc), "replay_only": True})
        return 2

    client, store_path = _open_knowledge(args)
    try:
        from rosclaw.storage.factory import retrieval_store

        native = retrieval_store(client)
        source = client if isinstance(client, SeekDBSQLStore) else None
        facade = build_retrieval_facade(native_store=native, source_store=source)
        matcher_config = MatcherConfig()
        config_path = getattr(args, "config", None) or _DEFAULT_REGIME_CONFIG
        if Path(config_path).is_file():
            import yaml

            with open(config_path, encoding="utf-8") as handle:
                matcher_config = MatcherConfig.from_dict(
                    (yaml.safe_load(handle) or {}).get("regime_matcher", {})
                )
        thresholds = load_thresholds(config_path) if Path(config_path).is_file() else None
        regime = CurrentRegimeBuilder(thresholds).build(
            samples, now=samples[-1].timestamp, **builder_identity(scope, samples)
        )
        pipeline = SelectiveInterventionPipeline(
            facade,
            ApplicabilityStore(client),
            matcher=RegimeMatcher(matcher_config),
            choreography_validator=choreography,
            timing_model=timing_model,
        )
        decision = pipeline.decide(
            args.failure,
            regime,
            robot_id=getattr(args, "robot_id", None),
            body_id=getattr(args, "body", None),
            joint_name=getattr(args, "joint", None),
            limit=getattr(args, "limit", 5),
        )
        # Every decision is evidence (v4 §14 observability).
        source_ref = practice_source_uri(scope["practice_id"], scope["session_id"])
        ledger = SelectiveRiskLedger(client, domain=EvidenceDomain.REPLAY)
        ledger.record_decision(decision, body_id=scope["body_id"], source_ref=source_ref)

        output = {
            "action": decision.action.value,
            "recording": scope,
            "source_ref": source_ref,
            "evidence_domain": EvidenceDomain.REPLAY.value,
            "replay_only": True,
            "reason_codes": decision.reason_codes,
            "decision": decision.to_dict(),
            "retrieval": {
                "memory_id": decision.selected_memory_id,
                "relevant": decision.selected_memory_id is not None,
            },
            "applicability": {
                "score": round(decision.applicability_score, 4),
                "matched_envelope": decision.matched_envelope_id,
            },
            "regime": {
                "label": regime.regime_label,
                "timestamp": regime.timestamp,
                "confidence": regime.confidence,
                "missing_features": regime.missing_features,
            },
            "store": store_path,
        }
    finally:
        client.disconnect()
    _emit(output)
    return 0


def cmd_how_selective_metrics(args: argparse.Namespace) -> int:
    client, _ = _open_knowledge(args)
    try:
        ledger = SelectiveRiskLedger(
            client, domain=EvidenceDomain(getattr(args, "domain", "HARDWARE"))
        )
        _emit(ledger.gate_report())
    finally:
        client.disconnect()
    return 0


def register_selective_commands(how_subparsers: Any) -> None:
    """Register selective-intervention subcommands into the how group."""
    p = how_subparsers.add_parser(
        "decide", help="Selective APPLY/SUGGEST/ABSTAIN/ESCALATE for a failure (v4, PR-HOW-3)"
    )
    p.add_argument("--failure", required=True, help="Failure symptom, e.g. joint_not_reached")
    p.add_argument("--body", required=True, help="Body instance, e.g. rh56_right_01")
    p.add_argument("--joint", default=None, help="Joint name, e.g. middle")
    p.add_argument("--robot-id", default=None)
    p.add_argument("--task-id", default=None)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--data-root", default=None, help="practice runs root for regime building")
    p.add_argument("--config", default=None, help="regime thresholds YAML")
    p.add_argument(
        "--choreography-contract",
        default=None,
        help="choreography contract YAML (enables the APPLY rung)",
    )
    p.add_argument("--v2-path", default=None, help="Local SeekDB runtime directory")
    p.add_argument(
        "--backend",
        choices=["seekdb_embedded", "seekdb_server", "mysql", "memory"],
        default=None,
    )
    p.add_argument("--seekdb-url", default=None)
    p.set_defaults(how_handler=cmd_how_decide)

    p = how_subparsers.add_parser(
        "selective-metrics",
        help="Coverage / abstention / selective harm risk + gate report (v4 §7.5)",
    )
    p.add_argument("--v2-path", default=None)
    p.add_argument(
        "--backend",
        choices=["seekdb_embedded", "seekdb_server", "mysql", "memory"],
        default=None,
    )
    p.add_argument("--seekdb-url", default=None)
    p.add_argument("--domain", choices=[d.value for d in EvidenceDomain], default="HARDWARE")
    p.set_defaults(how_handler=cmd_how_selective_metrics)
