"""``rosclaw how decide`` / ``rosclaw how selective-metrics`` (v4 §15)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from rosclaw.how.recording_cli import register_selective_commands as register_selective_commands
from rosclaw.memory.document import extract_exact_terms
from rosclaw.memory.models import practice_source_uri
from rosclaw.memory.regime import (
    ApplicabilityStore,
    CurrentRegimeBuilder,
    MatcherConfig,
    RegimeMatcher,
)
from rosclaw.memory.regime.cli import _DEFAULT_DATA_ROOT
from rosclaw.memory.regime.models import load_regime_config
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
        joints = extract_exact_terms(args.failure).get("joints", [])
        joint = getattr(args, "joint", None) or (joints[0] if len(joints) == 1 else None)
        scope, events, samples = recorded_regime_inputs(
            directory,
            hand="left" if body == "rh56_left_01" else "right",
            body_id=body,
            robot_id=getattr(args, "robot_id", None),
            task_id=getattr(args, "task_id", None),
            joint=joint,
        )
        from rosclaw.how.choreography import ChoreographyValidator
        from rosclaw.how.choreography.cli import _rounds_from_events
        from rosclaw.how.choreography.contract import load_replay_contract
        from rosclaw.how.choreography.timing import build_timing_model

        contract = load_replay_contract(getattr(args, "choreography_contract", None))
        if scope["task_id"] != contract.task_id or (
            contract.skill_id and scope["skill_id"] != contract.skill_id
        ):
            raise ValueError("recording does not match choreography contract")
        choreography = ChoreographyValidator(contract)
        timing_model = build_timing_model(contract, _rounds_from_events(events))
        thresholds, matcher = load_regime_config(getattr(args, "config", None))
        matcher_config = MatcherConfig.from_dict(matcher)
        regime = CurrentRegimeBuilder(thresholds).build(
            samples, now=samples[-1].available_at, **builder_identity(scope, samples)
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
        pipeline = SelectiveInterventionPipeline(
            facade,
            ApplicabilityStore(client),
            matcher=RegimeMatcher(matcher_config),
            thresholds=thresholds,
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
            "verification": samples[-1].verification,
            "source_ref": source_ref,
            "evidence_domain": EvidenceDomain.REPLAY.value,
            "contract_id": contract.contract_id,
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
                "position_error_p95": regime.position_error_p95,
                "position_joint": joint,
                "evidence_refs": regime.evidence_refs,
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
