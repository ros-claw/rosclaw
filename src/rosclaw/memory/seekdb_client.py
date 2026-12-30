"""SeekDB SQL domain store and ephemeral test double."""

import contextlib
import hashlib
import json
import logging
import queue
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from rosclaw.contracts.common import RECORDING_DOMAINS, fact_digest, fact_json, fact_time_key
from rosclaw.utils.files import check_json_fields, parse_json_object

if TYPE_CHECKING:
    from rosclaw.memory.retrieval import MemoryQuery

logger = logging.getLogger(__name__)

ROSCLAW_STRUCTURED_SCHEMAS: dict[str, Any] = {
    "experience_graph": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "event_type": "TEXT NOT NULL",
            "robot_id": "TEXT NOT NULL",
            "timestamp": "REAL NOT NULL",
            "instruction": "TEXT",
            "cot_trace": "TEXT",
            "trajectory": "TEXT",
            "outcome": "TEXT",
            "duration_sec": "REAL",
            "error_details": "TEXT",
            "tags": "TEXT",
            "metadata": "TEXT",
        },
        "indices": ["robot_id", "event_type", "outcome", "timestamp"],
        "compound_indices": [("robot_id", "timestamp"), ("robot_id", "outcome")],
    },
    "skill_metadata": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "skill_id": "TEXT NOT NULL",
            "name": "TEXT NOT NULL",
            "description": "TEXT",
            "category": "TEXT",
            "source": "TEXT",
            "success_count": "INTEGER DEFAULT 0",
            "failure_count": "INTEGER DEFAULT 0",
            "avg_duration_sec": "REAL",
            "last_used": "REAL",
            "prerequisites": "TEXT",
            "metadata": "TEXT",
        },
        "indices": ["name", "category", "source", "skill_id"],
    },
    "knowledge_graph": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "subject": "TEXT NOT NULL",
            "predicate": "TEXT NOT NULL",
            "object": "TEXT NOT NULL",
            "confidence": "REAL DEFAULT 1.0",
            "source": "TEXT",
            "timestamp": "REAL NOT NULL",
        },
        "indices": ["subject", "predicate", "object"],
    },
    "heuristic_rules": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "condition": "TEXT NOT NULL",
            "action": "TEXT NOT NULL",
            "priority": "INTEGER DEFAULT 0",
            "success_count": "INTEGER DEFAULT 0",
            "failure_count": "INTEGER DEFAULT 0",
            "last_triggered": "REAL",
            # PR-EVO-1 (§11.1): applicability + efficacy evidence
            "failure_signature": "TEXT",
            "action_template": "TEXT",
            "applicable_robot_types": "TEXT",
            "applicable_body_ids": "TEXT",
            "context_constraints": "TEXT",
            "safety_level": "TEXT",
            "evidence_count": "INTEGER DEFAULT 0",
            "success_rate": "REAL DEFAULT 0.0",
            "confidence_interval": "TEXT",
            "last_validated_at": "REAL",
            "evidence_refs": "TEXT",
            "status": "TEXT DEFAULT 'active'",
        },
        "indices": ["priority", "failure_signature", "status", "safety_level"],
    },
    # Memory 2.0 (PR-MEM-2) — embedding index lifecycle registry
    "memory_index_registry": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "table_or_collection": "TEXT NOT NULL",
            "embedder_type": "TEXT",
            "model_name": "TEXT",
            "model_revision": "TEXT",
            "dimension": "INTEGER",
            "distance_metric": "TEXT",
            "corpus_hash": "TEXT",
            "index_version": "INTEGER DEFAULT 1",
            "record_count": "INTEGER DEFAULT 0",
            "created_at": "REAL",
            "completed_at": "REAL",
            "status": "TEXT",
        },
        "indices": ["table_or_collection", "status", "model_name"],
    },
    # Memory 2.0 (PR-MEM-1) — typed embodied memory with evidence rows
    "memory_items": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "memory_type": "TEXT NOT NULL",
            "robot_id": "TEXT NOT NULL",
            "tenant_id": "TEXT",
            "project_id": "TEXT",
            "site_id": "TEXT",
            "body_id": "TEXT",
            "practice_id": "TEXT",
            "session_id": "TEXT",
            "episode_id": "TEXT",
            "task_id": "TEXT",
            "task_name": "TEXT",
            "skill_id": "TEXT",
            "policy_id": "TEXT",
            "failure_type": "TEXT",
            "joint_name": "TEXT",
            "gesture_name": "TEXT",
            "title": "TEXT",
            "document": "TEXT",
            "summary": "TEXT",
            "outcome": "TEXT",
            "reward": "REAL",
            "confidence": "REAL DEFAULT 1.0",
            "importance": "REAL DEFAULT 0.5",
            "novelty": "REAL DEFAULT 0.5",
            "quality_score": "REAL DEFAULT 0.5",
            "evidence_refs": "TEXT",
            "artifact_refs": "TEXT",
            "tags": "TEXT",
            "metadata": "TEXT",
            "embedding_model": "TEXT",
            "embedding_version": "TEXT",
            "embedding_profile_id": "TEXT",
            "content_hash": "TEXT",
            "event_time": "REAL",
            "created_at": "REAL",
            "updated_at": "REAL",
            "expires_at": "REAL",
            "schema_version": "TEXT",
            "status": "TEXT DEFAULT 'active'",
            "pinned": "INTEGER DEFAULT 0",
        },
        "indices": [
            "tenant_id",
            "project_id",
            "site_id",
            "robot_id",
            "memory_type",
            "body_id",
            "task_id",
            "skill_id",
            "outcome",
            "failure_type",
            "joint_name",
            "gesture_name",
            "event_time",
            "content_hash",
            "status",
            "practice_id",
        ],
    },
    "forgotten_experience_sources": {
        "columns": {"id": "TEXT PRIMARY KEY"},
    },
    "memory_evidence": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "memory_id": "TEXT NOT NULL",
            "evidence_type": "TEXT NOT NULL",
            "source_event_id": "TEXT",
            "artifact_uri": "TEXT",
            "byte_offset": "INTEGER",
            "sha256": "TEXT",
            "confidence": "REAL DEFAULT 1.0",
            "created_at": "REAL",
        },
        "indices": ["memory_id", "evidence_type", "source_event_id"],
    },
    # Memory v4 (PR-MEM-6) — per-regime applicability envelopes
    "memory_applicability": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "memory_id": "TEXT NOT NULL",
            "body_ids": "TEXT",
            "hardware_revisions": "TEXT",
            "firmware_versions": "TEXT",
            "calibration_hashes": "TEXT",
            "control_profile_hashes": "TEXT",
            "task_ids": "TEXT",
            "skill_ids": "TEXT",
            "gestures": "TEXT",
            "joints": "TEXT",
            "failure_types": "TEXT",
            "temperature_min": "REAL",
            "temperature_max": "REAL",
            "temperature_slope_min": "REAL",
            "temperature_slope_max": "REAL",
            "elapsed_sec_min": "REAL",
            "elapsed_sec_max": "REAL",
            "action_count_min": "INTEGER",
            "action_count_max": "INTEGER",
            "position_error_p95_min": "REAL",
            "position_error_p95_max": "REAL",
            "recent_failure_rate_min": "REAL",
            "recent_failure_rate_max": "REAL",
            "regime_labels": "TEXT",
            "envelope_type": "TEXT",
            "evidence_count": "INTEGER",
            "success_count": "INTEGER",
            "failure_count": "INTEGER",
            "confidence": "REAL",
            "required_features": "TEXT",
            "reason": "TEXT",
            "evidence_refs": "TEXT",
            "created_at": "REAL",
            "updated_at": "REAL",
        },
        "indices": ["memory_id", "envelope_type"],
    },
    # Memory v4 (PR-MEM-6) — regime snapshots + confirmed transitions
    "regime_history": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "row_kind": "TEXT",
            "regime_id": "TEXT",
            "policy_id": "TEXT",
            "tenant_id": "TEXT",
            "project_id": "TEXT",
            "site_id": "TEXT",
            "hardware_revision": "TEXT",
            "firmware_version": "TEXT",
            "calibration_hash": "TEXT",
            "control_profile_hash": "TEXT",
            "skill_id": "TEXT",
            "gesture_name": "TEXT",
            "joint_name": "TEXT",
            "failure_type": "TEXT",
            "session_elapsed_sec": "REAL",
            "rounds_completed": "INTEGER",
            "cumulative_action_count": "INTEGER",
            "ambient_temperature_c": "REAL",
            "position_error_mean": "REAL",
            "position_error_p95": "REAL",
            "time_to_reach_mean_ms": "REAL",
            "time_to_reach_p95_ms": "REAL",
            "recent_invalid_rate": "REAL",
            "recent_failure_rate": "REAL",
            "consecutive_failures": "INTEGER",
            "action_frequency_hz": "REAL",
            "gesture_interval_sec": "REAL",
            "control_phase": "TEXT",
            "communication_error_rate": "REAL",
            "sensor_health": "TEXT",
            "robot_id": "TEXT",
            "body_id": "TEXT",
            "task_id": "TEXT",
            "regime_label": "TEXT",
            "confidence": "REAL",
            "temperature_c": "REAL",
            "temperature_slope_c_per_min": "REAL",
            "from_label": "TEXT",
            "to_label": "TEXT",
            "changed_features": "TEXT",
            "bocd_shadow": "TEXT",
            "missing_features": "TEXT",
            "evidence_refs": "TEXT",
            "timestamp": "REAL",
        },
        "indices": ["row_kind", "body_id", "regime_label"],
    },
    # Memory v4 (PR-HOW-3) — selective intervention decision ledger
    "selective_intervention_ledger": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "action": "TEXT",
            "failure_signature": "TEXT",
            "memory_id": "TEXT",
            "body_id": "TEXT",
            "regime_label": "TEXT",
            "applicability_score": "REAL",
            "reason_codes": "TEXT",
            "outcome": "TEXT",
            "wrong_body_apply": "INTEGER",
            "wrong_joint_apply": "INTEGER",
            "wrong_regime_apply": "INTEGER",
            "evidence_domain": "TEXT",
            "source_ref": "TEXT",
            "decision_hash": "TEXT",
            "conflict": "INTEGER",
            "created_at": "REAL",
        },
        "indices": ["action", "memory_id", "outcome", "evidence_domain"],
    },
    # Sprint 8 — Knowledge Plane tables
    "robots": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "name": "TEXT NOT NULL",
            "robot_type": "TEXT",
            "eurdf_profile": "TEXT",
            "status": "TEXT DEFAULT 'active'",
            "registered_at": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["robot_type", "status"],
    },
    "providers": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "name": "TEXT NOT NULL",
            "capability_type": "TEXT NOT NULL",
            "endpoint": "TEXT",
            "status": "TEXT DEFAULT 'active'",
            "metadata": "TEXT",
        },
        "indices": ["capability_type", "status"],
    },
    "skills": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "name": "TEXT NOT NULL",
            "version": "TEXT DEFAULT '1.0'",
            "description": "TEXT",
            "parameters": "TEXT",
            "metadata": "TEXT",
        },
        "indices": ["name", "version"],
    },
    "tasks": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "name": "TEXT NOT NULL",
            "description": "TEXT",
            "robot_id": "TEXT",
            "status": "TEXT DEFAULT 'pending'",
            "created_at": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["robot_id", "status", "created_at"],
    },
    "episodes": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "task_id": "TEXT",
            "robot_id": "TEXT NOT NULL",
            "started_at": "REAL",
            "ended_at": "REAL",
            "outcome": "TEXT",
            "artifact_uri": "TEXT",
            "metadata": "TEXT",
        },
        "indices": ["task_id", "robot_id", "outcome", "started_at"],
    },
    "praxis_events": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "episode_id": "TEXT",
            "robot_id": "TEXT NOT NULL",
            "event_type": "TEXT NOT NULL",
            "timestamp": "REAL NOT NULL",
            "payload": "TEXT",
            "metadata": "TEXT",
            "body_condition_failure": "INTEGER",
            "body_sense_evidence": "TEXT",
        },
        "indices": ["episode_id", "robot_id", "event_type", "timestamp"],
    },
    "body_events": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "event_type": "TEXT NOT NULL",
            "body_instance_id": "TEXT NOT NULL",
            "old_effective_body_hash": "TEXT",
            "new_effective_body_hash": "TEXT",
            "diff": "TEXT",
            "affected_skills": "TEXT",
            "payload": "TEXT",
            "timestamp": "REAL NOT NULL",
        },
        "indices": ["body_instance_id", "event_type", "timestamp"],
    },
    "failures": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "episode_id": "TEXT",
            "task_id": "TEXT",
            "robot_id": "TEXT NOT NULL",
            "body_id": "TEXT",
            "failure_type": "TEXT",
            "root_cause": "TEXT",
            "timestamp": "REAL",
            "recovery_hint": "TEXT",
            "metadata": "TEXT",
            "body_condition_failure": "INTEGER",
            "body_sense_evidence": "TEXT",
        },
        "indices": ["episode_id", "task_id", "robot_id", "body_id", "failure_type", "timestamp"],
    },
    "success_patterns": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "skill_id": "TEXT",
            "robot_id": "TEXT",
            "context_hash": "TEXT",
            "success_count": "INTEGER DEFAULT 0",
            "avg_duration_sec": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["skill_id", "robot_id", "context_hash"],
    },
    "benchmarks": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "robot_id": "TEXT",
            "task_id": "TEXT",
            "score": "REAL",
            "metrics": "TEXT",
            "run_at": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["robot_id", "task_id", "run_at"],
    },
    "artifacts": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "episode_id": "TEXT",
            "artifact_type": "TEXT NOT NULL",
            "uri": "TEXT NOT NULL",
            "size_bytes": "INTEGER",
            "created_at": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["episode_id", "artifact_type", "created_at", "uri"],
    },
    # Sprint 8 — Practice distilled knowledge tables
    "how_interventions": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "failure_id": "TEXT",
            "episode_id": "TEXT",
            "robot_id": "TEXT NOT NULL",
            "task_id": "TEXT",
            "intervention_type": "TEXT",
            "description": "TEXT",
            "action_taken": "TEXT",
            "outcome": "TEXT",
            "timestamp": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["failure_id", "episode_id", "robot_id", "outcome"],
    },
    "body_cognition": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "body_id": "TEXT NOT NULL",
            "robot_id": "TEXT NOT NULL",
            "episode_id": "TEXT",
            "session_id": "TEXT",
            "cognition_type": "TEXT",
            "data": "TEXT",
            "timestamp": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["body_id", "robot_id", "episode_id", "cognition_type"],
    },
    "sim2real_deltas": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "body_id": "TEXT NOT NULL",
            "robot_id": "TEXT NOT NULL",
            "episode_id": "TEXT",
            "dofs": "TEXT",
            "sim_value": "TEXT",
            "real_value": "TEXT",
            "delta": "TEXT",
            "unit": "TEXT",
            "timestamp": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["body_id", "robot_id", "episode_id"],
    },
    "skill_candidates": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "skill_id": "TEXT",
            "robot_id": "TEXT NOT NULL",
            "episode_id": "TEXT",
            "policy_id": "TEXT",
            "policy_type": "TEXT",
            "policy_params": "TEXT",
            "metrics": "TEXT",
            "status": "TEXT DEFAULT 'candidate'",
            "evidence_refs": "TEXT",
            "timestamp": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["skill_id", "robot_id", "episode_id", "policy_id", "status"],
    },
    "promotion_results": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "candidate_id": "TEXT",
            "policy_id": "TEXT",
            "robot_id": "TEXT NOT NULL",
            "episode_id": "TEXT",
            "gate_name": "TEXT",
            "passed": "INTEGER",
            "metrics": "TEXT",
            "failures": "TEXT",
            "evidence_refs": "TEXT",
            "promoted_policy_ref": "TEXT",
            "timestamp": "REAL",
            "metadata": "TEXT",
        },
        "indices": ["candidate_id", "policy_id", "robot_id", "episode_id", "passed"],
    },
    "retries": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "failure_type": "TEXT",
            "rule_id": "TEXT",
            "parameter_patch": "TEXT",
            "max_retries": "INTEGER DEFAULT 3",
            "attempt_count": "INTEGER DEFAULT 0",
            "status": "TEXT DEFAULT 'pending'",
            "created_at": "REAL",
            "updated_at": "REAL",
            "original_outcome": "TEXT",
            "retry_outcome": "TEXT",
            "improvement": "TEXT",
        },
        "indices": ["status", "rule_id", "created_at"],
    },
    # Memory distillation ledger (PR-DF-16B, phase-II §5.8-5.9): one row per
    # (practice_id, source_manifest_hash) answering "why did this session not
    # become memory" instead of silently missing.
    "memory_distillation_runs": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "practice_id": "TEXT",
            "session_id": "TEXT",
            "episode_id": "TEXT",
            "source_manifest_hash": "TEXT",
            "session_dir": "TEXT",
            "status": "TEXT",
            "attempt": "INTEGER",
            "candidate_count": "INTEGER",
            "stored_count": "INTEGER",
            "merged_count": "INTEGER",
            "updated_count": "INTEGER",
            "ignored_count": "INTEGER",
            "quarantined_count": "INTEGER",
            "started_at": "REAL",
            "finished_at": "REAL",
            "last_error": "TEXT",
            "created_at": "REAL",
            "updated_at": "REAL",
        },
        "indices": ["practice_id", "status", "created_at"],
    },
    # Knowledge usage ledger (PR-DF-21, phase-II §32.1): durable observation
    # of ReferencePack/Advice usage and conservative verdicts.  Observation
    # only — NO ranking formula consumes this yet (§32.3).
    "knowledge_usage_events": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "usage_id": "TEXT",
            "reference_pack_id": "TEXT",
            "knowledge_unit_id": "TEXT",
            "advice_id": "TEXT",
            "trace_id": "TEXT",
            "practice_id": "TEXT",
            "episode_id": "TEXT",
            "receipt_id": "TEXT",
            "robot_id": "TEXT",
            "body_id": "TEXT",
            "task_id": "TEXT",
            "skill_id": "TEXT",
            "verdict": "TEXT",
            "evidence_sha256": "TEXT",
            "confidence": "REAL",
            "created_at": "REAL",
        },
        "indices": ["knowledge_unit_id", "reference_pack_id", "verdict", "created_at"],
    },
    # Execution receipts (PR-DF-14, flywheel §21): the data-plane projection
    # of kernel ExecutionReceipts.  rosclawd's own ledgers stay authoritative
    # — this table is an async index, never consulted for authorization.
    "execution_receipts": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "receipt_id": "TEXT",
            "action_id": "TEXT",
            "trace_id": "TEXT",
            "session_id": "TEXT",
            "practice_id": "TEXT",
            "episode_id": "TEXT",
            "robot_id": "TEXT",
            "body_id": "TEXT",
            "capability_id": "TEXT",
            "execution_mode": "TEXT",
            "final_state": "TEXT",
            "acknowledgement_stage": "TEXT",
            "evidence_level": "TEXT",
            "evidence_domain": "TEXT",
            "dispatched_at": "REAL",
            "observed_at": "REAL",
            "verified_at": "REAL",
            "artifact_refs": "TEXT",
            "verification_refs": "TEXT",
            "schema_version": "TEXT",
            "created_at": "REAL",
        },
        "indices": ["action_id", "trace_id", "practice_id", "episode_id", "final_state"],
    },
    "daemon_receipt_facts": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "scope_id": "TEXT NOT NULL",
            "source_id": "TEXT NOT NULL",
            "source_sequence": "INTEGER NOT NULL",
            "action_id": "TEXT NOT NULL",
            "body_id": "TEXT",
            "evidence_domain": "TEXT",
            "recorded_at": "TEXT NOT NULL",
            "receipt": "TEXT NOT NULL",
            "content_hash": "TEXT NOT NULL",
        },
        "indices": ["scope_id", "action_id"],
    },
    "practice_recording_facts": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "scope_id": "TEXT NOT NULL",
            "practice_id": "TEXT NOT NULL",
            "session_id": "TEXT NOT NULL",
            "episode_id": "TEXT NOT NULL",
            "robot_id": "TEXT NOT NULL",
            "body_id": "TEXT",
            "evidence_domain": "TEXT NOT NULL",
            "recorded_at": "TEXT NOT NULL",
            "outcome": "TEXT NOT NULL",
            "event_count": "INTEGER NOT NULL",
            "manifest_sha256": "TEXT NOT NULL",
            "asset": "TEXT NOT NULL",
            "content_hash": "TEXT NOT NULL",
        },
        "indices": ["scope_id", "episode_id"],
    },
    # Lineage edges (PR-DF-14, flywheel §36-38): the typed ancestry graph
    # answering "why is this champion v1.7" down to the physical receipt.
    "lineage_edges": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "from_type": "TEXT",
            "from_id": "TEXT",
            "relation": "TEXT",
            "to_type": "TEXT",
            "to_id": "TEXT",
            "trace_id": "TEXT",
            "metadata": "TEXT",
            "created_at": "REAL",
        },
        "indices": ["from_id", "to_id", "relation", "trace_id"],
    },
    # Evolution module canonical tables (PR-DF-12, ADR-0010 §33-34): the
    # generic namespace-row shape backing EvolutionRepository.  Legacy
    # auto_* tables below stay for compat until the migration PR.
    "evolution_records": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "namespace": "TEXT",
            "key": "TEXT",
            "data": "TEXT",
            "updated_at": "REAL",
        },
        "indices": ["namespace", "updated_at"],
    },
    # Auto module tables
    "auto_proposals": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "task_id": "TEXT",
            "target_skill": "TEXT",
            "source": "TEXT",
            "hypothesis": "TEXT",
            "search_space": "TEXT",
            "status": "TEXT DEFAULT 'open'",
            "created_at": "REAL",
        },
        "indices": ["task_id", "status", "created_at"],
    },
    "auto_patches": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "proposal_id": "TEXT",
            "target_skill": "TEXT",
            "patch_type": "TEXT",
            "changes": "TEXT",
            "status": "TEXT DEFAULT 'created'",
            "created_at": "REAL",
        },
        "indices": ["proposal_id", "target_skill", "status"],
    },
    "auto_experiments": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "proposal_id": "TEXT",
            "patch_id": "TEXT",
            "task_id": "TEXT",
            "baseline_skill": "TEXT",
            "candidate_skill": "TEXT",
            "status": "TEXT",
            "metrics": "TEXT",
            "created_at": "REAL",
            "completed_at": "REAL",
        },
        "indices": ["task_id", "status", "created_at"],
    },
    "auto_results": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "experiment_id": "TEXT",
            "decision": "TEXT",
            "delta": "TEXT",
            "created_at": "REAL",
        },
        "indices": ["experiment_id", "decision"],
    },
    "champions": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "skill_id": "TEXT NOT NULL",
            "task_id": "TEXT",
            "level": "TEXT",
            "parent_skill": "TEXT",
            "metrics": "TEXT",
            "promoted_at": "REAL",
        },
        "indices": ["skill_id", "task_id", "level"],
    },
    "dead_ends": {
        "columns": {
            "id": "TEXT PRIMARY KEY",
            "task_id": "TEXT",
            "direction": "TEXT",
            "rejection_reason": "TEXT",
            "registered_at": "REAL",
        },
        "indices": ["task_id", "registered_at"],
    },
}


# v1.3.0's live SQL layout predates the v2 domain dump format. In particular
# its regime rows have no deployment scope, policy or derived features.
_SQL_13_REGIME_COLUMNS = frozenset({
    "id", "row_kind", "robot_id", "body_id", "task_id", "regime_label",
    "confidence", "temperature_c", "temperature_slope_c_per_min",
    "from_label", "to_label", "changed_features", "bocd_shadow",
    "missing_features", "evidence_refs", "timestamp",
})
V4_DOMAIN_ADDITIONS = {
    "selective_intervention_ledger": {"evidence_domain", "source_ref", "decision_hash", "conflict"},
    "regime_history": {"policy_id"},
}
V5_DOMAIN_ADDITIONS = {"knowledge_usage_events": {"evidence_sha256"}}
_FACT_PAYLOAD = {"daemon_receipt_facts": "receipt", "practice_recording_facts": "asset"}
FACT_TABLES = tuple(_FACT_PAYLOAD)
# The three columns added by 037/039 must survive an offline copy. Keep
# their DDL in the original checksummed migrations, outside table creation.
DOMAIN_COLUMNS = {
    name: tuple(schema["columns"])
    + {"artifacts": ("revision", "producer"), "tasks": ("user_accepted_at",)}.get(name, ())
    for name, schema in ROSCLAW_STRUCTURED_SCHEMAS.items()
    if name not in FACT_TABLES
}

# SQL equivalent of fact_time_key. DATETIME drops zone offsets and rounds
# beyond six places. Shift only whole seconds, then append the original fraction.
_FACT_TIME_KEY = """
CONCAT(TIMESTAMPADD(MINUTE,
    CASE WHEN RIGHT(recorded_at, 1) = 'Z' THEN 0 ELSE
        IF(SUBSTRING(REPLACE(RIGHT(recorded_at, 6), ':', ''), -5, 1) = '-', 1, -1)
        * (CAST(SUBSTRING(REPLACE(RIGHT(recorded_at, 6), ':', ''), -4, 2) AS SIGNED) * 60
           + CAST(RIGHT(recorded_at, 2) AS SIGNED))
    END, CAST(LEFT(recorded_at, 19) AS DATETIME)),
    '.', RPAD(IF(SUBSTRING(recorded_at, 20, 1) = '.',
        REGEXP_SUBSTR(SUBSTRING(recorded_at, 21), '^[0-9]+'), ''), 9, '0'))
"""


def _decode_fact(table: str, row: dict[str, Any]) -> dict[str, Any]:
    # Only the designated payload is JSON. Keep malformed payloads opaque so
    # readers can report integrity failure without returning partial evidence.
    field = _FACT_PAYLOAD[table]
    if isinstance(row.get(field), str):
        with contextlib.suppress(ValueError, RecursionError):
            row[field] = parse_json_object(row[field])
    return row


def validate_receipt_payload(row: dict[str, Any], payload: dict[str, Any]) -> None:
    """Check terminal receipt semantics after validating the source-specific envelope."""
    from rosclaw.kernel.contracts import (
        TERMINAL_ACTION_STATES,
        ActionState,
        EvidenceDomain,
        ExecutionMode,
        evidence_domain_for_mode,
    )

    if (
        type(row["source_sequence"]) is not int
        or not 1 <= row["source_sequence"] < 2**63
        or not row["action_id"].strip()
        or not row["body_id"]
        or any(payload.get(k) != row[k] for k in ("action_id", "body_id", "evidence_domain"))
    ):
        raise ValueError("receipt does not match its physical fact")
    domain = EvidenceDomain(row["evidence_domain"])
    if "final_state" in payload and ActionState(payload["final_state"]) not in TERMINAL_ACTION_STATES:
        raise ValueError("receipt does not have a terminal state")
    if "mode" in payload and payload.get("execution_mode", payload["mode"]) != payload["mode"]:
        raise ValueError("inconsistent receipt modes")
    for key in ("mode", "execution_mode"):
        if key in payload and evidence_domain_for_mode(ExecutionMode(payload[key])) != domain:
            raise ValueError("receipt execution mode disagrees with its evidence domain")


def validate_physical_fact(table: str, row: dict[str, Any]) -> None:
    """Apply one identity and content check at ingestion, recovery and retrieval."""
    if table not in FACT_TABLES or not isinstance(row, dict):
        raise ValueError("invalid physical fact table or row")
    columns = ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
    if row.keys() != columns.keys():
        raise ValueError(f"incomplete {table} fact")
    field = _FACT_PAYLOAD[table]
    payload = row[field]
    # Do not let the SQL driver coerce a signed field and store an unreadable row.
    if not isinstance(payload, dict) or any(
        not isinstance(row[k], str)
        for k, kind in columns.items()
        if k != field and kind.startswith("TEXT") and not (k == "body_id" and row[k] is None)
    ):
        raise ValueError(f"invalid {table} payload")
    check_json_fields(payload)
    fact_time_key(row["recorded_at"])
    if table == "daemon_receipt_facts":
        keys = ("scope_id", "source_id", "source_sequence")
        if not re.fullmatch("[0-9a-f]{64}", row["source_id"]):
            raise ValueError("receipt does not match its physical fact")
        validate_receipt_payload(row, payload)
    else:
        keys = ("scope_id", "practice_id", "episode_id")
        if (
            row["evidence_domain"] not in RECORDING_DOMAINS
            or not re.fullmatch("[0-9a-f]{64}", row["manifest_sha256"])
            or type(row["event_count"]) is not int
            or not 0 <= row["event_count"] < 2**63
            or payload.get("media_type") != "application/mcap"
            or not isinstance(payload.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", payload["sha256"])
            or type(payload.get("size_bytes")) is not int
            or payload["size_bytes"] <= 0
        ):
            raise ValueError("invalid Practice recording fact")
    if any(not 0 < len(row[k]) <= 160 for k in keys if k != "source_sequence"):
        raise ValueError(f"invalid {table} identity")
    try:
        if row["id"] != fact_digest({k: row[k] for k in keys}) or row["content_hash"] != fact_digest(
            {k: v for k, v in row.items() if k != "content_hash"}
        ):
            raise ValueError(f"invalid {table} identity or fact digest")
    except (TypeError, RecursionError) as exc:
        raise ValueError(f"invalid {table} JSON") from exc


def experience_source_key(robot_id: str, event_id: str) -> str:
    """A stable, unambiguous key without retaining the deleted evidence link."""
    robot = robot_id.encode("utf-8")
    return hashlib.sha256(str(len(robot)).encode() + b":" + robot + event_id.encode("utf-8")).hexdigest()


class StructuredStore(ABC):
    """Abstract interface to SeekDB Knowledge Plane."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def is_connected(self) -> bool: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def insert(self, table: str, record: dict) -> str: ...

    @abstractmethod
    def query(
        self,
        table: str,
        filters: dict | None = None,
        order_by: str | None = None,
        limit: int = 100,
    ) -> list[dict]: ...

    @abstractmethod
    def update(self, table: str, record_id: str, updates: dict) -> bool: ...

    @abstractmethod
    def count(self, table: str, filters: dict | None = None) -> int: ...

    @abstractmethod
    def delete(self, table: str, record_id: str) -> bool: ...

    @abstractmethod
    def delete_where(self, table: str, filters: dict) -> int: ...


class InMemoryStructuredStore(StructuredStore):
    """In-memory knowledge store for testing.

    Maintains inverted indexes on columns declared in ROSCLAW_STRUCTURED_SCHEMAS
    to avoid full-table scans on the most common filter patterns.

    Thread-safe: all mutating operations are protected by a reentrant lock
    so that concurrent EventBus handlers and Runtime threads do not corrupt
    the inverted indexes.
    """

    MAX_SCAN_LIMIT = 10_000

    def __init__(self):
        self._tables: dict[str, dict[str, dict]] = {}
        # Inverted indexes: _indices[table][column][value] = set of record_ids
        self._indices: dict[str, dict[str, dict[Any, set[str]]]] = {}
        self._lock = threading.RLock()
        self._undo: dict[tuple[str, str], dict | None] | None = None

    @contextlib.contextmanager
    def row_transaction(self) -> Iterator[None]:
        """Keep fixture rollback proportional to the touched rows."""
        with self._lock:
            if self._undo is not None:
                raise RuntimeError("nested row transaction")
            self._undo = {}
            try:
                yield
            except BaseException:
                before, self._undo = self._undo, None
                for (table, key), row in before.items():
                    if row is None:
                        self.delete(table, key)
                    else:
                        self.insert(table, row)
                raise
            finally:
                self._undo = None

    def claim_row(self, table: str, record: dict) -> bool:
        with self._lock:
            if record["id"] in self._tables.get(table, {}):
                return False
            self.insert(table, record)
            return True

    def connect(self) -> None:
        for table_name, schema in ROSCLAW_STRUCTURED_SCHEMAS.items():
            if table_name not in self._tables:
                self._tables[table_name] = {}
            if table_name not in self._indices:
                self._indices[table_name] = {}
            for col in schema.get("indices", []):
                if col not in self._indices[table_name]:
                    self._indices[table_name][col] = {}

    def is_connected(self) -> bool:
        return bool(self._tables)

    def disconnect(self) -> None:
        pass

    def insert(self, table: str, record: dict) -> str:
        with self._lock:
            if table not in self._tables:
                self._tables[table] = {}
                self._indices[table] = {}
            record_id = record.get("id") or str(uuid.uuid4())
            if self._undo is not None:
                self._undo.setdefault((table, record_id), self._tables[table].get(record_id))
            if record_id in self._tables[table]:
                self.delete(table, record_id)
            stored = dict(record)
            stored["id"] = record_id
            self._tables[table][record_id] = stored
            # Update inverted indexes
            if table in self._indices:
                for col, idx in self._indices[table].items():
                    val = stored.get(col)
                    if val is not None:
                        if val not in idx:
                            idx[val] = set()
                        idx[val].add(record_id)
            return record_id

    def unlinked_experiences(self, robot_id: str, outcome: str | None, limit: int) -> list[dict]:
        """Mirror the SQL history exclusions for the ephemeral store."""
        with self._lock:
            items = self._tables.get("memory_items", {})
            linked = {
                row.get("source_event_id") for row in self._tables.get("memory_evidence", {}).values()
                if items.get(row.get("memory_id", ""), {}).get("robot_id") == robot_id
            }
            forgotten = self._tables.get("forgotten_experience_sources", {})
            filters = {"robot_id": robot_id}
            if outcome:
                filters["outcome"] = outcome
            if not linked and not forgotten:
                return self.query("experience_graph", filters, order_by="-timestamp", limit=limit)
            rows = self.query("experience_graph", filters, order_by="-timestamp",
                              limit=len(self._tables.get("experience_graph", {})))
            return [
                row for row in rows if row["id"] not in linked
                and (not forgotten or experience_source_key(robot_id, row["id"]) not in forgotten)
            ][:limit]

    def lock_import(self) -> None:
        """The fixture transaction already holds the store lock."""
        if self._undo is None:
            raise RuntimeError("import requires a transaction")

    def suppress_sources(self, robot_id: str, memory_id: str) -> None:
        with self._lock:
            for row in self._tables.get("memory_evidence", {}).values():
                if row.get("memory_id") == memory_id and row.get("source_event_id"):
                    key = experience_source_key(robot_id, row["source_event_id"])
                    self.insert("forgotten_experience_sources", {"id": key})

    def forgotten_sources(self, keys: list[str]) -> set[str]:
        with self._lock:
            return self._tables.get("forgotten_experience_sources", {}).keys() & set(keys)

    def read_memory_items(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Copy one candidate batch under the lock without scanning the whole source."""
        with self._lock:
            rows = self._tables.get("memory_items", {})
            return {key: dict(rows[key]) for key in ids if key in rows}

    def query(
        self,
        table: str,
        filters: dict | None = None,
        order_by: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        with self._lock:
            if table not in self._tables:
                return []

            # Use inverted indexes when filters match indexed columns
            candidate_ids = None
            remaining_filters = {}
            if filters and table in self._indices:
                for k, v in filters.items():
                    if k in self._indices[table] and v is not None:
                        idx = self._indices[table][k]
                        matched_ids = idx.get(v, set())
                        if candidate_ids is None:
                            candidate_ids = set(matched_ids)
                        else:
                            candidate_ids &= matched_ids
                    else:
                        remaining_filters[k] = v

            if candidate_ids is not None:
                # Iterate the table (insertion-ordered), not the set — set
                # iteration order depends on hash randomization, which made
                # query result order differ between processes and flipped
                # near-tied benchmark rankings between runs.
                records = [
                    dict(record)
                    for rid, record in self._tables[table].items()
                    if rid in candidate_ids
                ]
            else:
                records = [dict(r) for r in self._tables[table].values()]

            # Apply remaining non-indexed filters
            if remaining_filters:
                records = [
                    r for r in records if all(r.get(k) == v for k, v in remaining_filters.items())
                ]

            if order_by:
                reverse = order_by.startswith("-")
                key = order_by.lstrip("-")
                records.sort(key=lambda r: r.get(key, 0), reverse=reverse)
            return records[:limit]

    def update(self, table: str, record_id: str, updates: dict) -> bool:
        with self._lock:
            if table not in self._tables or record_id not in self._tables[table]:
                return False
            self.insert(table, {**self._tables[table][record_id], **updates, "id": record_id})
            return True

    def count(self, table: str, filters: dict | None = None) -> int:
        with self._lock:
            # Use index for simple counts when possible
            if filters and table in self._indices:
                indexed_keys = [k for k in filters if k in self._indices[table]]
                if len(indexed_keys) == len(filters) and None not in filters.values():
                    candidate_ids = None
                    for k in indexed_keys:
                        matched = self._indices[table][k].get(filters[k], set())
                        if candidate_ids is None:
                            candidate_ids = set(matched)
                        else:
                            candidate_ids &= matched
                    return len(candidate_ids) if candidate_ids else 0
            rows = self._tables.get(table, {})
            if not filters:
                return len(rows)
            return sum(
                all(row.get(k) == v for k, v in filters.items()) for row in rows.values()
            )

    def delete(self, table: str, record_id: str) -> bool:
        with self._lock:
            if table not in self._tables or record_id not in self._tables[table]:
                return False
            record = self._tables[table].pop(record_id)
            if self._undo is not None:
                self._undo.setdefault((table, record_id), record)
            # Remove from indexes
            if table in self._indices:
                for col, idx in self._indices[table].items():
                    val = record.get(col)
                    if val is not None and val in idx:
                        idx[val].discard(record_id)
            return True

    def delete_where(self, table: str, filters: dict) -> int:
        with self._lock:
            if table not in self._tables:
                return 0
            to_delete = []
            for rid, record in self._tables[table].items():
                if all(record.get(k) == v for k, v in filters.items()):
                    to_delete.append(rid)
            for rid in to_delete:
                self.delete(table, rid)
            return len(to_delete)


class _PooledConnection:
    """Context manager that returns a connection to its pool on exit."""

    def __init__(self, pool: "_ConnectionPool", conn: Any) -> None:
        self._pool = pool
        self._conn = conn
        self._broken = False

    def __enter__(self) -> Any:
        return self._conn

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self._broken = True
        self._pool._release(self._conn, self._broken)


class SeekDBPoolTimeout(queue.Empty):
    """The SQL pool had no idle connection or capacity before the deadline."""


class _ConnectionPool:
    """Simple blocking connection pool for PyMySQL connections."""

    def __init__(
        self,
        creator: Any,
        pool_size: int = 4,
        timeout: float = 10.0,
    ) -> None:
        self._creator = creator
        self._max_size = max(1, pool_size)
        self._timeout = timeout
        self._idle: deque[Any] = deque()
        self._available = threading.Condition()
        # Includes reservations for connections still being opened.
        self._created = 0
        self._closed = False

    def acquire(self) -> _PooledConnection:
        deadline = time.monotonic() + self._timeout
        while True:
            with self._available:
                # A failed writer frees capacity without returning an idle link.
                while not self._closed and not self._idle and self._created >= self._max_size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise SeekDBPoolTimeout("Timed out waiting for a SeekDB connection")
                    self._available.wait(remaining)
                if self._closed:
                    raise RuntimeError("Connection pool is closed")
                create = not self._idle
                if create:
                    self._created += 1
                    conn = None
                else:
                    conn = self._idle.popleft()

            # No socket operation may hold the condition needed by other borrowers.
            try:
                if create:
                    conn = self._creator()
                else:
                    ping = getattr(conn, "ping", None)
                    if ping is not None:
                        ping()
            except BaseException as exc:
                self._discard(conn)
                if create or not isinstance(exc, Exception):
                    raise
                logger.warning("Discarded unhealthy MySQL connection from pool")
                continue

            with self._available:
                if not self._closed:
                    return _PooledConnection(self, conn)
            self._discard(conn)
            raise RuntimeError("Connection pool is closed")

    def _release(self, conn: Any, is_broken: bool) -> None:
        if conn is not None and not is_broken and not self._closed:
            try:
                # Successful reads can leave an open snapshot with autocommit off.
                conn.rollback()
            except Exception:
                logger.warning("Discarded MySQL connection after transaction reset failed")
            except BaseException:
                self._discard(conn)
                raise
            else:
                with self._available:
                    if not self._closed:
                        self._idle.append(conn)
                        self._available.notify()
                        return
        self._discard(conn)

    def _discard(self, conn: Any) -> None:
        try:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
        finally:
            with self._available:
                self._created -= 1
                self._available.notify()

    def close(self) -> None:
        with self._available:
            self._closed = True
            idle, self._idle = self._idle, deque()
            self._available.notify_all()
        for conn in idle:
            self._discard(conn)


@dataclass(frozen=True)
class SeekDBAddress:
    """One endpoint for SQL, the retrieval client and durable destination bindings."""

    host: str
    port: int
    user: str
    password: str = field(repr=False)
    database: str

    @classmethod
    def parse(cls, url: str, *, unix_socket: str | None = None) -> "SeekDBAddress":
        if isinstance(url, str) and url.lower().startswith(("http://", "https://")):
            raise ValueError("The SeekDB SQL port is not an HTTP API. Use seekdb://user@host:2881/database.")
        try:
            parsed = urlsplit(url)
            port = parsed.port
            user = unquote(parsed.username or "", errors="strict")
            password = unquote(parsed.password or "", errors="strict")
            host = parsed.hostname or ""
            server = parsed.netloc.rsplit("@", 1)[-1]
            if (
                parsed.scheme not in {"mysql", "mysql+pymysql", "seekdb"}
                or not user.strip()
                or (not host and not unix_socket)
                or port == 0
                or parsed.netloc.count("@") != 1
                or not re.fullmatch(r"(?:\[[A-Fa-f0-9:.]+\]|[\w.-]*)(?::[0-9]+)?", server)
                or not re.fullmatch(r"/[A-Za-z_][A-Za-z0-9_]{0,63}", parsed.path)
                or re.search(r"[\s\x00-\x1f\x7f?#\\]|%(?![a-fA-F0-9]{2})", url)
                or re.search(r"[\x00-\x1f\x7f]", user + password)
            ):
                raise ValueError
        except (ValueError, AttributeError, TypeError):
            # urllib can quote an invalid port or address in the exception.
            raise ValueError(
                "Invalid SeekDB SQL URL. Use seekdb://user@host:2881/database and "
                "percent-encode reserved characters in credentials."
            ) from None
        return cls(host, port or 2881, user, password, parsed.path.lstrip("/"))


def projection_destination(
    *, host: str | None, port: int, database: str, unix_socket: str | None, path: str | None = None
) -> str:
    """Resolve a physical index address without retaining credentials."""
    if path:
        endpoint = {"embedded": str(Path(path).expanduser().resolve())}
    elif unix_socket:
        endpoint = {"socket": str(Path(unix_socket).resolve())}
    else:
        if not host:
            raise ValueError("Missing projection endpoint")
        endpoint = {"host": host.lower(), "port": str(port)}
    return fact_digest({**endpoint, "database": database})


class RestoreBusyError(ValueError):
    """The destination transaction is still active. No restore has started."""

    def __init__(self) -> None:
        super().__init__("RESTORE_BUSY: another physical restore holds the destination database lock")


class SeekDBSQLStore(StructuredStore):
    """Experimental MySQL-compatible backend (SeekDB/OceanBase SQL port).

    URLs use a database DSN, for example
    ``seekdb://rosclaw@127.0.0.1:2881/rosclaw``. Port 2881 is the SeekDB SQL
    protocol, not an HTTP endpoint.
    """

    def __init__(
        self,
        url: str,
        *,
        pool_size: int = 4,
        connect_timeout: float = 5.0,
        read_timeout: float = 10.0,
        write_timeout: float = 10.0,
        unix_socket: str | None = None,
        initialize_schema: bool = False,
    ):
        self._row_tx = threading.local()
        address = SeekDBAddress.parse(url, unix_socket=unix_socket)
        self._url = url
        self._host = address.host
        self._port = address.port
        self._user = address.user
        self._password = address.password
        self._database = address.database
        # PR-SDB-140-5 (P0-7): 1.4 local-runtime connection_options() may
        # hand back a Unix socket instead of host/port — never drop it and
        # fall through to a default TCP endpoint (that would be an instance
        # identity error: we'd silently talk to whatever owns :2881).
        self._retrieval: Any | None = None
        self._initialize_schema = initialize_schema
        self._unix_socket = unix_socket
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._write_timeout = write_timeout
        self._initialized = False
        self._pool_size = pool_size
        self._pool = self._new_pool()

    def _new_pool(self) -> _ConnectionPool:
        return _ConnectionPool(
            creator=self._create_raw_connection,
            pool_size=self._pool_size,
            timeout=max(self._connect_timeout, 10.0),
        )

    def _open_connection(self, database: str | None) -> Any:
        """Create a PyMySQL connection, optionally selecting *database*."""
        try:
            import pymysql
        except ImportError as exc:
            raise RuntimeError(
                "PyMySQL is required for SeekDB server connections; install rosclaw again "
                "with current dependencies"
            ) from exc

        kwargs: dict[str, Any] = {
            "user": self._user,
            "password": self._password,
            "charset": "utf8mb4",
            "autocommit": False,
            "connect_timeout": int(self._connect_timeout),
            "read_timeout": int(self._read_timeout),
            "write_timeout": int(self._write_timeout),
            "cursorclass": pymysql.cursors.DictCursor,
        }
        if self._unix_socket:
            # Local-runtime attach: the socket IS the instance identity.
            kwargs["unix_socket"] = self._unix_socket
        else:
            kwargs["host"] = self._host
            kwargs["port"] = self._port
        if database is not None:
            kwargs["database"] = database
        return pymysql.connect(**kwargs)

    def _create_raw_connection(self) -> Any:
        """Create a pooled PyMySQL connection bound to the configured database."""
        return self._open_connection(self._database)

    @staticmethod
    def _validate_identifier(identifier: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
            raise ValueError(f"Invalid SQL identifier: {identifier!r}")
        return identifier

    @classmethod
    def _quoted(cls, identifier: str) -> str:
        return f"`{cls._validate_identifier(identifier)}`"

    def create_fact_views(self, database: str, scope: str) -> tuple[str, ...]:
        """Create a fresh per-site namespace. Only a DBA can grant its runtime access."""
        from rosclaw.daemon.receipt_feed import validate_scope

        validate_scope(scope)
        target = self._quoted(database)
        if (
            database.lower() == self._database.lower()
            or len(database) > 64
            or self._user.split("@")[0].strip().lower() in {"", "root"}
        ):
            raise ValueError("Require distinct databases and a dedicated view owner")
        # DDL can commit independently. Never reuse or replace a namespace
        # that could already have grants, even when a previous run failed.
        with contextlib.closing(self._open_connection(self._database)) as db, db.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE {target} DEFAULT CHARACTER SET utf8mb4")
            for table in FACT_TABLES:
                columns = ", ".join(
                    self._quoted(c) for c in ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
                )
                name = self._quoted(table)
                cursor.execute(
                    f"CREATE VIEW {target}.{name} AS SELECT {columns} "
                    f"FROM {self._quoted(self._database)}.{name} "
                    f"WHERE BINARY scope_id = 0x{scope.encode().hex()} WITH CASCADED CHECK OPTION"
                )
        return FACT_TABLES

    def connect(self) -> None:
        if self._initialized:
            return

        try:
            import pymysql  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "PyMySQL is required for SeekDB server connections; install rosclaw again "
                "with current dependencies"
            ) from exc

        if self._pool._closed:
            # A prior owner may have stopped and released all connections.
            self._pool = self._new_pool()

        if not self._initialize_schema:
            # Runtime roles only use pre-provisioned schemas. Never require DDL.
            with self._pool.acquire():
                pass
            self._initialized = True
            return

        bootstrap = self._open_connection(None)
        try:
            with bootstrap.cursor() as cursor:
                cursor.execute(
                    f"CREATE DATABASE IF NOT EXISTS {self._quoted(self._database)} "
                    "DEFAULT CHARACTER SET utf8mb4"
                )
            bootstrap.commit()
        finally:
            bootstrap.close()

        with self._pool.acquire() as connection:
            try:
                from rosclaw.storage.migrations import MigrationRunner

                MigrationRunner().apply(connection, "mysql", prepare=self._create_tables)
                self.check_source_history(connection)
                connection.commit()
            except Exception:
                # A broken connection will be discarded by the pool. Preserve
                # the schema or migration failure that triggered cleanup.
                with contextlib.suppress(Exception):
                    connection.rollback()
                raise
        self._initialized = True

    def is_connected(self) -> bool:
        return self._initialized and not self._pool._closed

    def projection_destination(self) -> str:
        """SQL notifications reload by ID from this source before indexing."""
        return "source:" + projection_destination(
            host=self._host, port=self._port, database=self._database, unix_socket=self._unix_socket
        )

    def open_retrieval(self, *, provision: bool = False) -> Any:
        """A rebuildable index on the same server, separate from SQL table names."""
        if self._retrieval is None:
            from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

            index = SeekDBServerRetrievalStore(
                host=self._host or "localhost", port=self._port, user=self._user,
                password=self._password, database=self._database + "_index",
                unix_socket=self._unix_socket, provision=provision,
            )
            index.connect()
            self._retrieval = index
        return self._retrieval

    @property
    def retrieval(self) -> Any | None:
        return self._retrieval

    def disconnect(self) -> None:
        if self._retrieval is not None:
            self._retrieval.disconnect()
            self._retrieval = None
        self._pool.close()
        self._initialized = False

    @property
    def _connection(self) -> _PooledConnection:
        if not self._initialized:
            self.connect()
        return self._pool.acquire()

    @staticmethod
    def _mysql_column_type(
        column_name: str,
        declaration: str,
        *,
        indexed: bool,
    ) -> str:
        normalized = declaration.upper()
        not_null = "NOT NULL" in normalized
        primary_key = "PRIMARY KEY" in normalized
        default_match = re.search(r"\bDEFAULT\s+(.+)$", declaration, flags=re.IGNORECASE)

        if "INTEGER" in normalized:
            sql_type = "BIGINT"
        elif "REAL" in normalized:
            sql_type = "DOUBLE"
        elif primary_key or indexed:
            sql_type = "VARCHAR(255)"
        else:
            sql_type = "LONGTEXT"

        parts = [sql_type]
        if not_null:
            parts.append("NOT NULL")
        if primary_key:
            parts.append("PRIMARY KEY")
        if default_match and sql_type != "LONGTEXT":
            parts.append(f"DEFAULT {default_match.group(1)}")
        return " ".join(parts)

    @classmethod
    def _validate_table_and_columns(
        cls,
        table: str,
        columns: list[str] | None = None,
    ) -> dict[str, Any]:
        if table not in ROSCLAW_STRUCTURED_SCHEMAS:
            raise ValueError(f"Unknown table: {table}")
        schema = ROSCLAW_STRUCTURED_SCHEMAS[table]
        if columns:
            unknown = set(columns) - set(schema["columns"])
            if unknown:
                raise ValueError(f"Unknown columns for {table}: {sorted(unknown)}")
        return schema

    @staticmethod
    def check_source_history(connection: Any) -> None:
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM forgotten_experience_sources LIMIT 0")
            cursor.execute("SELECT policy_id FROM regime_history LIMIT 0")
            cursor.execute("SELECT evidence_sha256 FROM knowledge_usage_events LIMIT 0")
            cursor.execute(
                "SELECT evidence_domain, source_ref, decision_hash, conflict "
                "FROM selective_intervention_ledger LIMIT 0"
            )

    def _create_tables(self, connection: Any) -> None:
        with connection.cursor() as cursor:
            for table_name, schema in ROSCLAW_STRUCTURED_SCHEMAS.items():
                # Only migration 042 may create this table. Recreating it after
                # data loss would silently make forgotten sources eligible again.
                if table_name == "forgotten_experience_sources":
                    continue
                indexed = set(schema.get("indices", []))
                column_sql = ", ".join(
                    f"{self._quoted(column_name)} "
                    f"{self._mysql_column_type(column_name, declaration, indexed=column_name in indexed)}"
                    for column_name, declaration in schema["columns"].items()
                )
                cursor.execute(
                    f"CREATE TABLE IF NOT EXISTS {self._quoted(table_name)} ({column_sql}) "
                    "DEFAULT CHARACTER SET utf8mb4"
                )

                cursor.execute(f"SHOW COLUMNS FROM {self._quoted(table_name)}")
                existing_columns = {
                    row["Field"] if isinstance(row, dict) else row[0] for row in cursor.fetchall()
                }
                for column_name, declaration in schema["columns"].items():
                    if column_name in existing_columns:
                        continue
                    cursor.execute(
                        f"ALTER TABLE {self._quoted(table_name)} ADD COLUMN "
                        f"{self._quoted(column_name)} "
                        f"{self._mysql_column_type(column_name, declaration, indexed=column_name in indexed)}"
                    )

                cursor.execute(f"SHOW INDEX FROM {self._quoted(table_name)}")
                existing_indices = {
                    row["Key_name"] if isinstance(row, dict) else row[2]
                    for row in cursor.fetchall()
                }
                indices = [(col,) for col in sorted(indexed)]
                indices.extend(schema.get("compound_indices", []))
                for columns in indices:
                    index_name = f"idx_{table_name}_{'_'.join(columns)}"
                    if index_name in existing_indices:
                        continue
                    keys = ", ".join(self._quoted(col) for col in columns)
                    cursor.execute(
                        f"CREATE INDEX {self._quoted(index_name)} "
                        f"ON {self._quoted(table_name)} ({keys})"
                    )

    @staticmethod
    def _serialize(value: Any) -> Any:
        return json.dumps(value) if isinstance(value, (list, dict)) else value

    @staticmethod
    def _deserialize_record(record: dict[str, Any]) -> dict[str, Any]:
        decoded = dict(record)
        for key, value in decoded.items():
            if key == "id" or key.endswith("_id"):
                continue
            if isinstance(value, str) and (value.startswith("[") or value.startswith("{")):
                with contextlib.suppress(json.JSONDecodeError):
                    decoded[key] = json.loads(value)
        return decoded

    @contextlib.contextmanager
    def row_transaction(self) -> Iterator[None]:
        """Bind synchronous row reads and writes to one pooled connection."""
        if getattr(self._row_tx, "connection", None) is not None:
            raise RuntimeError("nested row transaction")
        with self._connection as connection:
            self._row_tx.connection = connection
            try:
                yield
                connection.commit()
            except BaseException:
                # A lost commit reply may also break rollback. Keep the first
                # failure for reconciliation and let the pool discard the link.
                with contextlib.suppress(Exception):
                    connection.rollback()
                raise
            finally:
                del self._row_tx.connection

    @contextlib.contextmanager
    def _row_write(self, acquire: Callable[[], _PooledConnection] | None = None) -> Iterator[Any]:
        """Join an outer transaction or commit a standalone write on its own connection."""
        current = getattr(self._row_tx, "connection", None)
        if current is not None:
            yield current
            return
        # Scoped fact writers must not bootstrap a schema when acquiring a connection.
        with (acquire() if acquire is not None else self._connection) as connection:
            yield connection
            connection.commit()

    def insert(self, table: str, record: dict) -> str:
        if table == "daemon_receipt_facts":
            return self._insert_immutable_fact(
                table, record, connection=lambda: self._connection
            )
        if table == "practice_recording_facts":
            return self.write_practice_recording_fact(record)
        return self._insert_row(table, record, replace=True)[0]

    def claim_row(self, table: str, record: dict) -> bool:
        """Let the primary key arbitrate concurrent first writes, including absent rows."""
        if table not in {
            "memory_distillation_runs",
            "memory_applicability",
            "selective_intervention_ledger",
            "regime_history",
            "memory_items",
            "experience_graph",
            "memory_evidence",
            "episodes",
            "failures",
            "body_cognition",
            "how_interventions",
            "sim2real_deltas",
            "skill_candidates",
            "promotion_results",
            "skill_metadata",
        } or not record.get("id"):
            raise ValueError("row claim requires a stable row ID")
        if getattr(self._row_tx, "connection", None) is None:
            raise RuntimeError("row claim requires a transaction")
        return self._insert_row(table, record, replace=False)[1]

    def _insert_row(self, table: str, record: dict, *, replace: bool) -> tuple[str, bool]:
        serialized = {key: self._serialize(value) for key, value in record.items()}
        serialized.setdefault("id", str(uuid.uuid4()))
        # Older tables default to perfect confidence. Bind NULL on sparse
        # inserts, while leaving an existing measurement alone on updates.
        if table in {"memory_items", "memory_evidence"}:
            serialized.setdefault("confidence", None)
        self._validate_table_and_columns(table, list(serialized))
        columns = list(serialized)
        updates = ", ".join(
            f"{self._quoted(col)} = VALUES({self._quoted(col)})"
            for col in columns if replace and col != "id" and col in record
        ) or "`id` = `id`"
        with self._row_write() as conn, conn.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO {self._quoted(table)} "
                f"({', '.join(self._quoted(column) for column in columns)}) "
                f"VALUES ({', '.join('%s' for _ in columns)}) ON DUPLICATE KEY UPDATE {updates}",
                list(serialized.values()),
            )
            return str(serialized["id"]), cursor.rowcount == 1

    def write_receipt_fact(self, record: dict) -> str:
        """Insert or reconcile a daemon fact in a preprovisioned database."""
        return self._insert_immutable_fact(
            "daemon_receipt_facts", record, connection=self._pool.acquire
        )

    def query(
        self,
        table: str,
        filters: dict | None = None,
        order_by: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        connection = getattr(self._row_tx, "connection", None)
        if connection is not None:
            return self._query_rows(
                lambda: contextlib.nullcontext(connection), table, filters, order_by, limit,
                lock=bool(filters and "id" in filters),
            )
        return self._query_rows(lambda: self._connection, table, filters, order_by, limit)

    def lock_import(self) -> None:
        """Serialize offline imports with each other and with domain restore."""
        connection = getattr(self._row_tx, "connection", None)
        if connection is None:
            raise RuntimeError("import requires a transaction")
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM physical_restore_guard WHERE id = 1 FOR UPDATE")
            if cursor.fetchone() != {"id": 1}:
                raise ValueError("destination is missing the physical restore guard")

    def suppress_sources(self, robot_id: str, memory_id: str) -> None:
        """Retain only digests, using the same connection as the parent row lock."""
        with self._row_write() as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT source_event_id FROM memory_evidence WHERE memory_id = BINARY %s",
                (memory_id,),
            )
            keys = {
                experience_source_key(robot_id, row["source_event_id"])
                for row in cursor.fetchall() if row["source_event_id"]
            }
            if keys:
                cursor.executemany(
                    "INSERT INTO forgotten_experience_sources (id) VALUES (%s) "
                    "ON DUPLICATE KEY UPDATE id = VALUES(id)",
                    [(key,) for key in sorted(keys)],
                )

    def forgotten_sources(self, keys: list[str]) -> set[str]:
        """Batch-check source identities in the caller's migration transaction."""
        with self._row_write() as conn, conn.cursor() as cursor:
            rows = self._memory_rows_by_id(
                cursor, keys, "SELECT id FROM forgotten_experience_sources WHERE 1", [],
            )
        return {row["id"] for row in rows}

    def unlinked_experiences(
        self, robot_id: str, outcome: str | None, limit: int,
    ) -> list[dict]:
        """Only uncurated events may extend a typed-memory miss.

        Even a retired memory owns its source events. Apply this before
        LIMIT so those events cannot crowd unrelated history out.
        """
        sql = """
            SELECT x.* FROM experience_graph x
            WHERE x.robot_id = BINARY %s
            AND NOT EXISTS (
                SELECT 1 FROM forgotten_experience_sources f
                WHERE f.id = SHA2(CONCAT(OCTET_LENGTH(x.robot_id), ':', x.robot_id, x.id), 256)
            )
            AND NOT EXISTS (
                SELECT 1 FROM memory_evidence e
                JOIN memory_items m ON m.id = e.memory_id AND BINARY m.id = BINARY e.memory_id
                WHERE e.source_event_id = x.id AND BINARY e.source_event_id = BINARY x.id
                AND BINARY m.robot_id = BINARY x.robot_id
            )"""
        params: list[Any] = [robot_id]
        if outcome:
            sql += " AND x.outcome = BINARY %s"
            params.append(outcome)
        sql += " ORDER BY x.timestamp DESC, x.id LIMIT %s"
        with self._connection as connection, connection.cursor() as cursor:
            cursor.execute(sql, [*params, max(0, limit)])
            return [self._deserialize_record(dict(row)) for row in cursor.fetchall()]

    def intervention_links(
        self, failure_type: str | None, failure_id: str | None, episode_id: str | None,
        outcome: str | None, page_size: int,
    ) -> Generator[tuple[dict, dict, dict], None, None]:
        """Read related rows together. The caller limits after checking payload provenance."""
        sql = """
            SELECT h.*, f.body_id AS incident_body, f.metadata AS incident_metadata,
                   f.timestamp AS incident_time, e.metadata AS episode_metadata
            FROM how_interventions h
            JOIN failures f ON f.id = h.failure_id AND BINARY f.id = BINARY h.failure_id
            JOIN episodes e ON e.id = h.episode_id AND BINARY e.id = BINARY h.episode_id
            WHERE BINARY f.episode_id = BINARY h.episode_id
              AND BINARY h.robot_id = BINARY e.robot_id AND BINARY f.robot_id = BINARY e.robot_id
              AND BINARY h.task_id <=> BINARY e.task_id AND BINARY f.task_id <=> BINARY e.task_id
              AND h.timestamp >= f.timestamp"""
        params: list[Any] = []
        for column, value in (
            ("f.failure_type", failure_type), ("h.failure_id", failure_id),
            ("h.episode_id", episode_id), ("h.outcome", outcome),
        ):
            if value is not None:
                sql += f" AND {column} = BINARY %s"
                params.append(value)
        page_size = max(16, min(page_size, 512))
        # Closing an iterator at the caller's limit is normal completion.
        # Each page is already fully buffered, so the connection can be reused.
        with self._connection as connection, connection.cursor() as cursor, contextlib.suppress(GeneratorExit):
            after: tuple[float, str] | None = None
            while True:
                statement = sql
                values = list(params)
                if after is not None:
                    statement += " AND (h.timestamp < %s OR (h.timestamp = %s AND BINARY h.id > %s))"
                    values.extend((after[0], after[0], after[1]))
                statement += " ORDER BY h.timestamp DESC, BINARY h.id LIMIT %s"
                cursor.execute(statement, [*values, page_size])
                page = cursor.fetchall()
                for row in page:
                    incident = {
                        "body_id": row.pop("incident_body"), "metadata": row.pop("incident_metadata"),
                        "timestamp": row.pop("incident_time"), "id": row["failure_id"],
                    }
                    episode = {"metadata": row.pop("episode_metadata"), "id": row["episode_id"]}
                    for key in ("robot_id", "task_id"):
                        incident[key] = episode[key] = row[key]
                    incident["episode_id"] = row["episode_id"]
                    raw = row.pop("metadata")
                    yield {**self._deserialize_record(row), "metadata": raw}, incident, episode
                if len(page) < page_size:
                    break
                after = (page[-1]["timestamp"], page[-1]["id"])

    def read_episodes(
        self, body_id: str | None, skill_id: str | None, outcome: str | None, limit: int
    ) -> list[dict]:
        """Filter in SQL before limiting, including sparse per-body histories."""
        predicates, values = [], []
        if outcome is not None:
            predicates.append("BINARY outcome = %s")
            values.append(outcome)
        for key, value in (("body_id", body_id), ("skill_id", skill_id)):
            if value is not None:
                predicates.append(
                    f"BINARY JSON_UNQUOTE(JSON_EXTRACT(IF(JSON_VALID(metadata), "
                    f"metadata, '{{}}'), '$.{key}')) = %s"
                )
                values.append(value)
        sql = "SELECT * FROM episodes"
        if predicates:
            sql += " WHERE " + " AND ".join(predicates)
        sql += " ORDER BY started_at DESC, id LIMIT %s"
        with self._connection as connection, connection.cursor() as cursor:
            cursor.execute(sql, [*values, limit])
            return [self._deserialize_record(dict(row)) for row in cursor.fetchall()]

    def memory_candidates(
        self, query: "MemoryQuery", *, ids: list[str] | None = None, limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Apply hard constraints before the lexical window or during ACTIVE hydration."""
        if ids == []:
            return []
        where, params = self._where("memory_items", {"status": "active", **query.filters()})
        now = time.time()
        where += " AND (expires_at IS NULL OR expires_at > %s) AND COALESCE(confidence, 0) BETWEEN %s AND 1"
        params.extend([now, query.minimum_confidence])
        if query.time_range:
            where += " AND event_time BETWEEN %s AND %s"
            params.extend(query.time_range)
        if query.memory_types:
            where += " AND BINARY memory_type IN (" + ",".join(["%s"] * len(query.memory_types)) + ")"
            params.extend(query.memory_types)
        if (scope := query.intervention_scope) is not None:
            # Preserve explicit null ownership before taking the source window.
            for key in ("tenant_id", "project_id", "site_id"):
                if getattr(query, key) is None:
                    where += f" AND {key} IS NULL"
            if scope.policy_id is None:
                where += " AND policy_id IS NULL"
            else:
                where += " AND policy_id = BINARY %s"
                params.append(scope.policy_id)
            for key in ("task_id", "skill_id"):
                where += f" AND ({key} IS NULL OR {key} = BINARY %s)"
                params.append(getattr(scope, key))
            for key in ("joint_name", "gesture_name", "failure_type"):
                if value := getattr(scope, key):
                    where += f" AND {key} = BINARY %s"
                    params.append(value)
        if query.safety_filter:
            where += """ AND (memory_type NOT IN ('failure','intervention') OR EXISTS (
                SELECT 1 FROM memory_evidence e WHERE e.memory_id = memory_items.id
                AND BINARY e.memory_id = BINARY memory_items.id))"""
        sql = "SELECT * FROM memory_items" + where
        with self._connection as connection, connection.cursor() as cursor:
            if query.safety_filter:
                # Bind the exact supporting rows in the same snapshot as the
                # items. Release it before ranking, including lexical fallback.
                cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                cursor.execute("START TRANSACTION READ ONLY")
            if ids is None:
                cursor.execute(sql + " ORDER BY event_time DESC, id LIMIT %s", [*params, limit])
                # MemoryItem.from_record decodes only JSON columns, leaving text intact.
                rows = list(cursor.fetchall())
            else:
                rows = self._memory_rows_by_id(cursor, ids, sql, params)
            if not query.safety_filter:
                return rows
            by_id = {row["id"]: row for row in rows}
            keys = list(by_id)
            for offset in range(0, len(keys), 256):
                batch = keys[offset : offset + 256]
                placeholders = ",".join(["%s"] * len(batch))
                cursor.execute(
                    f"SELECT * FROM memory_evidence WHERE memory_id IN ({placeholders}) "
                    "ORDER BY BINARY id", batch,
                )
                for link in cursor.fetchall():
                    # SeekDB's default text collation can return case aliases.
                    if link["memory_id"] in by_id:
                        by_id[link["memory_id"]].setdefault("_evidence_snapshot", []).append(link)
            return rows

    @staticmethod
    def _memory_rows_by_id(cursor: Any, ids: list[str], sql: str, params: list[Any]) -> list[dict]:
        rows = []
        for offset in range(0, len(ids), 256):
            batch = ids[offset : offset + 256]
            placeholders = ", ".join(["%s"] * len(batch))
            cursor.execute(f"{sql} AND id IN ({placeholders})", [*params, *batch])
            rows.extend(cursor.fetchall())
        return rows

    def read_memory_items(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Hydrate only index candidates, in bounded SQL batches."""
        records: dict[str, dict[str, Any]] = {}
        unique = list(dict.fromkeys(ids))
        if not unique:
            return records
        with self._connection as conn, conn.cursor() as cursor:
            rows = self._memory_rows_by_id(cursor, unique, "SELECT * FROM memory_items WHERE 1", [])
            for row in rows:
                records[row["id"]] = self._deserialize_record(row)
        return records

    def read_receipt_facts(self, filters: dict[str, str]) -> list[dict]:
        """Read with a SELECT-only DB account, bypassing schema initialization."""
        required = {"scope_id", "body_id", "action_id", "evidence_domain"}
        if not required <= filters.keys() <= required | {"content_hash"}:
            raise ValueError("exact receipt reads require scope, body, action and evidence domain")
        if "content_hash" in filters and (
            not isinstance(filters["content_hash"], str)
            or not re.fullmatch("[0-9a-f]{64}", filters["content_hash"])
        ):
            raise ValueError("receipt content_hash must be a lowercase SHA-256 digest")
        return self._query_rows(self._pool.acquire, "daemon_receipt_facts", filters, None, 2)

    def search_receipt_facts(
        self, filters: dict[str, str], *, not_before: str | None, limit: int, before: str | None = None
    ) -> list[dict]:
        """Read a bounded candidate window with no schema initialization."""
        required = {"scope_id", "body_id", "evidence_domain"}
        optional = ("capability_id", "final_state", "fault_code")
        if (
            not required <= filters.keys() <= required.union(optional)
            or any(not isinstance(v, str) or not v.strip() for v in filters.values())
            or type(limit) is not int
            or not 1 <= limit <= 100
        ):
            raise ValueError("receipt discovery requires scope, body, evidence domain, and a limit")
        where, params = self._where("daemon_receipt_facts", {
            key: value for key, value in filters.items() if key in required
        })
        sql = "SELECT * FROM daemon_receipt_facts" + where
        # Only these fixed paths may enter SQL. Compare case and trailing
        # spaces exactly, before LIMIT, then recheck the hashed fact on read.
        for key in optional:
            if key in filters:
                sql += (
                    " AND BINARY JSON_UNQUOTE(JSON_EXTRACT(IF(JSON_VALID(receipt), "
                    f"receipt, '{{}}'), '$.{key}')) = BINARY %s"
                )
                params.append(filters[key])
        for op, boundary in ((">=", not_before), ("<", before)):
            if boundary is not None:
                sql += f" AND {_FACT_TIME_KEY} {op} %s"
                params.append(fact_time_key(boundary))
        sql += f" ORDER BY {_FACT_TIME_KEY} DESC, id LIMIT %s"
        params.append(limit)
        with self._pool.acquire() as connection, connection.cursor() as cursor:
            cursor.execute(sql, params)
            return [_decode_fact("daemon_receipt_facts", row) for row in cursor.fetchall()]

    def write_practice_recording_fact(self, record: dict) -> str:
        """Insert or reconcile a sealed fact using only INSERT and SELECT privileges."""
        return self._insert_immutable_fact(
            "practice_recording_facts", record, connection=self._pool.acquire
        )

    def _insert_immutable_fact(
        self, table: str, record: dict, *, connection: Callable[[], _PooledConnection]
    ) -> str:
        from pymysql.err import IntegrityError

        validate_physical_fact(table, record)
        columns = ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
        values = self._snapshot_values(table, tuple(columns), record)
        quoted_table = self._quoted(table)
        with self._row_write(connection) as db, db.cursor() as cursor:
            try:
                cursor.execute(
                    f"INSERT INTO {quoted_table} ({', '.join(self._quoted(column) for column in columns)}) "
                    f"VALUES ({', '.join('%s' for _ in values)})",
                    values,
                )
            except IntegrityError as exc:
                if not exc.args or exc.args[0] != 1062:
                    raise
                cursor.execute(f"SELECT * FROM {quoted_table} WHERE id = BINARY %s", (record["id"],))
                row = cursor.fetchone()
                try:
                    if row is None or row.get("content_hash") != record["content_hash"]:
                        raise ValueError("missing or different digest")
                    validate_physical_fact(table, _decode_fact(table, row))
                except ValueError as conflict:
                    raise ValueError(
                        f"IDEMPOTENCY_CONFLICT: {table} has different content"
                    ) from conflict
        return str(record["id"])

    def recent_recordings(
        self, *, scope_id: str, body_id: str, limit: int,
        domains: tuple[str, ...] = ("UNKNOWN",),
    ) -> list[dict]:
        """Read one bounded page from the operator's scope, most recently sealed first."""
        if not scope_id or not body_id or not 1 <= limit <= 21:
            raise ValueError("recording discovery requires scope, body and a bounded limit")
        return self._recording_rows(
            {"scope_id": scope_id, "body_id": body_id}, domains, limit,
        )

    def find_practice_recordings(
        self, *, scope_id: str, body_id: str, practice_id: str,
        domains: tuple[str, ...] = ("UNKNOWN",),
    ) -> list[dict]:
        """Return at most two rows so a reused batch name is never resolved by recency."""
        if not scope_id or not body_id or not practice_id:
            raise ValueError("practice lookup requires scope, body and practice ID")
        filters = {
            "scope_id": scope_id, "body_id": body_id,
            "practice_id": practice_id,
        }
        return self._recording_rows(filters, domains, 2)

    def _recording_rows(
        self, filters: dict[str, str], domains: tuple[str, ...], limit: int
    ) -> list[dict]:
        if not domains or len(domains) > len(RECORDING_DOMAINS) or any(
            d not in RECORDING_DOMAINS for d in domains
        ):
            raise ValueError("invalid recording domains")
        where, params = self._where("practice_recording_facts", filters)
        selected = " OR ".join("evidence_domain = BINARY %s" for _ in domains)
        with self._pool.acquire() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT * FROM practice_recording_facts{where} AND ({selected}) "
                f"ORDER BY {_FACT_TIME_KEY} DESC, id LIMIT %s",
                [*params, *domains, limit],
            )
            return [_decode_fact("practice_recording_facts", row) for row in cursor.fetchall()]

    def read_practice_recording_fact(self, *, scope_id: str, fact_id: str) -> dict | None:
        """Look up one indexed recording in the operator's trusted scope."""
        filters = {"scope_id": scope_id, "id": fact_id}
        rows = self._query_rows(self._pool.acquire, "practice_recording_facts", filters, None, 1)
        if not rows or any(rows[0].get(key) != value for key, value in filters.items()):
            return None
        (row,) = rows
        validate_physical_fact("practice_recording_facts", row)
        return row

    @classmethod
    def snapshot_rows(
        cls, connection: Any, table: str, *, legacy_sql: bool = False
    ) -> Generator[dict[str, Any], None, None]:
        """Keep SQL text verbatim, including JSON-looking strings."""
        from pymysql.cursors import SSDictCursor

        columns = set(DOMAIN_COLUMNS[table])
        missing: set[str] = set()
        if legacy_sql:
            if table == "regime_history":
                missing = columns - _SQL_13_REGIME_COLUMNS
            else:
                missing = V4_DOMAIN_ADDITIONS.get(table, set()) | V5_DOMAIN_ADDITIONS.get(table, set())
        with connection.cursor(SSDictCursor) as cursor:
            cursor.execute(f"SELECT * FROM {cls._quoted(table)} ORDER BY BINARY id")
            if {d[0] for d in cursor.description} != columns - missing:
                raise ValueError(f"unexpected domain schema for {table}")
            if missing:
                defaults = dict.fromkeys(missing)
                for row in cursor:
                    yield defaults | row
            else:
                yield from cursor

    @classmethod
    def _snapshot_values(
        cls, table: str, columns: tuple[str, ...], row: dict[str, Any]
    ) -> tuple[Any, ...]:
        # Preserve raw domain text. Canonicalize only the two typed SQL payloads.
        field = _FACT_PAYLOAD.get(table)
        return tuple(fact_json(row[k]) if k == field else cls._serialize(row[k]) for k in columns)

    @classmethod
    def insert_snapshot_rows(
        cls, cursor: Any, table: str, columns: tuple[str, ...], rows: Iterator[dict[str, Any]]
    ) -> None:
        """Insert bounded batches. A conflict must abort the whole restore."""
        known = (
            ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
            if table in FACT_TABLES
            else DOMAIN_COLUMNS[table]
        )
        if not columns or not set(columns) <= set(known):
            raise ValueError("unexpected snapshot column")
        cursor.executemany(
            f"INSERT INTO {cls._quoted(table)} "
            f"({', '.join(cls._quoted(column) for column in columns)}) "
            f"VALUES ({', '.join('%s' for _ in columns)})",
            (cls._snapshot_values(table, columns, row) for row in rows),
        )

    @classmethod
    def _physical_fact_rows(
        cls, connection: Any
    ) -> Generator[tuple[str, dict[str, Any]], None, None]:
        from pymysql.cursors import SSDictCursor

        with connection.cursor(SSDictCursor) as cursor:
            for table in FACT_TABLES:
                columns = ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
                cursor.execute(
                    f"SELECT {', '.join(cls._quoted(column) for column in columns)} "
                    f"FROM {cls._quoted(table)} ORDER BY id"
                )
                for row in cursor:
                    yield table, _decode_fact(table, row)

    @contextlib.contextmanager
    def read_snapshot(self) -> Iterator[Any]:
        """Share a single SELECT-only snapshot across all exported tables."""
        with (
            contextlib.closing(self._create_raw_connection()) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cursor.execute("START TRANSACTION READ ONLY")
            yield connection

    def iter_physical_facts(self) -> Generator[tuple[str, dict[str, Any]], None, None]:
        with self.read_snapshot() as connection:
            yield from self._physical_fact_rows(connection)

    def snapshot_physical_facts(self) -> dict[str, list[dict[str, Any]]]:
        """Materialized view for small diagnostic comparisons."""

        rows: dict[str, list[dict[str, Any]]] = {table: [] for table in FACT_TABLES}
        for table, row in self.iter_physical_facts():
            rows[table].append(row)
        return rows

    @contextlib.contextmanager
    def _physical_restore_connection(self):
        # A session-level GET_LOCK can outlive a killed client on SeekDB.
        # Keep exclusion, verification and publication in the same transaction.
        from pymysql.err import MySQLError

        with (
            contextlib.closing(self._create_raw_connection()) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            connection.begin()
            try:
                cursor.execute("SELECT id FROM physical_restore_guard WHERE id = 1 FOR UPDATE NOWAIT")
            except MySQLError as exc:
                if exc.args and exc.args[0] in (1205, 3572):
                    raise RestoreBusyError() from exc
                raise
            if cursor.fetchone() != {"id": 1}:
                raise ValueError("destination is missing the physical restore guard")
            yield connection, cursor

    @classmethod
    def snapshot_empty(cls, cursor: Any, tables: tuple[str, ...]) -> bool:
        for table in tables:
            cursor.execute(f"SELECT 1 FROM {cls._quoted(table)} LIMIT 1")
            if cursor.fetchone() is not None:
                return False
        return True

    def restore_physical_facts(
        self,
        rows: Callable[[], Generator[tuple[str, dict[str, Any]], None, None]],
        verify_and_publish: Callable[[Generator[tuple[str, dict[str, Any]], None, None]], None],
        *,
        restore_domain: Callable[[Any, Any, bool], None] | None = None,
    ) -> None:
        """Reconcile an offline restore inside one guarded transaction."""

        with self._physical_restore_connection() as (connection, cursor):
            # A replay may verify an exact copy, never fill a partial database.
            tables = FACT_TABLES if restore_domain is None else (*FACT_TABLES, *DOMAIN_COLUMNS)
            empty = self.snapshot_empty(cursor, tables)
            if restore_domain is not None:
                restore_domain(connection, cursor, empty)
            if empty:
                # PyMySQL consumes the iterator in bounded SQL statements.
                with contextlib.closing(rows()) as source:
                    for table, batch in groupby(source, key=itemgetter(0)):
                        if table not in FACT_TABLES:
                            raise ValueError("unexpected physical fact table")
                        self.insert_snapshot_rows(
                            cursor, table, tuple(ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]),
                            (fact for _, fact in batch),
                        )
            # Close the unbuffered cursor before its connection on every failure.
            with contextlib.closing(self._physical_fact_rows(connection)) as actual:
                verify_and_publish(actual)
            connection.commit()

    def memory_evidence_summary(self) -> tuple[int, int, list[str]]:
        """Check all active IDs in one statement snapshot. Return at most 20 examples."""
        with self._connection as conn, conn.cursor() as cursor:
            cursor.execute("""
                SELECT id, missing, COUNT(*) OVER () AS checked, SUM(missing) OVER () AS gaps
                FROM (
                    SELECT m.id, CASE WHEN COUNT(e.id) = 0 THEN 1 ELSE 0 END AS missing
                    FROM memory_items m
                    LEFT JOIN memory_evidence e
                        ON e.memory_id = m.id AND BINARY e.memory_id = BINARY m.id
                    WHERE m.status = BINARY 'active'
                    GROUP BY m.id
                ) coverage
                ORDER BY missing DESC, BINARY id LIMIT 20
            """)
            rows = cursor.fetchall()
        if not rows:
            return 0, 0, []
        return int(rows[0]["checked"]), int(rows[0]["gaps"]), [
            row["id"] for row in rows if row["missing"]
        ]

    def receipt_lineage_summary(self) -> tuple[int, int]:
        """Count receipts lacking a typed link to their own action in one snapshot."""
        with self._connection as conn, conn.cursor() as cursor:
            cursor.execute("""
                SELECT COUNT(*) AS checked, COUNT(*) - COUNT(linked) AS gaps
                FROM (
                    SELECT r.id, MAX(e.id) AS linked
                    FROM execution_receipts r
                    LEFT JOIN lineage_edges e
                        ON e.from_id = r.id AND BINARY e.from_id = BINARY r.id
                        AND e.from_type = BINARY 'receipt'
                        AND e.relation = BINARY 'generated_from'
                        AND e.to_type = BINARY 'action'
                        AND BINARY e.to_id = BINARY r.action_id
                        AND LENGTH(r.action_id) > 0
                    GROUP BY r.id
                ) links
            """)
            row = cursor.fetchone()
        return int(row["checked"]), int(row["gaps"])

    def active_memory_counts(self, robot_id: str | None = None) -> dict[str, int]:
        filters = {"status": "active"}
        if robot_id is not None:
            filters["robot_id"] = robot_id
        where, params = self._where("memory_items", filters)
        with self._connection as conn, conn.cursor() as cursor:
            cursor.execute(
                f"SELECT memory_type, COUNT(*) AS n FROM memory_items{where} GROUP BY memory_type",
                params,
            )
            return {row["memory_type"]: int(row["n"]) for row in cursor.fetchall()}

    def _where(self, table: str, filters: dict | None) -> tuple[str, list[Any]]:
        self._validate_table_and_columns(table, list(filters or {}))
        conditions = []
        params = []
        for key, value in (filters or {}).items():
            column = self._quoted(key)
            if value is None:
                conditions.append(f"{column} IS NULL")
                continue
            # SeekDB databases can default to case-insensitive text comparisons.
            exact = key in {"robot_id", "body_id", "tenant_id", "project_id", "site_id", "memory_id"}
            if table in FACT_TABLES and (
                key.endswith("_id") or key in {"id", "evidence_domain", "content_hash"}
            ):
                exact = True
            if key == "id" and table in {
                "memory_items", "memory_evidence", "memory_applicability", "experience_graph",
            }:
                exact = True
            if table in {
                "episodes", "failures", "how_interventions", "body_cognition",
                "skill_candidates", "promotion_results", "sim2real_deltas",
            } and (key.endswith("_id") or key in {"id", "failure_type", "intervention_type", "outcome"}):
                exact = True
            # A usage handle and all of its component IDs are opaque. Database
            # defaults may fold case or accents across distinct attempts.
            if table == "knowledge_usage_events" and (key == "id" or key.endswith("_id")):
                exact = True
            if table == "regime_history" and key in {"id", "policy_id", "regime_id", "row_kind"}:
                exact = True
            if table == "selective_intervention_ledger" and key in {"id", "evidence_domain"}:
                exact = True
            if table == "memory_distillation_runs" and key in {
                "id", "practice_id", "session_id", "episode_id", "source_manifest_hash", "status",
            }:
                exact = True
            if table == "memory_evidence" and key in {"artifact_uri", "evidence_type", "source_event_id"}:
                exact = True
            if table == "memory_items" and key in {
                "practice_id", "session_id", "task_id", "skill_id", "policy_id", "memory_type", "joint_name",
                "failure_type", "gesture_name", "outcome", "status", "content_hash",
            }:
                exact = True
            if table == "skill_metadata" and key in {"skill_id", "name"}:
                exact = True
            if table == "lineage_edges" and key in {
                "from_type", "from_id", "relation", "to_type", "to_id"
            }:
                exact = True
            conditions.append(f"{column} = BINARY %s" if exact else f"{column} = %s")
            params.append(value)
        return (" WHERE " + " AND ".join(conditions) if conditions else ""), params

    def _query_rows(
        self,
        connection: Callable[[], contextlib.AbstractContextManager[Any]],
        table: str,
        filters: dict | None,
        order_by: str | None,
        limit: int,
        *,
        lock: bool = False,
    ) -> list[dict]:
        where, params = self._where(table, filters)
        sql = f"SELECT * FROM {self._quoted(table)}{where}"
        if order_by:
            descending = order_by.startswith("-")
            key = order_by.lstrip("-")
            self._validate_table_and_columns(table, [key])
            sql += f" ORDER BY {self._quoted(key)} {'DESC' if descending else 'ASC'}"
        sql += " LIMIT %s"
        params.append(max(0, int(limit)))
        if lock:
            sql += " FOR UPDATE"

        with connection() as conn, conn.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()
        if table in FACT_TABLES:
            return [_decode_fact(table, row) for row in rows]
        return [self._deserialize_record(dict(row)) for row in rows]

    def update(self, table: str, record_id: str, updates: dict) -> bool:
        if not updates:
            return False
        if table in FACT_TABLES:
            raise ValueError(f"{table} are immutable")
        self._validate_table_and_columns(table, list(updates))
        serialized = {key: self._serialize(value) for key, value in updates.items()}
        set_clause = ", ".join(f"{self._quoted(key)} = %s" for key in serialized)
        where, params = self._where(table, {"id": record_id})
        with self._row_write() as conn, conn.cursor() as cursor:
            cursor.execute(
                f"UPDATE {self._quoted(table)} SET {set_clause}{where}",
                [*serialized.values(), *params],
            )
            changed = cursor.rowcount > 0
        return changed

    def count(self, table: str, filters: dict | None = None) -> int:
        """Observe committed rows, even when the caller is inside a row transaction."""
        return self._count_rows(table, filters, None)

    def count_for_query(self, table: str, filters: dict) -> int:
        """Use query's own snapshot, without acquiring another pooled connection."""
        return self._count_rows(table, filters, getattr(self._row_tx, "connection", None))

    def _count_rows(self, table: str, filters: dict | None, current: Any) -> int:
        where, params = self._where(table, filters)
        sql = f"SELECT COUNT(*) AS row_count FROM {self._quoted(table)}{where}"
        connection = contextlib.nullcontext(current) if current is not None else self._connection
        with connection as conn, conn.cursor() as cursor:
            cursor.execute(sql, params)
            row = cursor.fetchone()
        if isinstance(row, dict):
            return int(row["row_count"])
        return int(row[0])

    def delete(self, table: str, record_id: str) -> bool:
        if table in FACT_TABLES:
            raise ValueError(f"{table} are immutable")
        return bool(self.delete_where(table, {"id": record_id}))

    def delete_where(self, table: str, filters: dict) -> int:
        if not filters:
            return 0
        if table in FACT_TABLES:
            raise ValueError(f"{table} are immutable")
        where, params = self._where(table, filters)
        sql = f"DELETE FROM {self._quoted(table)}{where}"
        with self._row_write() as conn, conn.cursor() as cursor:
            cursor.execute(sql, params)
            deleted = cursor.rowcount
        return int(deleted)


class SeekDBMemoryClient(InMemoryStructuredStore):
    """Deprecated alias for :class:`InMemoryStructuredStore`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        import warnings

        warnings.warn(
            "SeekDBMemoryClient is deprecated; use InMemoryStructuredStore",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# ADR-0010 compatibility aliases (pre-DF-01 names — import surface kept until
# all internal/external references migrate; do not add new uses).
# ---------------------------------------------------------------------------
SeekDBClient = StructuredStore
InMemoryKnowledgeStore = InMemoryStructuredStore
SeekDBMySQLClient = SeekDBSQLStore
SEEKDB_SCHEMAS = ROSCLAW_STRUCTURED_SCHEMAS
