"""Client binding to the configured daemon Body and registered Pack executors."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from rosclaw.kernel.contracts import ActionEnvelope, PackContractError, pack_action_blocker


@dataclass(frozen=True)
class ActionInventory:
    body: dict[str, Any]
    capabilities: dict[str, Any]
    daemon_instance_id: str = ""
    observation_state: str = ""

    @classmethod
    def select(
        cls,
        inventory: dict[str, Any],
        body_id: str | None,
        snapshot: str,
        *,
        require_configured: bool = False,
    ) -> ActionInventory | None:
        """Resolve an omitted hash only for an explicitly named Body."""
        missing = PackContractError(
            "BODY_SNAPSHOT_REQUIRED",
            "Specify the exact configured body_id or supply the verified body snapshot hash.",
        )
        if not isinstance(inventory, dict) or not isinstance(body := inventory.get("body"), dict):
            raise missing
        if body.get("configured") is not True:
            if body.get("configured") is False and snapshot.strip() and not require_configured:
                return None
            raise missing
        current = body.get("body_snapshot_hash")
        if not snapshot or require_configured:
            generation = inventory.get("daemon_instance_id")
            if (
                not body_id
                or inventory.get("inventory_owner") != "rosclawd"
                or inventory.get("schema_version") != "rosclaw.capability_inventory.v1"
                or not isinstance(generation, str)
                or not generation.strip()
                or not isinstance(current, str)
                or not re.fullmatch(r"[0-9a-f]{64}", current)
            ):
                raise missing
        if body_id and body_id != body.get("instance_id"):
            raise PackContractError(
                "ROBOT_PACK_BODY_MISMATCH", "Body does not match the configured instance"
            )
        if snapshot and current != snapshot:
            raise PackContractError("ROBOT_PACK_BODY_SNAPSHOT_MISMATCH", "Body snapshot is stale")
        if not isinstance(capabilities := inventory.get("capabilities"), dict):
            raise PackContractError("ROBOT_PACK_CONTRACT_INVALID", "Missing capability inventory")
        observation = inventory.get("observation")
        return cls(
            body,
            capabilities,
            inventory.get("daemon_instance_id", ""),
            observation.get("state", "") if isinstance(observation, dict) else "",
        )

    def require_ready(self, capability: str) -> None:
        """Read-only acquisition may be the first observation of a dedicated sensor."""
        descriptor = self.capabilities.get(capability)
        if isinstance(descriptor, dict) and descriptor.get("status") == "enabled":
            kind = descriptor.get("safety_class")
            readiness = descriptor.get("readiness")
            if isinstance(readiness, dict):
                if (
                    self.observation_state == "live"
                    and readiness.get("status") == "ready"
                    and kind in ("read_only", "actuation", "guarded_motion")
                ):
                    return
                if (
                    kind == "read_only"
                    and readiness.get("status") == "unknown"
                    and (
                        self.observation_state == "live"
                        or (
                            self.observation_state == "unavailable"
                            and readiness.get("reason") == "SENSE_NOT_CONFIGURED"
                        )
                    )
                ):
                    return
        raise PackContractError("CAPABILITY_NOT_READY", "Check current capability readiness")

    def check_executor(self, capability: str, mode: str) -> None:
        modes = self.capabilities[capability].get("registered_modes")
        if not isinstance(modes, list) or not all(isinstance(item, str) for item in modes):
            raise PackContractError("ROBOT_PACK_CONTRACT_INVALID", "Missing executor inventory")
        if mode not in modes:
            raise PackContractError(
                f"{mode}_EXECUTOR_UNAVAILABLE", f"No {mode} executor registered"
            )

    def bind(self, action: ActionEnvelope) -> ActionEnvelope:
        if not action.body_snapshot_hash:
            action = replace(action, body_snapshot_hash=self.body["body_snapshot_hash"])
        blocker = pack_action_blocker(action, self.body, self.capabilities)
        if blocker:
            raise PackContractError(*blocker)
        self.check_executor(action.capability_id, action.execution_mode.value)
        return action
