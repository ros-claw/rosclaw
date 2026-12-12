---
name: rosclaw-robot
description: Observe, request, cancel, and verify robot tasks through the ROSClaw MCP harness. Use when the user asks to operate a ROSClaw-managed robot or to recover the result of an earlier action.
---

## Start with observations

For runtime readiness, use `get_runtime_status` or read `rosclaw://daemon/status`. Report the daemon instance and any blockers. REAL work requires an ARMED daemon, privilege separation, an intact writable ledger, no recovery requirement and no latched stop. These checks alone grant no permission. If the daemon is unavailable, report its error and stop.

Use `get_robot_state` and `list_body_capabilities` for the selected robot. Check frame, readiness, and the advertised action contract before preparing a target. Use the catalog's `robot_id` and `body.body_snapshot_hash` for the action. A state error or unavailable capability is a reason to diagnose the connection before submitting motion.

## Request and supervise work

- Use `request_action` for SHADOW validation. Submit REAL work through `request_guarded_action` with the exact target, constraints, and expected effect visible to the operator. When confirmation is pending, keep the original proposal ID for `get_approval_status` or `cancel_approval`.
- Follow the returned action ID with `get_action_status`. A short wait or a lost reply can leave an action active. Read the original action or approval before considering another submission.
- Keep the ROSClaw MCP transport alive while the host owns the action. The daemon controls authorization, lease deadlines, and behavior on disconnect. Use the MCP boundary for motion and stop requests.

## Verify the outcome

Pass the original action ID as `run_reference` to `get_execution_receipt` and `explain_execution` for terminal results. Report the achieved pose or observed effect from those results. For cancellation, distinguish the request, the ROS goal acknowledgement, and the stop observation. Use `emergency_stop` when an immediate stop is requested. If stop evidence is unavailable, report the uncertainty to the operator and keep the original action ID.
