# Example Workflow: Desktop Pick-and-Place

This page walks through a complete ROSClaw closed-loop example: teaching a robot to pick a red cube from a table and place it in a bin.

---

## The Task

```text
Agent: "Pick the red cube from the table and place it in the bin."
```

## Closed Loop

```text
Agent intent
  ↓
Provider selects the pick-and-place skill for the current body.
  ↓
Sandbox validates the trajectory against the e-URDF and safety limits.
  ↓
Runtime dispatches the validated trajectory.
  ↓
Practice records the episode: video, state, events, outcome.
  ↓
Memory indexes the experience for similar future tasks.
  ↓
How intervenes if the grasp fails and requests a retry pattern.
  ↓
Know compiles a TaskCard: "red cube, glossy surface, parallel jaw grip."
  ↓
Auto proposes a grip-force patch.
  ↓
Darwin evaluates the patch across 100 simulated seeds.
  ↓
Promotion gate moves the patch to champion if it improves success rate.
```

## Commands

The closed loop above is the intended product path. The commands below are
the current verified simulation check. `rosclaw sandbox run --task pick_red_cube`
has no registered executor and exits with `EXECUTOR_UNAVAILABLE`.

```bash
# 1. First boot in an offline workspace
rosclaw firstboot --yes --profile offline --no-telemetry

# 2. Link the robot body
rosclaw body init --robot sim_ur5e

# 3. Run the verified MuJoCo reach demo
rosclaw demo run ur5e-reach
rosclaw explain latest
```

Expect `SIMULATION`, `COMPLETED`, and `TASK_VERIFIED` on the same receipt.

## What happens under the hood

1. **Body Context**: ROSClaw loads the effective body model for `sim_ur5e`, including joint limits, gripper geometry, and camera calibration.
2. **Capability Routing**: The Provider picks a `pick_red_cube` skill candidate and checks compatibility.
3. **Sandbox Validation**: The trajectory is pre-played in MuJoCo against the e-URDF. If a collision is predicted, the action is blocked or modified.
4. **Execution**: The validated trajectory is dispatched to the simulation.
5. **Receipt**: `rosclaw explain latest` reads the simulation receipt. A practice session is recorded separately with `rosclaw practice start`.
6. **Memory**: The failure or success pattern is indexed for recall.
7. **How Intervention**: If the grasp slips, How returns an injection with a suggested force or approach adjustment.
8. **Knowledge Compilation**: Know turns the episode into a TaskCard with constraints and evidence.
9. **Auto Evolution**: Auto generates a patch and proposes it for evaluation.
10. **Darwin Evaluation**: The patch is stress-tested across many seeds.
11. **Promotion Gate**: Only patches that improve the success rate become the new champion skill.

## See Also

- [QUICKSTART.md](../QUICKSTART.md) — Get started with ROSClaw.
- [docs/SAFETY.md](SAFETY.md) — Safety model and deployment rules.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — Runtime architecture.
