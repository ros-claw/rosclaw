# `rosclaw.body` — Physical AI Body Runtime layer

This module implements ROSClaw's three-layer body model:

| Layer | Concept | Responsibility |
|-------|---------|----------------|
| **e-URDF** | `EurdfProfile` | Physical DNA — model-level joints, sensors, actuators, capability hints, safety limits. |
| **body.yaml** | `BodyYaml` | Body Instance Ledger — per-robot installation state, overrides, notes, identity. |
| **EMBODIMENT.md** | rendered output | Agent-readable compiled manual from the Effective Body Model. |

The module is intentionally self-contained under `src/rosclaw/body/`. Other
parts of the codebase should interact with it only through the public API
or `rosclaw://` URIs.

## Catalog and inventory

The bundled models live in `e-urdf-zoo/<model>/`. The wheel includes the same
YAML files. `RobotRegistry` resolves model aliases for the Body and Sandbox
commands. The existing Python profile constants also read these files.
Use `RobotRegistry().get(name)` for per-registry state.

Declare the class in `identity.robot_class` and the required and optional
provider interfaces in `robot.eurdf.yaml`. A component marked optional starts
uninstalled. A profile describes the equipment expected on a body. Live
provider observations, calibration, the signed Robot Pack and runtime policy
determine what can run. Existing instances retain their pinned profile.
Review their lock, installation records and calibration before relinking.

## Public API

```python
from rosclaw.body import BodyResolver, EffectiveBodyCompiler, SkillCompatibilityChecker
from rosclaw.body.resolver import BodyNotLinkedError

resolver = BodyResolver()
if resolver.is_linked():
    body = resolver.get_effective_body()
    print(body.effective_body_hash)
```

Main entry points:

- `BodyResolver` — load body state, compile effective body, resolve URIs,
  discover skill manifests, render artifacts.
- `EffectiveBodyCompiler` — merge e-URDF + body.yaml + calibration + maintenance
  into an `EffectiveBody`.
- `SkillCompatibilityChecker` — classify skills as `compatible`, `degraded`,
  `blocked`, or `unknown` against the current effective body.
- `EmbodimentRenderer` — render `EMBODIMENT.md` and preserve human notes.
- `BodyDiffer` — detect changes between body states and decide whether skills
  need rechecking.

## CLI

```bash
# Link a robot model to the current workspace
rosclaw body link-eurdf unitree-g1 [--version 1.0.0]

# Inspect the compiled body
rosclaw body inspect [--json --agent --capabilities --components --skills]

# Diff against the e-URDF base or a snapshot
rosclaw body diff [--against eurdf|snapshot:PATH] [--format json]

# Update instance state with an audit trail
rosclaw body update-state --component-status head_camera=unavailable --reason "cable unplugged"

# Append a maintenance/incident note
rosclaw body note "Right arm overheated" --type incident --severity warning --affects right_arm
```

## Checking a tighter operating limit

On a Limo instance, preview a more restrictive longitudinal limit with

```bash
rosclaw body update-state --dry-run \
  --set safety_overrides.safety_limits.velocity_limits.linear_x=0.1 \
  --reason "review indoor speed limit"
```

Both preview and write validate the proposed value against the declared
model and the current instance. Use a single numeric leaf per change.
Unsupported paths, changes to guard flags, inverted ranges and increases
to the effective speed cap are rejected. Read the resulting constraints
and `effective_body_hash` in `refs/generated/safety.summary.json`.
These bounds inform compatibility checks. Changing an instance file
grants no hardware permission and cannot reconfigure a running controller.

## Cross-module rules

- Read body state through `BodyResolver`, never by opening `~/.rosclaw/body/body.yaml`
  directly.
- Use `rosclaw://body/current/effective` or `rosclaw://eurdf/{id}@{version}` URIs
  when passing body references across module boundaries.
- Body capabilities can only be **restricted** by instance state, never expanded
  beyond what the e-URDF permits.
- `SkillExecutor` enforces fail-closed compatibility checks: `unknown` status or
  resolver errors block execution.

## Validating a pinned instance

Run `rosclaw body validate --json` before selecting an existing instance.
The normalized model, lock, instance and registry must agree. A missing
snapshot, checksum mismatch or inconsistent revision blocks resolution.
The installed catalog is used for an advisory drift check. Read-only
commands leave files untouched. Use `rosclaw body render` to regenerate
derived files only after verifying the source files.

Every new calibration must identify the target `body_instance_id`. Include
the complete versioned `model_ref` URI when exporting between workspaces.
The update command fills this field from the pinned model if omitted,
validates the data and records the old and new checksums in the maintenance
log. Refresh generated documentation after a successful update.

Earlier preview hashes may differ because the effective model now records
the model and calibration checksums. Preserve a copy of the workspace and
test upgrades separately. Recover missing files from a verified backup.
An incompatible model or calibration requires a reviewed new instance.
For a Robot Pack, verify its device identity and snapshot binding again
before requesting motion. Never edit a hash or reuse an old permit to
carry approval across a change.

## Files in the workspace

```
~/.rosclaw/body/
├── body.yaml                  # instance ledger
├── calibration.yaml           # offsets/extrinsics
├── maintenance.log            # JSONL audit trail
├── EMBODIMENT.md              # rendered body manual
├── skill_compatibility.yaml   # cached compatibility report
├── refs/
│   ├── eurdf.lock             # pinned e-URDF reference
│   ├── eurdf.profile.yaml     # normalized profile
│   └── effective_body.json    # compiled effective body
├── snapshots/                 # historical body states
└── generated/                 # machine-readable summaries
```

## Tests

Run body module tests:

```bash
pytest tests/body -q
```

Run skill-manager + CLI regression tests:

```bash
pytest tests/test_skill_manager.py tests/test_cli.py tests/test_cli_coverage.py -q
```
