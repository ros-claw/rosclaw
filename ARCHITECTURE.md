# ROSClaw 1.5 Architecture

## Mission

**Trustworthy Physical Execution Runtime and Control Plane for Embodied Agents**

Ground Agent intent into a body, authorize and execute through a daemon-owned
control plane, verify physical outcomes, and return auditable receipts.

## Physical AI Harness

External hosts use MCP, SDK and CLI to discover robot capabilities, submit
bounded actions and inspect evidence. They own model connections, conversation
and general development tools.

- **Physical execution.** `rosclawd` owns the action lifecycle, resource leases,
  durable receipts and stop state. `operatord` applies independent operator
  decisions. Hardware adapters own device-specific I/O.
- **Physical data and cognition.** The runtime emits execution facts. Recording,
  SeekDB projections and optional PowerContext consumers provide provenance,
  retrieval and reusable experience.
- **Physical verification.** Optional Sandbox plugins produce scoped
  evidence for simulation, replay or formal verification. Runtime Guard
  applies mandatory action policy using current operating conditions.

The [ADRs](docs/adr/README.md) record historical architecture decisions. The
Native Agent and its Node packages were retired in the 1.5 migration.
See the [transcript export](README.md#upgrade-with-an-existing-native-installation)
before retiring an existing installation.

## Module Boundaries

| Module | Owns | Must NOT Do |
|--------|------|-------------|
| rosclawd | Southbound privileges, action queue, durable permit/action ledger, leases, E-Stop latch, receipts | Trust Agent approval flags, expose raw device/ROS writes |
| Runtime | Lifecycle, config, plugin registration, dependency injection | Bypass sandbox, allow unapproved code patches |
| EventBus | Module communication, topic routing, trace correlation | Hold business logic, mutate payloads |
| Provider | Capability routing, schema, safety boundary | Direct robot control, raw model inference |
| Verification Sandbox | Optional backend jobs and typed evidence | Grant runtime authority or promote skills |
| Practice | Timeline, MCAP, JSONL, PraxisEvent | Intervene in runtime, modify skills |
| Memory | Experience graph, failure/success patterns, recall | Compile knowledge, generate patches |
| Know | TaskCard, Pattern, EvidenceTrace, failure taxonomy | Direct intervention, real-time control |
| How | Runtime intervention, injection_id, evidence | Large-scale research, skill promotion |
| Auto | Proposal, Patch, Experiment, Champion, DeadEnd | Direct robot control, bypass sandbox |
| Darwin | Multi-seed benchmark, stress scenario, regression | Approve patches, override safety |
| Skill Registry | Version, lineage, champion, rollback | Execute skills, validate safety |
| Dashboard | Observability, evolution trace, lineage viz | Mutate state, bypass gates |

## Execution Loop

```text
1. Agent receives task and inspects Body/Capability.
2. Agent submits a structured ActionEnvelope through MCP/CLI/SDK.
3. rosclawd authenticates the Unix peer and matches an expiring, use-bounded
   permit to the Body Snapshot, explicit Capability, and exact Action Intent.
4. rosclawd durably records action transitions and consumes the exact permit
   before REAL dispatch.
5. Runtime Guard evaluates the policy, live state and required verification evidence.
6. ActionGateway acquires the physical resource lease.
7. A daemon-registered executor dispatches and obtains Driver ACK.
8. Observation and task verification produce a durable ExecutionReceipt.
9. Practice, Memory, Know, How, Auto, and Darwin consume receipts asynchronously.
```

The Agent process must not construct a second physical Runtime or load a
southbound driver. See [docs/ROSCLAWD.md](docs/ROSCLAWD.md).

This is the target REAL contract. The current base `rosclawd` deliberately
loads no hardware pack, REAL executor, permit issuer, or pack-specific policy
validator, so REAL fails closed until those daemon-side pieces are installed
and accepted for a specific body.

The local daemon ledger restores terminal receipts and permit consumption after
restart. An interrupted REAL action is not retried: its outcome becomes unknown,
E-Stop is requested, and daemon-UID operator review is required. The HMAC key
and signed head are local integrity controls, not TPM or remote audit witnesses.

## Self-Evolution Loop

```text
PraxisFailedEvent
  → FailureCase
  → Diagnosis
  → Hypothesis
  → Proposal
  → Patch
  → Sandbox Experiment
  → Darwin Evaluation
  → Promotion Gate
  → Champion / DeadEnd
  → Skill Registry Update
  → How / Know / Memory Evidence Update
```

## SeekDB Collections

```text
robots, providers, skills, skill_versions, tasks, runs, episodes
praxis_events, failures, memory_nodes, memory_edges
knowledge_patterns, task_cards, embodiment_cards, verifier_cards
interventions, evidence_traces
auto_proposals, auto_patches, auto_experiments, auto_results
champions, dead_ends, darwin_benchmarks, artifacts
```

## Core Events

```text
TaskSubmittedEvent
ProviderInferenceCompletedEvent
SandboxActionBlockedEvent
SandboxEpisodeFinishedEvent
RuntimeExecutionStartedEvent
RuntimeExecutionCompletedEvent
RuntimeExecutionFailedEvent
PraxisEventCreatedEvent
MemoryWriteCompletedEvent
HowInterventionIssuedEvent
HowFeedbackReceivedEvent
KnowAssetPublishedEvent
AutoProposalCreatedEvent
AutoPatchCreatedEvent
AutoExperimentStartedEvent
AutoExperimentCompletedEvent
ChampionPromotedEvent
DeadEndRegisteredEvent
DarwinBenchmarkCompletedEvent
HumanApprovalRequiredEvent
```

## Event Envelope

```json
{
  "event_id": "evt_...",
  "event_type": "rosclaw.auto.proposal.created",
  "timestamp": "2026-06-04T00:00:00Z",
  "trace_id": "trace_...",
  "run_id": "run_...",
  "task_id": "task_...",
  "robot_id": "ur5e",
  "skill_id": "pick_cube_v1.4",
  "source": "rosclaw-auto",
  "payload": {}
}
```

## ROS Expert Harness extension

ROS runtime intelligence extends `connectors/ros`, using existing discovery/manifests, ContextCompiler source protocols, TaskGraphV1 and Practice/KNOW/HOW adapters. Optional native read-only probes stay outside Python core. Readiness never grants authorization; physical execution continues through rosclawd. See [ADR-0016](docs/adr/0016-ros-expert-harness-boundaries.md). No new runtime, safety system, memory store or agent framework is introduced. Live Nav2/coverage execution is not yet integrated.
