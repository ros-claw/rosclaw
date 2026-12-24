# Know / How v2 core integration

Status: baseline merged; 2026-08-06 usefulness hardening implemented, with
Core pull request #252 merged, and rosclaw-know 1.2.2 plus rosclaw-how 1.2.1
published.

## Ownership boundary

| Domain | Owns | Must not own |
| --- | --- | --- |
| `rosclaw-know` | external sources, immutable snapshots, source-linked wiki, knowledge units, retrieval indexes, Reference Packs, knowledge-governance feedback | robot experience, action authorization, physical success claims |
| `rosclaw-how` | current-context interpretation and cited advisory output | a retrieval index, Memory records, ROS actions, safety authority |
| Core `rosclaw` | optional transports, context projection, tool exposure, bounded orchestration, events and health | Know indexing algorithms or How recommendation algorithms |
| Memory | robot experience and receipts from prior operation | external-world knowledge corpus |
| Practice | sandbox evaluation and knowledge-use feedback | rewriting source provenance or bypassing normal execution policy |

The data flow is deliberately one-way at the cognition boundary:

```text
external source -> Know snapshot/wiki/unit -> ReferencePackV2
                                               |
Body + Software + Runtime + labelled Memory ---+-> HowAdviceBundleV2
                                                        |
                                                        +-> external agent (advisory)
                                                        +-> KnowledgeUsageFeedbackV1

physical commands -> normal ROSClaw policy/safety/daemon path only
```

No raw trajectory, video, sensor stream, secret, Memory store handle or action
authorization is accepted by the v2 context and event adapters.

## Runtime modes

- `disabled` is the rollback-safe default. Core loads neither optional package and makes no network connection.
- `service` uses the versioned HTTP APIs. Core never starts or supervises the external processes implicitly.
- `inprocess` imports `rosclaw-know` and `rosclaw-how` lazily. Only Know receives the explicitly configured Know store; How receives a Reference Pack client.

`KnowledgeServiceManager` degrades missing packages, URLs and unavailable services into explicit health state. It does not fall back to Memory as a knowledge source. The older in-core Know/How modules remain available only when v2 is disabled.

Environment controls:

- `ROSCLAW_KNOWLEDGE_MODE` for both `RuntimeConfig` and the standalone v2 CLI adapter (`disabled`, `service`, `inprocess`).
- `ROSCLAW_KNOW_URL`, `ROSCLAW_HOW_V2_URL`, API-key variables and `ROSCLAW_KNOWLEDGE_TIMEOUT` for service mode.
- `ROSCLAW_KNOW_STORE_MODE` and `ROSCLAW_KNOW_SEEKDB_PATH` for in-process Know.

How service advice/cache persistence additionally uses the
ROSCLAW_HOW_ADVICE_* and ROSCLAW_HOW_REFERENCE_PACK_* controls documented by
rosclaw-how.

## Live access checks in 1.5

Use a separate facade per security principal. In service mode the Know
endpoint must enforce current read policy even on lookup by ID. When the
knowledge engine separates business and policy data into two SeekDB instances,
both connections stay inside that service. Core only calls the configured
Know and How URLs. A direct in-process store is for a trusted local scope and
does not exercise a separate policy service. Configure the final URLs because
the clients reject redirects.

Active references retain up to 50 pack identifiers and content digests per
facade. Each listing reads the packs again. A missing, withdrawn (HTTP 401,
403, 404 or 410), stale or changed source drops out. A temporary read failure
returns an empty workspace marked stale and allows a later retry. The timeout
is checked between reads and before returning. It cannot interrupt an
in-process provider. The listing reports only current source warnings.
Advice-specific warnings stay on the advice response.

Core checks the requested mode and context hash, reopens the source pack and
checks citations against items containing the selected units. Opening an
explanation repeats the source check. An unavailable source cannot support a
recommendation. An abstention without citations can still be returned.
Neither a successful check nor a cached result authorizes physical execution.

## Agent and MCP surface

The registered tools are intentionally small:

- `rosclaw_know_research`: bounded read-only research.
- `rosclaw_know_build_reference_pack`: evidence-cited retrieval.
- `rosclaw_know_open_reference_pack`: progressive disclosure by opaque ID.
- `rosclaw_knowledge_active_references` returns the currently readable workspace.
- `rosclaw_knowledge_route_intent` classifies the request locally.
- `rosclaw_how_advice`: DISCOVER, CONSULT, DIAGNOSE or CATALYZE advice.

Every tool is S0/read-only. `rosclaw_how_advice` is additionally marked advisory. None can create an `ActionEnvelope`, call a robot driver or grant approval.

## Feedback and observability

Only allowlisted lifecycle events containing identifiers, counts, versions and statuses cross the EventBus adapter. Feedback records whether a unit was presented, opened or useful; a receipt or Practice reference is only a reference. Feedback cannot claim that a physical action succeeded and cannot carry raw Memory content.

Dashboard status includes v2 mode and component health. A How or Know failure therefore remains observable without changing estop, safety policy, daemon or driver behavior.

Feedback verdicts now create explicit, non-mutating Know governance records:
useful/irrelevant feedback records signals; stale feedback enters source
refresh review; incompatible feedback enters compatibility review; misleading
feedback enters ranking review. No verdict permits automatic deletion,
rewriting, promotion or constraint override.

How keeps advice in a durable bounded store and service-mode Reference Packs
in a separate bounded cache. Fresh, cached and stale states are explicit
contract fields. A missing or over-age cached pack causes abstention.

The reproducible fixture campaign and raw paired-model output are under
docs/reports/validation_runs/know-how-usefulness-v2/. It proves that the
mechanism changes the next engineering action (value level 3); it does not
claim real-hardware effectiveness.
