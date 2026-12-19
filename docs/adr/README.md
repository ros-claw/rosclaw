# ROSClaw 架构决策记录（ADR）

本目录记录 ROSClaw 的架构级决策。流程、命名规范与成熟度等级见 [ADR-0000](0000-adr-process-naming-maturity.md)。

1.5 的 Native 退役范围与审批边界见 [ADR-0024](0024-native-retirement.md)。下表保留旧版本作出决策时的状态。

| ADR | 标题 | 状态 |
|---|---|---|
| [0000](0000-adr-process-naming-maturity.md) | ADR 流程、命名规范与功能成熟度等级 | Accepted |
| [0001](0001-native-agent-process-boundary.md) | Native Agent 独立进程边界（rosclaw-agentd） | Accepted |
| [0002](0002-mission-vs-physical-session.md) | MissionSession 与物理 AgentSession 分离 | Accepted |
| [0003](0003-cognitive-worker-fabric.md) | 认知 Worker Fabric 与 daemon 硬件 adapter 分离 | Accepted |
| [0004](0004-team-fabric-planes-legacy-swarm.md) | Team Fabric 平面分离与 legacy swarm 冻结 | Accepted |
| [0005](0005-embodied-context-compiler.md) | Embodied Context Compiler | Accepted |
| [0006](0006-authorization-invariant-operator-broker.md) | 授权不变量与 Operator Broker / MissionGrant | Accepted |
| [0007](0007-dual-layer-operator-consent.md) | 双层 Operator Consent 集成路径（agentd grants ↔ daemon proposals） | Accepted |
| [0008](0008-pi-dependency-boundary.md) | Pi 依赖边界（pi-tui/pi-ai 可 import，Pi Agent 生态禁止） | Accepted |
| [0009](0009-data-plane.md) | Data Plane：Structured/Retrieval Store 分层与 SeekDB 定位 | Accepted |
| [0010](0010-canonical-vocabulary.md) | Canonical Vocabulary（数据平面命名冻结） | Accepted |
| [0011](0011-agent-runtime-fabric.md) | Agent Runtime Fabric——术语、状态与边界冻结（无为而治） | Accepted |
| [0012](0012-native-harness-backend.md) | ROSClaw owns Native Runtime; Pi is default Harness Backend（Native 直干，Worker 退出默认链） | Accepted |
| [0013](0013-harness-backend-default-and-certification.md) | Harness Backend 默认与认证路线——用户无 engine 面（调整方案"ADR-0012A"，amends 0012） | Accepted |
| [0014](0014-simulation-harness.md) | Simulation Harness 架构冻结——MuJoCo 不是 Harness Backend | Accepted |
| [0015](0015-single-simulation-stack.md) | 单一仿真栈——SimulationRuntime 为唯一仿真内核（agentd/sim_render 降级 deprecated 适配层） | Accepted |
| [0016](0016-ros-expert-harness-boundaries.md) | ROS Expert Harness boundaries | Proposed |
| [0017](0017-independent-sim-source-binding.md) | Independent SIM source binding | Proposed |

依据文档：《ROSClaw Native Agent、Worker Fabric 与多机器人 Team Fabric 实施总纲 v1.0》（2026-08-01）。

- [0018: Fresh SIM navigation readiness](0018-fresh-sim-navigation-readiness.md)

- [0019: Profile-free SIM source observation](0019-profile-free-sim-source-observer.md)

- [0020: Passive SIM source continuity](0020-passive-sim-source-continuity.md) — terminal read-only groundwork, not execution admission.

- [0021: Bounded passive ECM stream supervision](0021-bounded-live-source-stream.md)

- [0022: Current SIM health and passive daemon generation](0022-current-sim-health-and-daemon-generation.md)

- [0023: Action-scoped observation contracts](0023-action-scoped-observation-contracts.md) — proposed; whole-task acceptance remains separate.
- [0024 退出 Native 任务编排](0024-native-retirement.md)
