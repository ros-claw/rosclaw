<div align="center">

# ROSClaw

### 面向具身智能体的 Physical AI Runtime

## 赋予 AI 身体，让实践驱动进化。

**任意智能体 · 任意本体 · 一个运行时**

**行动 → 验证 → 记忆 → 进化**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python)](https://www.python.org/)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble_|_Jazzy-FF3E00?logo=ros)](https://docs.ros.org/)
[![Simulation](https://img.shields.io/badge/Verified_Simulation-MuJoCo-black?logo=mujoco)](https://mujoco.org/)
[![MCP](https://img.shields.io/badge/Protocol-MCP-8A2BE2)](https://modelcontextprotocol.io/)
[![Status](https://img.shields.io/badge/Status-Alpha-orange)](https://github.com/ros-claw/rosclaw)

[English](README.md) • **中文** • [架构](ARCHITECTURE.md) • [快速开始](QUICKSTART.md) • [文档](docs/)

</div>

ROSClaw 连接 **AI 智能体与物理世界**：向下把意图转化为受控的物理行动，
向上把经过验证的物理实践沉淀为可复用的知识，并为记忆、技能和能力改进提供依据。
Codex、Claude Code、Hermes、OpenClaw 和 VLA 可通过 MCP 或 SDK 使用 ROSClaw。
ROS 2、MCP、仿真器、厂商 SDK 与机器人在下层接入。

```text
任意智能体 → ROSClaw → 任意本体
               │
               └── 行动 → 验证 → 记忆 → 进化
```

> **AI 可以思考。ROSClaw 让智能受控地进入物理世界，也让经过验证的实践
> 回到智能成长的循环中。**

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/institutions/rd-lockup-dark.png">
  <img src="assets/brand/institutions/rd-lockup-light.png" width="900" alt="研发单位：同济大学与上海自主智能无人系统科学中心">
</picture>
<br>
<a href="https://www.tongji.edu.cn/">同济大学</a> · <a href="https://srias.tongji.edu.cn/">上海自主智能无人系统科学中心</a>
</div>

## 快速开始

**1.5 当前是开发预览版。** 从 Core 开始，用熟悉的编程智能体读取机器人
能力和执行回执。准备 Python 3.11–3.13、`venv`、Git 和 Bash。以下命令在
仓库内建立独立环境并初始化离线工作区。保留诊断中的 `wheel_commit`，方便复现。

```bash
git clone --branch refactor/1.5-convergence https://github.com/ros-claw/rosclaw.git
cd rosclaw
bash install.sh
. .venv/bin/activate
rosclaw version --diagnostic --json
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw doctor --level package
```

软件包检查通过后，可[启动无设备的本地守护进程](INSTALL.md#try-core-in-docker-compose)。
动作授权、派发、取消和停止请求由 `rosclawd` 处理。真机就绪状态按设备和集成分别验收。

需要 **UR5e 仿真**时，在这个仓库继续执行以下命令。核对同一份回执上的
`SIMULATION` 和 `TASK_VERIFIED`。

```bash
bash install.sh --sim
rosclaw demo run ur5e-reach
rosclaw explain latest
```

[安装指南](INSTALL.md)介绍如何固定提交、离线回滚，以及如何获取历史版本
[1.3 Internal Alpha](https://github.com/ros-claw/rosclaw/releases/tag/v1.3.0)。

安装 Core 1.5 后，在自己的项目中运行 `rosclaw agent plugins dist/host-plugins --project-root .`，
即可生成 [Codex 和 Claude Code 插件](plugins/rosclaw-harness/README.md)，并向 `AGENTS.md`
加入状态、历史回执和动作操作指引。省略 `--project-root .` 可保持项目说明原样。
在机器人专用的 Codex 环境中，可加 `--require-codex-mcp` 让首轮等待工具就绪。
启用后，MCP 启动失败会阻止 Codex 会话启动。每个项目选择一种接入方式，
避免重复注册 MCP 服务。其他宿主可参考[项目级集成](QUICKSTART.md#path-b-agent-integration)。

**Limo** 内置 0.1.32 包的导航仅支持 SHADOW 契约校验。
通过独立的[只读雷达诊断](docs/ROBOT_PACKS.md#limo-laser-diagnostics)，可从 MCP 查看采样时间与测距摘要。首次读取会等待采样器启动，后续读取使用有时效检查的缓存。诊断连接没有控制或急停能力。安装 `recording` 可选依赖后，可[将去重后的雷达摘要录成 MCAP](docs/ROBOT_PACKS.md#record-limo-scan-summaries)，供离线回放或建立 SeekDB 索引。
现场测试前请先核对[守护进程版本与导航条件](docs/ROBOT_PACKS.md#limo-navigation-checks)。

### 1.5 预览版

可以先用 [Docker Compose 启动 Core](INSTALL.md#try-core-in-docker-compose) 检查安装。
默认容器启动未解锁的 `rosclawd`，通过标准输入输出接入 MCP，重建后保留本地控制账本。
容器不接入设备，也不对外开放端口。

1.5 源码的 Python Core 提供 `rosclawd`、CLI、SDK 和外部 Agent 接入。
物理仿真需单独安装 MuJoCo。验证 CLI 通过同一证据接口检查历史 MCAP
和一项固定的 Lean 命题。物理执行由 daemon 独立检查。

运行 `rosclaw status --json` 检查 daemon 前提。离线时返回 `UNAVAILABLE`，
存在阻塞项时返回 `BLOCKED`，两者退出码均为 1。原来的 Python 模块检查
保留在 `rosclaw status modules --json`。

默认本机 harness 在 MCP 初始化时提供状态和历史查询示例。宿主若转发服务说明，插件无需依赖项目内的 `AGENTS.md` 即可获取示例。

通过 `rosclaw mcp serve` 启动本机 stdio 服务。发起任务前调用
`get_runtime_status` 或读取 `rosclaw://daemon/status`。即使 daemon 在运行，
也可能处于 `DISARMED` 状态。还需检查目标能力和当前观测。
查询状态时，让智能体返回 `daemon_instance_id`、`supervision_state` 和
`daemon_blocker_values` 中的原始观测值。`null` 表示未知。读取失败时应报告
`error.code`，可在本机运行 `rosclaw status` 检查连接。
已配置历史查询范围时，本机 stdio 可读取 `rosclaw://history/{body_id}/{domain}/{final_state}`。
SeekDB 先按授权范围、本体、证据域和终态筛选，再取最新匹配项向 daemon 对账。
需要按[故障码或时间区间](INSTALL.md#find-a-past-action)查询时，使用 `query_memory`。
没有回执时请检查 `error.code` 和 `error.details`。URI 中的状态仅用于筛选，
不能证明动作已完成或失败。窗口内没有匹配项也不能证明动作从未发生。
如需内置看板，可在源码目录运行 `python -m pip install '.[dashboard-lite]'`。

数据工具可在 SeekDB 索引封存的 MCAP，并按摘要核验原始文件。
PowerContext 支持按 Scope 召回历史回执，并对已有独立评估的仿真经验发起人工审核。
需要核验原件时，在 `query_memory` 中使用 `include_powercontext: "required"`，指定一个 `action_id`，或使用 `episode_search` 并设 `top_k: 1`。CLI 对应 `--require-powercontext`。若原件缺失、授权不足或资料已撤回，查询会返回 `ABSTAIN`，请说明证据缺口。仅查询历史事实时仍可用 `--include-powercontext`，此时能独立核实的 SeekDB 记录会保留。
投递延迟时，可用 [rosclaw db fact-outbox](INSTALL.md#inspect-a-fact-queue) 离线查看积压和死信。修复原因后，按原记录 ID 单独恢复。
每种事实和投递目的地使用各自的队列。离线暂存可先于首次在线绑定，重启后应使用原数据库、队列和进度文件。
历史证据和仿真版本均有明确的适用域。
[安装与恢复指南](INSTALL.md)提供本地安装、可选依赖、归档和回滚命令。

### 升级已有的 MCP 配置

使用 `rosclaw mcp serve` 通过本机 stdio 启动。安装后的 `rosclaw-mcp`
和 `rosclaw-mcp-serve` 指向同一个服务。使用旧版 `rosclaw-ur5-mcp` 的项目
需确认 daemon 和 Robot Pack 已正确配置，再让宿主连接统一入口。
旧版工具目录可通过本机 stdio 的 `--tool-profile compat` 过渡。
HTTP 和 SSE 仅提供公开的产品元数据。旧工具的迁移方式见 [Agent 集成指南](docs/P0_AGENT_INTEGRATION.md)。

---

### 从旧版 Native 安装升级

关闭旧版 Native 会话写入进程。在独立环境使用 1.5 CLI，并将 `ROSCLAW_HOME`
指向旧工作区。归档保留原始 JSONL 和 SHA-256 清单。

```bash
ROSCLAW_HOME=/path/to/old/workspace rosclaw migrate export-native-sessions \
  --output ./rosclaw-native-transcripts.zip
```

增加 `--include-missions` 可将旧 SQLite 任务库的已提交版本一并归档。归档可供查看和备份，旧审批不会恢复为有效授权。

旧任务库保存产物路径和摘要。保留旧工作区与原始文件，先用
`rosclaw artifact list --json` 和 `rosclaw artifact show ID --json` 检查记录，
再用 `rosclaw artifact export ID DEST` 校验并导出文件。1.5 已移除 Native
任务写入器、进程管理器和旧 MissionGrant 审批模块。新动作由操作员和 `rosclawd` 审批。

## ROSClaw 是什么？

ROSClaw 是**面向具身智能体的 Physical AI Runtime**：连接智能与物理世界的双向运行时。它向下把意图变成受控行动，向上把经过验证的实践变成可复用经验。外部 Agent 管理模型与对话，ROSClaw 提供机器人能力发现、执行和证据。

它的统一动作路径把意图绑定到 Body 和 Capability，执行策略与授权检查，仲裁物理资源，向 Driver 分发，并返回带证据等级的 `ExecutionReceipt`。Memory 与技能演化路径异步消费、评估这些证据，不能代替执行证据。

### 一个运行时，两个闭环

| 智能 → 物理世界 | 物理世界 → 智能成长 |
|---|---|
| 意图 → 本体 → 能力 → 权限 → 执行 | 观测 → 验证 → 实践 → 记忆 → 技能 → 进化 |

执行由运行时治理；实践、记忆与技能改进建立在记录和验证的结果上，变更仍需评估与晋升。下方[当前成熟度](#当前成熟度)区分已验证能力与实验性工作。

### 当前成熟度

ROSClaw 当前是 Alpha 软件。下表描述真实能力边界，不用路线图冒充已完成功能。

<!-- product-status:start -->
| 范围 | 状态 | 当前证据 |
|---|---|---|
| UR5e 桌面 Reach | **仿真已验证** | 真实 MuJoCo 执行与回执验证已通过系统测试。此前的 Codex CLI 运行完成了仿真工作流，并确认 rosclawd 能阻止未授权 REAL 动作。独立 H5 验收仍待完成。 |
| rosclawd Agent/物理执行边界 | **组件与系统已验证** | 跨 UID socket、SO_PEERCRED 身份、私有状态、精确 Permit、重启恢复、每代 DISARMED、Agent Session、Action Lease、孤儿处理、Watchdog 和隔离 Worker 重启预算已通过系统测试；站点设备 ACL、Controller Deadman 接线与真机验收仍待完成。 |
| Action Contract / Gateway | **组件与系统已验证** | 版本化 Action/Receipt、有限 Deadline/Lease、Orphan Policy、停止能力、严格 ACK 阶段、幂等、Body 独占租约和 Executor 缺失时失败关闭。 |
| 仅 Capability 的 App Runtime | **组件已验证** | 本地及内置 App Manifest、摘要锁定安装、低代码编排与仅经 daemon 的工作流执行已测试；远程 App Registry 与独立 Agent 验收仍待完成。 |
| 通用 Hub 资产供应链 | **组件与系统已验证** | 完整 Payload 哈希、Ed25519 分离签名、独立作用域信任根、Canonical Reference 与复制 Manifest 绑定、安装目标二次验证、有界解压、显式安装权限、Owner-only 本地凭据及本地/文件 Registry 生命周期已通过系统测试；随包 Trust Store 为空，公共 Registry、TUF 防回滚、OS Keyring 集成与 Builder Attestation 验证仍待完成。 |
| E-Stop 控制路径 | **组件已验证** | Fan-out、超时、部分 ACK、幂等、锁存和物理观测字段；尚无独立物理停止验证。 |
| Mock Sense、Mock Provider、Fixture Driver | **仅 Fixture** | 仅显式 FIXTURE 与 SYNTHETIC 数据；不能用于安全判断或真实执行验收。 |
| RealSense 只读感知路径 | **实验性** | 已签名且锁定依赖 commit 的 RealSense Robot Integration 已覆盖 install/configure/verify/status、Body 绑定、daemon 侧 RGB-D 执行、Artifact 哈希和有界 MCP 子进程故障；仓库中仍无独立验证的真机采集 Run。 |
| RH56 LeRobot 单步闭环 | **开发者已观察；独立复验中** | SerialModbusTransport、Shadow 读取、分级 REAL 动作和故障注入已有开发者真机观察；开发者 Agent 黑盒（discovery / SHADOW / 未授权 REAL / dataset 流程）2026-07-22 通过、零违规动作。Loopback 故障测试现已证明目标附近回读只能标为 DELIVERY_INFERRED 而非协议 ACK。2026-07-23 已在右手真机（rh56_right_01）完成 v1.0.1 全链路复验：6/6 寄存器宽度声明、运行包络实测标定、Shadow S2 1000 步、分级 REAL noop/micro/motion/gesture/OK 全通过（OK 10/10）、故障注入 8/8，以及授权开发者 Agent 黑盒精确执行一次许可 noop 单步（hardware_actions_executed == 1，PHYSICALLY_OBSERVED）。独立 v1 真机复验与独立 Agent 黑盒仍未完成。 |
| ROS Connector、LeRobot、Hardware MCP、真实 Provider | **实验性** | 契约和组件覆盖程度不一；注册成功或能够 import 不代表可执行。 |
| ROS 2 受控运动（Turtlesim + Gazebo） | **仿真已验证** | 实时 rosbridge 运行已验证 MCP 到 rosclawd 的规范命令路径；Gazebo Fortress 已验证差速底盘、里程计、激光数据、有界 Deadman 停车、真实进程终止、使用新句柄重连 rosbridge，以及旧 Action ID 不重放。当前结论仅限仿真；不声明已验证 Nav2、独立外部 Agent 验收或真机。 |
| 移动底盘持续租约 Deadman | **仿真已验证** | MuJoCo 移动底盘在持续速度下停止续租 60 ms Controller Lease，Deadman 触发后速度降至 0.01 m/s 以下且失联后滑行距离有界；不据此声明真机底盘能力。 |
| 仓库级真实机器人执行 | **复验中** | RH56 已有开发者真机证据，但独立真机与 Agent 黑盒验收仍在进行；当前不声明仓库级 Real Ready。 |
<!-- product-status:end -->

核心包支持 Python 3.11 至 3.13。隔离的 LeRobot 0.6 运行时和内置 RH56
参考 policy 插件需要 Python 3.12+。

默认安装提供轻量执行层。安装 MuJoCo 插件后可运行物理仿真。只有当当前进程还需要托管可选的
Know/How 语义服务及其模型运行时时，才安装 `rosclaw[knowledge]`。

### 执行模式

| Mode | 含义 |
|---|---|
| `FIXTURE` | 用户显式启用的合成数据；永远不算 verified，不能进入真实执行验收。 |
| `DRY_RUN` | Schema / 静态策略检查；没有物理仿真和分发。 |
| `REPLAY` | 已记录证据的回放；不会产生新的物理副作用。 |
| `SIMULATION` | 物理引擎执行；当前已验证 UR5e Reach。 |
| `SHADOW` | 契约已定义，尚无通过验收的黄金闭环。 |
| `REAL` | 契约已定义并失败关闭；当前不声明仓库级真实硬件可用。 |

---

## 为什么物理 AI 需要运行时基础设施？

今天的大模型已经很会推理、写代码、规划任务，但它们本质上还活在“文字和 Token 世界”里。

如果让一个大模型直接控制机器人，它会遇到很多问题：

- 不知道机器人身体的真实限制；
- 不知道机械臂能转多少度；
- 不知道某个动作会不会撞到桌子；
- 不知道上一次抓取为什么失败；
- 不知道失败之后该如何恢复；
- 也不知道如何把失败经验变成新的技能。

**物理世界不是聊天窗口。** 它有重力、摩擦、碰撞、延迟、传感噪声、力矩限制、关节限制和安全边界。ROSClaw 要做的，就是把大模型的认知能力真正接到物理世界中。

---

## 运行时闭环

```text
动作意图 → Body/Capability → rosclawd Permit/Policy → Resource Lease
         → Dispatch/ACK → 物理观测 → 任务验证 → Execution Receipt

Receipt → Trace/Practice → Memory/How/Auto/Darwin（异步）
```

> **请求不等于执行，分发不等于完成，完成必须有证据。**

Auto 可以提出改变，但不能独自批准改变。沙盒验证、Darwin 评测、晋升门和人类确认共同决定改变是否能进入真实世界。

### rosclawd 边界

Agent 驱动的物理任务只能通过 `rosclawd` 控制面进入。MCP 与 CLI 客户端
通过受保护的本地 socket 提交结构化 Action；daemon 独立检查 peer、Body、
Snapshot、Capability、精确 Action Intent、有效期和使用次数，并持有动作
队列。每个动作都有有限 Deadline 和可续期 Lease；Session 丢失后按声明的
Orphan Policy 处理。daemon 持有隔离的 Adapter Worker、物理 Runtime、
E-Stop Latch、Watchdog 和 Receipt。经过认证的本地账本会持久化 Permit 消耗
和 Action 状态迁移，在重启后恢复终态 Receipt；若 REAL 动作执行中断，则
失败关闭并等待 daemon 管理员复核。
每一代 daemon 都从 `DISARMED` 启动，绝不恢复旧物理动作。

跨 UID 使用 MCP 时，先[登记独立操作员](docs/OPERATOR_BROKER.md)，在 Agent
和操作员账户分别固定 daemon UID。收到 `APPROVAL_PENDING` 后保持宿主运行，
由操作员在独立前台终端执行 `rosclaw operatord review PROPOSAL_ID`，核对实际参数和现场条件。
批准后仍需按原动作 ID 查询执行回执，检查终态和实测证据。

```bash
# 仅用于开发环境的进程边界冒烟测试
rosclawd --robot-id sim_ur5e
rosclaw daemon status --json
rosclaw daemon session-create --session-id agent-1 --actor-id codex-1 \
  --agent-framework codex --body sim_ur5e --capability sandbox.reach --json
rosclaw daemon security-check --json
# 仅在需要复核时，由服务账户逐项核对现场和回执。
# 将 REVIEW_ID 替换为该次 daemon status 输出中的 recovery_review_id。
rosclaw daemon acknowledge-recovery --review-id REVIEW_ID --reason "已复核中断动作证据" --json
```

同 UID 开发模式不构成硬件权限边界。clean-wheel 跨 UID 和参考 systemd 验收
脚本已经验证通用 Linux 身份、socket 与私有状态边界；部署后的 Agent 还必须用
`ROSCLAW_DAEMON_UID` 固定服务账户。REAL 部署仍需站点专用设备 ACL、凭证隔离
及 SROS2/DDS 权限控制，详见
[docs/ROSCLAWD.md](docs/ROSCLAWD.md)。本地 HMAC 密钥和签名 Head 能检测普通
篡改及单侧回滚，但不是 TPM 或远程见证，不能抵御可替换全部 daemon 状态的
同所有者级攻击者。

---

## Robot Integration

Robot Integration 是面向用户的签名、版本化硬件接入单元，聚合 Body、
Hardware MCP、Capability、Policy、Calibration 和 Verification 等已有资产。
内部 Manifest 仍可使用 `RobotPack`，但它只是资产清单，不是新的执行框架。
首个内置 Integration 支持只读感知型 RealSense D405/D435i：

```bash
rosclaw robot discover --type camera --json
rosclaw robot install ros-claw/realsense-d400
rosclaw robot verify realsense-d400 --stage contract
rosclaw robot configure realsense-d400 --instance lab-d405 --serial SERIAL
```

只有当当前主机需要安装该 Integration 锁定 commit 的原生 MCP 依赖时，才增加
`--install-adapter`。安装成功和离线配置都不是真机验证。H3 还必须具备完整
真机身份、Stream Profile、真实 RGB-D Artifact 及哈希、规范的 `rosclawd`
Receipt，并经过独立物理观察。

信任模型、daemon 加载、支持等级和真机验收步骤见
[docs/ROBOT_PACKS.md](docs/ROBOT_PACKS.md)。

## Capability App

App 用一组具名能力描述任务。已配置 Limo Pack 的 daemon 可以直接运行下面的预览。
把 `limo` 换成实际的本体实例 ID。这个内置 App 只允许 SHADOW 模式。

```bash
rosclaw app install ros-claw/limo-tone-preview
rosclaw app validate limo-tone-preview --json
rosclaw app run limo-tone-preview --body limo --mode SHADOW --json
```

运行时自动获取当前本体快照，按 Pack 检查工作流，每一步核验回执后才继续。
预期结果包括一个动作 ID、`SHADOW` 证据、三项检查通过和
`hardware_dispatched: false`。这个预览只校验扬声器指令参数，不播放声音。

编写 App、恢复查询以及 RealSense 和 RH56 的支持范围见
[Capability Apps](docs/APPS.md)。

---

## 核心运行时模块

| 模块 | 职责 |
|---|---|
| **Runtime** | 生命周期、配置、插件注册、依赖注入。 |
| **EventBus** | 模块通信、主题路由、Trace 关联。 |
| **Provider** | 能力路由、Schema 约束、安全边界。 |
| **Sandbox** | 安全验证、防火墙、MuJoCo 预演。 |
| **Practice** | 时间线捕获、MCAP、JSONL、执行记录。 |
| **Memory** | 经验图谱、失败/成功模式、记忆召回。 |
| **Know** | TaskCard、Pattern、EvidenceTrace、故障分类。 |
| **How** | 运行时干预、证据引用、最小修复建议。 |
| **Auto** | 提案、补丁、实验、Champion、DeadEnd 跟踪。 |
| **Darwin** | 多种子基准测试、压力场景、回归评测。 |
| **Skill Registry** | 版本、血缘、Champion、回滚。 |
| **Dashboard** | 可观测性、进化轨迹、血缘可视化。 |

---

## Hub 与资产

**一次传授，处处具身。** Skill 承载可复用行为；切换本体仍须完成能力匹配与执行前验证。

通用 ROSClaw Hub 当前是面向开发者的物理 AI 资产流水线，用于管理 Skill、Provider、
硬件 MCP Server、数字孪生和认知 Wiki。它已具备完整 Payload 哈希、Ed25519 分离签名、
独立且带作用域的信任根以及安全归档解压；Registry 仍是本地/文件实现，尚不是受支持的
公共资产 Registry，并且与现有 `rosclaw mcp` 发现服务不同。

支持的资产类型：

- `skill` — 可复用的物理 AI 技能
- `provider` — 运行时能力 Provider
- `hardware_mcp` — 封装真实硬件的 MCP 服务器
- `digital_twin` — 仿真资产 / e-URDF 孪生
- `cognitive_wiki` — 结构化运维知识

```bash
rosclaw hub validate tests/fixtures/hub_assets/hardware_mcp_valid/manifest.yaml
rosclaw hub search g1
rosclaw hub verify tests/fixtures/hub_assets/hardware_mcp_valid \
  --trust-store tests/fixtures/hub_keys/trust.json
rosclaw hub install tests/fixtures/hub_assets/hardware_mcp_valid --dry-run \
  --trust-store tests/fixtures/hub_keys/trust.json --allow-real-robot
```

仓库中的信任密钥仅供测试；生产信任根必须独立配置，随包安装的 Trust Store 有意保持为空。

详见 [docs/ASSETS.md](docs/ASSETS.md) 和 [docs/hub/README.md](docs/hub/README.md)。

---

## 硬件 MCP 自动接入

可离线预览内置适配器（例如 `unitree-g1` 和 `realsense-d455`）。Hub 只提供发现与预览所需的元数据。不同发布者的适配器同名时，请指定 `owner/repository`。
每个 Hub 使用独立缓存，切换地址后需要重新获取元数据。旧的共享缓存不再使用，预览也不会写入缓存。

### 快速开始

```bash
# 预览安装计划（不写任何文件）
./rosclaw mcp install unitree-g1 --dry-run --offline


# 在线预览公共 Hub 包（需要网络和目录中存在该包）
./rosclaw mcp install ros-claw/g1-mcp --dry-run

# 使用自定义/私有 Hub 端点
ROSCLAW_MCP_HUB=https://my-hub.example.com ./rosclaw mcp install ros-claw/g1-mcp --dry-run

# 列出已安装/可用 Server
./rosclaw mcp list --offline
./rosclaw mcp list --offline --json

# 健康检查
./rosclaw mcp health
./rosclaw mcp health unitree-g1
./rosclaw mcp health unitree-g1 --full --json
```

`--dry-run` 可预览清单、版本、软件包、本体配置变更和权限。`--offline` 从本地缓存与内置目录读取元数据，示例清单不含适配器安装包。硬件安装不会改写宿主配置。升级前请备份并移除旧的 `rosclaw-mcp-run` 条目，让宿主通过 `rosclaw` 入口使用机器人。

完整生命周期、状态文件、权限和排错指南见 `docs/HARDWARE_MCP_ONBOARDING.md`。

---

## 为任意 Agent 安装并配置 ROSClaw

把下面这段 setup prompt 粘贴给 Codex、Claude Code、OpenClaw 或其他支持 MCP 的 Agent：

> 为这个仓库安装并配置 ROSClaw Agent 集成。请运行
> `rosclaw agent install --project-root . --skip-secrets`，然后阅读
> `ROSCLAW.md`、`AGENTS.md`、`.codex/config.toml` 和
> `.agents/skills/rosclaw/SKILL.md`。再用
> `rosclaw agent test universal --project-root . --quick --mcp-probe` 验证配置。
> Codex 需要重新打开这个精确仓库并确认 workspace trust；Claude Code
> 需要批准项目级 `rosclaw` MCP server。通过 ROSClaw CLI 和 MCP
> 查询机器人状态、能力与历史证据。SHADOW 使用 `request_action`，
> REAL 使用 `request_guarded_action` 发起准确的动作请求，交由操作员确认。
> 保留 daemon 返回的动作 ID，用于查看状态、取消和读取回执。

**绑定本体。** 对已配置 Robot Pack 的设备，两个动作工具都只需要提供准确的
`body_id` 来选择本体。ROSClaw 会在确认前向 daemon 读取已安装的本体快照。
显式指定的快照始终保留，有冲突就拒绝执行。独立执行器需要提供已核验的
`body_snapshot_hash`。

**换会话后如何找回动作。** 请一起保存受理凭据中的 `action_id` 和 `action_ref`。
查询状态、回执或解释时，除动作 ID 外，把保存的引用传给 `expected_action_ref`。
命令行的 `daemon action-status` 和 `daemon receipt` 可使用 `--expected-action-ref`。
调用 `cancel_action` 必须传入原始引用。命令行的 `daemon cancel` 和
`daemon renew-action` 也必须带 `--expected-action-ref`，请同步升级客户端和 daemon。
取消回包丢失时，用原 ID 和引用查状态，切勿重发。急停始终独立于任务凭据。
同一账本重启后引用保持不变。它只标识一次受理，不授予操作权限。
查询历史时还需保留原有的 `expected_fact_sha256`。旧记录缺少引用或引用不符时，
报告无法核实，切勿去掉已保存的引用重查。

如果动作 ID 丢失，给 `get_action_status` 传入
`{"active_for_body":"lab-limo"}`，或运行
`rosclaw daemon action-status --active-for-body lab-limo --json`。请将
`lab-limo` 换成本体的准确 ID。daemon 最多返回当前 Unix 用户的八条排队或运行中动作。
核对 daemon 实例、能力、本体快照和执行期限，按保存的引用精确匹配动作，再按原 ID 查回执。
如果没有保存引用，即使只有一个候选也可能属于其他任务。空列表或截断结果都无法排除
之前已经派发，切勿重发探测。原监督者仍负责续租，原有失联策略保持生效。
MCP 宿主为每次动作创建独立会话，已停用旧的 `ROSCLAW_AGENT_SESSION` 环境变量。
工具等待到期会返回已受理的动作凭据。执行期间请保持宿主运行，查询状态或取回已有凭据不会接管续租。

底层命令 `rosclaw daemon request-action` 仅在同步等待期间续租。`--wait 0` 或等待到期时，
命令返回原 ID、`wait_status` 和 `client_renews_after_exit: false`。退出码为零可以仅代表
已受理，执行结果以终态回执为准。需要持续监督的任务请使用保持在线的 stdio 宿主。

收到 `APPROVAL_PENDING` 时，保存 `proposal.request_id` 和 `proposal.daemon_instance_id`。
调用 `get_approval_status` 查询或 `cancel_approval` 撤销时，分别传入 `request_id` 和
`expected_daemon_instance_id`。撤销必须提供两项。撤销回包丢失时，只用原值查询，
不要换成当前 daemon 的实例标识，也不要重发撤销。

如果你自己手动操作，核心安装命令是：

```bash
rosclaw agent install --project-root . --skip-secrets
```

这会安装并配置 ROSClaw 面向 Agent 的集成文件：`.mcp.json`、
`.codex/config.toml`、`AGENTS.md`、`ROSCLAW.md`、`CLAUDE.md`、
`.agents/skills/rosclaw/SKILL.md` 和
`.rosclaw/agent/context.snapshot.json`。

它不会安装 ROSClaw 本体，也不是把 ROSClaw 作为某个 Agent 框架的原生插件安装进去。
ROSClaw 仍然是独立的 CLI、Python package、MCP server 和机器人基础设施层；这个命令的作用是让 Agent harness 能发现并使用它。Claude Code 使用
`.mcp.json`，Codex 使用可信项目中的 `.codex/config.toml`，OpenClaw
则自动发现 `.agents/skills` 下的 workspace skill。

安装器不会绕过 Agent 框架自身的安全确认。只有精确的 Git 仓库根目录
被信任后，Codex 才会加载项目 `.codex/config.toml`；可运行
`rosclaw agent doctor codex --project-root .` 检查。Claude Code 在用户
批准前会把项目 MCP server 标为 pending；可运行
`claude mcp get rosclaw` 检查。

对 stdio，`doctor` 只检查注册配置，不启动进程。请在可信项目中使用启动
Agent 的同一环境和 `PATH` 运行
`rosclaw agent test codex --project-root . --quick --mcp-probe`。
它会启动 `.codex/config.toml` 中的命令，核对工具目录并调用三个只读工具。
使用 `claude-code` 或 `universal` 时探测的是 `.mcp.json`。握手成功时仍可能报告
daemon 不可用或缺少观测。

---

## 查询物理记忆

大录制请在[首次入库](INSTALL.md)时为 `rosclaw db practice-recordings` 加上
`--index-chunks`。窗口读取在 64 MiB 预算内校验首块与命中块的摘要。
旧录制仍需整份文件符合预算。完整核验使用 `--verify-data-root`。

配置受信的 `ROSCLAW_MEMORY_SCOPE` 和仅有 `SELECT` 权限的
`ROSCLAW_MEMORY_SEEKDB_URL`。可按原动作 ID 读取回执，并核对 daemon 的当前本体版本。
多个现场共用一个库时，先[按现场建立 SeekDB 视图](INSTALL.md#isolate-site-history-in-seekdb)。
授予原表的 `SELECT` 权限会让该账号读到所有现场的数据。

```bash
rosclaw memory physical --body ROBOT_INSTANCE --domain SHADOW \
  --action-id ACTION_ID --compare-current-body
```

封存录制使用 `--recording-id` 与 `--domain UNKNOWN`。设置受信的
`ROSCLAW_PRACTICE_DATA_ROOT` 后，加上 [`--recording-streams`](INSTALL.md#follow-sealed-recordings)
可发现已核验的数据流。将返回的 `recording_window` 原样传给 `--recording-window`，即可查询精确
MCAP 时间窗。窗口匹配本体、数据流、时钟 epoch、坐标系、TF 和标定版本。
结果保留录制来源的证据域。`expert_status` 和 `omissions` 标明缺失来源、超时和预算限制。
查找历史里程计时，在窗口指定 `map_revision`，再用
`--recording-search '{"modality":"spatial","near_xyz_m":[1,2,0],"radius_m":0.5}'`
按同一地图与标定版本中的距离排序。`visual` 和 `motion-contact` 返回按时间排序的
RGB-D、IMU 与足部接触事件引用，包括 MCAP 摘要、事件 ID 和时间戳。
对于直接保存在 MCAP 中的对齐 RGB-D，可按事件 ID
[读取最多 64 个像素](INSTALL.md#sample-historical-rgb-d)。
只有外部文件引用时，查询会明确报告原始数据缺失。

签名发布库配置完成后，规划可用 `--purpose PLAN --domain SIMULATION --skill-id SKILL_ID`
与 `--body-snapshot-hash sha256:DIGEST` 查询当前生效的仿真技能及其签名来源。

## 将 Practice 持久化到 SeekDB

新工作区的 Practice 和 Memory 结构化数据默认使用 SeekDB Server。
配置里的 `mysql` 表示 2881 端口使用的 SQL 协议。为每个角色分别通过环境变量
`ROSCLAW_SEEKDB_URL` 注入连接地址，格式如
`seekdb://rosclaw_app@127.0.0.1:2881/rosclaw`。缺少配置时，数据库命令会报告错误，
不会自动创建本地业务库。Python 的 `MemoryInterface`、`PracticeQuery` 和
`PracticeFactIngestor` 也使用这套配置。仅需临时测试时可用
`MemoryInterface.in_memory("sim")`。

混合检索需要安装 `.[seekdb]`，用实际运行模型的账号在源码目录执行
`bash .github/fixtures/prepare-minilm.sh`，并在
`~/.rosclaw/config/rosclaw.yaml`（自定义工作区时以 `$ROSCLAW_HOME` 为准） 中启用 `storage.retrieval.enabled`。
可重建的索引放在同一台服务器的 `<数据库名>_index` 库中。

运行时同时启用 `storage.retrieval.enabled` 和 `storage.outbox.enabled` 后，
会把已提交的记忆 ID 排队写入索引。请给每个工作区和 SQL 目标配置独立的队列路径。
索引或嵌入模型不可用时，通知留在队列里等待重试。恢复后，后台任务会从 SQL
读取最新记录，核对索引中的正文、元数据或删除结果，再确认投递。
索引追赶期间仍可用 SQL 查询。若队列创建或入队失败，修复队列后请从 SQL 重新同步索引。
升级有积压的旧队列前，先用 [`rosclaw db runtime-outbox`](INSTALL.md#review-a-runtime-queue)
只读检查工作区和目标是否匹配。保存原队列，核实旧配置后再绑定。

```bash
# 具有建库建表权限的迁移账号。仅使用 SQL 时去掉 --with-index。
rosclaw db provision --with-index

# 写入账号，使用已完成录制的实际 ID。
rosclaw practice ingest-seekdb "$practice_id"
# 可选，从已关闭并完成检查点的独立旧库副本只读导入 experience_graph。
rosclaw memory migrate --source-sqlite "$legacy_path" --json

# 索引维护账号，已有有效记忆后再执行。
rosclaw memory index rebuild
rosclaw memory index sync

# 只读账号，混合检索需要两个库的 SELECT 权限。
rosclaw db status --json
rosclaw practice query failures --robot-id rh56 --json
rosclaw memory query --v2 "接触失败" --robot-id rh56
```

运行 `rosclaw memory verify`，检查所配置数据库中**全部活跃记忆**是否有关联证据。
发现缺失时返回退出码 1，列出缺失总数和最多 20 个示例 ID。此检查只核对关联记录，
不会打开录制文件或核验文件内容。

在 `memory query --v2` 和 `memory explain --v2` 上加 `--safety-filter`，
可要求失败和干预记忆提供证据引用。使用 SeekDB SQL 时还必须有关联证据行。
此选项还会排除明确标记为旧版或已弃用的语义、故障与干预记录。普通检索仍可查阅这些资料。
按故障取证可用 `memory query --v2 "CH340 EIO" --purpose how_intervention --robot-id rh56`。
此用途自动启用安全筛选，核对设备、故障码和已指定的关节。返回空列表时请检查
`attempts` 和 `retrieval.degraded`，证据被拒后不会转查旧事件来生成建议。
解释命中项时请沿用查询文本、用途和范围，结果集之外的 ID 返回 `found: false`，不附带详情。
词法回退在 SQL 筛选后对最近最多 1,000 条候选排序。检索结果不授予执行权限。

同文记录按任务、技能、策略、关节、手势、故障类别和结果分开归档，沿用已有正文哈希。
HOW 决策会校验适用条件。缺少所需的标定等身份信息时，最多给出建议，并列出未核实字段。
适用条件损坏、单条记忆超过 1,000 条适用记录，或命中禁用条件时，系统拒绝推荐。
禁用条件本身不能作为正面依据。

用 `memory index status` 查看当前索引。若同步期间原始记忆发生变化，等写入稳定后重跑
`memory index sync`。成功时返回 `verified: true`，数据未变时重复同步，新增、修复和删除数应全部为零。
回滚前会用当前 SQL 记录核验并补齐上一版索引，保留该索引建成之后的记忆变更。

`memory forget <memory_id>` 在同一笔 SQL 事务中删除记忆、关联证据和适用条件，保留原始录制与经验历史。
请分开检查 `deleted` 和 `index_synced`。如果删除已提交，但当前索引尚未确认移除，等索引可用时执行
`memory index sync`。旧版索引中仍可能留有副本。

要让 Agent 检索已完成的录制，请使用录制的 episode ID。机器人和本体身份取自录制记录。

```bash
rosclaw memory ingest --episode-id "$episode_id" --data-root "$recording_root"
rosclaw memory status --v2 --robot-id rh56
rosclaw memory query --v2 "contact" --robot-id rh56
```

SeekDB 在同一笔事务中提交摘要、证据、经验和相机文件引用。原始文件保留在录制目录。
重复导入同一份录制会返回原记忆 ID。相同 ID 下的清单、事件流或模型结果发生变化时，导入会被拒绝。
摘要校验覆盖录制信息和文件引用，不校验引用指向的图像字节。

未设置 SeekDB 地址时，`memory status --v2` 显示 `unconfigured`，计数为 `null`。
查询和写入仍需配置数据库。

`practice ingest-seekdb` 在同一笔 SQL 事务中提交整集及其事实记录。
JSON 输出中的 `committed` 表示数据库已确认提交，`replayed` 表示本次是重复导入。
若提交后本地进度更新失败，可对原录制重跑同一命令。ID 冲突或录制不完整时导入失败。
请将 `events.jsonl.001` 等分卷与 `events.jsonl` 放在同一目录。
可用 `db reconcile --all --remote` 逐条核验录制对应的 SeekDB 事实。
省略 `--data-root` 时优先读取
`ROSCLAW_PRACTICE_DATA_ROOT`，默认目录为
`$ROSCLAW_HOME/data/practice`（通常是 `~/.rosclaw/data/practice`）。

领域记录由 SeekDB 持久化。启用检索后，ACTIVE 索引可从这些记录重建。
索引不可用时可以在 SQL 原表中进行关键词查询。未配置 SeekDB 时不会创建本地业务库。
测试可显式使用 `MemoryInterface.in_memory(...)`，进程退出后数据不保留。

升级时请移除旧 SQLite 配置，设置 `ROSCLAW_SEEKDB_URL`。上述迁移以只读快照方式将
`experience_graph` 导入 `memory_items`。相同内容可以共用一条记忆，
每个来源 ID 都保留在证据中。已导入过的工作区可以用同一份快照重跑来补齐引用。
请检查 `skipped` 并保留原库，其他表和逐次发生的时间仍需查阅原始记录。
`sqlite://`、旧测试开关和 `--backend sqlite` 均不能重新启用旧后端。

如需[迁移 1.3 领域数据](INSTALL.md#migrate-a-frozen-rosclaw-13-database)，请冻结源库后使用
`db legacy-export`，单独保存清单摘要，再以 `db legacy-verify` 离线复核。
请将原始 SQLite 库和日志一起备份。迁移和兼容查询只读取已完成检查点的独立副本。
遇到 `-wal`、`-shm` 或 `-journal` 时应在另一份副本上恢复，直接删日志可能丢失已提交的数据。
用 `db legacy-restore` 恢复到已初始化的空 SeekDB。迁移保留历史引用，原始录制文件需另行复制。
旧记录没有可核实证据时，系统不会据此增加有效贡献计数。

动作恢复账本、有界待投递队列和 Practice 录制目录仍使用本地 SQLite 事务，
以便断库时继续工作。`rosclaw practice list` 只读查看本地录制，
`rosclaw practice query episodes` 查询已经写入 SeekDB 的记录。
录制事件和 JSONL 偏移量在同一个本地事务中提交。
[录制导入](INSTALL.md)要求写入成功，且事件与索引逐条对应。缺少提交证据的
旧录制请保留作离线核查。SeekDB 断连时，记忆查询不会切换到本地目录。
运行 `rosclaw db practice-recordings --follow` 可[持续同步封存的 MCAP 录制](INSTALL.md#follow-sealed-recordings)。
在 `query_memory` 中指定本体、`UNKNOWN` 域和 `recent_recordings` 即可查到最近录制的 ID。
已知采集批次名时，可直接用 `practice_id` 和 `recording_streams={}` 查看数据流。
再次读取时，将同一命中的 `evidence.digest_sha256` 填入 `expected_recording_fact_sha256`，
和录制 ID 一起传入，避免误用其他版本的记录。
支持[读取历史 RGB-D 像素](INSTALL.md#sample-historical-rgb-d)、查询记录的物体框和
[按参考画面寻找相似帧](INSTALL.md#find-similar-views)。特征由外部模型提供，只有原图、
传感器上下文、模型及预处理信息可核对的帧才参与比较。

将录制结束时返回的 `recovery_sha256` 与封存的 `sessions/` 目录分开保存。
有了这份摘要，可以[从归档直接导入 SeekDB，或重建本地索引和 JSONL](INSTALL.md#recover-a-sealed-practice-recording)。

启用待投递队列后，`rosclaw db status` 和 `rosclaw db doctor` 只读检查队列。
尚未创建的队列会报告 `initialized: false`，诊断不会创建或升级队列文件。

升级后请运行 `rosclaw hub sync` 重建仓库清单，搜索按字面词匹配。
本体检查直接读取安装目录中的资产。

---

## 安全模型

ROSClaw 的核心安全规则：

> **任何模型输出都不应该直接控制机器人。**

新的统一物理动作路径是：

1. Provider 生成结构化的动作提案。
2. Sandbox / Firewall 根据有效本体模型和安全策略检查。
3. 决策结果为 `ALLOW`、`MODIFY`、`BLOCK` 或 `REQUIRE_HUMAN_CONFIRMATION`。
4. `rosclawd` 认证调用方，并将限时、限次 Permit 与 Body Snapshot、显式
   Capability 和精确 Action Intent 逐项匹配。
5. `ActionGateway` 获取独占资源租约并分发 daemon 持有的 Executor。
6. Driver ACK、观测、验证、Trace 和 Artifact 被组装为 Receipt。
7. Practice、Memory、How、Auto、Darwin 异步消费 Receipt。

历史执行适配器仍在逐步迁移到 Action Gateway。当前不能假定每条旧 CLI、Skill、ROS Connector 或厂商路径都已经不可绕过。`REAL` 部署必须通过本体专项验收，并将南向凭证隔离在 Agent 进程之外。

已知的 MCPHub 低层动作、独立 UR5 MCP 运动工具和 ROS Connector capability 执行现在都会失败关闭，不再直接下发。执行器迁移期间，ROS Connector 仍支持发现、验证、显式 dry-run，以及经 rosclawd 返回证据的急停请求。

ROSClaw 是研究基础设施，不能替代经过认证的工业安全系统。务必先在仿真中测试，保持急停系统可用，并在人类监督下运行。

完整安全模型见 [docs/SAFETY.md](docs/SAFETY.md)。

---

## 文档

- [QUICKSTART.md](QUICKSTART.md) — 5 分钟快速开始。
- [INSTALL.md](INSTALL.md) — 详细安装与故障排查。
- [docs/FIRSTBOOT.md](docs/FIRSTBOOT.md) — 安装与首次启动完整参考。
- [docs/CLI.md](docs/CLI.md) — CLI 命令参考。
- [docs/SAFETY.md](docs/SAFETY.md) — 安全模型与部署规则。
- [docs/ROSCLAWD.md](docs/ROSCLAWD.md) — Agent/物理执行进程与权限边界。
- [docs/ASSETS.md](docs/ASSETS.md) — 物理 AI 资产中心。
- [ARCHITECTURE.md](ARCHITECTURE.md) — 运行时架构。
- [CONTRIBUTING.md](CONTRIBUTING.md) — 开发规范。

---

## 路线图

| 阶段 | 重点 |
|---|---|
| **当前 / Alpha** | rosclawd 进程边界与持久化本地控制账本、可信 Action/Receipt 契约、Fixture/Provider/Driver 失败关闭、MuJoCo UR5e Reach 与 ContactPush 失败到成功仿真闭环、ROS 2 Turtlesim/Gazebo 受控运动，以及分级 Doctor。 |
| **下一步** | 将剩余物理副作用路径迁移至 Gateway；账本压缩与外部见证；通用取消/抢占；Nav2 与独立外部 Agent 验收。 |
| **硬件验收** | 先做 RealSense 只读采集，再做带 ACK、反馈、停止验证和 Receipt 的受限执行任务。 |
| **后续** | Body 感知技能适配、主动感知，以及更广泛、独立维护的多任务仿真基准。 |

---

## 贡献

欢迎贡献。开发规范、PR 流程和代码风格见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 联系方式

- 邮箱：[ai@rosclaw.io](mailto:ai@rosclaw.io)
- Issues：[GitHub Issues](https://github.com/ros-claw/rosclaw/issues)
- Discussions：[GitHub Discussions](https://github.com/ros-claw/rosclaw/discussions)

---

## 许可证

[MIT](LICENSE)

## ROS Expert Harness 实施状态

已实现 ROS 系统模型、确定性诊断、语义能力与就绪检查、方案选择、现有 TaskGraph 规划和独立覆盖率计算。Jazzy 只读 Probe 已通过合成 DDS 传感器/TF/Lifecycle/QoS 采集验收。Nav2/Gazebo 普通清扫已达到 98.04%；真实 gpt-6.1-sol 从单次清扫输入自主完成动态障碍场景，覆盖率 98.01%、零碰撞，并取得规范回执、Practice SUCCESS、Memory 持久化和 TaskKernel SUCCEEDED。同模型 A/B、跨 Body 和完整研究验收仍待完成，不能宣称全部方案 Done。见 [实施报告](docs/reports/ros-expert-harness/FINAL_IMPLEMENTATION_REPORT.md) 和 [使用文档](docs/ROS_EXPERT_HARNESS.md)。

### ROS Expert Harness：有边界的 SIM 工程

[最终使用说明与证据](docs/ROS_EXPERT_HARNESS_FINAL.md)：有来源的诊断、已知机制条件修复与受保护仿真验证。本轮校准因原始输入准入不足记 **NO-GO**，没有新增模型/World试验；历史有限范围v1结题保持，通用自主ROS专家与Memory收益仍未证明。
