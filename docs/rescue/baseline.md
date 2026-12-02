# ROSClaw 救援实施记录

实施分支为 `integration/rescue-harness`，从远端 `main` 的 `8edd694066490416aa5fd53d39978f0d81f68fbb` 建立。原工作树位于同机的旧检出。隔离工作树用于源码修复，另有基线复查和安装旅程工作树。

## 执行路径

| 任务 | 本轮实现 | 验收边界 |
| --- | --- | --- |
| T01 | Limo 导航 executor 管理一次性 worker，并有独立急停。候选 adapter 在发 goal 前同步 goal 文件和目录。daemon 能从持久记录启动 helper 取消确切 goal。候选控制器只接受有近期 daemon 监督的导航指令。 | 已通过子进程组强制终止、车载 Melodic 隔离 actionlib 和虚拟串口台架。台架覆盖 daemon 与 worker 崩溃，以及 daemon 暂停。真机停止时间与距离待验。 |
| T02 | stdio MCP 的 SHADOW、REAL 和待确认任务由宿主监督。短等待与工具等待取消保留原动作。查询为纯读，App、CLI 和 Native 的同步等待显式续租。宿主退出清理自己创建的 Session，拒绝迟到续租。 | HTTP 和 SSE 的 REAL 入口要求同步等待覆盖整个动作期限。实际宿主长时间延迟和所有代次切换待验。 |
| T03 | 已签名的决定、动作受理和 permit 消费使用同一 ledger 事务，提交后才排队。授权读取可跨 daemon 代次对账，重复 MCP 确认只查询原动作。审批卡展示已绑定的总期限和验证时限。 | 已覆盖写入失败、持久化后未排队、派发后丢 ACK、终态落库前中断、迟到决定和过期新申请。独立的排队、执行和总预算 schema 仍待完成。 |
| T04 | 独立 adapter 候选保留 `limo.navigation.v2`。缺省 readiness 引用在准备审批时采集。ROS1 worker 派发前检查扫描、里程计与 map 到 base_link 共同时间，并在结果中记录源时间。 | 车载 Melodic 的内存 TF 验证通过。正式安装仍需要锁定 adapter 的受信 Pack，完整时钟代次、配置变化与硬件联调仍待验。 |
| T05 | 移植通用导航、心跳活性、紧凑协议 JSON、ROS 版本和动作类型识别、LeRobot 映射与 CLI 诊断。ROSBridge RPC 对连接、发送和回包共用一个期限。已写入但回执结果未知时保留原请求 ID。 | 已验证 DNS 模拟阻塞、实际 socket 写阻塞和响应丢失。旧 Humble 镜像在读取 action 类型时退出 rosapi，修复镜像返回真实类型并继续提供服务。未带来可信类型证据的图发现仍保留未知。 |
| T08 | 已安装 wheel 经 stdio 和 Unix socket 单次派发 SHADOW。车载 ARM 通过读取服务与 Pack 状态，操作员 Broker 已启动。 | 本机串口权限修复需 OS 管理员认证，生产 Pack 候选需发布方签名。设备导航未启动，实际移动与停机测量待执行。 |
| T12 | 复查 86 个 PR 的精确 head/base、四个已包含 head 及 main 保护规则。首批吸收已测试的补丁，修复 Native 启动隔离诊断和旅程失败证据。手动运行候选远端 CI。 | [PR 处置表](pr-resolution.csv)记录吸收范围与提交。正式整合和发布需要当前候选通过所需工作流。 |
| T06、T09 | Python `HarnessClient` 与 MCP 共用 daemon 动作、审批、取消、停止和回执。通过本地 Unix socket 的 SHADOW、REAL Broker 夹具证明两者合同一致。stdio harness 有九项基础工具和两项审批工具。默认 wheel 使用核心依赖，`[sim]`、`[native]` 可选。Native wheel 升级按完整 JS 内容选择运行时，并核对实际启动入口的构建戳。 | 隐藏源码后的同一 venv 升级验证了 Native 新启动与旧会话继续。相同候选 wheel 的最小安装验证了工具发现及缺少 Native extra 时的安装指引。宿主模型加真机的组合仍待验。 |
| T10 | 移植 #740 的 Practice writer 生命周期。Receipt 索引、dashboard JSONL 和 `receipt.json` 副本使用有界后台队列。副本在终态 ledger 提交后生成，待导出字段和已存在的证据引用独立。显式急停在分发后写入认证 ledger。 | 文件写入阻塞与部分 ENOSPC 注入后，终态仍可读，急停仍到达夹具驱动。副本队列在进程内，崩溃可能丢失未导出的副本，已提交 ledger 仍可查证。关停类停止的单独 ledger 记录仍待完善。 |
| T11 | 同一机器人技能生成 Codex 和 Claude 各自的 manifest 与 MCP 配置。实际 Codex CLI 读到插件和工具，Claude CLI 通过 manifest 检查，独立安装的 Pi 1.7.0 通过 stdio 找到同样的 11 项工具。 | Claude、Codex、Pi 的模型与 Limo REAL 旅程，以及 MCP Tasks 扩展待验。 |
| T07、T13 | 继续使用现有按单个动作签名的授权。回滚脚本在独立目录中通过外部测试签名和内容校验，拒绝篡改后，切回完整的上一版本并保留失败版本。 | 范围授权、真机 A/B、停止包络、正式发布与现场回滚演练待验。 |

## 版本与安装证据

- 已对照审计的 86 个 open PR，其中 56 个 draft。#778–#781 的精确 head 均是基线祖先。分支保护返回 13 项严格所需检查。两次先期 CI 已执行，首轮跨 UID、Product Acceptance 和 ROS2 DDS 通过，第二轮 Type Check 通过。完整候选的检查按各自 SHA 读取。 [首轮 CI](https://github.com/ros-claw/rosclaw/actions/runs/46680955121) · [第二轮 CI](https://github.com/ros-claw/rosclaw/actions/runs/46684151142)
- 现有签名 Robot Pack 为 `limo-ros1@0.1.32`，manifest digest 为 `sha256:a33ea6258d68762110e0c145dbacd023dc311be0083419fdefd362ec332dc77b`，锁定 `0c7cf9a92510dc8867faf404a946d8131ba956ff`。已在临时工作区安装，签名合同校验通过。adapter Git HEAD、安装记录和签名包锁定值一致，支持等级为 `H1_CONTRACT_VERIFIED`。
- Adapter 候选 `5ee5b2d1a5e1b086e499e88d2c1222ce7e08bd04` 已发布到候选分支，并纳入待签署的 Limo Pack `0.1.33rc3` 草案。 [Adapter 分支](https://github.com/ros-claw/limo-ros-mcp/tree/rescue/limo-stop-readiness)
- 本机 Python 3.12.13、MuJoCo 3.13.0、MCP 1.30.0。Codex CLI 0.172.0 和 Claude CLI 2.1.305 已用于实际宿主包验证。Limo 车辆部署与 ROS1/Python 2 状态见 [现场记录](limo-field.md)。
- 本机历史 ROSCLAW_HOME 应用了另一条检出线的 migration 013，主线基线与救援候选的原始迁移内容一致。测试使用独立 ROSCLAW_HOME。历史数据库的升级须另行核对，保留校验失败停止行为。

## 五个基线反例

| 基线反例 | 候选证据 |
| --- | --- |
| 短等待关闭动作 | 正向 UDS 回归证明 SHADOW 返回原 ticket，经无查询的续租窗口后完成。原脚本在下一次等待时超时，因为夹具仍在运行。 |
| 丢失 Session 创建 ACK | 正向 UDS 回归覆盖随机 ID、调用方提供的 ID、同 UID 已有 Session。审计脚本的直接调用 transport 缺少新增 `session.close_owned`，旧负例仍复现于该夹具。 |
| operation 自行恢复 | 正向回归证明保留旧 observed heartbeat，直到实际 progress 才恢复。 |
| 探测超时推断 ROS1 | 正向回归收到 `RosApiDetectionError`。旧脚本把这一异常记为 `PROBE_ERROR`。 |
| 无后端导航报成功 | 正向 SkillExecutor 回归返回 `NAVIGATION_BACKEND_UNAVAILABLE`，成功统计保持零。 |

## 证据位置

本机原始日志位于 `/data/rosclaw/rosclaw-rescue-evidence`。每个候选的 UDS、adapter、矩阵、全量回归与安装结果都保留独立记录。原始审计包及其 SHA256 清单保持原样。

- [52 项验收记录](acceptance-matrix.csv)
- [86 项 PR 处置记录](pr-resolution.csv)
- [Limo 现场部署核查](limo-field.md)

## 本地验证

- 固定主线的 UDS、核心、Pack 加载与 MuJoCo 组合基线 317 项通过。
- 候选相关回归 509 项通过。adapter 离线和 stdio 测试 187 项通过，19 项真实 ROS 测试按环境筛出。daemon、MCP adapter、Runtime 和 Body 的 71 个文件通过 mypy。
- 源码候选 `cfbb2f69b076f07faf83e1b468fca823e7d8c4f0` 对应 wheel 的 SHA256 为 `9e69eecb8e36729b172240e15a410f6d2f18b8b7a7644a58fc1a3e5d58c1f616`。归档内 22 个修改过的源文件与候选工作树逐字节一致。隔离安装下列出 42 项工具，SHADOW 动作一次派发并完成。另一个 SHADOW 动作在 stdio 断开后形成 `ORPHANED` 和停止请求，观测字段保留未核验。
- 全量本地匹配 CI 筛选的回归出现 11,231 通过、114 跳过和 18 项失败。其中 16 项失败在固定主线上直接复现。另一个文件替换用例在基线重复六次出现四次失败。全量运行中的 wheel 子进程遇到包索引重试并终止，直连 PyPI 的独立干净安装重测通过。完整失败清单在 `candidate-full.log`，基线对照在 `baseline-failing-subset.log` 和 `baseline-collision-repeat-*.log`。

- 安装产物 Native Product Journey A 在 Python 3.12 下通过，覆盖隐藏源码后的 PTY 路径。被测源码为 `df9a66e48d41a6bdd353051a5051d245ec270dd7`，离线包 SHA256 为 `11fe53fffabc188c853006232233b64797f2f915f1b097ebc7826da81ea947cb`。首次构建因依赖镜像返回 502 停滞，第二次安装选到系统 Python 3.10。使用直连 PyPI 和本地受支持的 Python 3.12 重试通过。Node 的隔离提示测试另通过 3 项。原始验证仍保留失败注入和远端 CI 门槛。

## 后续整合顺序

首批小补丁的吸收范围与测试在处置表。#692 的 Humble 兼容只提取了基于明确 graph 元数据的 ROS2 探测，#690 余下 transport 行为需继续核对。关闭和合并记录等候正式整合，发布门槛包含现场停止证据、安装包签名绑定和所需 CI。
