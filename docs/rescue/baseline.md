# ROSClaw 救援实施记录

实施分支为 `integration/rescue-harness`，从远端 `main` 的 `8edd694066490416aa5fd53d39978f0d81f68fbb` 建立。原工作树位于同机的旧检出。隔离工作树用于源码修复，另有基线复查和安装旅程工作树。

## 执行路径

| 任务 | 本轮实现 | 验收边界 |
| --- | --- | --- |
| T01 | Limo 导航 executor 持有一次性 worker。急停独立分发。候选协议按动作所有权取消确切 goal，并记录 ROS 取消终态和后续里程计。 | 已通过 daemon 与子进程夹具。设备断流 watchdog、worker 强制终止后的独立停止通道及物理停止包络待验。 |
| T02 | stdio MCP 的 SHADOW 短等待返回同一动作，由宿主独立续租。ACK 丢失按原身份清理或对账。拒绝迟到的续租，保留可在重启后查询的 `ORPHANED` 回执。 | REAL、HTTP MCP 和所有入口的纯读状态迁移仍待完成。现有 REAL 续租路径仍依赖轮询。 |
| T03 | agentd 核验迟到的签名决定并对账原动作。daemon 把签名决定入账，只在原 challenge、决定和授权人匹配时返回原回执。 | 已受理决定的迟到回执与同决定重试回归通过。受理与签署的崩溃窗口、跨进程 ACK 故障全矩阵及新预算模型待验。 |
| T04 | 独立 adapter 候选保留 `limo.navigation.v2`。缺省 readiness 引用由适配器在准备审批时采集。ROS1 worker 在发 goal 前检查扫描、里程计时间和取消标记，并在结果中记录源时间。 | 需要新发行的 adapter SHA 与受信签名 Robot Pack。TF、稳定配置、完整时钟代次和硬件联调仍待验证。 |
| T05 | 移植通用导航、心跳活性、紧凑协议 JSON、ROS 版本和动作类型识别、LeRobot 映射与 CLI 诊断。 | 完整 ROS transport deadline 与 Humble 兼容镜像仍在队列。 |
| T08 | 已安装 wheel 通过 stdio MCP 到 Unix socket 的 SHADOW 单次派发。对 Limo 的 ARM 主机完成只读部署核查。 | 设备 ROS 导航与 Broker 未运行，权限预检失败。候选 Pack 待发布人签名。实际移动和停机测量待执行。 |
| T12 | 复查精确 PR head/base、四个已包含 head 及 main 保护规则。修复 Native 启动隔离探测和旅程失败证据。 | 本地候选验证和远端所需 CI 分别记录。PR 队列保存在本目录。 |
| T06、T09 | opt-in harness 目录含九项基础工具和两项审批工具。精简依赖环境下，已安装 wheel 的 MCP、基础 doctor、status 与 daemon status 通过。 | SDK 与多宿主契约对齐、默认依赖及 Native 可选资源拆分待完成。 |
| T07、T10、T11、T13 | 保留原计划。 | 范围授权、异步非关键记录、宿主插件与 A/B 实测仍待完成。 |

## 版本与安装证据

- 远端仍有 86 个 open PR，其中 56 个 draft。逐一与审计的 head/base SHA 比对一致。#778–#781 的精确 head 均是基线祖先。分支保护返回 13 项严格所需检查。当前候选尚无远端检查结果。 [仓库](https://github.com/ros-claw/rosclaw) · [基线](https://github.com/ros-claw/rosclaw/commit/8edd694066490416aa5fd53d39978f0d81f68fbb)
- 现有签名 Robot Pack 为 `limo-ros1@0.1.32`，manifest digest 为 `sha256:a33ea6258d68762110e0c145dbacd023dc311be0083419fdefd362ec332dc77b`，锁定 `0c7cf9a92510dc8867faf404a946d8131ba956ff`。已在临时工作区安装，签名合同校验通过。adapter Git HEAD、安装记录和签名包锁定值一致，支持等级为 `H1_CONTRACT_VERIFIED`。
- Adapter 本地分支 `rescue/limo-stop-readiness` 含 `3d520bd` 和 `7b10e09`。保留原包信任材料和原锁定值，避免安装产物指向未发行候选。
- 本机 Python 3.12.13、pytest 9.2.0、MuJoCo 3.13.0、MCP 1.30.0。Unix socket 可用。现场机器的部署与动作 trace 尚未取得。本机可运行 Codex CLI 0.172.0，未找到 Python 2，Claude CLI 文件执行返回权限错误。现场采集字段见 [部署记录模板](deployment-manifest.example.json)。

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

沿用审计顺序，优先验证 #752、#754、#748、#740、#745、#764、#790。#692 需要独立 Humble 兼容验证，#690 余下 transport 行为需继续核对。远端 PR 仍保持原状态。现场停止证据、安装包签名绑定和所需 CI 成功后再切换默认路径。
