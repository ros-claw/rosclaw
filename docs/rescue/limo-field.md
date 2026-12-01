# LIMO 实机部署核查

2026-12-01 通过 `ssh agilex@agilex` 只读检查。没有修改设备文件、启动 ROS 节点或派发动作。

| 项目 | 实际观测 |
| --- | --- |
| 主机 | Ubuntu 18.04.6 LTS，aarch64 Tegra，ROS Melodic。系统 Python 2.7.17；daemon 专用 venv 为 Python 3.12.13。 |
| 执行权威 | `rosclawd.service` 运行 ROSClaw 1.2.0，账户 `rosclaw-hw`，组 `agilex`。只读 RPC 通过 `/run/rosclaw/rosclawd.sock`，权限 `0660`，返回 `privilege_separated=true`。 |
| 已安装 Pack | daemon 报告受信的 `ros-claw/limo-ros1@0.1.32`，`H1_CONTRACT_VERIFIED`，摘要 `sha256:a33ea6258d68762110e0c145dbacd023dc311be0083419fdefd362ec332dc77b`，导航与另外三项有 REAL/SHADOW executor。用户目录里的 0.1.25 实例与该服务分开。0.1.32 对应源码锁定 adapter `0c7cf9a92510dc8867faf404a946d8131ba956ff`，服务账户的安装记录由其目录权限保护。 |
| 执行状态 | `DISARMED`，本次服务启动以来 `hardware_actions_executed=0`，无急停锁存或待人工恢复项。两次采样均未发现本机 ROS master、`move_base` 或底盘节点在运行。 |
| 现场复查 | 操作员在场。22:47 再次探测时只有 daemon socket 在监听。旧 daemon 对 `observation.robot_state` 返回 `METHOD_NOT_ALLOWED`。 |
| 权限预检 | daemon UID 固定和 ledger 隔离通过。设备节点 `/dev/ttyUSB0` 为 `0666 root:dialout`，`agilex` 账户可读写该节点及其 by-id 别名，`security-check` 返回 `boundary_ready=false`。这一结果来自权限元数据。 |
| 已存在的驱动候选 | `/home/agilex/rosclaw/jev/runtime-ws/hardware.launch` 启用 `command_watchdog_enabled=true`。源码使用单调时钟检查速度指令与底盘模式是否断流，锁存后经驱动请求零速。发现的可执行文件摘要为 `sha256:675ffae4d1c77133941e0f547b0b62fad7fafed49eacc763d673b4b84853b463`，未发现运行中的实例。 |
| 尚需复测 | 活跃导航的底盘指令来源、固件与运动模式、当前地图和可用操作员入口、物理停机开关、停止时间与距离。未取得用户此前失败的完整 action/goal trace。 |

## 取消路径的证据

适配器候选 `212692c9e4d458abbd46aae93f356fb79972d770` 使用设备上的 Melodic actionlib API 取消确切 goal。worker 记录 goal ID、目标终态，以及终态之后两条不同时间戳的低速里程计样本。它用独立于 ROS 时钟的有界等待检查信号、执行结果和本机 daemon 的父进程身份。候选脚本通过该设备 Python 2.7 的内存编译。本地协议测试覆盖过期里程计、重复样本、冻结的 ROS 时钟和 daemon 消失。导航成功还要通过派发后的 map TF 与停止里程计验证，检测出的源时间随回执保存。

daemon 仅在受信 Pack 声明 `limo.move_base.cancel.v1` 时接受运行中 scoped cancel。它先记录请求，终态回执再说明结果。如果目标取消或里程计核验失败，daemon 请求急停，终态保留失败和已有证据。里程计字段是软件观测，`physical_stop_observed` 保持为 false。

现有驱动候选的速度 watchdog 能覆盖 `/cmd_vel` 断流。如果 worker 已被强制终止，而 `move_base` 仍持续向底盘发速度，它不能凭现有输入识别 daemon 所有权已失效。独立停止路径和该失效场景仍需验证。

## 安装与验收门槛

保留生产签名和绑定。待 adapter 固定提交进入可安装源后，由发布主体更新 Pack 版本、adapter revision、签名与安装索引。新安装需核对 adapter 的实际 HEAD 与干净工作树，以及实例、Body 和已签名 manifest 的摘要。当前两个候选工作树仅完成软件验证，设备保持原部署。

本地待签名草案使用 `0.1.33rc1`，锁定上述 adapter SHA，manifest 摘要为 `sha256:4dac36c935a09d72978eef5eafc2b4ccc43698af7066f9705d8be6e1f6fc00c7`。按现有检查器核验时，schema、组件和文件校验通过，缺失的生产签名使草案无法被可信加载。

## 验证记录

- Core 相关回归 768 项通过；最后一次类型收窄调整后，42 项 Pack loader 测试再次通过，23 项源码通过 CI 的 mypy 配置检查。
- Adapter 197 项通过，19 项需现场 ROS 的用例跳过。Native TUI 27 项通过。
- Core wheel 对应源码 `7b1a6969034562a57e8fb5a05b46faebda0a8efe`，SHA256 为 `82b58dbe847c2a39630176b395b04c28fc1ff6f12f1072f3e6a9cf20c58176b9`。在车载 ARM 上从临时目录导入候选 wheel，核验随包 0.1.32 的签名，使用固定 UID 查询现有 daemon 成功。daemon 仍为 `DISARMED`，执行动作计数为零。
- 安装版 MCP 的护栏入口和审批工具可通过 stdio 发现，SHADOW 用例只派发一次并返回原动作。独立精简环境验证了基础 `doctor`、`status`、`daemon status` 和 `mcp serve --tool-profile harness`；当前发布元数据仍安装完整依赖。
