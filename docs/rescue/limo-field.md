# LIMO 实机部署核查

2026-12-01 通过 `ssh agilex@agilex` 只读检查。没有修改设备文件、启动 ROS 节点或派发动作。

| 项目 | 实际观测 |
| --- | --- |
| 主机 | Ubuntu 18.04.6 LTS，aarch64 Tegra，ROS Melodic。系统 Python 2.7.17；daemon 专用 venv 为 Python 3.12.13。 |
| 执行权威 | `rosclawd.service` 运行 ROSClaw 1.2.0，账户 `rosclaw-hw`，组 `agilex`。只读 RPC 通过 `/run/rosclaw/rosclawd.sock`，权限 `0660`，返回 `privilege_separated=true`。 |
| 已安装 Pack | daemon 报告受信的 `ros-claw/limo-ros1@0.1.32`，`H1_CONTRACT_VERIFIED`，摘要 `sha256:a33ea6258d68762110e0c145dbacd023dc311be0083419fdefd362ec332dc77b`，导航与另外三项有 REAL/SHADOW executor。用户目录里的 0.1.25 实例与该服务分开。0.1.32 对应源码锁定 adapter `0c7cf9a92510dc8867faf404a946d8131ba956ff`，服务账户的安装记录由其目录权限保护。 |
| 执行状态 | `DISARMED`，本次服务启动以来 `hardware_actions_executed=0`，无急停锁存或待人工恢复项。两次采样均未发现本机 ROS master、`move_base` 或底盘节点在运行。 |
| 已存在的驱动候选 | `/home/agilex/rosclaw/jev/runtime-ws/hardware.launch` 启用 `command_watchdog_enabled=true`。源码使用单调时钟检查速度指令与底盘模式是否断流，锁存后经驱动请求零速。发现的可执行文件摘要为 `sha256:675ffae4d1c77133941e0f547b0b62fad7fafed49eacc763d673b4b84853b463`，未发现运行中的实例。 |
| 尚需复测 | 活跃导航的底盘指令来源、固件与运动模式、当前地图和可用操作员入口、物理停机开关、停止时间与距离。未取得用户此前失败的完整 action/goal trace。 |

## 取消路径的证据

在适配器候选 `4da12b2ecc68d6d5dae5ec42eb6edea4c0d00e03` 中，用设备所装 Melodic actionlib 的 API 约束单一目标取消。worker 记录确切 goal ID、目标终态，以及终态之后两条不同时间戳的低速里程计样本。它用独立于 ROS 时钟的有界等待检查信号、执行结果和本机 daemon 的父进程身份。候选 worker 脚本通过该设备 Python 2.7 的内存编译。本地协议测试覆盖过期里程计、重复样本、冻结的 ROS 时钟和 daemon 消失。

daemon 仅在受信 Pack 声明 `limo.move_base.cancel.v1` 时接受运行中 scoped cancel。它先记录请求，终态回执再说明结果。如果目标取消或里程计核验失败，daemon 请求急停，终态保留失败和已有证据。里程计字段是软件观测，`physical_stop_observed` 保持为 false。

现有驱动候选的速度 watchdog 能覆盖 `/cmd_vel` 断流。如果 worker 已被强制终止，而 `move_base` 仍持续向底盘发速度，它不能凭现有输入识别 daemon 所有权已失效。独立停止路径和该失效场景仍需验证。

## 安装与验收门槛

保留生产签名和绑定。待 adapter 固定提交进入可安装源后，由发布主体更新 Pack 版本、adapter revision、签名与安装索引。新安装需核对 adapter 的实际 HEAD 与干净工作树，以及实例、Body 和已签名 manifest 的摘要。当前两个候选工作树仅完成软件验证，设备保持原部署。
