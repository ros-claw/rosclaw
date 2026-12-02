# Limo 实机部署与停止核查

2026-12-01，经 `ssh agilex@agilex` 读取部署状态、启动已登记的操作员 Broker，并在车载机的隔离 ROS master 上运行合成 actionlib 夹具。

| 项目 | 实际观测 |
| --- | --- |
| 主机 | Ubuntu 18.04.6 LTS，aarch64 Tegra，ROS Melodic。系统 Python 2.7.17，daemon 专用 venv 使用 Python 3.12.13。 |
| 执行权威 | `rosclawd.service` 运行 ROSClaw 1.2.0，账户 `rosclaw-hw`，组 `agilex`。RPC socket 为 `/run/rosclaw/rosclawd.sock`，权限 `0660`，daemon 报告 `privilege_separated=true`。 |
| 已安装 Pack | `ros-claw/limo-ros1@0.1.32`，`H1_CONTRACT_VERIFIED`，摘要 `sha256:a33ea6258d68762110e0c145dbacd023dc311be0083419fdefd362ec332dc77b`，锁定 adapter `0c7cf9a92510dc8867faf404a946d8131ba956ff`。 |
| 执行状态 | `DISARMED`，`hardware_actions_executed=0`。未观测到生产 ROS master、`move_base` 或底盘节点。现有 daemon 对 `observation.robot_state` 返回 `METHOD_NOT_ALLOWED`。 |
| 操作员 Broker | `rosclaw-rescue-operatord.service` 已在设备上启动，使用已登记的操作员身份与固定 daemon UID，维持现有本机人员确认规则。已验证授权查询，返回零个待审批请求。 |
| 串口权限 | `/dev/ttyTHS1`、`/dev/ttyTHS2`、`/dev/ttyUSB0` 均为 `0666 root:dialout`，其中 USB 节点还有 by-id 别名。机器人账户能直接访问这些设备，`security-check` 返回 `boundary_ready=false`。 |
| 管理员认证 | 设备本机已打开「ROSClaw LIMO serial maintenance」窗口。经审核的脚本仅修复三个节点的访问权限，创建回滚备份，并在校验失败时恢复。最近复查时 sudo 正等待本机管理员认证。 |

## 停止证据

适配器候选 `5ee5b2d1a5e1b086e499e88d2c1222ce7e08bd04` 在发布导航 goal 前把 ID 同步到 daemon 私有的持久目录。worker 能协作取消确切 goal。worker 非正常退出或 daemon 在进程组退出后重启，可由独立 helper 取消相同 goal。证据不全时保留记录并锁存导航。 [Adapter 候选](https://github.com/ros-claw/limo-ros-mcp/commit/5ee5b2d1a5e1b086e499e88d2c1222ce7e08bd04)

- 在车载 Melodic 和 Python 2.7 上运行两个独立的 loopback ROS master。合成 action server 确认了协作取消的 `PREEMPTED` 终态。独立 helper 的测试中，原 goal 退出且另一个无关 goal 保持 `ACTIVE`。
- 停止证据区分 ROS 终态、后续新鲜里程计和物理观测。夹具提供模拟里程计，`physical_stop_observed=false`。对应的 JSON 为 `melodic-goal-fixture.json` 和 `melodic-independent-stop-fixture.json`。
- 本地夹具同时强制终止父进程和 worker，重建 executor 后只向独立 helper 提交原 goal。车载 Melodic/Python 2.7 的内存 TF 验证使用 AMCL 未来 `20.1` 秒样本，合成链路采用真实共同时间 `19.9` 秒。记录为 `melodic-timestamped-transform-fixture.json`。
- 新驱动候选要求 `move_base` 使用指定的速度输入路径，并在每次写运动指令前验证 daemon 对当前动作的监督时间。使用 ROS Melodic 编译的候选驱动在虚拟串口台架中通过了 daemon `SIGKILL`、worker `SIGKILL` 与 daemon `SIGSTOP` 三组注入，分别在 235.1、235.3、235.7 ms 观察到零速帧。规划器一直发布，恢复 daemon 后也没有观察到后续非零帧。真机最坏停止时间和距离尚待测量。 [控制器构建与台架记录](https://github.com/ros-claw/limo-ros-mcp/blob/5ee5b2d1a5e1b086e499e88d2c1222ce7e08bd04/controller/README.md)

## 安装证据与发布条件

车载 ARM 临时安装冒烟通过现有 Pack 签名校验和固定 UID 的状态查询。默认 wheel 与 Native extra 已在本机独立环境安装验证。生产 daemon 仍运行表中版本。

`0.1.33rc3` Pack 草案锁定上述 adapter 提交，manifest 摘要是 `sha256:13d2f667c6efd9ee9479c00218b37129ca1cba480675ccb0412e92a5b2684a90`。schema、组件与 12 个文件的校验通过。候选 wheel 将现有发布公钥 `rosclaw-limo-pack-v10` 扩展到这个精确版本。可信安装需要发布环境生成 `signatures/manifest.ed25519`。待签署 ZIP 的 SHA256 为 `a7c0697823f5628be132a849a499a2582e3ec56085e94deed99473e447150aa0`。

2026-12-02，后续候选 `4bbf47e8` 把同一发布公钥的授权范围扩展到 `0.1.33rc4`。该 Pack 固定 Adapter `79f1923cdd2574ff48d71f3f37177c19abd02b44`，manifest 摘要为 `sha256:cc6b5a6d281534d50df59d198693fdf4e1569aa6f5ebf04d8ce605fee3d2ccf8`，待签 ZIP 的 SHA-256 为 `fcf926ff4544c49607ad93c9ad3a47394f2201e2cc28909cb5e61e2e6e728e15`。12 个载荷文件及 loader 合约通过校验，隔离安装使用测试签名验证 Adapter HEAD、实例与 Body 和停止驱动的绑定。发布方签名仍待生成。 [rc4 Adapter](https://github.com/ros-claw/limo-ros-mcp/commit/79f1923cdd2574ff48d71f3f37177c19abd02b44)

最近成功读取的设备边界仍为 `boundary_ready=false`。本轮的只读 SSH 复查触发 Tailscale 二次认证，设备状态以最近成功的读取为准。

`0.1.33rc5` Pack 草案锁定 Adapter `252b4b0f635f0f0d87c7019dbf38151a0817f0f9`，合入相机冷启动修复与静态地图一致性检查。草案 manifest 摘要为 `sha256:36fb63c051476c310a87135f0fa25caedc264fc5b07e3b68ee2498decc8fe5f6`。12 个载荷文件及 loader 合约通过校验。同行的 core 草案将既有发布公钥精确授权到 `0.1.33rc5`，安装仍需要该发布键对草案签名。正式启动时须核对规划器和定位实际加载的地图。 [rc5 Adapter](https://github.com/ros-claw/limo-ros-mcp/pull/43)

`0.1.33rc5` Adapter 在隔离的 Melodic PTY 台架通过三组进程故障注入，最慢在 247.8 ms 观察到模拟底盘串口零速帧。真机停车时间、距离和位置证据待现场测量。此次只读复查时，Tailscale 路径要求会话认证，局域网路径拒绝 SSH 登录凭据。

正式部署依次验证管理员修复和 `boundary_ready`、受信签名与 adapter HEAD 及实例绑定、控制器所有权失效保护、生产 ROS 观测、Broker 审批与真实停止。建图、初始定位、导航和停止包络的现场记录，以及用户此前完整失败链仍待补齐。
