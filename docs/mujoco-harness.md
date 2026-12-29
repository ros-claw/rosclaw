# MuJoCo Simulation Harness — Agent 使用指南（MH6，experimental）

> 面向 Native Agent 的原生物理实验面。原则：**理解物理世界 → 修改物理
> 世界 → 做物理实验 → 用物理证据判断结果。** 成功由 Verifier/审计决定，
> 不是 Agent 自由文本。

## 工具面（全部 ≤ S1，永不生成 REAL permit）

| 工具 | 级别 | 用途 |
|---|---|---|
| `sim_get_capabilities` | S0 | 探测本机 MuJoCo 能力面（真探测，不靠记忆猜） |
| `sim_load_model` | S1 | 加载 task-local / e-URDF zoo MJCF → `model_ref` |
| `sim_inspect_model` | S0 | 编译态检查：关节/执行器/传感器/相机/site/物理选项 + 中文摘要 |
| `sim_patch_model` | S1 | MjSpec 结构化补丁（set 白名单）→ 新 `model_ref`（母模型不变） |
| `sim_snapshot` | S1 | 完整可续仿真状态快照 → `state_ref` |
| `sim_observe` | S0 | 语义化有界观测通道（joint/body/site/sensor/contact/energy） |
| `sim_rollout` | S1 | 有界 rollout → SimulationReceipt（含指标+审计） |
| `sim_audit` | S1 | 物理诚实审计 A01-A08 + A15-A20 |
| `sim_compare` | S0 | 实验对比：指标表 + best + Pareto 候选 |
| `sim_render` | S1 | trace → GIF 证据 artifact（render 不是验证真相） |

## 标准实验链

```text
sim_load_model → sim_inspect_model          # 先理解身体，不要猜
  → sim_audit                               # baseline 物理诚实
  → sim_snapshot                            # 固定起点
  → sim_patch_model（参数分支 A/B/N）
  → sim_rollout（每个分支 → SimulationReceipt）
  → sim_compare（指标表 + best + Pareto）
  → sim_audit（候选复核）→ sim_render（证据 artifact）
```

## 硬性约束

- ref（`simmdl_/simsta_/simtrc_/simadt_/simrnd_/simexp_`）是内容寻址令牌，
  不可变；patch 必产新 ref，亲缘（parent/patches）全记录。
- 跨模型 state/trace → `CROSS_MODEL_REF`；维度/NaN/越界全部 fail closed。
- `trust_level=SIMULATED`、`usable_for_real_execution=false` 恒成立。
- patch P0 只开放 set 白名单（damping/range/friction/mass/density/rgba/
  kp/kv/ctrlrange/pos/quat/timestep/integrator）；add/remove/attach 显式拒绝。
- rollout 强制预算（steps/duration/wall_time/trace_bytes），超限
  `SIM_BUDGET_EXCEEDED`。

## 隔离运行固定 UR5e 轨迹验证

在安装 `rosclaw-sandbox-mujoco` 的 Linux 环境中，使用支持用户命名空间的
Bubblewrap 运行验证。

```sh
rosclaw sandbox validate-evidence REQUEST.json SCENARIO.json
```

在 `ValidationRequest` 中设置 `evidence_kind` 为 `PHYSICS_ROLLOUT`、
`backend_id` 为 `mujoco`、`backend_version` 为 `3.13.0`、
`property_ids` 为 `['ur5e.trajectory.collision_free_tracking']`、`details` 为 `{}`。
`subject_digest` 是场景文件原始字节的 SHA-256。`assumption_digest` 是从场景对象移除
`seed` 和 `trajectory` 后按键排序并用紧凑 JSON 编码的 SHA-256。两者均使用小写十六进制。

```json
{
  "schema_version": "rosclaw.mujoco-trajectory.v1",
  "robot_id": "ur5e",
  "world_id": "empty",
  "model_digest": "ffd0a7b336d3c2d27c35a15cc0d4aaa95196769aca190ac8d6522d3318c345a0",
  "mesh_digest": "defa0be728412857c566ba40f3853d63483b6aee7d3fd979daa2ff6279a2ac53",
  "world_digest": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
  "body_snapshot_digest": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "seed": 42,
  "trajectory": [[-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]]
}
```

示例的 `body_snapshot_digest` 表示测试用快照标识。每个路点以弧度表示六个关节位置。
可选的 `tabletop` 场景使用 `dc7406467a88cdd40eca139b2d8179ba619396ca741feabe2183170b8f955219`
作为 `world_digest`。worker 在私有命名空间中加载固定模型，执行有界 CPU rollout，
再用新会话严格回放。结果的 `details.rollout` 包含物理步数、碰撞、跟踪状态以及回放报告，
其中的轨迹文件散列在 worker 内核对。轨迹验证结果的适用域为 `SIMULATION`。

## 用 Python 预演一条轨迹

已初始化的 UR5e Runtime 可以通过可选的 MuJoCo 插件预演到达动作。

```python
result = runtime.execute({
    "robot_id": "ur5e",
    "execution_mode": "SIMULATION",
    "type": "reach",
    "parameters": {"target": [0.4, 0.0, 0.3]},
})
reached = (
    result["status"] == "ok"
    and result.get("verified_property") == "cartesian_reach"
    and result["goal"]["reached"] is True
)
```

- `target` 为模型世界坐标系中的 XYZ（米）。可选的 `orientation` 为 XYZW 单位四元数，默认工具朝下。也可单独传入 `target_pose`，依次给出 XYZ 和绕固定轴的滚转、俯仰、偏航角（弧度）。
- 可以直接传入非空的顶层 `trajectory`（关节位置序列）。同时声明到达目标时，插件用该轨迹的末态做正运动学检查。UR5e 的 `attachment_site` 位置误差须在 8 mm 内，方向误差须在 0.02 rad 内。
- 只有物体标签和关节轨迹时，`verified_property=joint_trajectory` 仅说明轨迹通过了检查。抓取物体是否成功仍需另外的观测。导航目标无法交给这个关节控制后端。
- `validation.simulation_receipt` 记录仿真事实，`validation.replay_report` 记录回放核验。回放失败或未达到目标都会阻止成功判定。完整采样保存在回放目录的 `trajectory_states.json`，返回的 `trajectory_data` 只保留有限样本和末态。
- 此接口不签发权限，显式 REAL 或 SHADOW 请求会被拒绝。FIXTURE 仅供测试，缺少轨迹时不会自动生成演示动作。真实动作须通过 daemon 的受控执行入口。
