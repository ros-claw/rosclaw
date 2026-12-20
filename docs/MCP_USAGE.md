# ROSClaw MCP 使用指南

## 什么是 MCP？

MCP (Model Context Protocol) 是 ROSClaw 与 Claude Code 等 AI 助手的标准通信协议。通过 MCP，Claude Code 可以直接调用 ROSClaw 的物理 AI 能力。

## 查看已注册的 MCP Tools

```bash
rosclaw provider list
```

已注册的 providers 自动暴露为 MCP tools：
- `llm` — 文本生成和任务规划
- `vlm` — 视觉感知和物体定位
- `vla` — 端到端控制
- `vln` — 移动机器人路径规划
- `skill` — 机器人动作执行
- `critic` — 成功/失败判断

## 通过 Claude Code 调用

在 Claude Code 中，直接描述你的物理 AI 任务：

```
让 UR5e 机械臂执行一个安全的 reach 动作到 [0.3, 0.2, 0.4]
```

Claude Code 会自动：
1. 查询 robot inspect 获取 UR5e 能力
2. 调用 firewall check 验证安全性
3. 调用 skill provider 执行动作
4. 通过 practice 记录 episode

## 生成新的 MCP Bundle

使用 Forge 将 SDK 文档转换为 MCP Server：

```bash
rosclaw forge sdk-to-mcp \
  --name my_sensor \
  --sdk-docs docs/my_sensor_sdk.md \
  --output bundles/my_sensor
```

生成的 handler 默认返回 `GENERATED_ADAPTER_REQUIRED`，不会直接操作硬件。必须由开发者补齐经过评审的适配器与安全契约，才能进入真机执行路径。

生成内容：
- `mcp_server.py` — MCP Server stub
- `skill_manifest.json` — Skill 注册清单
- `provider_manifest.json` — Provider 路由清单
- `tests/` — 单元测试
- `README.md` — 使用文档

## 验证和安装 Bundle

```bash
rosclaw forge validate bundles/my_sensor
rosclaw forge install bundles/my_sensor --staging
```

## MCP Server 架构

```
Claude Code
    ↓ MCP Protocol
ROSClaw MCPHub
    ↓ EventBus
Providers / Skills / Sandbox / Runtime
    ↓
Physical Robot (ROS2 / MuJoCo / Mock)
```

## 硬件 MCP 自动接入 (Hardware MCP Onboarding)

ROSClaw 支持通过声明式清单自动接入硬件 MCP Server。内置 registry 包含
`unitree-g1`、`realsense-d455` 等；离线时也可使用本地缓存。

### 安装硬件 MCP Server

```bash
# 查看安装计划（不修改系统）
rosclaw mcp install unitree-g1 --dry-run --offline

# 以 JSON 输出计划
rosclaw mcp install unitree-g1 --dry-run --offline --json

```

完整流程：alias 解析 → 版本求解 → 权限生效检查 → preflight → artifact 安装 →
运行配置登记 → `body.yaml` 绑定。

1.5 已移除直接调用硬件的 `mcp call` 和通用 `rosclaw-mcp-run` 启动器。硬件安装不会修改 Agent 配置。
升级前先结束旧会话，备份项目，核对并移除 `.mcp.json` 和 `.codex/config.toml` 里的旧硬件条目及重复的 ROSClaw 注册。
项目以外的宿主配置需要另行检查。再用 `rosclaw agent install --project-root .` 配置单个 ROSClaw 入口。
真机动作必须经 `request_guarded_action` 提交给 rosclawd。

### 列出可用/已安装的服务器

```bash
rosclaw mcp list --offline
rosclaw mcp list --offline --json
```

### 健康检查

```bash
# 检查单个服务器
rosclaw mcp health unitree-g1

# 检查所有已安装服务器
rosclaw mcp health

# JSON 输出与完整检查
rosclaw mcp health unitree-g1 --json
rosclaw mcp health unitree-g1 --full   # 执行清单声明的协议握手，报告不支持的设备检查
```

清单可声明安装、协议、绑定、权限和宿主配置检查。默认跳过 `hardware` 和 `safety`，
在 `skipped` 列出，并将结果标为 `degraded`。使用 `--full` 时，通用检查器无法执行的
设备必检项会返回 `failed` 和退出码 1。可选项未通过或清单未声明检查时返回
`degraded` 和退出码 0。其他必检项失败时仍以 `failed` 为准。

Git 或本地路径安装的服务器默认只核验登记和文件，标记为 `scope=installation`。
加 `--full` 会启动适配器，执行 MCP 握手并分页发现工具，JSON 标记为
`scope=protocol`。这些结果不能证明设备已就绪或已经停稳。

### 相关文件

- `~/.rosclaw/mcp/installed.yaml`：已安装服务器
- `~/.rosclaw/mcp/permissions.yaml`：权限授权状态
- `~/.rosclaw/mcp/lock.yaml`：版本锁定
- `~/.rosclaw/mcp/runtime/<server>.yaml`：运行时配置

## 故障排除

| 问题 | 解决 |
|------|------|
| MCP tools 不显示 | 确认 providers 已注册：`rosclaw provider list` |
| 调用失败 | 检查 firewall：`rosclaw firewall check --robot <robot> --action <action>` |
| 无 episode 记录 | 确认 practice recorder 健康：`rosclaw status` |
| `rosclaw mcp install` 报 preflight 失败 | 确认清单要求的命令在 PATH 中可执行 |
| `rosclaw mcp health` protocol 失败 | 确认 transport command 可解析，或检查 runtime 配置 |
| `rosclaw mcp health` binding 失败 | 确认 `body.yaml` 已链接且包含清单要求的 binding key |
| `.mcp.json` agent 检查失败 | 确认项目中只有一个 ROSClaw stdio 入口且没有旧硬件条目 |
