# ROSClaw MCP 使用指南

## 接入项目

Codex、Claude Code 和其他宿主负责规划和对话。本地 MCP 进程通过 rosclawd 使用已经配置的机器人。
在可信的项目根目录安装并检查宿主配置。

```bash
rosclaw agent install --project-root .
rosclaw agent doctor codex --project-root .
rosclaw agent test universal --project-root . --quick --mcp-probe
```

自定义宿主可以通过标准输入输出启动 `rosclaw mcp serve --transport stdio --tool-profile harness`。
HTTP 与 SSE 仅开放产品元数据。可选的 `observe` 配置仅提供四个只读工具。

### SDK 升级与旧宿主

ROSClaw 服务端使用 Python MCP SDK 2.3 及以上的 2.x 版本。新宿主可以直接发起
`server/discover`，已有客户端仍可通过 `initialize` 连接。两个入口共用同一套工具、权限和审计。
宿主读到的 JSON 字段仍为 `inputSchema`、`structuredContent` 和 `isError`。在 Python SDK 2.x
对象上使用 `input_schema`、`structured_content` 和 `is_error`。

依赖 `mcp<2` 的旧客户端、独立适配器或其他服务可以保留自己的 Python 环境，启动命令指向
ROSClaw 环境里的 `rosclaw`。升级后先运行上面的 `--mcp-probe`，核对工具目录、只读调用和结果字段。
默认 harness 的 REAL 请求始终需要独立审批。断开连接时，服务会关闭所持会话。断连前已经提交的动作
须凭原标识核对回执和停止证据。尚未提交的审批随会话失效，迟到的同意无法启动动作。

## 从发现到核验

请宿主先确认所连接的本体、坐标系和能力。可以先试这句话。

> 查看当前机器人的状态和能力。告诉我设备标识、数据来源和可用的执行模式，暂时不要发送动作。

| 步骤 | 默认 stdio 工具 | 需要检查的结果 |
| --- | --- | --- |
| 发现 | `get_runtime_status`、`get_robot_state`、`list_body_capabilities`、`describe_capability` | 当前本体、观测时间、能力参数和约束 |
| 检索 | `query_memory` | 作用域、证据域和来源。历史记录不能授予权限 |
| 请求 | `request_action`、`request_guarded_action` | 前者仅用于 SHADOW，真机通过后者提交给守护进程和审批流程 |
| 审批 | `get_approval_status`、`cancel_approval` | 请求标识、是否已经受理、原动作标识 |
| 监督 | `get_action_status`、`cancel_action`、`emergency_stop` | 状态、取消结果与停止观测分开核对 |
| 核验 | `get_execution_receipt`、`explain_execution` | 终态、实际效果、证据等级和失败原因 |

工具等待结束后保留原始动作标识并保持宿主在线。确认回包丢失时，按原请求查询审批与动作状态，
避免再次派发。急停后仍需独立确认设备已经停止。安装适配器不会自动把其底层工具加入宿主目录。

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

内置 Python 示例会核对预装的 wheel、版本和入口模块，安装器不会执行清单里的 Shell 命令。
通过明确指定的源码安装适配器时，依赖安装使用独立虚拟环境。安装前请核对来源和构建脚本。
离线安装请提供已准备好的本地源码和环境，例如

```bash
rosclaw mcp install sensor --local-path /opt/reviewed/sensor \
  --venv /opt/adapters/sensor --no-install-deps --offline --json
```

用 `rosclaw mcp inspect sensor --json` 核对解释器路径。升级保留旧环境以便回滚。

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
| MCP tools 不显示 | 运行宿主的 MCP 探测，核对工具配置与选定传输 |
| 调用失败 | 保存原始请求标识，检查审批状态、动作状态及回执 |
| 无 episode 记录 | 核对录制配置、证据域和 SeekDB 写入状态 |
| `rosclaw mcp install` 报 preflight 失败 | 检查内置前提条件。任意清单命令会被拒绝。 |
| `rosclaw mcp health` protocol 失败 | 确认 transport command 可解析，或检查 runtime 配置 |
| `rosclaw mcp health` binding 失败 | 确认 `body.yaml` 已链接且包含清单要求的 binding key |
| `.mcp.json` agent 检查失败 | 确认项目中只有一个 ROSClaw stdio 入口且没有旧硬件条目 |
