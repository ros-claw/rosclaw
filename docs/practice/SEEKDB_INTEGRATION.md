# ROSClaw SeekDB 实践事件集成

本文档说明两种不同的 SeekDB 集成：

1. `SeekDBSQLStore` 通过 MySQL-compatible SQL 协议直连 SeekDB/OceanBase，
   用于 `practice ingest-seekdb` 和 `practice query`。
2. 旧 `SeekDBBridge` 通过独立的 HTTP adapter 转发单个 `PraxisEvent`。

SeekDB 原生 `2881` 端口不是 HTTP API，不能使用
`http://localhost:2881/api/v1/insert`。

---

## 目标

`EpisodeRecorder` 在每次实践episode结束时已经组装出完整的 `PraxisEvent`，并写入本地 artifact 目录、发布 `praxis.recorded` 事件。本集成在此基础上，把同样的事件对象经 `SeekDBBridge` 转发到 SeekDB，使经验数据进入统一存储，便于后续检索、回放与模型训练。

---

## 前置条件

- ROSClaw 1.5 主仓库已安装。
- 直连 server 时，SeekDB 可通过
  `mysql://root@127.0.0.1:2881/rosclaw` 访问。
- 使用旧 HTTP 接口时，需另装与部署匹配的 `rosclaw-practice` 事件模型。本地验证使用 0.1.0。
  `rosclaw[practice]` 仅保留兼容名称，不会自动安装外部包。

---

## 直接写入真实 SeekDB

```bash
rosclaw practice ingest-seekdb <practice_id> \
  --data-root /data/rosclaw/practice \
  --seekdb-url mysql://root@127.0.0.1:2881/rosclaw \
  --json

rosclaw practice query failures \
  --robot-id rh56 \
  --data-root /data/rosclaw/practice \
  --seekdb-url mysql://root@127.0.0.1:2881/rosclaw \
  --json
```

由管理员先执行 `rosclaw db provision` 初始化数据库和表。日常写入使用受限账号。重复 ingest 使用稳定 evidence ID
做幂等 upsert。

---

## 启用旧 HTTP Bridge

HTTP 接口需要单独部署。将本地确认的接收地址配置到 `RuntimeConfig.seekdb_http_url`
或以下环境变量。URL 不接受用户凭据、查询字符串和片段。

```bash
export ROSCLAW_PRACTICE_HTTP_ADAPTER_URL=https://practice.example/site-a
export ROSCLAW_SEEKDB_FALLBACK_DIR=/data/rosclaw/fallback
```

`ROSCLAW_SEEKDB_URL` 用于 SQL 连接。若老配置在此填写 HTTP 地址，
兼容路径仍会启用转发。只需本地录制时，确保两处都未设置 HTTP 地址。

## 数据映射

`SeekDBBridge._convert()` 把 ROSClaw 的 `PraxisEvent`（frozen dataclass）映射为 `rosclaw_practice` 的 Pydantic `PraxisEvent`：

| ROSClaw `PraxisEvent` | `rosclaw_practice` `PraxisEvent` | 说明 |
|-----------------------|----------------------------------|------|
| `event_id` | `practice_id` | episode 唯一标识 |
| `timestamp`（float） | `timestamp`（ISO 8601 UTC） | 转换时格式化为 UTC 时间字符串 |
| `robot_id` | `robot_id` | 机器人标识 |
| `agent_instruction` | `cognitive_context.semantic_intent` | 自然语言指令 |
| `cot_trace`（list） | `cognitive_context.llm_cot` | 用 `\n` 连接 |
| `event_type` | `physical_feedback.status` | 转大写，如 `SUCCESS` / `FAILURE` |
| `metadata["reward"]` | `physical_feedback.reward` | 缺失时默认 `0.0` |
| `error_details` | `physical_feedback.error_log` | 缺失时为空字符串 |
| `mcap_path` | `data_pointers.mcap_path` | 当前 `EpisodeRecorder` 中一般为 `None`，映射为空字符串 |

---

## 送达确认和恢复

接收端应按 `Idempotency-Key` 去重，持久化后返回 HTTP 200、201 或 204。
响应体可为空，或返回含 `"success": true` 的 JSON 对象。返回的事件标识和幂等键
如有提供，须与事件一致。HTTP 202、重定向、失败或错误响应均不算送达。
适配器确认只表明接收端报告成功，最终事实仍需在目标库核对。

启用 `storage.outbox.enabled` 后，失败事件保留在原队列，按策略重试或隔离。
迁移时先检查[工作区队列](../../INSTALL.md#review-a-runtime-queue)。
未启用队列时，网络失败后会写本地 JSON 文件。新文件名包含适配器地址、表名与内容的摘要，
旧文件缺少该信息，补传前请对照原配置。请勿混放多个站点的文件。

```bash
rosclaw practice sync-fallback --fallback-dir "$ROSCLAW_SEEKDB_FALLBACK_DIR"
```

补传会检查数据完整性，在接收端确认后归档对应的原文。清理中断时，
下次补传先恢复 `.settling` 中的文件，沿用原幂等键。请保留该目录。
测试使用回环服务和合成事件，不涉及机器人。

```bash
python3 -m pytest tests/practice/test_seekdb_bridge.py tests/practice/test_fallback_sync.py tests/storage/test_runtime_routes.py
```

## 相关链接

- `rosclaw_practice` 独立仓库文档与示例：`https://github.com/ros-claw/rosclaw-practice`
- 主仓库 `SeekDBBridge` 实现：`src/rosclaw/practice/seekdb_bridge.py`
- `EpisodeRecorder` 集成点：`src/rosclaw/practice/episode_recorder.py`
