# RH56 猜拳示例的录制与 SeekDB 查询

在 `configs/dual/rps_rosclaw.yaml` 中，`memory.backend: seekdb` 让技能执行器把运行统计写入
SeekDB 的 `skill_metadata` 表。请为工作区配置已建好表的 `ROSCLAW_SEEKDB_URL`。
临时模拟可以显式设置 `memory.backend: memory`，此时统计只存在于进程内。
示例没有本地 SQLite 业务库。旧版 `seekdb.sqlite` 请保留原件，按
[迁移说明](../../../README.zh.md#将-practice-持久化到-seekdb)处理其中的历史经验。

## 查看一次录制

默认录制根目录为 `~/.rosclaw/data/practice`。如果用过旧版，历史录制仍在 `~/.rosclaw/practice/runs/rh56_rps`。读取历史时显式指定旧目录。
`indexes/practice_catalog.sqlite` 是录制器的本地目录。以下命令只读访问目录，
无需启动 SeekDB。将 `practice_id` 换成列表中的实际 ID。

```bash
root="${ROSCLAW_PRACTICE_DATA_ROOT:-${ROSCLAW_HOME:-$HOME/.rosclaw}/data/practice}"
rosclaw practice list --data-root "$root"
practice_id="prac_..."
rosclaw practice verify "$practice_id" --data-root "$root" --strict --json
```

录制文件位于 `sessions/<practice_id>/`。清单中的 `session_id` 与录制 ID 不同。
原始事件位于 `raw/events.jsonl`，启用 MCAP 后可以用 `mcap info` 查看通道。

```bash
session="$root/sessions/$practice_id"
head -n 3 "$session/raw/events.jsonl"
if test -f "$session/raw/events.mcap"; then mcap info "$session/raw/events.mcap"; fi
```

## 写入并核验

默认配置关闭 Practice 自动投递。技能统计和录制入库是两个独立步骤。
用写入账号导入已完成的录制，检查返回的 `success`、`table_counts` 和错误列表。
示例没有覆盖每一种事件，实际写入的表取决于录制内容。

```bash
rosclaw practice ingest-seekdb "$practice_id" --data-root "$root" --json
rosclaw practice query episodes --skill-id rh56_rps --limit 10 --json
```

若已启用 MCAP，先确认清单中的 `mcap_recording.status` 为 `sealed`。
用同一个数据库、作用域和录制根目录建立帧索引，再按录制 ID 查询。

```bash
export ROSCLAW_MEMORY_SCOPE=lab-rh56
export ROSCLAW_MEMORY_SEEKDB_URL="${ROSCLAW_SEEKDB_URL:?请先设置 SeekDB 连接}"
export ROSCLAW_PRACTICE_DATA_ROOT="$root"
rosclaw db practice-recordings --outbox "${ROSCLAW_HOME:-$HOME/.rosclaw}/queue/index" \
  --scope "$ROSCLAW_MEMORY_SCOPE" --data-root "$root" --practice-id "$practice_id" --index-chunks
rosclaw memory physical --domain FIXTURE --body rh56_rps_body --practice-id "$practice_id"
```

本示例新生成的模拟录制带有 `FIXTURE` 标记。没有来源标记的旧录制用 `UNKNOWN` 查询。
两种记录都不能证明真机执行，也不能授权动作。

业务查询从 SeekDB 返回已入库的记录。若本地有录制而查询为空，先核对
`ROSCLAW_SEEKDB_URL` 指向的数据库和入库回执，再核对技能 ID。
也可以在连接到相同数据库的 SQL 客户端中只读核验。

```sql
SELECT skill_id, success_count, failure_count, last_used
FROM skill_metadata WHERE skill_id = 'rh56_rps';

SELECT id, robot_id, task_id, started_at, outcome, metadata
FROM episodes WHERE robot_id = 'rh56_rps_robot'
ORDER BY started_at DESC LIMIT 5;
```
