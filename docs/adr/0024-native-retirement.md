# ADR-0024 退出 Native 任务编排

适用于 1.5。本文取代 ADR-0001、0006、0007、0011、0012 和 0013 中有关内置会话宿主、进程管理和 Native 授权的部分。保留权限隔离、单次动作身份校验和回执要求。

## 职责

外部宿主管理模型、对话、工作区和开发任务。ROSClaw 接收有明确身份的动作请求。
`rosclawd` 通过操作员提案、决定、执行许可和动作账本管理执行。宿主恢复时查询原动作和回执。历史任务、聊天记录、团队分工和模型生成的报告均无权发起执行。

旧 `TaskKernel`、`OperationManager` 和 Native `OperatorBroker` 依赖已退出的 agentd 任务库。它们不再随 Core 提供。保留 daemon 的 `OperatorProposalStore`、独立操作员通路、终态回执与物理停止核验。仿真轨迹、接触及姿态检查继续可用。ROS 任务和基准仍通过相同的文件读取函数验证产物。

## 旧工作区

停止旧写入进程后，按 README 归档会话与任务库。归档和产物命令共用只读连接，同时读取已提交的 WAL 页面。路径或关联日志为符号链接时拒绝读取。任务库包含外部产物引用，迁移前还应逐项导出、核对摘要并独立保留原始文件。

历史协议保留用于解释记录。任务库不能恢复旧授权或自动重播动作。新部署不需要创建 `agentd/missions.db`。

回归检查覆盖 `tests/architecture/test_native_retirement.py`、`tests/cli/test_artifact_entry.py`、`tests/product/test_native_archive.py`、`tests/operator`、`tests/operatord` 和 `tests/daemon`。
