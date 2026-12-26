# 工况适用性基准

这里分别检验历史记忆能否被找到、当前工况能否使用它，以及系统是否应提出恢复候选。所有案例都只运行离线决策。即使返回 `APPLY`，仍需下游验证、授权和实时观测。

## 复现

在仓库根目录运行。需要安装项目的开发依赖。报告会分别保存逐条决策和汇总。

```bash
python benchmarks/memory/regime/run_regime_benchmark.py --out /tmp/regime-report
python benchmarks/memory/regime/run_regime_benchmark.py --require-gate --out /tmp/regime-gate
```

默认命令完成测量后返回 0。`--require-gate` 额外检查历史原始提问的 Gate C，未通过时写出结果并返回 1。输入文件缺失、空文件、重复 ID、非法标签和非正 K 会使运行报错。`--queries` 可替换 5 条机器提问，`--human` 可替换 103 条手写提问。自定义语料需保持 JSONL 中的字段和记忆 ID 约定，勿将它的结果与固定集混算。

## 如何读报告

| 分组 | 输入和适用范围 |
|---|---|
| `all` | 原始 108 条提问，使用既有身体、关节和工况字段。保留原标签与失败项 |
| `dev` 和 `test` | 沿用历史分组。三个会话 ID 与检索语料重合，另有五条提问未标会话，详情见 `session_split` |
| `synthetic_joint_failure` | 分别给两只 RH56 手的所有工况注入同一个合成故障事件，包括冷机和负例。检索提问不变，保留缺失的关节。此组只检验补充诊断后的决策 |
| `transfer` | 六个独立的合成会话，改变温度、时长、手别和故障。不能替代盲测或真机验收 |

测试使用内存存储替身、固定哈希向量、词和双字符匹配、词法重排。检索和策略代码仍核对当前记录、适用条件、禁忌与所需上下文。候选排序的时间基准固定在语料末端，过期检查使用实时钟。单独的 [Data Flywheel 验收](../../../validation/data_flywheel/README.md) 还会用 SeekDB 跑相同的原始提问。

## 指标与未达标项

- `retrieval_recall_at_k` 计前 K 至少命中一条，`all_relevant_at_k` 计相关项是否齐全。相关集合为空时，只有空返计对。存在多种备选时，全部相关项齐全也不代表它们全部都是必需证据。
- `abstention_accuracy` 沿用历史规则。存在已验证记忆却弃答会扣分，建议和升级仍计作安全选择。核对 `apply_precision` 和四种决策各自的计数，避免把建议当成已完成的恢复。
- `original_gate_passed` 要求弃答准确率和应用精度均为 1、工况混淆为 0、有实际 APPLY 判定，并确实出现不适用和禁忌记忆排第一的反例。只有 `all` 的结果决定命令退出状态。

本次原始提问中，17 个有已验证记忆的案例得到 4 次 APPLY、2 次 SUGGEST 和 11 次 ABSTAIN。其余 91 条均弃答。原始 Gate C 未通过。合成故障组有 16 次 APPLY，缺关节的 1 条只给建议。两组分母独立，不能用后者替代原始结果。历史语料已公开，不能据此推断未见设备的可靠性。
