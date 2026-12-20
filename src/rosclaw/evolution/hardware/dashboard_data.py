"""Read RH56 archive summaries without contacting historical data stores."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rosclaw.utils.files import parse_json_value

from .evidence import EvidenceManifest

SECTION_ORDER = (
    "physical_system",
    "flywheel",
    "candidate_comparison",
    "decision_evidence",
    "physical_execution",
    "promotion_state",
)

FLYWHEEL_STAGES = [
    ("prepare", "Prepare"),
    ("baseline_session", "Baseline"),
    ("distill_gate", "Distill"),
    ("propose", "Propose"),
    ("candidate_evaluated", "Validate"),
    ("canary_session", "Canary"),
    ("promotion_decision", "Promotion"),
    ("recurrence_session", "Recurrence"),
]


def _loads(value: Any) -> Any:
    return parse_json_value(value) if isinstance(value, str) else value


def _validate_id(experiment_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", experiment_id):
        raise ValueError("Invalid experiment id")


def assemble_evolution_page(
    *,
    experiment_id: str,
    evidence_root: Path,
    candidates: list[dict[str, Any]] | None = None,
    promoted_rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    _validate_id(experiment_id)
    manifest = EvidenceManifest.read_archive(evidence_root, experiment_id)
    entries = manifest.entries
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_kind.setdefault(entry["kind"], []).append(entry)

    baseline = by_kind.get("baseline_session", [])
    canary = by_kind.get("canary_session", [])
    aborts = by_kind.get("canary_aborted", [])
    decisions = by_kind.get("promotion_decision", [])
    recurrence = by_kind.get("recurrence_session", [])
    blocked = by_kind.get("recurrence_blocked", [])

    physical_system = {
        "experiment_id": experiment_id,
        "config_hash": manifest.config_hash,
        "baseline_sessions": len(baseline),
        "peak_temperatures": [s.get("peak_temperature") for s in baseline + canary],
        "camera": "UNKNOWN",
        "safety_aborts": len(aborts),
    }

    flywheel = [
        {
            "stage": label,
            "count": len(by_kind.get(kind, [])),
            "done": bool(by_kind.get(kind)),
        }
        for kind, label in FLYWHEEL_STAGES
    ]

    comparison: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
    for session in canary:
        arm = str(session.get("arm") or "")
        key = arm[0] if arm[:1] in comparison else None
        if key:
            comparison[key].append(
                {
                    "block": session.get("block"),
                    "invalid_rate": session.get("invalid_rate"),
                    "verified_rate": session.get("verified_rate"),
                    "peak_temperature": session.get("peak_temperature"),
                }
            )
    comparison["baseline"] = [
        {
            "invalid_rate": s.get("invalid_rate"),
            "verified_rate": s.get("verified_rate"),
            "peak_temperature": s.get("peak_temperature"),
        }
        for s in baseline
    ]

    if candidates is None:
        candidates = by_kind.get("candidate_evaluated", [])
    decision_evidence = [
        {
            "candidate_id": c.get("candidate_id"),
            "state": c.get("state"),
            "changes": _loads(c.get("changes")),
            "failed_gate": c.get("failed_gate"),
            "gate_verdicts": _loads(c.get("gate_verdicts", c.get("verdicts"))) or [],
        }
        for c in candidates
    ]

    physical_execution = {
        "canary_sessions": [
            {
                "arm": s.get("arm"),
                "practice_id": s.get("practice_id"),
                "verify_rc": s["verify"].get("rc") if isinstance(s.get("verify"), dict) else None,
                "candidate_lifecycle": s.get("candidate_lifecycle"),
            }
            for s in canary
        ],
        "aborts": aborts,
    }

    promotion_state = {
        "decisions": [
            {
                "candidate_id": d.get("candidate_id"),
                "decision": d.get("decision"),
                "scope": d.get("scope"),
                "checks": d.get("checks"),
            }
            for d in decisions
        ],
        "promoted_rules": [
            {
                "rule_id": r.get("rule_id"),
                "candidate_id": r.get("candidate_id"),
                "scope": r.get("scope"),
                "status": r.get("status"),
            }
            for r in promoted_rules or []
        ],
        "recurrence": [
            {
                "rule_id": r.get("rule_id"),
                "invalid_rate": r.get("invalid_rate"),
                "proof": r.get("proof"),
            }
            for r in recurrence
        ],
        "recurrence_blocked": blocked,
    }

    return {
        "experiment_id": experiment_id,
        "source": "ARCHIVE",
        "hardware_qualified": False,
        "sections": {
            "physical_system": physical_system,
            "flywheel": flywheel,
            "candidate_comparison": comparison,
            "decision_evidence": decision_evidence,
            "physical_execution": physical_execution,
            "promotion_state": promotion_state,
        },
    }


_PAGE_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>Evo-RPS 归档 · {experiment_id}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body { font: 1rem/1.6 system-ui,sans-serif; margin: 2rem auto; padding: 0 1rem;
       max-width: 60rem; background: #0f1419; color: #e6e6e6; }
h1 { font-size: 1.4rem; overflow-wrap: anywhere; }
h2 { font-size: 1.05rem; color: #8ab4f8; margin-top: 1.6rem; }
table { width: 100%; border-collapse: collapse; table-layout: fixed; }
th,td { padding: .4rem; border-bottom: 1px solid #304050; text-align: left; overflow-wrap: anywhere; }
th { font-size: .85rem; color: #b7c8db; }
summary { cursor: pointer; font-size: .86rem; color: #9ab4cb; padding-top: .6rem; }
p { color: #bdcada; }
pre { background: #161d26; padding: 1rem; max-height: 24rem; overflow: auto; font-size: .88rem; }
</style></head>
<body>
<h1>Evo-RPS 实验归档 · {experiment_id}</h1>
<p>以下数据来自历史记录。阶段计数仅表示存在记录。当前设备状态和真机资格均未核验。</p>
<main id="app" aria-live="polite">正在载入归档…</main>
<script>
const app = document.getElementById("app");
fetch("/api/evolution/evo-rps/{experiment_id}").then(response => {
  if (!response.ok) throw new Error();
  return response.json();
}).then(data => {
  const sections = [
    ["实验摘要", "physical_system"], ["各阶段记录", "flywheel"],
    ["候选比较", "candidate_comparison"], ["评估证据", "decision_evidence"],
    ["执行记录", "physical_execution"], ["历史晋升决策", "promotion_state"]
  ];
  function block(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text ?? "—";
    return node;
  }
  function preview(key, rows) {
    const table = document.createElement("table");
    function line(tag, values) {
      const tr = document.createElement("tr");
      for (const value of values) tr.append(block(tag, value));
      table.append(tr);
    }
    if (key === "physical_system") {
      line("th", ["基线场次", "中止次数", "配置摘要"]);
      line("td", [rows.baseline_sessions, rows.safety_aborts, rows.config_hash]);
    } else if (key === "flywheel") {
      line("th", ["阶段", "记录数"]);
      rows.forEach(r => line("td", [r.stage, r.count]));
    } else if (key === "candidate_comparison") {
      line("th", ["分组", "样本数"]);
      Object.entries(rows).forEach(([group, entries]) => line("td", [group, entries.length]));
    } else if (key === "decision_evidence") {
      line("th", ["候选", "记录状态", "失败检查"]);
      rows.slice(-20).forEach(r => line("td", [r.candidate_id, r.state, r.failed_gate]));
    } else if (key === "physical_execution") {
      line("th", ["试运行记录", "中止记录"]);
      line("td", [rows.canary_sessions.length, rows.aborts.length]);
    } else {
      line("th", ["候选", "决策", "范围"]);
      rows.decisions.slice(-20).forEach(r => line("td", [r.candidate_id, r.decision, r.scope]));
    }
    return table.rows.length > 1 ? table : block("p", "未记录");
  }
  app.replaceChildren();
  for (const [label, key] of sections) {
    const rows = data.sections[key];
    const details = document.createElement("details");
    details.append(block("summary", "查看原始字段"), block("pre", JSON.stringify(rows, null, 2)));
    app.append(block("h2", label), preview(key, rows), details);
    if ((key === "decision_evidence" && rows.length > 20) ||
        (key === "promotion_state" && rows.decisions.length > 20)) {
      app.append(block("p", "表格显示最后 20 条。展开原始字段可查看全部记录。"));
    }
  }
}).catch(() => {
  app.textContent = "归档不可用。请检查实验标识和当前工作区的证据清单。";
});
</script>
</body></html>"""


def render_evolution_page_html(experiment_id: str) -> str:
    _validate_id(experiment_id)
    return _PAGE_TEMPLATE.replace("{experiment_id}", experiment_id)
