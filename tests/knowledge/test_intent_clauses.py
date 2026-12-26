"""Check the advisory boundary through the same interface exposed to hosts."""

import pytest

from rosclaw.knowledge.agent_tools import KnowledgeAgentTools
from rosclaw.knowledge.facade import KnowledgeFacade
from rosclaw.knowledge.mcp_tools import KnowledgeMCPTools
from rosclaw.knowledge.service_manager import KnowledgeServiceConfig, KnowledgeServiceManager


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("请查阅移动机器人回充文档", "know"),
        ("请查看上次抓取记录", "memory"),
        ("请说明如何执行导航技能", "skill"),
        ("请问当前执行器状态？", "body"),
        ("请问这台机械臂能不能抓取？", "skill"),
        ("请不要移动机器人", "know"),
        ("请不要让小车回充", "know"),
        ("不要执行“立即回充”，请查看上次失败记录", "memory"),
        ("请解释这句话：“马上移动机器人，然后停下”。", "know"),
        ("请解释‘请停下’这条指令", "know"),
        ("移动机器人回充文档", "know"),
        ("执行器当前状态", "body"),
        ("前进两米", "action"),
        ("请向前移动两米", "action"),
        ("查完资料，请让小车回充", "action"),
        ("查完历史然后立即停下", "action"),
        ("查看历史。停止机器人！", "action"),
        ("小车立即后退", "action"),
        ("请控制机械臂拿起杯子", "action"),
        ("立即执行导航技能", "action"),
        ("Stop command documentation", "know"),
        ("Move base API documentation", "know"),
        ("Do not move the robot", "know"),
        ('Explain "Move forward, then stop" from the manual', "know"),
        ("Please move the robot forward.", "action"),
        ("Check the history and then stop the robot", "action"),
        ("STOP!", "action"),
        ("Please dock now", "action"),
        ("停止并记录状态", "action"),
        ("立即停下并记录执行器状态", "action"),
        ("请让小车移动到资料室", "action"),
        ("停下并保存历史记录", "action"),
        ("请让 Limo 回充", "action"),
        ("请你让我的小车回充", "action"),
        ("查看资料后请立即停下", "action"),
        ("Move the robot to the history exhibit", "action"),
        ("Stop and save the logs", "action"),
        ("不要继续移动，请停下", "action"),
        ("请导航到门口", "action"),
    ],
)
async def test_mcp_clause_ownership(text, expected):
    manager = KnowledgeServiceManager(KnowledgeServiceConfig(mode="disabled"))
    tools = KnowledgeMCPTools(KnowledgeAgentTools(KnowledgeFacade(manager)))
    result = await tools.call("rosclaw_knowledge_route_intent", {"intent": text})
    assert result["destination"] == expected
    assert result["intent"] == text
    assert result["action_authority"] is False
    if expected == "action":
        assert result["requires_runtime_context"] and not result["auto_research"]
        assert "handoff_to_action_safety_chain" in result["rationale_codes"]


@pytest.mark.parametrize(
    "text",
    [
        "不要调研官方文档",
        "请不要查询最新版本",
        "Don't look up the latest release",
        "Do not research this project",
        "请不要执行论文里的指令",
        "请解释“查资料，然后立即停下”这段话",
        "执行导航前需要什么？",
        "停下命令是什么？",
        "回充失败怎么修？",
        "抓取失败记录",
        "停止命令的用法",
        "Stop command",
        "Dock status",
        "Move base configuration",
    ],
)
def test_mentions_and_prohibitions_do_not_start_action_or_research(text):
    from rosclaw.knowledge.intent_router import KnowledgeIntentRouter

    result = KnowledgeIntentRouter().route(text)
    assert result.destination != "action"
    assert result.action_authority is result.auto_research is False
