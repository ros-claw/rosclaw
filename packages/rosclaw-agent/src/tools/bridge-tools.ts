// HP2-COMPAT: 工具定义原语（defineTool/Type/ToolDefinition）——工具层在 HP3 投影层（Codex MCP）落地前保持 Pi 形态；不新增会话装配引用。
/** ROSClaw 工具集（PNA-3）：经 pi-bridge 调用 agentd，全部带验证链。
 *
 * Pi 主 Agent 只有这些工具（noTools:"all"）；每个调用都携带
 * session/mission/lease/idempotency 语义，由 agentd 强制。
 */

import { createHash, randomUUID } from "node:crypto";

import { Type } from "@earendil-works/pi-ai";
import { defineTool, type ToolDefinition } from "@earendil-works/pi-coding-agent";

import type { ActiveSessionContext } from "../session/active-context.js";
import type { OwnedOperationInterrupt } from "../native/owned-operation-interrupt.js";
import type { ProductStateCenter } from "../session/state-center.js";

export interface BridgeToolContext {
	rosclawHome: string;
	ownedOperations?: OwnedOperationInterrupt;
	/** NA-FIX-1/2：动态 session 上下文（执行时读取，不捕获启动值）。 */
	active: ActiveSessionContext;
	/** PR-SIX-1：唯一状态中心——工具的桥调用经 center.call（UDS 失败
	 *  原子降级 kernel/context，不允许局部报错而 Header 保持 FRESH）。 */
	center: ProductStateCenter;
	/** 十一审 PR-D：绑定的 workspace（delegate 默认目标——不再让模型
	 *  在自然语言里猜路径）。 */
	workspace?: () => string | null;
	/** PR-N1：ActiveTaskContext 的工作根（artifact 登记的会话目录
	 *  语义就是它——不再读 process.cwd()）。 */
	workspaceRoot?: string;
}

/** One logical Pi call keeps its key across transport retries and clock changes.
 * Do not include tool/arguments: reuse with a changed intent must still conflict
 * at the existing daemon binding check. Missing IDs are fresh calls, not retries.
 */
export function requestIdentity(sessionId: string | null, missionId: string | null | undefined, toolCallId?: string) {
	const digest = createHash("sha256").update(JSON.stringify([
		"rosclaw.pi.tool-call.v1", sessionId, missionId, toolCallId || randomUUID(),
	])).digest("hex");
	return { request_id: `ptr_${digest}`, idempotency_key: `idem_${digest}` };
}

export async function executeVia(
	ctx: BridgeToolContext,
	toolName: string,
	arguments_: Record<string, unknown>,
	toolCallId?: string,
) {
	const state = ctx.active.current;
	if (!state.missionId) {
		return {
			content: [{ type: "text" as const, text: "REJECTED [NO_MISSION]: 未绑定 Mission" }],
			details: { ok: false, error_code: "NO_MISSION", status: "REJECTED", rosclaw_bridge_result: "v1", reconciliation_required: false },
			isError: true,
		};
	}
	const request = {
		schema_version: "rosclaw.pi_tool_request.v1",
		...requestIdentity(state.sessionId, state.missionId, toolCallId),
		pi_session_id: state.sessionId,
		mission_id: state.missionId,
		// P0-7：携带已验证 envelope 的精确 revision/body/mode。
		context_revision: state.contextRevision,
		context_lease_id: state.contextLeaseId ?? "",
		body_hash: state.bodyHash ?? "",
		mode: state.mode,
		tool_name: toolName,
		arguments: arguments_,
		requested_at: new Date().toISOString(),
		actor: { engine: "pi", process_id: process.pid, uid: process.getuid?.() ?? 0 },
	};
	const turn = toolName === "rosclaw_process_start" ? ctx.ownedOperations?.currentTurn() : undefined;
	const response = await ctx.center.call("pi.tools.execute", turn
		? { request, ui_turn_id: turn.turn_id } : { request });
	const result = (response.result ?? {}) as { ok?: boolean; summary?: string; error_code?: string; status?: string; reconciliation_required?: boolean };
	const ok = response.ok === true;
	if (ok && turn) {
		ctx.ownedOperations?.record(turn, request.idempotency_key,
			(result as { ui_operation_receipt?: unknown }).ui_operation_receipt);
	}
	const status = result.status ?? (ok ? "COMPLETED" : "UNKNOWN");
	return {
		content: [
			{
				type: "text" as const,
				text: ok
					? (result.summary ?? "ok")
					: `REJECTED [${result.error_code ?? response.code ?? "?"}]: ${String(response.error ?? result.summary ?? "")}`,
			},
		],
		details: { ok, error_code: result.error_code ?? response.code ?? null, status,
			rosclaw_bridge_result: "v1", reconciliation_required: result.reconciliation_required ?? ["UNKNOWN", "LOST"].includes(status) },
		isError: !ok,
	};
}

export function buildBridgeTools(ctx: BridgeToolContext): ToolDefinition[] {
	return [
		defineTool({
			name: "rosclaw_observe",
			label: "ROSClaw Observe",
			description:
				"Read-only observation via agentd (MCP capability / body / self state). " +
				"Action-class capabilities are refused — they need the approval chain.",
			parameters: Type.Object({
				capability_id: Type.String({ description: "catalog capability id, e.g. limo.get_pose" }),
				arguments: Type.Optional(Type.Record(Type.String(), Type.Unknown())),
				reason: Type.Optional(Type.String()),
			}),
			async execute(_id, params, _signal, _onUpdate, _ctx) {
				return await executeVia(ctx, "rosclaw_observe", params as Record<string, unknown>, _id);
			},
		}),
		defineTool({
			name: "rosclaw_verify",
			label: "ROSClaw Verify",
			description:
				"Read execution receipts and check success criteria. A submitted command " +
				"is never proof of a completed task.",
			parameters: Type.Object({
				receipt_id: Type.Optional(Type.String()),
				success_criteria: Type.Optional(Type.String()),
			}),
			async execute(_id, params, _signal, _onUpdate, _ctx) {
				return await executeVia(ctx, "rosclaw_verify", params as Record<string, unknown>, _id);
			},
		}),
		defineTool({
			name: "rosclaw_memory_query",
			label: "ROSClaw Memory Query",
			description: "Query memory/practice/how with evidence references.",
			parameters: Type.Object({
				query: Type.String(),
				scope: Type.Optional(Type.String()),
			}),
			async execute(_id, params, _signal, _onUpdate, _ctx) {
				return await executeVia(ctx, "rosclaw_memory_query", params as Record<string, unknown>, _id);
			},
		}),
		defineTool({
			name: "rosclaw_fail_safe",
			label: "ROSClaw Fail Safe",
			description:
				"Pause the current turn and request operator attention. NOT an emergency " +
				"stop — E-Stop uses the independent operator path (/estop).",
			parameters: Type.Object({
				reason: Type.String(),
			}),
			async execute(_id, params, _signal, _onUpdate, _ctx) {
				return await executeVia(ctx, "rosclaw_fail_safe", params as Record<string, unknown>, _id);
			},
		}),
	];
}
