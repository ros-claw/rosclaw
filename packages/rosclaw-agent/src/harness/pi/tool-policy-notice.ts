import { createHash } from "node:crypto";
import type { ExtensionFactory } from "@earendil-works/pi-coding-agent";
import type { NoToolPolicy } from "../../native/tool-call-policy.js";

export const fullToolPolicyMarker = "ROSCLAW_TOOL_POLICY_JSON:";
export const compactToolPolicyMarker = "ROSCLAW_TOOL_BUDGET_COMPACT_JSON:";
const limits = { allowedTools: [], exactCommands: {}, maxCalls: {}, maxTotalCalls: 0 };
const counters = { usedCalls: {}, usedTotal: 0, remainingCalls: {}, remainingTotal: 0 };
const policyDigest = createHash("sha256").update(JSON.stringify(limits)).digest("hex");

export function stripToolPolicyNotices(text: string): string {
	return text.split("\n").filter(line => !line.startsWith(fullToolPolicyMarker) && !line.startsWith(compactToolPolicyMarker)).join("\n");
}

export function createNoToolPolicyExtension(policy: NoToolPolicy): ExtensionFactory {
	return pi => {
		// Defense in depth if a later SDK or extension supplies a new definition.
		pi.on("tool_call", () => ({ block: true as const, reason: "TOOL_CALL_POLICY_NO_TOOLS" }));
		if (!policy.visibleBudget) return;
		const notice = policy.visibleBudgetMode === "compact"
			? compactToolPolicyMarker + JSON.stringify({ policyDigest, ...counters })
			: fullToolPolicyMarker + JSON.stringify({ ...limits, ...counters });
		pi.on("before_agent_start", event => ({
			systemPrompt: `${stripToolPolicyNotices(event.systemPrompt)}\n${notice}`,
		}));
	};
}
