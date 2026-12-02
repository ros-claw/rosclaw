import { readFileSync, statSync } from "node:fs";

export interface NoToolPolicy {
	readonly visibleBudget: boolean;
	readonly visibleBudgetMode: "full" | "compact";
}

const supportedKeys = new Set(["allowedTools", "maxCalls", "maxTotalCalls", "visibleBudget", "visibleBudgetMode"]);

export function loadNoToolPolicy(path: string): NoToolPolicy {
	let raw: unknown;
	try {
		if (!statSync(path).isFile()) throw new Error("expected a regular file");
		raw = JSON.parse(readFileSync(path, "utf8"));
	} catch {
		throw new Error("INVALID_TOOL_CALL_POLICY: expected a readable JSON file");
	}
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("INVALID_TOOL_CALL_POLICY");
	const policy = raw as Record<string, unknown>;
	if (!Array.isArray(policy.allowedTools)) throw new Error("INVALID_TOOL_CALL_POLICY: allowedTools must be an array");
	if (Object.keys(policy).some(key => !supportedKeys.has(key)) || policy.allowedTools.length
		|| (Object.hasOwn(policy, "maxCalls") && (!policy.maxCalls || typeof policy.maxCalls !== "object"
			|| Array.isArray(policy.maxCalls) || Object.keys(policy.maxCalls).length > 0))
		|| (Object.hasOwn(policy, "maxTotalCalls") && policy.maxTotalCalls !== 0)) {
		throw new Error("TOOL_CALL_POLICY_UNSUPPORTED: Native currently supports only a zero-tool policy");
	}
	if ((Object.hasOwn(policy, "visibleBudget") && typeof policy.visibleBudget !== "boolean")
		|| (Object.hasOwn(policy, "visibleBudgetMode") && policy.visibleBudgetMode !== "full" && policy.visibleBudgetMode !== "compact")) {
		throw new Error("INVALID_TOOL_CALL_POLICY: invalid budget notice settings");
	}
	return Object.freeze({
		visibleBudget: policy.visibleBudget === true,
		visibleBudgetMode: policy.visibleBudgetMode === "compact" ? "compact" : "full",
	});
}
