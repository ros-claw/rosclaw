import { closeSync, constants, fstatSync, openSync, readSync, realpathSync } from "node:fs";

export interface NoToolPolicy {
	readonly visibleBudget: boolean;
	readonly visibleBudgetMode: "full" | "compact";
}

const supportedKeys = new Set(["allowedTools", "maxCalls", "maxTotalCalls", "visibleBudget", "visibleBudgetMode"]);
const maxPolicyBytes = 4096;

function readPolicy(path: string): string {
	const { O_RDONLY, O_NOFOLLOW, O_NONBLOCK } = constants;
	if (!O_NOFOLLOW || !O_NONBLOCK) throw new Error("safe policy file open is unavailable");
	const fd = openSync(realpathSync(path), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
	try {
		const before = fstatSync(fd, { bigint: true });
		if (!before.isFile() || before.size > maxPolicyBytes) throw new Error("invalid policy file size or type");
		const size = Number(before.size);
		const bytes = Buffer.alloc(size + 1);
		let offset = 0;
		while (offset < bytes.length) {
			const count = readSync(fd, bytes, offset, bytes.length - offset, null);
			if (count === 0) break;
			offset += count;
		}
		const after = fstatSync(fd, { bigint: true });
		if (offset !== size || before.size !== after.size
			|| before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs) {
			throw new Error("policy file changed during read");
		}
		return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes.subarray(0, size));
	} finally {
		closeSync(fd);
	}
}

export function loadNoToolPolicy(path: string): NoToolPolicy {
	let raw: unknown;
	try {
		raw = JSON.parse(readPolicy(path));
	} catch {
		throw new Error(`INVALID_TOOL_CALL_POLICY: expected a readable UTF-8 JSON file up to ${maxPolicyBytes} bytes`);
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
