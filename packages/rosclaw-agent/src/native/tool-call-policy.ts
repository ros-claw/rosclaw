import { closeSync, constants, fstatSync, openSync, readSync, realpathSync } from "node:fs";
import { MODEL_TOOL_NAMES } from "../tools/surface.js";

export interface NoToolPolicy {
	readonly visibleBudget: boolean;
	readonly visibleBudgetMode: "full" | "compact";
}

export interface ScopedToolPolicy extends NoToolPolicy {
	readonly allowedTools: readonly string[];
	readonly maxCalls: Readonly<Record<string, number>>;
	readonly maxTotalCalls?: number;
	readonly exactCommands: Readonly<Record<string, readonly string[]>>;
	readonly exactPaths: Readonly<Record<string, readonly string[]>>;
}

export type ToolCallPolicy = NoToolPolicy | ScopedToolPolicy;

const supportedKeys = new Set(["allowedTools", "maxCalls", "maxTotalCalls", "exactCommands", "exactPaths",
	"visibleBudget", "visibleBudgetMode"]);
const maxPolicyBytes = 4096;

function exactCount(value: number, source = ""): number | null {
	if (!Number.isSafeInteger(value) || value < 0) return null;
	const parts = /^(-?)([0-9]+)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?$/.exec(source);
	if (!parts) return null;
	const [, negative, integer, fractional = "", exponent = "0"] = parts;
	const digits = `${integer}${fractional}`.replace(/^0+/, "");
	if (digits.length === 0) return 0;
	if (negative || value === 0) return null;
	const scale = Number(exponent) - fractional.length;
	const significant = digits.replace(/0+$/, "");
	return scale >= significant.length - digits.length ? value : null;
}

function record(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

export function isPolicyPath(value: unknown): value is string {
	return typeof value === "string" && value.trim().length > 0 && !value.includes("\0")
		&& !value.split(/[\\/]/).includes("..") && !value.endsWith("/");
}

export function isPolicyCommand(value: unknown): value is string {
	// Both shell entry points trim arguments before spawning. Require an exact
	// command to survive both JavaScript trim() and Python strip() unchanged.
	return typeof value === "string" && value.length > 0 && value === value.trim() && !value.includes("\0")
		&& !/^[\u001c-\u001f\u0085]|[\u001c-\u001f\u0085]$/u.test(value);
}

function restrictions(value: unknown, allowed: Set<string>, eligible: readonly string[],
	valid: (value: unknown) => boolean): Readonly<Record<string, readonly string[]>> {
	if (!record(value)) throw new Error("TOOL_CALL_POLICY_UNSUPPORTED: invalid restrictions");
	const entries = Object.entries(value);
	for (const [tool, values] of entries) {
		if (!allowed.has(tool) || !eligible.includes(tool) || !Array.isArray(values) || values.length === 0
			|| new Set(values).size !== values.length || !values.every(valid)) {
			throw new Error("TOOL_CALL_POLICY_UNSUPPORTED: invalid command or path scope");
		}
		Object.freeze(values);
	}
	return Object.freeze(value as Record<string, readonly string[]>);
}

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

function parsePolicyJson(source: string): unknown {
	const policy: unknown = JSON.parse(source, (_key, value: unknown, context?: { source: string }) => {
		return typeof value === "number" ? exactCount(value, context?.source) : value;
	});
	// JSON.parse has already validated the grammar. Scan object boundaries and whole strings
	// to catch keys that would otherwise be overwritten before the reviver sees them.
	const objects: Set<string>[] = [];
	for (const [token] of source.matchAll(/"(?:[^"\\]|\\.)*"\s*:?|[{}]/g)) {
		if (token === "{") objects.push(new Set());
		else if (token === "}") objects.pop();
		else if (token.endsWith(":")) {
			const key: string = JSON.parse(token.slice(0, -1));
			const keys = objects[objects.length - 1];
			if (keys.has(key)) throw new Error("duplicate JSON object key");
			keys.add(key);
		}
	}
	return policy;
}

export function loadToolCallPolicy(path: string): ToolCallPolicy {
	let raw: unknown;
	try {
		raw = parsePolicyJson(readPolicy(path));
	} catch {
		throw new Error(`INVALID_TOOL_CALL_POLICY: expected a readable UTF-8 JSON file up to ${maxPolicyBytes} bytes with unique keys`);
	}
	if (!record(raw)) throw new Error("INVALID_TOOL_CALL_POLICY");
	const policy = raw;
	if (!Array.isArray(policy.allowedTools)) throw new Error("INVALID_TOOL_CALL_POLICY: allowedTools must be an array");
	const allowed = new Set<string>(policy.allowedTools);
	if (Object.keys(policy).some(key => !supportedKeys.has(key)) || allowed.size !== policy.allowedTools.length
		|| policy.allowedTools.some(name => !MODEL_TOOL_NAMES.includes(name))) {
		throw new Error("TOOL_CALL_POLICY_UNSUPPORTED: expected distinct static Native tools");
	}
	if ((Object.hasOwn(policy, "visibleBudget") && typeof policy.visibleBudget !== "boolean")
		|| (Object.hasOwn(policy, "visibleBudgetMode") && policy.visibleBudgetMode !== "full" && policy.visibleBudgetMode !== "compact")) {
		throw new Error("INVALID_TOOL_CALL_POLICY: invalid budget notice settings");
	}
	const notices: NoToolPolicy = {
		visibleBudget: policy.visibleBudget === true,
		visibleBudgetMode: policy.visibleBudgetMode === "compact" ? "compact" : "full",
	};
	const maxCalls = Object.hasOwn(policy, "maxCalls") ? policy.maxCalls : {};
	const maxTotalCalls = policy.maxTotalCalls;
	if (!record(maxCalls) || Object.entries(maxCalls).some(([name, count]) => !allowed.has(name)
		|| typeof count !== "number" || !Number.isSafeInteger(count) || count < 0)
		|| (Object.hasOwn(policy, "maxTotalCalls") && (typeof maxTotalCalls !== "number" || (allowed.size === 0 && maxTotalCalls !== 0)))) {
		throw new Error("TOOL_CALL_POLICY_UNSUPPORTED: invalid call count");
	}
	const exactCommands = restrictions(Object.hasOwn(policy, "exactCommands") ? policy.exactCommands : {}, allowed,
		["bash", "process_start"], isPolicyCommand);
	const exactPaths = restrictions(Object.hasOwn(policy, "exactPaths") ? policy.exactPaths : {}, allowed,
		["read", "write", "edit", "rosclaw_deliver"], isPolicyPath);
	if (allowed.size === 0) return Object.freeze(notices);
	return Object.freeze({ ...notices, allowedTools: Object.freeze([...allowed]),
		maxCalls: Object.freeze(maxCalls as Record<string, number>), exactCommands, exactPaths,
		maxTotalCalls: maxTotalCalls as number | undefined,
	});
}
