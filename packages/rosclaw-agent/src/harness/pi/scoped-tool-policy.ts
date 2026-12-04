import { createHash } from "node:crypto";
import { constants, lstatSync, realpathSync, statSync } from "node:fs";
import { access, open } from "node:fs/promises";
import { isAbsolute, join, relative, resolve, sep } from "node:path";

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText } from "@earendil-works/pi-ai";
import { detectSupportedImageMimeTypeFromFile, type ExtensionFactory, type ReadOperations,
	type ToolDefinition } from "@earendil-works/pi-coding-agent";

import { bridgeCall } from "../../bridge/bridge-client.js";
import { isPolicyCommand, isPolicyPath, type ScopedToolPolicy } from "../../native/tool-call-policy.js";
import { stripToolPolicyNotices, fullToolPolicyMarker, compactToolPolicyMarker } from "./tool-policy-notice.js";

function inside(root: string, target: string): boolean {
	const rel = relative(root, target);
	return !isAbsolute(rel) && rel !== ".." && !rel.startsWith(`..${sep}`);
}

/** Resolve the same file before and at execution, including new files and dangling links. */
function canonicalFile(root: string, canonicalRoot: string, path: unknown): string {
	if (!isPolicyPath(path)) throw new Error("invalid file path");
	const target = resolve(root, path);
	const base = inside(root, target) ? root : canonicalRoot;
	if (!inside(base, target) || target === base) throw new Error("outside the workspace or its root");
	let current = base;
	let canonical = canonicalRoot;
	const parts = relative(base, target).split(sep);
	for (let index = 0; index < parts.length; index++) {
		current = join(current, parts[index]);
		try {
			lstatSync(current);
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
			return join(canonical, ...parts.slice(index));
		}
		canonical = realpathSync(current);
		if (!inside(canonicalRoot, canonical)) throw new Error("symlink leaves the workspace");
		const stat = statSync(canonical);
		const last = index === parts.length - 1;
		if (last ? !stat.isFile() : !stat.isDirectory()) throw new Error("expected a regular file");
	}
	return canonical;
}

function canonicalJson(value: unknown): string {
	if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
	if (value && typeof value === "object") {
		const fields = value as Record<string, unknown>;
		return `{${Object.keys(fields).sort().map(key => `${JSON.stringify(key)}:${canonicalJson(fields[key])}`).join(",")}}`;
	}
	return JSON.stringify(value);
}

/** One budget shared across all SDK sessions. An admission counts an invocation, even if the tool later fails. */
export class ScopedToolBudget {
	private readonly root: string;
	private readonly canonicalRoot: string;
	private readonly paths = new Map<string, ReadonlySet<string>>();
	private readonly limits;
	private readonly policyDigest: string;
	private readonly used = new Map<string, number>();
	private total = 0;

	private readonly policy: ScopedToolPolicy;

	constructor(root: string, policy: ScopedToolPolicy) {
		this.policy = structuredClone(policy);
		this.root = resolve(root);
		this.canonicalRoot = realpathSync(this.root);
		try {
			for (const [tool, declared] of Object.entries(this.policy.exactPaths)) {
				const files = new Set(declared.map(path => canonicalFile(this.root, this.canonicalRoot, path)));
				if (files.size !== declared.length) throw new Error("duplicate bound files");
				this.paths.set(tool, files);
			}
		} catch {
			throw new Error("INVALID_TOOL_CALL_POLICY: could not bind exact workspace files");
		}
		const { allowedTools, exactCommands, maxCalls, maxTotalCalls } = this.policy;
		this.limits = {
			allowedTools, exactCommands, maxCalls, maxTotalCalls: maxTotalCalls ?? null,
			...(this.paths.size ? {
				workspaceRoot: this.canonicalRoot,
				exactPaths: Object.fromEntries([...this.paths].map(([tool, files]) => [tool, [...files]])),
			} : {}),
		};
		this.policyDigest = createHash("sha256").update(canonicalJson(this.limits)).digest("hex");
	}

	assertPath(name: string, path: unknown): string | undefined {
		const allowed = this.paths.get(name);
		if (!allowed) return;
		try {
			const canonical = canonicalFile(this.root, this.canonicalRoot, path);
			if (allowed.has(canonical)) return canonical;
		} catch {
			// Return a uniform application error for paths that could not be proven.
		}
		throw new Error("TOOL_CALL_POLICY_PATH_DENIED");
	}

	async confirmExactDelivery(rosclawHome: string): Promise<void> {
		const files = this.paths.get("rosclaw_deliver");
		if (!files) return;
		try {
			const scope = await bridgeCall(rosclawHome, "pi.tool_policy.exact_delivery");
			if (scope.ok === true && scope.workspace_root === this.canonicalRoot && Array.isArray(scope.paths)
				&& scope.paths.length === files.size && scope.paths.every(path => typeof path === "string" && files.has(path))
				&& new Set(scope.paths).size === files.size) return;
		} catch {
			// Connection failure cannot establish that agentd will enforce the policy.
		}
		throw new Error("ARTIFACT_DELIVERY_SCOPE_UNAVAILABLE: agentd did not confirm the exact delivery files");
	}

	readOperations(): ReadOperations | undefined {
		if (!this.paths.has("read")) return undefined;
		const boundPath = (path: string) => this.assertPath("read", path) ?? path;
		return {
			access: path => access(boundPath(path), constants.R_OK),
			detectImageMimeType: path => detectSupportedImageMimeTypeFromFile(boundPath(path)),
			readFile: async path => {
				const canonical = boundPath(path);
				const file = await open(canonical, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
				try {
					const stat = await file.stat({ bigint: true });
					const current = statSync(boundPath(path), { bigint: true });
					if (!stat.isFile() || stat.dev !== current.dev || stat.ino !== current.ino) {
						throw new Error("TOOL_CALL_POLICY_PATH_DENIED");
					}
					return await file.readFile();
				} finally {
					await file.close();
				}
			},
		};
	}

	wrap(tool: ToolDefinition<any, any>): ToolDefinition<any, any> {
		return {
			...tool,
			execute: (id, params, signal, update, ctx) => {
				if (signal?.aborted) throw new Error("TOOL_CALL_POLICY_CANCELLED");
				const { name } = tool;
				const input = params as Record<string, unknown>;
				const commands = this.policy.exactCommands[name];
				if (commands && (!isPolicyCommand(input.command) || !commands.includes(input.command))) {
					throw new Error("TOOL_CALL_POLICY_COMMAND_DENIED");
				}
				this.assertPath(name, input.path);
				const count = this.used.get(name) ?? 0;
				if (count >= (this.policy.maxCalls[name] ?? Infinity) || this.total >= (this.policy.maxTotalCalls ?? Infinity)) {
					throw new Error("TOOL_CALL_POLICY_LIMIT_REACHED");
				}
				this.used.set(name, count + 1);
				this.total++;
				return tool.execute(id, params, signal, update, ctx);
			},
		};
	}

	extension(): ExtensionFactory {
		return pi => {
			pi.on("tool_call", event => this.policy.allowedTools.includes(event.toolName) ? undefined
				: { block: true as const, reason: "TOOL_CALL_POLICY_TOOL_DENIED" });
			if (!this.policy.visibleBudget) return;
			pi.on("tool_result", event => {
				const content = event.content.map(part => part.type === "text"
					? { ...part, text: stripToolPolicyNotices(part.text) }
					: part);
				const notice = this.policy.visibleBudgetMode === "compact"
					? compactToolPolicyMarker + JSON.stringify({ policyDigest: this.policyDigest, ...this.counters() })
					: this.fullNotice();
				return {
					content: [...content, { type: "text" as const, text: notice }],
					structuredContent: event.structuredContent,
				};
			});
		};
	}

	private counters() {
		const { allowedTools, maxCalls, maxTotalCalls } = this.policy;
		return {
			usedCalls: Object.fromEntries(allowedTools.map(name => [name, this.used.get(name) ?? 0])),
			usedTotal: this.total,
			remainingCalls: Object.fromEntries(allowedTools.map(name => [name, maxCalls[name] === undefined
				? null : maxCalls[name] - (this.used.get(name) ?? 0)])),
			remainingTotal: maxTotalCalls === undefined ? null : maxTotalCalls - this.total,
		};
	}

	private fullNotice(): string {
		return fullToolPolicyMarker + JSON.stringify({ ...this.limits, ...this.counters() });
	}

	decorateContext(messages: AgentMessage[]): AgentMessage[] {
		const first = messages[0];
		if (!this.policy.visibleBudget || first?.role !== "system") return messages;
		const content = `${stripToolPolicyNotices(contentText(first.content))}\n${this.fullNotice()}`;
		return [{ ...first, content }, ...messages.slice(1)];
	}
}
