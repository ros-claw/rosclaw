import { createHash } from "node:crypto";
import { constants, lstatSync, realpathSync, statSync } from "node:fs";
import { access, open } from "node:fs/promises";
import { isAbsolute, join, relative, resolve, sep } from "node:path";

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText } from "@earendil-works/pi-ai";
import { detectSupportedImageMimeTypeFromFile, type ExtensionFactory, type ReadOperations,
	type ToolDefinition } from "@earendil-works/pi-coding-agent";

import { isPolicyPath, type ScopedToolPolicy } from "../../native/tool-call-policy.js";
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

/** One budget shared across all SDK sessions. An admission counts an invocation, even if the tool later fails. */
export class ScopedToolBudget {
	private readonly root: string;
	private readonly canonicalRoot: string;
	private readonly paths = new Map<string, ReadonlySet<string>>();
	private readonly used = new Map<string, number>();
	private total = 0;

	constructor(root: string, private readonly policy: ScopedToolPolicy) {
		this.root = resolve(root);
		this.canonicalRoot = realpathSync(this.root);
		try {
			for (const [tool, declared] of Object.entries(policy.exactPaths)) {
				const files = new Set(declared.map(path => canonicalFile(this.root, this.canonicalRoot, path)));
				if (files.size !== declared.length) throw new Error("duplicate bound files");
				this.paths.set(tool, files);
			}
		} catch {
			throw new Error("INVALID_TOOL_CALL_POLICY: could not bind exact workspace files");
		}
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
				if (commands && (typeof input.command !== "string" || !commands.includes(input.command))) {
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
		};
	}

	decorateContext(messages: AgentMessage[]): AgentMessage[] {
		const { allowedTools, exactCommands, exactPaths, maxCalls, maxTotalCalls, visibleBudget, visibleBudgetMode } = this.policy;
		const first = messages[0];
		if (!visibleBudget || first?.role !== "system") return messages;
		const limits = { allowedTools, exactCommands, exactPaths, maxCalls, maxTotalCalls: maxTotalCalls ?? null };
		const counters = {
			usedCalls: Object.fromEntries(allowedTools.map(name => [name, this.used.get(name) ?? 0])),
			usedTotal: this.total,
			remainingCalls: Object.fromEntries(allowedTools.map(name => [name, maxCalls[name] === undefined
				? null : maxCalls[name] - (this.used.get(name) ?? 0)])),
			remainingTotal: maxTotalCalls === undefined ? null : maxTotalCalls - this.total,
		};
		const notice = visibleBudgetMode === "compact"
			? compactToolPolicyMarker + JSON.stringify({ policyDigest: createHash("sha256").update(JSON.stringify(limits)).digest("hex"), ...counters })
			: fullToolPolicyMarker + JSON.stringify({ ...limits, ...counters });
		const content = `${stripToolPolicyNotices(contentText(first.content))}\n${notice}`;
		return [{ ...first, content }, ...messages.slice(1)];
	}
}
