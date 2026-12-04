import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createAssistantMessageEventStream, getCurrentSystemPrompt, getCurrentTools, type AssistantMessage } from "@earendil-works/pi-ai";

import { createRosclawRuntime } from "../src/harness/pi/pi-runtime.js";
import { resolveTaskContext } from "../src/native/active-task-context.js";
import { loadToolCallPolicy } from "../src/native/tool-call-policy.js";

for (const mode of ["full", "compact", "hidden", "omitted"] as const) {
	test(`Native SDK zero-tool policy: ${mode}`, async t => {
		const home = await mkdtemp(join(tmpdir(), "rosclaw-no-tool-"));
		let dispose: (() => Promise<void>) | undefined;
		t.after(async () => {
			try { await dispose?.(); } finally { await rm(home, { recursive: true, force: true }); }
		});
		const agentDir = join(home, "agent");
		const cwd = join(home, "workspace");
		await Promise.all([mkdir(agentDir), mkdir(cwd)]);
		await writeFile(join(agentDir, "settings.json"), JSON.stringify({
			defaultProvider: "fixture", defaultModel: "fixture", compaction: { enabled: false },
		}));
		await writeFile(join(agentDir, "models.json"), JSON.stringify({ providers: { fixture: {
			baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions", apiKey: "synthetic",
			models: [{ id: "fixture", name: "Fixture", contextWindow: 8192, maxTokens: 128 }],
		} } }));
		const { runtime } = await createRosclawRuntime({
			cwd, rosclawHome: home, profile: "developer", version: "test",
			taskContext: resolveTaskContext({ rosclawHome: home, cwd, mode: "SIMULATION" }),
			...(mode === "omitted" ? {} : { toolCallPolicy: {
				visibleBudget: mode !== "hidden", visibleBudgetMode: mode === "compact" ? "compact" : "full",
			} }),
		});
		dispose = runtime.dispose;
		const run = async () => {
			const session = runtime.session;
			await session.bindExtensions({});
			if (mode !== "omitted") {
				assert.deepEqual(session.getAllTools(), []);
				session.setActiveToolsByName(["write", "process_start", "rosclaw_capabilities"]);
				assert.deepEqual(session.getActiveToolNames(), []);
			} else {
				assert.ok(session.getAllTools().some(tool => tool.name === "write"));
			}
			let requests = 0;
			const notices: string[] = [];
			const perRequestCounts: number[] = [];
			const offeredTools: string[][] = [];
			session.agent.streamFunction = (model, context) => {
				requests++;
				offeredTools.push(getCurrentTools(context.messages).map(tool => tool.name));
				const text = getCurrentSystemPrompt(context.messages);
				const notice = text.split("\n").filter(line => line.startsWith("ROSCLAW_TOOL_"));
				perRequestCounts.push(notice.length);
				notices.push(...notice);
				const useTool = requests === 1 && mode !== "omitted";
				const message: AssistantMessage = {
					role: "assistant", api: model.api, provider: model.provider, model: model.id,
					content: useTool
						? [{ type: "toolCall", id: "denied-write", name: "write", arguments: { path: "blocked.txt", content: "fixture" } }]
						: [{ type: "text", text: "finished" }],
					stopReason: useTool ? "toolUse" : "stop", timestamp: Date.now(),
					usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				};
				const stream = createAssistantMessageEventStream();
				stream.push({ type: "start", partial: message });
				stream.push({ type: "done", reason: useTool ? "toolUse" : "stop", message });
				return stream;
			};
			await session.prompt("/fixture synthetic no-tool run", { expandPromptTemplates: false });
			const last = session.messages.at(-1);
			assert.equal(last?.role, "assistant");
			assert.equal(last.stopReason, "stop", last.errorMessage);
			assert.equal(requests, mode === "omitted" ? 1 : 2);
			assert.ok(perRequestCounts.every(count => count === (mode === "full" || mode === "compact" ? 1 : 0)),
				`unexpected notice counts ${perRequestCounts}`);
			assert.equal(existsSync(join(cwd, "blocked.txt")), false);
			if (mode !== "omitted") {
				assert.deepEqual(offeredTools, [[], []]);
				const denied = session.messages.find(message => message.role === "toolResult" && message.toolCallId === "denied-write");
				assert.ok(denied?.role === "toolResult" && denied.isError);
			}
			if (mode === "full") {
				assert.match(notices[0], /^ROSCLAW_TOOL_POLICY_JSON:/);
				assert.deepEqual(JSON.parse(notices[0].slice(notices[0].indexOf(":") + 1)), {
					allowedTools: [], exactCommands: {}, maxCalls: {}, maxTotalCalls: 0,
					usedCalls: {}, usedTotal: 0, remainingCalls: {}, remainingTotal: 0,
				});
			}
			if (mode === "compact") {
				assert.match(notices[0], /^ROSCLAW_TOOL_BUDGET_COMPACT_JSON:/);
				const payload = JSON.parse(notices[0].slice(notices[0].indexOf(":") + 1));
				assert.match(payload.policyDigest, /^[a-f0-9]{64}$/);
				assert.equal(payload.usedTotal, 0);
				assert.equal(payload.remainingTotal, 0);
				assert.equal(new Set(notices).size, 1);
			}
		};
		await run();
		if (mode === "compact") {
			const original = runtime.session.sessionFile;
			assert.ok(original);
			assert.equal((await runtime.newSession()).cancelled, false);
			await run();
			assert.equal((await runtime.switchSession(original)).cancelled, false);
			assert.equal(runtime.session.sessionFile, original);
			await run();
			const entry = runtime.session.sessionManager.getEntries().find(item =>
				item.type === "message" && item.message.role === "user",
			);
			assert.ok(entry);
			assert.equal((await runtime.fork(entry.id, { position: "at" })).cancelled, false);
			assert.notEqual(runtime.session.sessionFile, original);
			await run();
		}
	});
}

test("Native exposes only allowed tools and scopes final calls across sessions", async t => {
	const home = await mkdtemp(join(tmpdir(), "rosclaw-scoped-tools-"));
	const cwd = join(home, "workspace");
	const agentDir = join(home, "agent");
	await Promise.all([mkdir(cwd), mkdir(agentDir)]);
	let close: (() => Promise<void>) | undefined;
	t.after(async () => { try { await close?.(); } finally { await rm(home, { recursive: true, force: true }); } });
	await writeFile(join(agentDir, "settings.json"), JSON.stringify({
		defaultProvider: "fixture", defaultModel: "fixture", compaction: { enabled: false },
	}));
	await writeFile(join(agentDir, "models.json"), JSON.stringify({ providers: { fixture: {
		baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions", apiKey: "synthetic",
		models: [{ id: "fixture", name: "Fixture", contextWindow: 8192, maxTokens: 128 }],
	} } }));
	const policyPath = join(home, "policy.json");
	await writeFile(policyPath, JSON.stringify({
		allowedTools: ["read", "bash"], exactPaths: { read: ["allowed.txt", "alias.txt"] },
		exactCommands: { bash: ["printf fixture"] }, maxCalls: { read: 3 }, maxTotalCalls: 2,
		visibleBudget: true, visibleBudgetMode: "compact",
	}));
	await writeFile(join(cwd, "allowed.txt"), "FIRST ALLOWED\n");
	await writeFile(join(cwd, "second.txt"), "SECOND ALLOWED\n");
	await writeFile(join(cwd, "denied.txt"), "PRIVATE FIXTURE\n");
	await symlink("second.txt", join(cwd, "alias.txt"));
	const { runtime } = await createRosclawRuntime({
		cwd, rosclawHome: home, profile: "developer", version: "test",
		taskContext: resolveTaskContext({ rosclawHome: home, cwd, mode: "SIMULATION" }),
		toolCallPolicy: loadToolCallPolicy(policyPath),
	});
	close = runtime.dispose;
	await rm(join(cwd, "alias.txt"));
	await symlink("denied.txt", join(cwd, "alias.txt"));
	const read = (id: string, path: string) => ({ type: "toolCall" as const, id, name: "read", arguments: { path } });
	const run = async (calls: NonNullable<Extract<AssistantMessage["content"][number], { type: "toolCall" }>>[]) => {
		const session = runtime.session;
		await session.bindExtensions({});
		assert.deepEqual(session.getAllTools().map(tool => tool.name).sort(), ["bash", "read"]);
		const notices: Record<string, unknown>[] = [];
		session.agent.streamFunction = (model, context) => {
			assert.deepEqual(getCurrentTools(context.messages).map(tool => tool.name).sort(), ["bash", "read"]);
			const marker = "ROSCLAW_TOOL_BUDGET_COMPACT_JSON:";
			const lines = getCurrentSystemPrompt(context.messages).split("\n").filter(line => line.startsWith(marker));
			assert.equal(lines.length, 1);
			const useTool = notices.length === 0;
			notices.push(JSON.parse(lines[0].slice(marker.length)));
			const message: AssistantMessage = {
				role: "assistant", api: model.api, provider: model.provider, model: model.id,
				content: useTool ? calls : [{ type: "text", text: "finished" }],
				stopReason: useTool ? "toolUse" : "stop", timestamp: Date.now(),
				usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			};
			const stream = createAssistantMessageEventStream();
			stream.push({ type: "start", partial: message });
			stream.push({ type: "done", reason: useTool ? "toolUse" : "stop", message });
			return stream;
		};
		await session.prompt("/fixture scoped test", { expandPromptTemplates: false });
		assert.equal(notices.length, 2);
		const results = new Map(session.messages.filter(msg => msg.role === "toolResult")
			.map(msg => [msg.toolCallId, { error: msg.isError, text: msg.content.map(c => c.type === "text" ? c.text : "").join("\n") }]));
		return { notices, results };
	};
	const first = await run([
		read("bad-path", "denied.txt"), read("retargeted", "alias.txt"),
		{ type: "toolCall", id: "bad-command", name: "bash", arguments: { command: "printf fixture " } },
		read("ok", "allowed.txt"),
	]);
	assert.match(first.results.get("bad-path")?.text ?? "", /TOOL_CALL_POLICY_PATH_DENIED/);
	assert.match(first.results.get("retargeted")?.text ?? "", /TOOL_CALL_POLICY_PATH_DENIED/);
	assert.match(first.results.get("bad-command")?.text ?? "", /TOOL_CALL_POLICY_COMMAND_DENIED/);
	assert.deepEqual(first.results.get("ok"), { error: false, text: "FIRST ALLOWED\n" });
	assert.equal(first.notices[0].remainingTotal, 2);
	assert.equal(first.notices[1].remainingTotal, 1);
	assert.equal((await runtime.newSession()).cancelled, false);
	const second = await run([read("one", "second.txt"), read("two", "allowed.txt")]);
	assert.equal(second.notices[0].remainingTotal, 1);
	assert.equal(second.notices[1].remainingTotal, 0);
	assert.equal(second.notices[0].policyDigest, first.notices[0].policyDigest);
	assert.deepEqual([...second.results.values()].map(result => result.error).sort(), [false, true]);
	assert.ok([...second.results.values()].some(result => result.text.includes("TOOL_CALL_POLICY_LIMIT_REACHED")));
});
