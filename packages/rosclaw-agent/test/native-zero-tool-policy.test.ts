import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createAssistantMessageEventStream, getCurrentSystemPrompt, getCurrentTools, type AssistantMessage } from "@earendil-works/pi-ai";

import { createRosclawRuntime } from "../src/harness/pi/pi-runtime.js";
import { resolveTaskContext } from "../src/native/active-task-context.js";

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
