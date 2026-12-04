import assert from "node:assert/strict";
import { execFile, spawnSync } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import { createAssistantMessageEventStream, normalizeContext } from "@earendil-works/pi-ai";
import type { AgentSession } from "@earendil-works/pi-coding-agent";
import { ModelRequestAdmission } from "../src/harness/pi/model-request-admission.js";
import { createRosclawRuntime, type RosclawRuntime } from "../src/harness/pi/pi-runtime.js";
import { resolveTaskContext } from "../src/native/active-task-context.js";

const setting = "ROSCLAW_NATIVE_MODEL_REQUEST_ADMISSION";
const entry = fileURLToPath(new URL("../src/main.js", import.meta.url));
const policy = {
	version: 1 as const,
	lifetime: "runtime" as const,
	guarantee: "local_reservation" as const,
	inclusiveInputLimit: 28,
	outputLimit: 99,
	requestReserveInput: 8,
	requestReserveOutput: 1,
};

type Reply = "usage" | "no-usage" | "no-output-usage" | "unavailable" | "read-then-usage" | "hold";

async function nativeSession(t: TestContext, admission: typeof policy | undefined, reply: Reply = "usage") {
	let requests = 0;
	let markDispatched!: () => void;
	const firstDispatch = new Promise<void>(resolve => { markDispatched = resolve; });
	const server = createServer((req, res) => {
		req.resume();
		req.once("end", () => {
			requests++;
			markDispatched();
			if (reply === "hold") return;
			if (reply === "unavailable") {
				res.writeHead(503, { "Content-Type": "application/json" });
				res.end('{"error":{"message":"unavailable"}}');
				return;
			}
			const usage = {
				prompt_tokens: 13, prompt_tokens_details: { cached_tokens: 9 },
				...(reply === "no-output-usage" ? {} : { completion_tokens: 2 }),
			};
			const tool = reply === "read-then-usage" && requests === 1;
			const delta = tool ? { tool_calls: [{
				index: 0, type: "function", id: "read_fixture",
				function: { name: "read", arguments: '{"path":"input.txt"}' },
			}] } : { content: "fixture response" };
			const chunk = (data: object) => `data: ${JSON.stringify({
				id: "fixture", object: "chat.completion.chunk", created: 1, model: "fixture", ...data,
			})}\n\n`;
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			res.end(
				chunk({ choices: [{ index: 0, delta, finish_reason: null }] })
				+ chunk({ choices: [{ index: 0, delta: {}, finish_reason: tool ? "tool_calls" : "stop" }] })
				+ (reply === "no-usage" ? "" : chunk({ choices: [], usage }))
				+ "data: [DONE]\n\n",
			);
		});
	});
	server.listen(0, "127.0.0.1");
	t.after(() => { server.closeAllConnections(); server.close(); });
	await once(server, "listening");
	const home = await mkdtemp(join(tmpdir(), "rosclaw-model-admission-"));
	let runtime: RosclawRuntime["runtime"] | undefined;
	t.after(async () => {
		try { await runtime?.dispose(); } finally { await rm(home, { recursive: true, force: true }); }
	});
	const cwd = join(home, "workspace");
	const agentDir = join(home, "agent");
	await mkdir(cwd);
	await mkdir(agentDir);
	await writeFile(join(cwd, "input.txt"), "local fixture\n");
	const settings = join(agentDir, "settings.json");
	await writeFile(settings, JSON.stringify({
		defaultProvider: "fixture", defaultModel: "fixture",
		compaction: { enabled: false, keepRecentTokens: 1 },
		retry: { enabled: true, maxRetries: 2, baseDelayMs: 1, provider: { maxRetries: 2, maxRetryDelayMs: 10 } },
	}));
	await writeFile(join(agentDir, "models.json"), JSON.stringify({ providers: { fixture: {
		baseUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
		api: "openai-completions", apiKey: "loopback-fixture",
		models: [{ id: "fixture", name: "Fixture", contextWindow: 8192, maxTokens: 2048 }],
	} } }));
	const options = {
		cwd, rosclawHome: home, profile: "developer" as const, version: "test",
		taskContext: resolveTaskContext({ rosclawHome: home, cwd, mode: "SIMULATION" }),
		modelRequestAdmission: admission,
	};
	({ runtime } = await createRosclawRuntime(options));
	return { runtime, cwd, home, settings, firstDispatch, requestCount: () => requests };
}

async function prompt(session: AgentSession, text: string) {
	// Command-form text bypasses the mission input ledger. No bridge or robot
	// is needed to exercise the Native session and the installed SDK provider.
	await session.prompt(`/fixture ${text}`, { expandPromptTemplates: false });
	const message = session.state.messages.at(-1);
	assert.equal(message?.role, "assistant");
	return message;
}

test("real Native usage counts cache reads across SDK session replacement", async (t) => {
	const { runtime, requestCount } = await nativeSession(t, policy);
	const first = await prompt(runtime.session, "first");
	assert.equal(first.stopReason, "stop");
	assert.equal(first.usage.input, 4);
	assert.equal(first.usage.cacheRead, 9);
	assert.equal((await runtime.newSession()).cancelled, false);
	assert.equal((await prompt(runtime.session, "second")).stopReason, "stop");
	const refused = await prompt(runtime.session, "third");
	assert.equal(refused.stopReason, "error");
	assert.match(refused.errorMessage ?? "", /MODEL_REQUEST_ALLOWANCE_EXHAUSTED/);
	assert.equal(requestCount(), 2);
});

for (const reply of ["no-usage", "no-output-usage"] as const) {
	test(`the pinned SDK's ${reply} response blocks the next provider dispatch`, async (t) => {
		const { runtime, requestCount } = await nativeSession(t, policy, reply);
		assert.equal((await prompt(runtime.session, "first")).stopReason, "stop");
		const refused = await prompt(runtime.session, "second");
		assert.equal(refused.stopReason, "error");
		assert.match(refused.errorMessage ?? "", /MODEL_REQUEST_USAGE_UNKNOWN/);
		assert.equal(requestCount(), 1);
	});
}

test("real retryable provider failure dispatches once and leaves runtime usage unknown", async (t) => {
	const { runtime, requestCount, settings } = await nativeSession(t, policy, "unavailable");
	assert.equal((await prompt(runtime.session, "first")).stopReason, "error");
	assert.equal(requestCount(), 1);
	const refused = await prompt(runtime.session, "second");
	assert.match(refused.errorMessage ?? "", /MODEL_REQUEST_USAGE_UNKNOWN/);
	assert.equal(requestCount(), 1);
	assert.equal(JSON.parse(await readFile(settings, "utf8")).retry.enabled, true);
});

test("the installed SDK's manual compaction uses the runtime allowance", async (t) => {
	const { runtime, requestCount } = await nativeSession(t, { ...policy, inclusiveInputLimit: 47 });
	assert.equal((await prompt(runtime.session, "first")).stopReason, "stop");
	assert.equal((await prompt(runtime.session, "second")).stopReason, "stop");
	assert.match((await runtime.session.compact()).summary, /fixture response/);
	assert.equal(requestCount(), 4);
	const refused = await prompt(runtime.session, "third");
	assert.match(refused.errorMessage ?? "", /MODEL_REQUEST_ALLOWANCE_EXHAUSTED/);
	assert.equal(requestCount(), 4);
});

test("the installed SDK's branch summary uses the runtime allowance", async (t) => {
	const { runtime, requestCount } = await nativeSession(t, { ...policy, inclusiveInputLimit: 34 });
	const session = runtime.session;
	assert.equal((await prompt(session, "first")).stopReason, "stop");
	assert.equal((await prompt(session, "second")).stopReason, "stop");
	const firstAssistant = session.sessionManager.getBranch().find(entry => entry.type === "message"
		&& entry.message.role === "assistant");
	assert.ok(firstAssistant);
	assert.equal((await session.navigateTree(firstAssistant.id, { summarize: true })).cancelled, false);
	assert.equal(requestCount(), 3);
	assert.match((await prompt(session, "third")).errorMessage ?? "", /MODEL_REQUEST_ALLOWANCE_EXHAUSTED/);
	assert.equal(requestCount(), 3);
});

test("simultaneous SDK stream entries hold allowance before dispatch", async (t) => {
	const { runtime, requestCount } = await nativeSession(t, { ...policy, inclusiveInputLimit: 13 });
	const model = runtime.session.model;
	assert.ok(model);
	const context = normalizeContext({ messages: [{ role: "user", content: "fixture", timestamp: Date.now() }] });
	const options = { apiKey: "loopback-fixture" };
	const agent = runtime.session.agent;
	await assert.rejects(async () => agent.streamFunction(model, context, { ...options, signal: AbortSignal.abort() }),
		/MODEL_REQUEST_CANCELLED_BEFORE_DISPATCH/);
	const first = agent.streamFunction(model, context, options);
	await assert.rejects(async () => agent.streamFunction(model, context, options), /MODEL_REQUEST_ALLOWANCE_EXHAUSTED/);
	assert.equal((await (await first).result()).stopReason, "stop");
	assert.equal(requestCount(), 1);
});

test("cancelling a dispatched HTTP stream leaves further provider requests closed", { timeout: 5000 }, async (t) => {
	const { runtime, firstDispatch, requestCount } = await nativeSession(t, policy, "hold");
	const model = runtime.session.model;
	assert.ok(model);
	const agent = runtime.session.agent;
	const context = normalizeContext({ messages: [{ role: "user", content: "fixture", timestamp: Date.now() }] });
	const controller = new AbortController();
	const stream = await agent.streamFunction(model, context, { apiKey: "loopback-fixture", signal: controller.signal });
	await firstDispatch;
	controller.abort();
	await assert.rejects(async () => agent.streamFunction(model, context, { apiKey: "loopback-fixture" }),
		/MODEL_REQUEST_USAGE_UNKNOWN/);
	assert.equal((await stream.result()).stopReason, "aborted");
	assert.equal(requestCount(), 1);
});

test("aborting an unresponsive provider settles usage immediately and does not accept a later terminal", { timeout: 5000 }, async (t) => {
	const { runtime, requestCount } = await nativeSession(t, undefined);
	const model = runtime.session.model;
	assert.ok(model);
	const context = normalizeContext({ messages: [{ role: "user", content: "fixture", timestamp: Date.now() }] });
	const held = createAssistantMessageEventStream();
	const completed = await (await runtime.session.agent.streamFunction(model, context, { apiKey: "loopback-fixture" })).result();
	const admission = new ModelRequestAdmission(policy);
	let starts = 0;
	const stream = admission.wrap(() => { starts++; return held; });
	const controller = new AbortController();
	const first = await stream(model, context, { signal: controller.signal });
	controller.abort();
	await assert.rejects(async () => stream(model, context), /MODEL_REQUEST_USAGE_UNKNOWN/);
	assert.equal((await first.result()).stopReason, "aborted");
	held.push({ type: "done", reason: "stop", message: completed });
	await assert.rejects(async () => stream(model, context), /MODEL_REQUEST_USAGE_UNKNOWN/);
	assert.equal(starts, 1);
	assert.equal(requestCount(), 1);
});

test("omission preserves provider requests even when usage is absent", async (t) => {
	const { runtime, requestCount } = await nativeSession(t, undefined, "no-usage");
	assert.equal((await prompt(runtime.session, "first")).stopReason, "stop");
	assert.equal((await prompt(runtime.session, "second")).stopReason, "stop");
	assert.equal(requestCount(), 2);
});

test("the built Native entry rejects explicit bad or unsupported policies before SDK bootstrap", () => {
	const cases = [
		["{", "INVALID_MODEL_REQUEST_ADMISSION", []],
		[JSON.stringify({ ...policy, requestReserveOutput: 100 }), "INVALID_MODEL_REQUEST_ADMISSION", []],
		[JSON.stringify({ ...policy, guarantee: "strict_billing" }), "MODEL_REQUEST_BILLING_GUARANTEE_UNSUPPORTED", []],
		[JSON.stringify(policy), "MODEL_REQUEST_ADMISSION_SESSION_REQUIRED", ["--probe"]],
	] as const;
	const preload = "data:text/javascript," + encodeURIComponent(`
		import { registerHooks } from "node:module";
		registerHooks({ resolve(specifier, context, nextResolve) {
			if (specifier.includes("/harness/pi/pi-sessions.js")) throw Error("UNEXPECTED_NATIVE_BOOTSTRAP");
			return nextResolve(specifier, context);
		} });
	`);
	for (const [value, expected, args] of cases) {
		const result = spawnSync(process.execPath, ["--import", preload, entry, ...args], {
			env: { ...process.env, [setting]: value }, encoding: "utf8", timeout: 5000,
		});
		assert.ifError(result.error);
		assert.equal(result.status, 2, result.stderr);
		assert.match(result.stderr, new RegExp(expected));
		assert.doesNotMatch(result.stderr, /UNEXPECTED_NATIVE_BOOTSTRAP/);
	}
});

for (const configured of [true, false]) {
	test(`built Native CLI ${configured ? "enforces the opt-in allowance after a tool call" : "continues after a tool call by default"}`, async (t) => {
		const { cwd, home, requestCount } = await nativeSession(t, undefined, "read-then-usage");
		const env: NodeJS.ProcessEnv = { ...process.env, ROSCLAW_HOME: home, PI_CODING_AGENT_DIR: join(home, "agent") };
		if (configured) env[setting] = JSON.stringify({ ...policy, inclusiveInputLimit: 13 });
		else delete env[setting];
		const result = promisify(execFile)(process.execPath, [entry, "--print", "--message", "/fixture entry", "--workspace", cwd], {
			cwd, env, timeout: 10_000,
		});
		if (configured) {
			await assert.rejects(result, { code: 1, stderr: /MODEL_REQUEST_ALLOWANCE_EXHAUSTED/ });
			assert.equal(requestCount(), 1);
		} else {
			assert.equal((await result).stdout, "fixture response\n");
			assert.equal(requestCount(), 2);
		}
	});
}
