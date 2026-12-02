import { resolveTaskContext } from "../src/native/active-task-context.js";
import assert from "node:assert/strict";
import test from "node:test";

import { createRosclawExtension } from "../src/extension/index.js";
import type { bridgeCall } from "../src/bridge/bridge-client.js";

type Handler = (event: unknown, ctx: unknown) => Promise<unknown>;

async function collectHandlers(centerCall?: typeof bridgeCall, home = "/tmp/rh-test") {
	const handlers = new Map<string, Handler>();
	const registered = new Map<string, Handler[]>();
	const commands = new Map<string, { description?: string; handler: (args: string, ctx: unknown) => Promise<void> }>();
	const pi = {
		on(name: string, handler: Handler) {
			handlers.set(name, handler);
			registered.set(name, [...(registered.get(name) ?? []), handler]);
		},
		registerCommand(name: string, options: { description?: string; handler: (args: string, ctx: unknown) => Promise<void> }) {
			commands.set(name, options);
		},
		registerShortcut() {},
		// P0-5F：内核结果卡/冲突条目的渲染器与落盘 API（mock 空实现）。
		registerEntryRenderer() {},
		// P0-6（0901）：内核消息卡渲染器注册（mock 空实现）。
		registerMessageRenderer() {},
		appendEntry() {},
	};
	const { ActiveSessionContext } = await import("../src/session/active-context.js");
	const { AgentSessionCoordinator } = await import("../src/session/coordinator.js");
	const { SessionLeaseManager } = await import("../src/session/lease-manager.js");

	const active = new ActiveSessionContext({
		sessionId: "pi_test",
		missionId: undefined,
		contextRevision: 0,
		mode: "SIMULATION",
		profile: "developer",
		contextState: "LOADING",
		leaseState: "NONE",
		actionsAllowed: false,
	});
	const call = async () => ({ ok: false, error: "no bridge in test" });
	const coordinator = new AgentSessionCoordinator({
		rosclawHome: home,
		active,
		leaseManager: new SessionLeaseManager(home, call),
		notify: () => undefined,
		call,
	});
	const { ProductStateCenter } = await import("../src/session/state-center.js");
	const { LocaleManager } = await import("../src/i18n/locale.js");
	const center = new ProductStateCenter({
		rosclawHome: home,
		active,
		operatorSocket: `${home}/run/operatord.sock`,
		productVersion: "0.1.0",
		call: centerCall ?? call,
		operatorCallFn: async () => ({ ok: false }),
	});
	const locale = new LocaleManager(`${home}/agent`);
	const factory = createRosclawExtension({ profile: "developer", version: "0.1.0", systemPrompt: "TEST PROMPT", active, coordinator, center, locale, rosclawHome: home, taskContext: resolveTaskContext({ rosclawHome: home, cwd: "/tmp", mode: "SIMULATION" }) });
	factory(pi as never);
	return { handlers, commands, active, registered, center };
}

test("lifecycle audit uses the configured bridge without promoting kernel readiness", async () => {
	const { mkdtemp, rm } = await import("node:fs/promises");
	const { tmpdir } = await import("node:os");
	const { join } = await import("node:path");
	const { contentHash } = await import("../src/extension/event-mirror.js");
	const home = await mkdtemp(join(tmpdir(), "rosclaw-mirror-transport-"));
	const events: Array<Record<string, unknown>> = [];
	let controlUnavailable = true;
	let auditUnavailable = false;
	let statusCalls = 0;
	try {
		const { active, center, registered } = await collectHandlers(async (target, method, params) => {
			assert.equal(target, home);
			if (method === "pi.status") {
				statusCalls++;
				if (controlUnavailable) throw new Error("fixture control bridge unavailable");
				return { ok: true };
			}
			if (method === "pi.capabilities") return { ok: false };
			assert.equal(method, "pi.events.batch");
			const batch = params?.events as Array<Record<string, unknown>>;
			events.push(...batch);
			if (auditUnavailable) throw new Error("fixture audit transport unavailable");
			return { ok: true, stored: batch.length };
		}, home);
		active.patch({ sessionId: "pi_recorded", missionId: "mis_recorded" });
		await center.call("pi.capabilities");
		await assert.rejects(center.call("pi.status"), /control bridge unavailable/);
		assert.equal(center.snapshot().kernel, "UNREACHABLE");
		const content = [{ type: "text", text: "unmirrored fixture text" }];
		const event = { message: { role: "assistant", model: "fixture-model", stopReason: "stop", content } };
		for (const hook of registered.get("message_end") ?? []) await hook(event, {});

		assert.equal(events.length, 1);
		assert.equal(events[0].event_type, "message_end");
		assert.equal(events[0].pi_session_id, "pi_recorded");
		assert.equal(events[0].mission_id, "mis_recorded");
		assert.equal(events[0].content_hash, contentHash(JSON.stringify(content)));
		assert.equal(JSON.stringify(events).includes("unmirrored fixture text"), false);
		assert.equal(center.snapshot().kernel, "UNREACHABLE");
		assert.equal(active.current.actionsAllowed, false);

		controlUnavailable = false;
		await center.call("pi.status");
		const previousStatusCalls = statusCalls;
		auditUnavailable = true;
		for (const hook of registered.get("turn_end") ?? []) await hook(event, {});
		assert.equal(events.length, 2);
		assert.equal(events[1].event_type, "turn_end");
		assert.equal(center.snapshot().kernel, "READY");
		assert.equal(statusCalls, previousStatusCalls);
	} finally {
		await rm(home, { recursive: true, force: true });
	}
});

test("per-LLM Pi context hook is wired and fails closed on unavailable observations", async () => {
	const { handlers, active } = await collectHandlers();
	active.patch({ missionId: "mission", contextState: "FRESH", leaseState: "ACTIVE", contextLeaseId: "old" });
	const hook = handlers.get("context");
	assert.ok(hook);
	const result = await hook({ messages: [] }, {});
	assert.equal(active.current.actionsAllowed, false);
	assert.match(JSON.stringify(result), /each_model_request/);
});

test("Pi tool-result hook marks canonical rejection as an error without losing receipt details", async () => {
	const { handlers } = await collectHandlers();
	const hook = handlers.get("tool_result"); assert.ok(hook);
	const details = { ok: false, status: "REJECTED", error_code: "NEEDS_REPLAN", action_id: null };
	assert.deepEqual(await hook({ toolName: "rosclaw_request_action", details, isError: false }, {}), { isError: true });
	assert.deepEqual(await hook({ toolName: "propose_navigation", details, isError: false }, {}), { isError: true });
	assert.deepEqual(await hook({ toolName: "rosclaw_request_action", details: { ok: true, status: "COMPLETED" } }, {}), undefined);
	assert.deepEqual(await hook({ toolName: "rosclaw_request_action", details: { ok: false, status: "DECLINED" } }, {}), undefined);
	assert.deepEqual(await hook({ toolName: "read", details, isError: false }, {}), undefined);
	assert.deepEqual(await hook({ toolName: "bash", details: { error: "denied" }, isError: false }, {}), { isError: true });
	for (const status of ["UNKNOWN", "CANCELLED", "EXPIRED"]) {
		assert.deepEqual(await hook({ toolName: "rosclaw_request_action", details: { ok: false, status } }, {}), { isError: true });
	}
	assert.equal(details.error_code, "NEEDS_REPLAN");
});

test("parallel SDK bash results preserve call identity and exit evidence", { timeout: 5000 }, async () => {
	const { mkdtemp, readFile, rm } = await import("node:fs/promises");
	const { tmpdir } = await import("node:os");
	const { join } = await import("node:path");
	const { runAgentLoop } = await import("@earendil-works/pi-agent-core");
	const { createAssistantMessageEventStream } = await import("@earendil-works/pi-ai");
	const { SessionManager } = await import("@earendil-works/pi-coding-agent");
	const { PiHarnessSession } = await import("../src/harness/pi/pi-session-adapter.js");
	const { buildWorkspacePackTools } = await import("../src/tools/workspace-pack.js");
	const { handlers } = await collectHandlers();
	const hook = handlers.get("tool_result");
	assert.ok(hook);
	const root = await mkdtemp(join(tmpdir(), "rosclaw-parallel-tool-result-"));
	let releaseFailed!: () => void;
	const succeeded = new Promise<void>(resolve => { releaseFailed = resolve; });
	const gateTimeout = setTimeout(releaseFailed, 2000);
	let receive: (event: unknown) => void = () => {};
	try {
		const session = SessionManager.create(root, join(root, "sessions"));
		const bash = buildWorkspacePackTools({ root, bwrapPath: () => null }).find(tool => tool.name === "bash");
		assert.ok(bash);
		const adapter = new PiHarnessSession({
			sessionId: session.getSessionId(),
			subscribe(listener: typeof receive) {
				receive = listener;
				return () => { receive = () => {}; };
			},
		} as never, root);
		const collected = (async () => {
			const endings = [];
			for await (const event of adapter.events()) {
				if (event.type === "turn.started" && event.turnId === "fixture-finished") break;
				if (event.type !== "tool.completed" && event.type !== "tool.failed") continue;
				endings.push([event.callId, event.type, event.type === "tool.failed" ? event.error.code : null]);
			}
			return endings;
		})();
		const model = {
			id: "fixture", name: "fixture", api: "openai-completions", provider: "fixture",
			baseUrl: "https://invalid.local", reasoning: false, input: ["text"],
			contextWindow: 4096, maxTokens: 100, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		} as const;
		let turns = 0;
		const ends: Array<[string, boolean, unknown]> = [];
		await runAgentLoop([{ role: "user", content: "use local fixtures", timestamp: 0 }], {
			messages: [{ role: "system", content: "Local shell-result fixture", timestamp: 0 }],
			tools: [{ ...bash, execute: async (id, args, signal, update) => {
				if (id === "failed") await succeeded;
				return bash.execute(id, args, signal, update, {} as never);
			} }],
		}, {
			model: { ...model, input: ["text"] },
			convertToLlm: messages => messages as never,
			toolExecution: "parallel",
			afterToolCall: ({ toolCall, result, isError }) => hook({
				toolName: toolCall.name, toolCallId: toolCall.id, details: result.details, isError,
			}, {}) as Promise<{ isError: boolean } | undefined>,
		}, event => {
			receive(event);
			if (event.type === "tool_execution_end") {
				ends.push([event.toolCallId, event.isError, event.result.details?.exitCode]);
				if (event.toolCallId === "succeeded") releaseFailed();
			}
			if (event.type === "message_end" && (event.message.role === "user"
				|| event.message.role === "assistant" || event.message.role === "toolResult")) {
				session.appendMessage(event.message);
			}
		}, undefined, () => {
			const first = turns++ === 0;
			const reason = first ? "toolUse" : "stop";
			const stream = createAssistantMessageEventStream();
			stream.push({ type: "done", reason, message: {
				role: "assistant", api: model.api, provider: model.provider, model: model.id,
				content: first ? [
					{ type: "toolCall", id: "failed", name: "bash", arguments: { command: "exit 7" } },
					{ type: "toolCall", id: "succeeded", name: "bash", arguments: { command: "printf ok" } },
				] : [{ type: "text", text: "fixture done" }],
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
					cost: { ...model.cost, total: 0 } }, stopReason: reason, timestamp: 0,
			} });
			return stream;
		});
		receive({ type: "turn_start", turnId: "fixture-finished" });
		assert.deepEqual(await collected, [
			["succeeded", "tool.completed", null],
			["failed", "tool.failed", "TOOL_EXECUTION_FAILED"],
		]);
		assert.deepEqual(ends, [["succeeded", false, 0], ["failed", true, 7]]);
		const entries = (await readFile(session.getSessionFile()!, "utf8")).trim().split("\n").map(line => JSON.parse(line));
		const persisted = entries.filter(entry => entry.message?.role === "toolResult").map(({ message }) =>
			[message.toolCallId, message.isError, message.details.exitCode]);
		assert.deepEqual(persisted.sort(), [["failed", true, 7], ["succeeded", false, 0]]);
	} finally {
		clearTimeout(gateTimeout);
		releaseFailed();
		receive({ type: "turn_start", turnId: "fixture-finished" });
		await rm(root, { recursive: true, force: true });
	}
});

test("user_bash is fully replaced by a policy refusal (PNA-0 safety)", async () => {
	const { handlers } = await collectHandlers();
	const handler = handlers.get("user_bash");
	assert.ok(handler, "user_bash handler must be registered");
	const result = (await handler({}, {})) as {
		result: { output: string; exitCode: number };
	};
	assert.equal(result.result.exitCode, 1);
	assert.match(result.result.output, /disabled by ROSClaw policy/);
});

test("session lifecycle hooks registered (fork veto point)", async () => {
	const { handlers } = await collectHandlers();
	assert.ok(handlers.get("session_start"), "session_start");
	assert.ok(handlers.get("session_before_fork"), "session_before_fork");
});


test("headless start bootstraps real status without UI access", async () => {
    const {registered, center} = await collectHandlers();
    let bootstraps = 0, probes = 0;
    center.bootstrap = async () => { bootstraps++; };
    center.probeOperator = async () => { probes++; return "UNKNOWN" as never; };
    const ctx = {hasUI:false, isIdle:() => true,
        sessionManager:{getSessionId:() => "pi_test"},
        ui:new Proxy({}, {get() { throw Error("Headless startup used UI"); }})};
    // All startup hooks are registered by the real extension factory.
    for (const handler of registered.get("session_start") ?? []) await handler({reason:"startup"},ctx);
    assert.equal(bootstraps, 1);
    assert.equal(probes, 1);
    for (const handler of registered.get("session_shutdown") ?? []) await handler({},ctx);
});
