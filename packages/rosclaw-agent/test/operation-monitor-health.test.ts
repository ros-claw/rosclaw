import assert from "node:assert/strict";
import test from "node:test";

import { OperationWatcher } from "../src/native/operation-watcher.js";

const operationId = "op_test";
const taskId = "task_test";
const progressKey = `op:${operationId}`;
const healthKey = `monitor:task:${taskId}`;
const pendingKey = `monitor:pending:${operationId}`;

function fixture(call: (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>) {
	const widgets = new Map<string, string[]>();
	const messages: unknown[] = [];
	const notifications: string[] = [];
	let now = 0;
	const deps = {
		call,
		now: () => now,
		sink: () => ({
			isIdle: true,
			api: { sendMessage: (message: unknown) => { messages.push(message); } },
			notify: (message: string) => { notifications.push(message); },
			setWidget: (key: string, lines: string[] | undefined) => {
				if (lines) widgets.set(key, lines);
				else widgets.delete(key);
			},
		}),
	};
	const watcher = new OperationWatcher(deps);
	return {
		watcher, widgets, messages, notifications,
		tick: () => (watcher as unknown as { tick(): Promise<void> }).tick(),
		setTime: (value: number) => { now = value; },
		health: (key = healthKey) => widgets.get(key)?.[0] ?? "",
	};
}

test("operation monitor reports observation age and resumes from the bridge cursor", async () => {
	const cursors: number[] = [];
	const events = [
		{ seq: 8, event_type: "operation.output", operation_id: operationId, payload: { text: "one line" } },
	];
	let availability: "connected" | "disconnected" | "invalid" = "connected";
	const f = fixture(async (method, params) => {
		if (method === "pi.op.get") return { ok: true, operation: { task_id: taskId, state: "RUNNING" } };
		assert.equal(method, "pi.kernel.events");
		// The production Python bridge reads after_seq in pi.kernel.events.
		const cursor = Number(params.after_seq ?? 0);
		cursors.push(cursor);
		if (availability === "disconnected") throw new Error("private socket path");
		if (availability === "invalid") return { ok: false, events: [] };
		return { ok: true, events: events.filter(event => event.seq > cursor) };
	});
	f.watcher.track(operationId);
	await f.tick();
	assert.match(f.health(), /monitor connected\/observation received/);
	assert.match(f.widgets.get(progressKey)?.[0] ?? "", /one line/);

	availability = "disconnected";
	f.setTime(2000);
	await f.tick();
	assert.match(f.health(), /monitor unavailable.*2 seconds ago.*worker state unknown/);
	assert.doesNotMatch(f.health(), /private socket path/);

	availability = "invalid";
	f.setTime(4000);
	await f.tick();
	assert.match(f.health(), /monitor unavailable.*4 seconds ago/);

	availability = "connected";
	f.setTime(6000);
	await f.tick();
	assert.match(f.health(), /monitor connected\/no new output.*0 seconds ago.*worker state unknown/);
	availability = "disconnected";
	f.setTime(8000);
	await f.tick();
	assert.match(f.health(), /monitor unavailable.*2 seconds ago/);
	assert.deepEqual(cursors, [0, 8, 8, 8, 8]);
	assert.match(f.widgets.get(progressKey)?.[0] ?? "", /one line/);
	assert.deepEqual(f.messages, []);
	assert.deepEqual(f.notifications, []);
});

test("an unresolved operation displays monitor availability and retires that widget", async () => {
	let resolved = false;
	let terminal = false;
	const f = fixture(async (method) => {
		if (method === "pi.op.get") {
			return resolved ? { ok: true, operation: { task_id: taskId, state: "RUNNING" } }
				: { ok: false, operation: null };
		}
		if (method === "pi.kernel.get") return { task: { state: "RUNNING" } };
		assert.equal(method, "pi.kernel.events");
		return { ok: true, events: terminal ? [
			{ seq: 1, event_type: "operation.completed", operation_id: operationId, payload: { state: "SUCCEEDED" } },
		] : [] };
	});
	f.watcher.track(operationId);
	await f.tick();
	assert.match(f.health(pendingKey), /monitor unavailable.*no successful observation yet/);
	resolved = true;
	await f.tick();
	assert.equal(f.widgets.has(pendingKey), false);
	assert.match(f.health(), /monitor connected/);
	terminal = true;
	await f.tick();
	assert.equal(f.widgets.has(healthKey), false);
	assert.equal(f.messages.length, 1);
});

test("shutdown clears monitor widgets and discards a reply from an earlier start", async () => {
	let release!: (reply: Record<string, unknown>) => void;
	let calls = 0;
	const delayed = new Promise<Record<string, unknown>>(resolve => { release = resolve; });
	const f = fixture(async () => {
		calls++;
		return calls === 2 ? delayed : { ok: true, events: [] };
	});
	f.watcher.trackTask(taskId);
	await f.tick();
	assert.match(f.health(), /monitor connected/);
	const pending = f.tick();
	await Promise.resolve();
	assert.equal(calls, 2);
	f.watcher.stop();
	assert.equal(f.widgets.has(healthKey), false);
	f.watcher.start();
	try {
		release({ ok: true, events: [] });
		await pending;
		assert.equal(f.widgets.has(healthKey), false);
		await f.tick();
		assert.match(f.health(), /monitor connected/);
	} finally {
		f.watcher.stop();
	}
});
