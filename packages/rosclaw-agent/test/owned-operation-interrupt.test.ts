import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtempSync, mkdirSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createRosclawExtension } from "../src/extension/index.js";
import { OwnedOperationInterrupt } from "../src/native/owned-operation-interrupt.js";

test("an assistant abort event does not request daemon cancellation", async () => {
	const handlers: Array<(event: unknown) => Promise<unknown>> = [];
	const calls: string[] = [];
	const pi = {
		on: (name: string, handler: (typeof handlers)[number]) => {
			if (name === "message_end") handlers.push(handler);
		},
		registerCommand() {}, registerShortcut() {}, registerTool() {},
		registerMessageRenderer() {}, registerEntryRenderer() {},
	};
	createRosclawExtension({
		profile: "developer", version: "test", systemPrompt: "", rosclawHome: "/tmp",
		active: { current: { missionId: "mission", sessionId: "session", mode: "SIMULATION" } },
		center: {
			async call(method: string) {
				calls.push(method);
				return { ok: true, operations_cancelled: 1 };
			},
			snapshot: () => ({}), noteWorkspace() {}, noteProviderOk() {},
		},
		locale: { effective: "en" }, coordinator: {},
		taskContext: { workspaceRoot: "/tmp", workspaceSource: "default" },
	} as never)(pi as never);
	assert.ok(handlers.length > 0);
	for (const handler of handlers) {
		await handler({ message: { role: "assistant", stopReason: "aborted" } });
	}
	assert.deepEqual(calls, []);
});

for (const report of [
	{ operations_cancelled: 0, operations_cancel_unconfirmed: 1, reconciliation_required: true },
	{ operations_cancelled: 0, operations_cancelling: 1, reconciliation_required: true },
]) {
	test("receipt-bound interrupt reports unconfirmed results honestly", async (t) => {
		const home = mkdtempSync(join(tmpdir(), "owned-cancel-"));
		mkdirSync(join(home, "run"));
		const calls: unknown[] = [];
		const server = createServer((socket) => {
			let input = "";
			socket.on("data", (chunk) => {
				input += chunk.toString();
				if (!input.endsWith("\n")) return;
				const { method, params: { token: _token, ...receipt } } = JSON.parse(input);
				calls.push({ method, receipt });
				socket.end(`${JSON.stringify({ ok: true, ...report })}\n`);
			});
		});
		t.after(() => { server.close(); rmSync(home, { recursive: true, force: true }); });
		server.listen(join(home, "run", "pi-bridge.sock"));
		await once(server, "listening");
		const owned = new OwnedOperationInterrupt(home, () => ({ missionId: "m", sessionId: "s" }));
		const notices: Array<{ text: string; level: string }> = [];
		owned.acceptInput(owned.beginInput(), { mission_id: "m", pi_session_id: "s", turn_id: "t" },
			(text, level) => notices.push({ text, level }));
		const turn = owned.currentTurn();
		assert.ok(turn);
		const receipt = { ...turn, operation_id: "op", task_id: "task", idempotency_key: "idem" };
		owned.record(turn, "idem", receipt);
		owned.interrupt();
		owned.interrupt();
		owned.finishTurn();
		await owned.drain();
		assert.deepEqual(calls, [{ method: "pi.op.cancel_owned", receipt }]);
		assert.deepEqual(notices, [{ text: "后台操作 op 的取消结果待确认", level: "warning" }]);
	});
}
