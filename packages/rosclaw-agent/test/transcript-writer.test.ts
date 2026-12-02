import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { AgentSessionRuntime } from "@earendil-works/pi-coding-agent";

test("Native recorder owns an open, switch and fork until the relevant session closes", async () => {
	const home = mkdtempSync(join(tmpdir(), "rosclaw-transcript-"));
	const agentDir = join(home, "agent");
	const sessionDir = join(agentDir, "sessions");
	mkdirSync(sessionDir, { recursive: true });
	process.env.ROSCLAW_HOME = home;
	process.env.PI_CODING_AGENT_DIR = agentDir;
	process.env.PI_OFFLINE = "1";
	const seed = (name: string, cwd = home) => {
		const path = join(sessionDir, `${name}.jsonl`);
		const timestamp = new Date().toISOString();
		const entries = [
			{ type: "session", version: 3, id: name, timestamp, cwd },
			{ type: "message", id: "user", parentId: null, timestamp,
				message: { role: "user", content: "offline fixture", timestamp: 1 } },
			{ type: "message", id: "assistant", parentId: "user", timestamp,
				message: { role: "assistant", api: "openai-completions", provider: "fixture", model: "fixture",
					stopReason: "stop", timestamp: 2, content: [{ type: "text", text: "fixture" }] } },
		];
		writeFileSync(path, entries.map(entry => JSON.stringify(entry)).join("\n") + "\n");
		return path;
	};
	const first = seed("first");
	const second = seed("second");
	const missingCwd = seed("missing", join(home, "missing"));
	const sidecar = (path: string) => `${path}.owner.json`;
	let initial: AgentSessionRuntime | undefined;
	try {
		const { createRosclawRuntime } = await import("../src/harness/pi/pi-runtime.js");
		const { createPiBackend } = await import("../src/harness/pi/pi-backend.js");
		const { listAllPiSessions, openPiSession } = await import("../src/harness/pi/pi-sessions.js");
		const { TranscriptWriter } = await import("../src/harness/pi/transcript-writer.js");
		const { resolveTaskContext } = await import("../src/native/active-task-context.js");
		const taskContext = resolveTaskContext({ rosclawHome: home, cwd: home, mode: "SIMULATION" });
		const existedAtFirstReservation = new Map<string, boolean>();
		class ObservedWriter extends TranscriptWriter {
			override claim(path: string): string {
				if (!existedAtFirstReservation.has(path)) existedAtFirstReservation.set(path, existsSync(path));
				return super.claim(path);
			}
		}
		const resumeDirect = async (path: string) => {
			const transcriptWriter = new ObservedWriter();
			return (await createRosclawRuntime({
				cwd: home, rosclawHome: home, profile: "developer", version: "fixture", taskContext,
				sessionManager: openPiSession(path, sessionDir, transcriptWriter), transcriptWriter,
			})).runtime;
		};
		const runtime = await resumeDirect(first);
		initial = runtime;
		const backend = createPiBackend();
		const ref = (nativeRef: string) => ({ backendId: backend.backendId, nativeRef });
		const firstBytes = readFileSync(first);
		assert.equal((await listAllPiSessions(sessionDir)).find(item => item.id === "first")?.path, first);
		const link = join(sessionDir, "alias.jsonl");
		symlinkSync(first, link);
		await assert.rejects(backend.resume(ref("first")), /SESSION_IN_USE/);
		assert.throws(() => openPiSession(link, sessionDir, new TranscriptWriter()), /SESSION_IN_USE/);
		assert.deepEqual(readFileSync(first), firstBytes);

		const activeSecond = await backend.resume(ref("second"));
		try {
			const secondBytes = readFileSync(second);
			await assert.rejects(runtime.renameSessionFile(second, "blocked rename"), /SESSION_IN_USE/);
			await assert.rejects(runtime.switchSession(second), /SESSION_IN_USE/);
			assert.equal(runtime.session.sessionFile, first);
			assert.deepEqual(readFileSync(second), secondBytes);
		} finally {
			await activeSecond.close();
		}
		await assert.rejects(activeSecond.setThinking("low"), /HARNESS_SESSION_CLOSED/);
		await runtime.renameSessionFile(second, "recorded rename");
		assert.equal(existsSync(sidecar(second)), false);
		assert.equal((await listAllPiSessions(sessionDir)).find(item => item.path === second)?.name, "recorded rename");
		await runtime.renameSessionFile(link, "rename current session");
		assert.equal(runtime.session.sessionManager.getSessionName(), "rename current session");
		await assert.rejects(runtime.switchSession(missingCwd), /working directory|does not exist/i);
		assert.equal(runtime.session.sessionFile, first);
		assert.equal(existsSync(sidecar(missingCwd)), false);
		assert.equal((await runtime.switchSession(link)).cancelled, false);
		assert.equal(existsSync(sidecar(first)), true);
		assert.equal((await runtime.switchSession(second)).cancelled, false);
		assert.equal(existsSync(sidecar(first)), false);
		assert.equal(existsSync(sidecar(second)), true);

		assert.equal((await runtime.fork("assistant", { position: "at" })).cancelled, false);
		const branch = runtime.session.sessionFile;
		assert.ok(branch && existsSync(branch));
		assert.notEqual(branch, second);
		assert.equal(existedAtFirstReservation.get(branch), false);
		assert.equal(existsSync(sidecar(second)), false);
		const branchBytes = readFileSync(branch);
		await assert.rejects(backend.resume(ref(runtime.session.sessionId)), /SESSION_IN_USE/);
		assert.deepEqual(readFileSync(branch), branchBytes);
		await runtime.dispose();
		assert.equal(existsSync(sidecar(branch)), false);
		const resumedBranch = await backend.resume(ref(runtime.session.sessionId));
		await resumedBranch.close();

		const failedClose = await resumeDirect(first);
		failedClose.session.abort = async () => { throw new Error("fixture abort unconfirmed"); };
		const closing = failedClose.dispose();
		assert.equal(failedClose.dispose(), closing);
		await assert.rejects(closing, /fixture abort unconfirmed/);
		const claim = readFileSync(sidecar(first));
		await assert.rejects(backend.resume(ref("first")), /SESSION_IN_USE/);
		assert.deepEqual(readFileSync(sidecar(first)), claim);
		failedClose.session.dispose();
	} finally {
		await initial?.dispose();
		rmSync(home, { recursive: true, force: true });
	}
});
