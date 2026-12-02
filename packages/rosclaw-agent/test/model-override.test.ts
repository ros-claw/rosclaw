import assert from "node:assert/strict";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { SessionManager } from "@earendil-works/pi-coding-agent";

import { forkPiSessionForOverride, resolveExplicitModel } from "../src/harness/pi/pi-model-override.js";
import { findRecentPiSessionPath } from "../src/harness/pi/pi-sessions.js";
import { TranscriptWriter } from "../src/harness/pi/transcript-writer.js";

for (const legacy of [false, true]) test(`private model fork preserves ${legacy ? "legacy" : "current"} source bytes`, async () => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-model-override-"));
	const agent = join(root, "agent");
	const sessions = join(agent, "sessions");
	mkdirSync(sessions, { recursive: true });
	const writer = new TranscriptWriter();
	const originalWriter = new TranscriptWriter();
	const fetch = globalThis.fetch;
	let requests = 0;
	globalThis.fetch = async () => { requests++; throw new Error("TEST_NETWORK_FORBIDDEN"); };
	try {
		const models = join(agent, "models.json");
		const auth = join(agent, "auth.json");
		writeFileSync(auth, JSON.stringify({ source: { type: "api_key", key: "synthetic-only" } }), { mode: 0o600 });
		const authBefore = readFileSync(auth);
		writeFileSync(models, JSON.stringify({ providers: {
			source: { baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions", apiKey: "synthetic-only",
				models: [{ id: "original", name: "Original", contextWindow: 8192, maxTokens: 128 }] },
			target: { baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions", apiKey: "synthetic-only",
				models: [{ id: "override", name: "Override", contextWindow: 8192, maxTokens: 128 }] },
			noauth: { baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions",
				models: [{ id: "known", name: "Known", contextWindow: 8192, maxTokens: 128 }] },
		} }));
		const source = SessionManager.create(root, sessions);
		source.appendModelChange("source", "original");
		source.appendThinkingLevelChange("off");
		const user = source.appendMessage({ role: "user", content: "kept synthetic input", timestamp: 1 });
		if (!legacy) {
			source.appendMessage({ role: "user", content: "discarded sibling", timestamp: 2 });
			source.branch(user);
		}
		source.appendMessage({
			role: "assistant", api: "openai-completions", provider: "source", model: "original",
			content: [{ type: "text", text: "inert synthetic response" }], stopReason: "stop", timestamp: 3,
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		});
		source.appendCustomEntry("legacy-authority", { token: "synthetic authority marker" });
		source.appendCustomMessageEntry("legacy-authority", "synthetic custom message", false);
		const path = source.getSessionFile()!;
		const entries = readFileSync(path, "utf8").trimEnd().split("\n").map(line => JSON.parse(line));
		if (legacy) {
			entries[0].version = 1;
			for (const line of entries.slice(1)) { delete line.id; delete line.parentId; }
		}
		// Opening either version through Pi would add a missing final newline.
		writeFileSync(path, entries.map(entry => JSON.stringify(entry)).join("\n"));
		chmodSync(path, 0o400);
		const before = readFileSync(path);
		const beforeStat = statSync(path);
		const modelConfig = readFileSync(models);

		await assert.rejects(resolveExplicitModel(agent, "developer", "unknown", "override"), /UNKNOWN_MODEL_PROVIDER/);
		await assert.rejects(resolveExplicitModel(agent, "developer", "target", "unknown"), /UNKNOWN_MODEL_TARGET/);
		await assert.rejects(resolveExplicitModel(agent, "developer", "noauth", "known"), /MODEL_AUTH_UNAVAILABLE/);
		const selection = await resolveExplicitModel(agent, "developer", "target", "override");
		assert.equal(findRecentPiSessionPath(root, sessions), path);
		assert.deepEqual(readFileSync(path), before);
		originalWriter.claim(path);
		assert.throws(() => forkPiSessionForOverride(path, sessions, agent, writer, selection), /SESSION_IN_USE/);
		assert.equal(readdirSync(sessions).filter(entry => entry.endsWith(".jsonl")).length, 1);
		originalWriter.releaseExcept();

		const result = forkPiSessionForOverride(path, sessions, agent, writer, selection);
		const forkFile = result.session.getSessionFile()!;
		assert.equal(result.sourceId, source.getSessionId());
		assert.notEqual(result.session.getSessionId(), result.sourceId);
		assert.equal(result.session.getHeader()?.parentSession, realpathSync(path));
		assert.equal(statSync(forkFile).mode & 0o777, 0o600);
		assert.deepEqual(result.session.buildSessionContext().model, { provider: "target", modelId: "override" });
		const forkBytes = readFileSync(forkFile, "utf8");
		assert.match(forkBytes, /kept synthetic input/);
		assert.doesNotMatch(forkBytes, /discarded sibling|synthetic authority marker|synthetic custom message/);
		assert.deepEqual(readFileSync(path), before);
		assert.equal(statSync(path).mtimeMs, beforeStat.mtimeMs);
		assert.deepEqual(readFileSync(models), modelConfig);
		assert.deepEqual(readFileSync(auth), authBefore);
		assert.deepEqual(source.buildSessionContext().model, { provider: "source", modelId: "original" });
		assert.throws(() => originalWriter.claim(forkFile), /SESSION_IN_USE/);
		assert.equal(requests, 0);
	} finally {
		globalThis.fetch = fetch;
		originalWriter.releaseExcept();
		writer.releaseExcept();
		rmSync(root, { recursive: true, force: true });
	}
});
