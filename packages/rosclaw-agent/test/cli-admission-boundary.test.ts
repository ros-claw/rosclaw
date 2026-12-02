import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

test("unsupported tool policy fails before the Native runtime initializes", (t) => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-unsupported-tool-policy-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const path = join(root, "policy.json");
	writeFileSync(path, JSON.stringify({ allowedTools: ["read"] }));
	const entry = fileURLToPath(new URL("../src/main.js", import.meta.url));
	const importGuard = `
		import { registerHooks } from "node:module";
		registerHooks({ resolve(specifier, context, nextResolve) {
			if (specifier.includes("/harness/pi/")) {
				throw new Error("UNEXPECTED_NATIVE_BOOTSTRAP");
			}
			return nextResolve(specifier, context);
		} });
	`;
	const preload = "data:text/javascript," + encodeURIComponent(importGuard);
	for (const flags of [["--tool-call-policy", path], [`--tool-call-policy=${path}`]]) {
		const result = spawnSync(process.execPath, ["--import", preload, entry, ...flags], {
			encoding: "utf8", timeout: 5000,
		});
		assert.ifError(result.error);
		assert.equal(result.status, 2, result.stderr);
		assert.match(result.stderr, /TOOL_CALL_POLICY_UNSUPPORTED/);
		assert.doesNotMatch(result.stderr, /UNEXPECTED_NATIVE_BOOTSTRAP/);
	}
});

test("explicit zero-tool policy is recognized before the model-only probe", (t) => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-zero-tool-policy-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const path = join(root, "policy.json");
	writeFileSync(path, JSON.stringify({ allowedTools: [], visibleBudget: true, visibleBudgetMode: "compact" }));
	const entry = fileURLToPath(new URL("../src/main.js", import.meta.url));
	const result = spawnSync(process.execPath, [entry, "--tool-call-policy", path, "--probe"], {
		encoding: "utf8", timeout: 5000, env: { ...process.env, ROSCLAW_HOME: root, PI_OFFLINE: "1" },
	});
	assert.ifError(result.error);
	assert.equal(result.status, 2, result.stderr);
	assert.match(result.stderr, /TOOL_CALL_POLICY_SESSION_REQUIRED/);
});
