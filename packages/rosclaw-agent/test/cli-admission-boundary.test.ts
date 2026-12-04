import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { loadToolCallPolicy } from "../src/native/tool-call-policy.js";

test("unsupported tool policy fails before the Native runtime initializes", (t) => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-unsupported-tool-policy-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const path = join(root, "policy.json");
	writeFileSync(path, JSON.stringify({ allowedTools: ["unknown_tool"] }));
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
	const input = [path];
	if (process.platform === "linux" || process.platform === "darwin") {
		const alias = join(root, "alias.json");
		symlinkSync("policy.json", alias);
		input.push(alias);
	}
	for (const candidate of input) {
		const result = spawnSync(process.execPath, [entry, "--tool-call-policy", candidate, "--probe"], {
			encoding: "utf8", timeout: 5000, env: { ...process.env, ROSCLAW_HOME: root, PI_OFFLINE: "1" },
		});
		assert.ifError(result.error);
		assert.equal(result.status, 2, result.stderr);
		assert.match(result.stderr, /TOOL_CALL_POLICY_SESSION_REQUIRED/);
	}
});

test("Native rejects oversized and malformed tool policy files", t => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-invalid-tool-policy-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const path = join(root, "policy.json");
	const entry = fileURLToPath(new URL("../src/main.js", import.meta.url));
	const valid = '{"allowedTools": []}';
	for (const [document, expected] of [
		[valid.padEnd(4096, " "), /TOOL_CALL_POLICY_SESSION_REQUIRED/],
		[valid.padEnd(4097, " "), /INVALID_TOOL_CALL_POLICY/],
		['{"allowedTools":', /INVALID_TOOL_CALL_POLICY/],
	] as const) {
		writeFileSync(path, document);
		const result = spawnSync(process.execPath, [entry, "--tool-call-policy", path, "--probe"], {
			encoding: "utf8", timeout: 5000,
		});
		assert.ifError(result.error);
		assert.equal(result.status, 2, result.stderr);
		assert.match(result.stderr, expected);
	}
});

test("Native accepts exact safe integer limits and unique JSON keys", t => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-exact-tool-policy-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const path = join(root, "policy.json");
	for (const number of ["0", "-0", "0e-999", "-0.00E+999999999999999999999"]) {
		writeFileSync(path, `{"allowedTools":[],"maxTotalCalls":${number}}`);
		assert.deepEqual(loadToolCallPolicy(path), { visibleBudget: false, visibleBudgetMode: "full" });
	}
	writeFileSync(path, '{"allowedTools":["read"],"maxCalls":{"read":20e-1},"maxTotalCalls":3.00}');
	const positive = loadToolCallPolicy(path);
	assert.ok("allowedTools" in positive);
	assert.deepEqual(positive.maxCalls, { read: 2 });
	assert.equal(positive.maxTotalCalls, 3);
	for (const [document, expected] of [
		['{"allowedTools":[],"maxTotalCalls":1e-999}', /TOOL_CALL_POLICY_UNSUPPORTED/],
		['{"allowedTools":[],"maxTotalCalls":-0.0001E-999}', /TOOL_CALL_POLICY_UNSUPPORTED/],
		['{"allowedTools":[],"maxTotalCalls":false}', /TOOL_CALL_POLICY_UNSUPPORTED/],
		['{"allowedTools":["read"],"maxCalls":{"read":0.99999999999999999}}', /TOOL_CALL_POLICY_UNSUPPORTED/],
		['{"allowedTools":["read"],"maxTotalCalls":9007199254740992}', /TOOL_CALL_POLICY_UNSUPPORTED/],
		['{"allowedTools":["read"],"exactPaths":{"read":["../target"]}}', /TOOL_CALL_POLICY_UNSUPPORTED/],
		[JSON.stringify({ allowedTools: ["bash"], exactCommands: { bash: ["printf fixture\\ "] } }), /TOOL_CALL_POLICY_UNSUPPORTED/],
		[JSON.stringify({ allowedTools: ["process_start"], exactCommands: { process_start: ["printf fixture\u0085"] } }), /TOOL_CALL_POLICY_UNSUPPORTED/],
		[String.raw`{"allowedTools":[],"maxTotalCalls":1,"ma\u0078TotalCalls":0}`, /INVALID_TOOL_CALL_POLICY/],
		['{"allowedTools":["read"],"allowedTools":[]}', /INVALID_TOOL_CALL_POLICY/],
	] as const) {
		writeFileSync(path, document);
		assert.throws(() => loadToolCallPolicy(path), expected);
	}
});

test("Native rejects a tool policy replaced by a FIFO before open", {
	skip: process.platform !== "linux" && process.platform !== "darwin",
}, t => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-policy-fd-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const path = join(root, "policy.json");
	const replacement = join(root, "replacement");
	writeFileSync(path, '{"allowedTools": []}');
	const fifo = spawnSync("mkfifo", [replacement], { encoding: "utf8", timeout: 5000 });
	assert.ifError(fifo.error);
	assert.equal(fifo.status, 0, fifo.stderr);
	const entry = fileURLToPath(new URL("../src/main.js", import.meta.url));
	const swapBeforeOpen = `
		import fs from "node:fs";
		import { syncBuiltinESMExports } from "node:module";
		const { POLICY_FIXTURE_PATH: target, POLICY_FIXTURE_REPLACEMENT: replacement } = process.env;
		let replaced = false;
		for (const name of ["realpathSync", "statSync"]) {
			const original = fs[name];
			fs[name] = Object.assign(function (path, ...args) {
				const result = original.call(this, path, ...args);
				if (path === target && !replaced) {
					fs.renameSync(replacement, target);
					replaced = true;
				}
				return result;
			}, original);
		}
		syncBuiltinESMExports();
	`;
	const preload = "data:text/javascript," + encodeURIComponent(swapBeforeOpen);
	const result = spawnSync(process.execPath, ["--import", preload, entry, "--tool-call-policy", path, "--probe"], {
		encoding: "utf8", timeout: 5000,
		env: { ...process.env, POLICY_FIXTURE_PATH: path, POLICY_FIXTURE_REPLACEMENT: replacement },
	});
	assert.ifError(result.error);
	assert.equal(result.status, 2, result.stderr);
	assert.match(result.stderr, /INVALID_TOOL_CALL_POLICY/);
});

test("built Native refuses exact delivery when agentd has not confirmed its scope", t => {
	const root = mkdtempSync(join(tmpdir(), "rosclaw-delivery-policy-"));
	t.after(() => rmSync(root, { recursive: true, force: true }));
	const policy = join(root, "policy.json");
	writeFileSync(policy, JSON.stringify({
		allowedTools: ["rosclaw_deliver"], exactPaths: { rosclaw_deliver: ["fixture.txt"] },
	}));
	const entry = fileURLToPath(new URL("../src/main.js", import.meta.url));
	const result = spawnSync(process.execPath, [entry, "--print", "--message", "/fixture",
		"--workspace", root, "--tool-call-policy", policy], {
		env: { ...process.env, ROSCLAW_HOME: root, PI_OFFLINE: "1" }, encoding: "utf8", timeout: 5000,
	});
	assert.ifError(result.error);
	assert.equal(result.status, 2, result.stderr);
	assert.match(result.stderr, /ARTIFACT_DELIVERY_SCOPE_UNAVAILABLE/);
});
