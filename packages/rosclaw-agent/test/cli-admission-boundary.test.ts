import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

test("explicit tool policy fails before the unsupported Native runtime initializes", () => {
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
	for (const flags of [["--tool-call-policy", "fixture.json"], ["--tool-call-policy=fixture.json"]]) {
		const result = spawnSync(process.execPath, ["--import", preload, entry, ...flags], {
			encoding: "utf8", timeout: 5000,
		});
		assert.ifError(result.error);
		assert.equal(result.status, 2, result.stderr);
		assert.match(result.stderr, /TOOL_CALL_POLICY_UNSUPPORTED/);
		assert.doesNotMatch(result.stderr, /UNEXPECTED_NATIVE_BOOTSTRAP/);
	}
});
