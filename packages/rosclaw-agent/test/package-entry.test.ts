import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";

import pkg from "../package.json" with { type: "json" };

test("package bin entry exists and dist is built", () => {
	const bin = pkg.bin["rosclaw-agent"];
	assert.ok(bin, "bin.rosclaw-agent must be declared");
	assert.ok(existsSync(join(import.meta.dirname, "..", "..", bin)), `${bin} must exist after build`);
});

test("pi dependencies are exactly pinned (no ^ ranges)", () => {
	// W08：pi 单源版本——deps/overrides 全部钉同一版本（0.85.1→1.3.0
	// 升级走 pi_upgrade_candidate.sh + 契约层验证后改这里）。
	const PI_PIN = "1.3.0";
	for (const [name, version] of Object.entries(pkg.dependencies)) {
		assert.ok(!version.startsWith("^") && !version.startsWith("~"), `${name} must be exact-pinned`);
		assert.equal(version, PI_PIN, `${name} must be ${PI_PIN}`);
	}
	for (const name of Object.keys(pkg.dependencies)) {
		assert.equal(new Map(Object.entries(pkg.overrides)).get(name), PI_PIN);
	}
});

test("cross-spawn uses the patched 7.1.2 release in the installed closure", () => {
	assert.equal(new Map(Object.entries(pkg.overrides)).get("cross-spawn"), "7.1.2");
	const lock = JSON.parse(readFileSync(join(import.meta.dirname, "..", "..", "package-lock.json"), "utf8"));
	const resolved = Object.entries(lock.packages as Record<string, { version?: string }>)
		.filter(([path]) => path.endsWith("/cross-spawn"));
	assert.ok(resolved.length > 0);
	for (const [path, dependency] of resolved) assert.equal(dependency.version, "7.1.2", path);
});

test("node engine floor matches Pi requirement", () => {
	assert.equal(pkg.engines.node, ">=22.19.0");
});
