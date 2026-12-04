import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { ScopedToolBudget } from "../src/harness/pi/scoped-tool-policy.js";
import { loadToolCallPolicy } from "../src/native/tool-call-policy.js";
import { buildWorkspacePackTools } from "../src/tools/workspace-pack.js";

test("scoped mutations recheck after effect admission and command scope retains the workspace guard", async t => {
	const workspace = await mkdtemp(join(tmpdir(), "rosclaw-scoped-workspace-"));
	t.after(() => rm(workspace, { recursive: true, force: true }));
	const alias = join(workspace, "alias.txt");
	await writeFile(join(workspace, "first.txt"), "first");
	await writeFile(join(workspace, "second.txt"), "second");
	await symlink("first.txt", alias);
	const policyPath = join(workspace, "policy.json");
	await writeFile(policyPath, JSON.stringify({
		allowedTools: ["write", "bash"], exactPaths: { write: ["alias.txt", "new.txt"] },
		exactCommands: { bash: ["sudo scoped-fixture"] }, maxCalls: { write: 2 }, maxTotalCalls: 4,
	}));
	const policy = loadToolCallPolicy(policyPath);
	assert.ok("allowedTools" in policy);
	const budget = new ScopedToolBudget(workspace, policy);
	let admissions = 0;
	let retarget = false;
	const tools = buildWorkspacePackTools({
		root: workspace,
		assertEffectPath: (name, path) => budget.assertPath(name, path),
		beforeEffect: async () => {
			admissions++;
			if (retarget) {
				await rm(alias);
				await symlink("second.txt", alias);
				retarget = false;
			}
		},
	}).map(tool => budget.wrap(tool));
	const write = tools.find(tool => tool.name === "write");
	const bash = tools.find(tool => tool.name === "bash");
	assert.ok(write && bash);
	const callWrite = (path: string) => write.execute("write", { path, content: "new" }, undefined, undefined, undefined!);
	const callBash = (command: string) => bash.execute("bash", { command }, undefined, undefined, undefined!);
	assert.throws(() => callWrite("second.txt"), /TOOL_CALL_POLICY_PATH_DENIED/);
	assert.equal(admissions, 0);
	await callWrite("new.txt");
	assert.equal(await readFile(join(workspace, "new.txt"), "utf8"), "new");
	retarget = true;
	await assert.rejects(callWrite("alias.txt"), /TOOL_CALL_POLICY_PATH_DENIED/);
	assert.equal(await readFile(join(workspace, "first.txt"), "utf8"), "first");
	assert.equal(await readFile(join(workspace, "second.txt"), "utf8"), "second");
	assert.throws(() => callWrite("new.txt"), /TOOL_CALL_POLICY_LIMIT_REACHED/);
	assert.throws(() => callBash("sudo scoped-fixture "), /TOOL_CALL_POLICY_COMMAND_DENIED/);
	assert.match(JSON.stringify(await callBash("sudo scoped-fixture")), /DENIED: .*sudo/);
	assert.equal(admissions, 3);
});
