/** 上游薄补丁应用器（NA-FIX-3 + HOTFIX-4）：patch-package 风格。
 *
 * 每个补丁：anchor（必须精确存在）→ replacement。锚点缺失即硬失败——
 * 静默不生效比构建失败更危险。
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const T = (...parts) => join(here, "..", "node_modules", ...parts);

const PATCHES = [
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "modes", "print-mode.js"),
		name: "patch-06: wait for the same print cleanup on repeated signals",
		anchor:
			"    let disposed = false;\n" +
			"    const signalCleanupHandlers = [];\n" +
			"    const disposeRuntime = async () => {\n" +
			"        if (disposed)\n" +
			"            return;\n" +
			"        disposed = true;\n" +
			"        unsubscribe?.();\n" +
			"        unsubscribeBackpressure?.();\n" +
			"        await runtimeHost.dispose();\n" +
			"    };",
		replacement:
			"    let disposing;\n" +
			"    const signalCleanupHandlers = [];\n" +
			"    const disposeRuntime = () => disposing ??= Promise.resolve().then(async () => {\n" +
			"        unsubscribe?.();\n" +
			"        unsubscribeBackpressure?.();\n" +
			"        await runtimeHost.dispose();\n" +
			"    });",
	},
	{
		// WP-P0-1：清理旧版 hint（'rosclaw chat --resume <id>'）——旧
		// patch 已应用的 node_modules 会残留旧 return（先 return 先生效）。
		// optionalAnchor：全新 npm ci 的 pristine 上游没有这行，跳过。
		target: T("@earendil-works", "pi-coding-agent", "dist", "modes", "interactive", "interactive-mode.js"),
		name: "patch-01b: retire pre-WP-P0-1 resume hint",
		optionalAnchor: true,
		anchor:
			"    return `rosclaw chat --resume ${sessionManager.getSessionId()}`;\n",
		replacement:
			"    // (retired by WP-P0-1: product resume hint below)\n",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "modes", "interactive", "interactive-mode.js"),
		name: "patch-01: rosclaw resume command formatter",
		anchor:
			"    const args = [APP_NAME];\n" +
			"    if (!sessionManager.usesDefaultSessionDir()) {\n" +
			"        args.push(\"--session-dir\", quoteIfNeeded(sessionManager.getSessionDir()));\n" +
			"    }\n" +
			"    args.push(\"--session\", sessionManager.getSessionId());",
		replacement:
			"    // ROSCLAW-PATCH-01: AppIdentity resumeCommandFormatter——恢复必须\n" +
			"    // 经 ROSClaw runtime（kernel/binding/lease/policy），绝不引导外部 CLI。\n" +
			"    // WP-P0-1：退出提示只给产品命令——不暴露内部 session id。\n" +
			"    const __name = sessionManager.getSessionName?.() || '';\n" +
			"    return `会话已保存${__name ? '：' + __name : ''}\\n继续：rosclaw continue\\n查看全部：rosclaw sessions`;\n" +
			"    // ROSCLAW-PATCH-01-APPLIED\n" +
			"    const args = [APP_NAME];\n" +
			"    if (!sessionManager.usesDefaultSessionDir()) {\n" +
			"        args.push(\"--session-dir\", quoteIfNeeded(sessionManager.getSessionDir()));\n" +
			"    }\n" +
			"    args.push(\"--session\", sessionManager.getSessionId());",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "modes", "interactive", "interactive-mode.js"),
		name: "patch-02: builtin command policy guard",
		anchor:
			"            text = text.trim();\n" +
			"            if (!text)\n" +
			"                return;\n" +
			"            // Handle commands",
		replacement:
			"            text = text.trim();\n" +
			"            if (!text)\n" +
			"                return;\n" +
			"            // ROSCLAW-PATCH-02: BuiltinCommandPolicy——内建 dispatch 前置拦截\n" +
			"            // （ROBOT profile 的 /trust /share /import /reload 语义由 ROSClaw 管理）。\n" +
			"            { const cmd = text.split(/\\s/, 1)[0].toLowerCase();\n" +
			"              if (globalThis.__rosclawBuiltinPolicy?.disabled?.has(cmd)) {\n" +
			"                  this.editor.setText(\"\");\n" +
			"                  this.chatContainer.addChild(new Text(theme.fg(\"warning\", `${cmd} is disabled by ROSClaw policy in this profile`), 1, 0));\n" +
			"                  return;\n" +
			"              } }\n" +
			"            // Handle commands",
	},
	// -- 大道至简 W01（规格 §5.2）：patch-03/04 退役 ----------------------
	// TranscriptPolicy 全局删除补丁（写前剥离 + 绝不回放）违反 thinking
	// 模型的官方 continuation 契约（Kimi/Claude 都要求按原样保留历史
	// reasoning）。新政策：provider continuation 由上游按官方协议管理；
	// 会话存储是受控区域；泄漏面（UI/非协议字段/遥测）由 journey 的
	// _assert_reasoning_protocol 钉死。以下为退役-恢复条目：已打过
	// 补丁的 node_modules 恢复为上游原文；pristine 环境自然 no-op。
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.js"),
		name: "retire patch-03 (delete strip block)",
		retire: true,
		optionalAnchor: true,
		anchor:
			"        // ROSCLAW-PATCH-03: TranscriptPolicy——raw reasoning 不持久化。\n" +
			"        // thinking/reasoning 只用于内存瞬态进度；写 session 前剥离\n" +
			"        // （thinking blocks + provider reasoning 字段变体）。\n" +
			"        if (message && message.role === \"assistant\") {\n" +
			"            const clone = { ...message };\n" +
			"            delete clone.reasoning_content;\n" +
			"            delete clone.reasoning;\n" +
			"            delete clone.reasoning_text;\n" +
			"            delete clone.redacted_thinking;\n" +
			"            delete clone.thinking;\n" +
			"            if (Array.isArray(clone.content)) {\n" +
			"                clone.content = clone.content.filter((block) => {\n" +
			"                    const t = block && block.type;\n" +
			"                    return t !== \"thinking\" && t !== \"redacted_thinking\";\n" +
			"                });\n" +
			"            }\n" +
			"            message = clone;\n" +
			"        }\n",
		replacement:
			"",
	},
	{
		target: [
			T("@earendil-works", "pi-ai", "dist", "api", "openai-completions.js"),
			{ path: T("@earendil-works", "pi-coding-agent", "node_modules",
				"@earendil-works", "pi-ai", "dist", "api", "openai-completions.js"),
				optional: true },
		],
		name: "retire patch-04 (restore upstream thinking replay)",
		retire: true,
		optionalAnchor: true,
		anchor:
			"                    // ROSCLAW-PATCH-04: TranscriptPolicy——raw reasoning\n" +
			"                    // 绝不回放进 provider 请求（resume/历史消息同策）。\n" +
			"                    // thinking blocks 只作内存瞬态进度，不再外发。\n" +
			"                    if (false) {\n" +
			"                        let signature = nonEmptyThinkingBlocks[0].thinkingSignature;\n" +
			"                        if (model.provider === \"opencode-go\" && signature === \"reasoning\") {\n" +
			"                            signature = \"reasoning_content\";\n" +
			"                        }\n" +
			"                        if (signature && signature.length > 0) {\n" +
			"                            assistantMsg[signature] = nonEmptyThinkingBlocks.map((block) => block.thinking).join(\"\\n\");\n" +
			"                        }\n" +
			"                    }",
		replacement:
			"                    // Use the signature from the first thinking block if available (for llama.cpp server + gpt-oss)\n" +
			"                    let signature = nonEmptyThinkingBlocks[0].thinkingSignature;\n" +
			"                    if (model.provider === \"opencode-go\" && signature === \"reasoning\") {\n" +
			"                        signature = \"reasoning_content\";\n" +
			"                    }\n" +
			"                    if (signature && signature.length > 0) {\n" +
			"                        assistantMsg[signature] = nonEmptyThinkingBlocks.map((block) => block.thinking).join(\"\\n\");\n" +
			"                    }",
	},
	// Pi 0.85.1 can repair a transcript during open and writes a persisted fork
	// before the host factory runs. Give the host a reservation callback at
	// those boundaries. Calls without a callback retain upstream behavior.
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.js"),
		name: "patch-05: reserve explicit open",
		anchor: "    static open(path, sessionDir, cwdOverride) {\n        const resolvedPath = resolvePath(path);",
		replacement: "    static open(path, sessionDir, cwdOverride, beforeOpen) {\n"
			+ "        const resolvedPath = resolvePath(path);\n        beforeOpen?.(resolvedPath);",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.js"),
		name: "patch-05: reserve continuation before its internal open",
		anchor: "    static continueRecent(cwd, sessionDir) {\n"
			+ "        const dir = sessionDir ? normalizePath(sessionDir) : getDefaultSessionDir(cwd);\n"
			+ "        const filterCwd = sessionDir !== undefined && dir !== getDefaultSessionDirPath(cwd);\n"
			+ "        const mostRecent = findMostRecentSession(dir, filterCwd ? cwd : undefined);\n"
			+ "        if (mostRecent) {",
		replacement: "    static continueRecent(cwd, sessionDir, beforeOpen) {\n"
			+ "        const dir = sessionDir ? normalizePath(sessionDir) : getDefaultSessionDir(cwd);\n"
			+ "        const filterCwd = sessionDir !== undefined && dir !== getDefaultSessionDirPath(cwd);\n"
			+ "        const mostRecent = findMostRecentSession(dir, filterCwd ? cwd : undefined);\n"
			+ "        if (mostRecent) {\n            beforeOpen?.(mostRecent);",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.js"),
		name: "patch-05: pass the fork reservation callback",
		anchor: "    createBranchedSession(leafId) {\n        const previousSessionFile = this.sessionFile;",
		replacement: "    createBranchedSession(leafId, beforePublish) {\n        const previousSessionFile = this.sessionFile;",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.js"),
		name: "patch-05: reserve fork before it becomes visible",
		anchor: "        if (this.persist) {\n            // Build label entries\n",
		replacement: "        if (this.persist) {\n            beforePublish?.(newSessionFile);\n            // Build label entries\n",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.js"),
		name: "patch-05: expose the runtime reservation callback",
		anchor: "    async emitBeforeSwitch(reason, targetSessionFile) {",
		replacement: "    setBeforeSessionFileWrite(beforeSessionFileWrite) {\n"
			+ "        this.beforeSessionFileWrite = beforeSessionFileWrite;\n    }\n"
			+ "    async emitBeforeSwitch(reason, targetSessionFile) {",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.js"),
		name: "patch-05: reserve the picker rename write",
		anchor: "    async dispose() {\n        await emitSessionShutdownEvent(this.session.extensionRunner, {",
		replacement: "    async renameSessionFile(sessionPath, name) {\n"
			+ "        const path = resolvePath(sessionPath);\n"
			+ "        const sameSession = this.beforeSessionFileWrite?.(path);\n"
			+ "        const manager = sameSession ? this.session.sessionManager : SessionManager.open(path);\n"
			+ "        manager.appendSessionInfo(name);\n    }\n"
			+ "    async dispose() {\n        await emitSessionShutdownEvent(this.session.extensionRunner, {",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.js"),
		name: "patch-05: reserve switch after preflight and before open",
		anchor: "        const sessionManager = SessionManager.open(sessionPath, undefined, options?.cwdOverride);",
		replacement: "        const sameSession = this.beforeSessionFileWrite?.(resolvePath(sessionPath));\n"
			+ "        if (sameSession) await this.session.abort();\n"
			+ "        const sessionManager = SessionManager.open(sessionPath, undefined, options?.cwdOverride);",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.js"),
		name: "patch-05: reserve runtime fork before publication",
		anchor: "            const forkedSessionPath = sessionManager.createBranchedSession(targetLeafId);",
		replacement: "            const forkedSessionPath = sessionManager.createBranchedSession(targetLeafId, this.beforeSessionFileWrite);",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.js"),
		name: "patch-05: reserve import before copy and open",
		anchor: "        if (!sourceAlreadyStored) {\n            copyFileSync(resolvedPath, destinationPath, constants.COPYFILE_EXCL);",
		replacement: "        const sameSession = this.beforeSessionFileWrite?.(destinationPath);\n"
			+ "        if (sameSession) await this.session.abort();\n"
			+ "        if (!sourceAlreadyStored) {\n            copyFileSync(resolvedPath, destinationPath, constants.COPYFILE_EXCL);",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.d.ts"),
		name: "patch-05: type the explicit open reservation",
		anchor: "    static open(path: string, sessionDir?: string, cwdOverride?: string): SessionManager;",
		replacement: "    static open(path: string, sessionDir?: string, cwdOverride?: string, beforeOpen?: (path: string) => void): SessionManager;",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "session-manager.d.ts"),
		name: "patch-05: type the continuation reservation",
		anchor: "    static continueRecent(cwd: string, sessionDir?: string): SessionManager;",
		replacement: "    static continueRecent(cwd: string, sessionDir?: string, beforeOpen?: (path: string) => void): SessionManager;",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.d.ts"),
		name: "patch-05: type the runtime reservation callback",
		anchor: "    private emitBeforeSwitch;",
		replacement: "    setBeforeSessionFileWrite(callback: (path: string) => boolean): void;\n    private emitBeforeSwitch;",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "core", "agent-session-runtime.d.ts"),
		name: "patch-05: type the picker rename operation",
		anchor: "    dispose(): Promise<void>;",
		replacement: "    renameSessionFile(path: string, name: string): Promise<void>;\n"
			+ "    dispose(): Promise<void>;",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "modes", "interactive", "interactive-mode.js"),
		name: "patch-05: reserve picker rename before opening a transcript",
		anchor: "                    const mgr = SessionManager.open(sessionFilePath);\n                    mgr.appendSessionInfo(next);",
		replacement: "                    await this.runtimeHost.renameSessionFile(sessionFilePath, next);",
	},
	{
		target: T("@earendil-works", "pi-coding-agent", "dist", "modes", "interactive", "interactive-mode.js"),
		name: "patch-05: keep the current session after a busy switch target",
		anchor: '            return this.handleFatalRuntimeError("Failed to resume session", error);',
		replacement: "            if (error?.code === 'SESSION_IN_USE') {\n"
			+ "                this.showError(error.message);\n                return { cancelled: true };\n            }\n"
			+ '            return this.handleFatalRuntimeError("Failed to resume session", error);',
	},
];

const grouped = new Map();
for (const patch of PATCHES) {
	const targets = Array.isArray(patch.target) ? patch.target : [patch.target];
	for (const raw of targets) {
		const target = typeof raw === "string" ? raw : raw.path;
		const optional = typeof raw === "string" ? false : Boolean(raw.optional);
		if (optional && !existsSync(target)) {
			console.log(`[skip optional] ${target}（npm dedupe 后不存在，正常）`);
			continue;
		}
		if (!grouped.has(target)) grouped.set(target, []);
		grouped.get(target).push(patch);
	}
}

for (const [target, patches] of grouped) {
	let source = readFileSync(target, "utf8");
	for (const patch of patches) {
		// retire 条目：锚点（已打的补丁文本）在场才恢复——空 replacement
		// 或锚点即原文前缀时，"already applied" 恒真会跳过恢复（实证）。
		if (patch.retire) {
			if (!source.includes(patch.anchor)) {
				console.log(`[already retired] ${patch.name}`);
				continue;
			}
			source = source.replace(patch.anchor, patch.replacement);
			console.log(`[retired] ${patch.name}`);
			continue;
		}
		if (source.includes(patch.replacement)) {
			console.log(`[already applied] ${patch.name}`);
			continue;
		}
		if (!source.includes(patch.anchor)) {
			if (patch.optionalAnchor) {
				console.log(`[skip: anchor absent] ${patch.name}`);
				continue;
			}
			console.error(`PATCH ANCHOR MISSING: ${patch.name}`);
			console.error("上游已漂移——升级 Pi 后必须人工复核补丁锚点（见 patches/README.md）。");
			process.exit(1);
		}
		source = source.replace(patch.anchor, patch.replacement);
		console.log(`[applied] ${patch.name}`);
	}
	writeFileSync(target, source);
}
console.log("upstream patches applied");
