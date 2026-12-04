/** Pi 会话存取 + 运行入口（PR-HP2）——main.ts 的 Pi SDK 调用集中此处。
 *
 * main.ts 不再 import '@earendil-works/pi-coding-agent'：会话打开/
 * 列出/续接与 InteractiveMode/print 模式的装配全部在本模块。
 */

import {
	InteractiveMode,
	type AgentSession,
	type AgentSessionRuntime,
	SessionManager,
	runPrintMode,
} from "@earendil-works/pi-coding-agent";
import type { TranscriptWriter } from "./transcript-writer.js";
import type { OwnedOperationInterrupt } from "../../native/owned-operation-interrupt.js";

export { SessionManager };

/** 打开既有 session（精确路径由调用方经 resolveSessionQuery 解析）。 */
export function openPiSession(path: string, sessionDir: string, writer: TranscriptWriter): SessionManager {
	if (SessionManager.open.length !== 4) throw new Error("NATIVE_TRANSCRIPT_PATCH_REQUIRED");
	return SessionManager.open(path, sessionDir, undefined, (file) => writer.claim(file));
}

export function listPiSessions(
	workspaceRoot: string,
	sessionDir: string,
	onProgress?: ( scanned: number, total: number) => void,
) {
	return SessionManager.list(workspaceRoot, sessionDir, onProgress);
}

export function listAllPiSessions(
	sessionDir: string,
	onProgress?: (scanned: number, total: number) => void,
) {
	return SessionManager.listAll(sessionDir, onProgress);
}

export function continueRecentPiSession(
	workspaceRoot: string,
	sessionDir: string,
	writer: TranscriptWriter,
): SessionManager | undefined {
	if (SessionManager.continueRecent.length !== 3) throw new Error("NATIVE_TRANSCRIPT_PATCH_REQUIRED");
	return SessionManager.continueRecent(workspaceRoot, sessionDir, (file) => writer.claim(file));
}

/** The editor and the SDK must both accept the same interrupt gesture. */
export function attachPiEditorInterrupt(mode: InteractiveMode, request: () => void): void {
	const input = mode as unknown as {
		defaultEditor?: { handleInput(data: string): void };
		keybindings?: { matches(data: string, action: "app.interrupt"): boolean };
		restoreQueuedMessagesToEditor?: (options?: { abort?: boolean; currentText?: string }) => number;
	};
	const { defaultEditor, keybindings, restoreQueuedMessagesToEditor } = input;
	if (!defaultEditor || !keybindings || typeof restoreQueuedMessagesToEditor !== "function") return;
	const handleInput = defaultEditor.handleInput;
	let interruptKey = false;
	defaultEditor.handleInput = function (data) {
		const prior = interruptKey;
		interruptKey = keybindings.matches(data, "app.interrupt");
		try { handleInput.call(this, data); }
		finally { interruptKey = prior; }
	};
	// Pi 0.85 aborts the Agent here. Pi 1.3 aborts its Session at the same
	// boundary. Programmatic aborts also reach here without editor input.
	input.restoreQueuedMessagesToEditor = function (options) {
		const result = restoreQueuedMessagesToEditor.call(this, options);
		if (interruptKey && options?.abort === true) request();
		return result;
	};
}

/** Resolve using the same Pi continuation order and stop before the SDK opens the file. */
export function findRecentPiSessionPath(workspaceRoot: string, sessionDir: string): string | undefined {
	if (SessionManager.continueRecent.length !== 3) throw new Error("NATIVE_TRANSCRIPT_PATCH_REQUIRED");
	const selected = new Error();
	let path: string | undefined;
	try {
		SessionManager.continueRecent(workspaceRoot, sessionDir, (file) => {
			path = file;
			throw selected;
		});
	} catch (err) {
		if (err !== selected) throw err;
	}
	return path;
}

/** 交互模式（TUI）。 */
export async function runPiInteractive(
	runtime: AgentSessionRuntime,
	options: {
		verbose?: boolean;
		initialMessage?: string;
		afterDispose: () => Promise<void>;
		ownedOperations?: OwnedOperationInterrupt;
	},
): Promise<number> {
	let closing: Promise<void> | undefined;
	const dispose = () => closing ??= (async () => {
		await options.ownedOperations?.drain();
		await runtime.dispose();
		await options.afterDispose();
	})();
	// Pi awaits runtime disposal before exiting the process. Keep the terminal
	// and signal lifecycle in the SDK and settle the session at that boundary.
	const host = new Proxy(runtime, {
		get(target, key) {
			if (key === "dispose") return dispose;
			const value = Reflect.get(target, key, target);
			return typeof value === "function" ? value.bind(target) : value;
		},
	});
	const mode = new InteractiveMode(host, {
		verbose: options.verbose ?? false,
		...(options.initialMessage ? { initialMessage: options.initialMessage } : {}),
	});
	const ownedOperations = options.ownedOperations;
	if (ownedOperations) attachPiEditorInterrupt(mode, () => ownedOperations.interrupt());
	try {
		await mode.run();
		return 0;
	} finally {
		await dispose();
	}
}

/** The SDK still owns prompting, rebinding, output, signals and disposal.
 * Bind methods to their real receivers (SDK objects have private fields).
 */
function managedPrintRuntime(
	runtime: AgentSessionRuntime,
	settle: (() => Promise<void>) | undefined,
	afterDispose: (() => Promise<void>) | undefined,
): AgentSessionRuntime {
	const sessions = new WeakMap<AgentSession, AgentSession>();
	let closing: Promise<void> | undefined;
	let settling = false;
	return new Proxy(runtime, {
		get(target, key) {
			if (key === "dispose" && afterDispose) {
				return () => closing ??= (async () => {
					await target.dispose();
					await afterDispose();
				})();
			}
			if (key !== "session" || !settle) {
				const value = Reflect.get(target, key, target);
				return typeof value === "function" ? value.bind(target) : value;
			}
			const session = target.session;
			let view = sessions.get(session);
			if (!view) {
				view = new Proxy(session, {
					get(owned, property) {
						if (property === "prompt") {
							return async (...args: Parameters<AgentSession["prompt"]>) => {
								await owned.prompt(...args);
								// SDK prompt() may resolve with an error/abort message.
								// Preserve its failure exit and disposal; waiting for an
								// unrelated operation would mask a provider timeout.
								const last = owned.state.messages.at(-1);
								if (last?.role === "assistant"
									&& (last.stopReason === "error" || last.stopReason === "aborted")) return;
								if (!settling) {
									settling = true;
									try { await settle(); }
									finally { settling = false; }
								}
							};
						}
						const value = Reflect.get(owned, property, owned);
						return typeof value === "function" ? value.bind(owned) : value;
					},
				});
				sessions.set(session, view);
			}
			return view;
		},
	});
}

/** 非 TTY 单发模式（冒烟/脚本）。 */
export async function runPiPrint(
	runtime: unknown,
	options: {
		initialMessage?: string;
		settleOperations?: () => Promise<void>;
		afterDispose?: () => Promise<void>;
	},
): Promise<number> {
	const host = runtime as AgentSessionRuntime;
	return await runPrintMode(options.settleOperations || options.afterDispose
		? managedPrintRuntime(host, options.settleOperations, options.afterDispose) : host, {
		mode: "text",
		...(options.initialMessage ? { initialMessage: options.initialMessage } : {}),
	});
}
