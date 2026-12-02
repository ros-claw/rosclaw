import { randomUUID } from "node:crypto";
import { linkSync, readFileSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { clampThinkingLevel, getSupportedThinkingLevels, type Api, type Model } from "@earendil-works/pi-ai";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import {
	CURRENT_SESSION_VERSION, migrateSessionEntries, ModelRuntime, SessionManager, SettingsManager,
	type FileEntry, type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import { credentialStoreFor } from "../../credentials/store.js";
import { openPiSession } from "./pi-sessions.js";
import { TranscriptWriter } from "./transcript-writer.js";

export interface ExplicitModel {
	modelRuntime: ModelRuntime;
	model: Model<Api>;
}

const sessionEntryTypes: ReadonlySet<string> = new Set([
	"message", "thinking_level_change", "model_change", "compaction", "branch_summary",
	"custom", "custom_message", "label", "session_info",
]);

export async function resolveExplicitModel(
	agentDir: string, profile: "developer" | "robot", provider: string, modelId: string,
): Promise<ExplicitModel> {
	const credentials = credentialStoreFor(profile, agentDir);
	const modelRuntime = await ModelRuntime.create({
		credentials: {
			read: credentials.read.bind(credentials),
			list: credentials.list.bind(credentials),
			modify: async () => { throw new Error("MODEL_OVERRIDE_AUTH_WRITE_FORBIDDEN"); },
			delete: async () => { throw new Error("MODEL_OVERRIDE_AUTH_WRITE_FORBIDDEN"); },
		} as never,
		authPath: `${agentDir}/auth.json`,
		modelsPath: profile === "robot" ? null : `${agentDir}/models.json`,
		allowModelNetwork: false,
	});
	if (!modelRuntime.getProvider(provider)) throw new Error("UNKNOWN_MODEL_PROVIDER");
	const model = modelRuntime.getModels(provider).find(entry => entry.provider === provider && entry.id === modelId);
	if (!model) throw new Error("UNKNOWN_MODEL_TARGET");
	if (!modelRuntime.getAvailableSnapshot().some(entry => entry.provider === provider && entry.id === modelId)) {
		throw new Error("MODEL_AUTH_UNAVAILABLE");
	}
	return { modelRuntime, model };
}

function loadSelectedBranch(path: string) {
	let entries: FileEntry[];
	try {
		entries = readFileSync(path, "utf8").split("\n").filter(line => line.trim()).map(line => JSON.parse(line));
	} catch {
		throw new Error("INVALID_OVERRIDE_SOURCE");
	}
	const [header, ...history] = entries;
	const version = header?.type === "session" ? header.version ?? 1 : undefined;
	if (header?.type !== "session" || typeof header.id !== "string" || !header.id
		|| typeof header.cwd !== "string" || !header.cwd || typeof version !== "number"
		|| !Number.isInteger(version) || version < 1 || version > CURRENT_SESSION_VERSION
		|| history.some(entry => !entry || typeof entry !== "object" || !sessionEntryTypes.has(entry.type))) {
		throw new Error("INVALID_OVERRIDE_SOURCE");
	}
	migrateSessionEntries(entries);
	const seen = new Set<string>();
	for (const entry of history) {
		if (entry.type === "session" || typeof entry.id !== "string" || !entry.id || seen.has(entry.id)
			|| (entry.type === "message" && (!entry.message || typeof entry.message !== "object"))
			|| (entry.type === "thinking_level_change" && typeof entry.thinkingLevel !== "string")
			|| (entry.parentId !== null && !seen.has(entry.parentId))) throw new Error("INVALID_OVERRIDE_SOURCE");
		seen.add(entry.id);
	}
	// In-memory loading uses the SDK's exact current-leaf semantics, including
	// migrated transcripts, and has no repair or persistence path.
	const snapshot = SessionManager.inMemory(header.cwd, undefined, entries);
	return { header, branch: snapshot.getBranch() };
}

function retainedBranch(branch: SessionEntry[]): SessionEntry[] {
	const retained = branch.filter(entry => entry.type !== "custom" && entry.type !== "custom_message"
		&& !(entry.type === "message" && entry.message.role === "custom"));
	const ids = new Set(retained.map(entry => entry.id));
	let parentId: string | null = null;
	const entries: SessionEntry[] = [];
	for (const entry of retained) {
		if (entry.type === "label" && !ids.has(entry.targetId)) continue;
		if (entry.type === "compaction" && !ids.has(entry.firstKeptEntryId)) {
			throw new Error("MODEL_OVERRIDE_COMPACTION_BOUNDARY_UNAVAILABLE");
		}
		entries.push({ ...entry, parentId });
		parentId = entry.id;
	}
	return entries;
}

export function forkPiSessionForOverride(
	source: string, sessionDir: string, agentDir: string, writer: TranscriptWriter, selection: ExplicitModel,
): { session: SessionManager; sourceId: string; thinking: ThinkingLevel } {
	const sourceWriter = new TranscriptWriter();
	const sourcePath = sourceWriter.claim(source);
	try {
		const { header, branch } = loadSelectedBranch(sourcePath);
		const recorded = branch.slice().reverse().find(entry => entry.type === "thinking_level_change")?.thinkingLevel;
		const settings = SettingsManager.create(header.cwd, agentDir);
		const thinking = recorded ?? clampThinkingLevel(selection.model,
			settings.getModelThinkingLevel(selection.model.provider, selection.model.id)
			?? settings.getDefaultThinkingLevel() ?? "medium");
		if (!getSupportedThinkingLevels(selection.model).includes(thinking as ThinkingLevel)) {
			throw new Error(`MODEL_THINKING_UNSUPPORTED: ${thinking}`);
		}
		const retained = retainedBranch(branch);
		const target = SessionManager.create(header.cwd, sessionDir, { parentSession: sourcePath });
		const file = target.getSessionFile()!;
		const targetHeader = target.getHeader()!;
		const snapshot = SessionManager.inMemory(header.cwd, undefined, [targetHeader, ...retained]);
		snapshot.appendModelChange(selection.model.provider, selection.model.id);
		snapshot.appendThinkingLevelChange(thinking);
		const data = [targetHeader, ...snapshot.getEntries()].map(entry => JSON.stringify(entry)).join("\n") + "\n";
		writer.claim(file);
		const temporary = `${file}.${randomUUID()}.tmp`;
		let published = false;
		try {
			try {
				writeFileSync(temporary, data, { flag: "wx", mode: 0o600 });
				linkSync(temporary, file);
				published = true;
			} finally {
				rmSync(temporary, { force: true });
			}
			const session = openPiSession(file, sessionDir, writer);
			const restored = session.buildSessionContext();
			if (session.getSessionId() !== targetHeader.id
				|| session.getHeader()?.parentSession !== sourcePath
				|| restored.model?.provider !== selection.model.provider || restored.model.modelId !== selection.model.id
				|| restored.thinkingLevel !== thinking) {
				throw new Error("MODEL_OVERRIDE_RESTORATION_MISMATCH");
			}
			return { session, sourceId: header.id, thinking: thinking as ThinkingLevel };
		} catch (err) {
			if (published) unlinkSync(file);
			throw err;
		}
	} finally {
		sourceWriter.releaseExcept();
	}
}
