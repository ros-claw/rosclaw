import { randomUUID } from "node:crypto";
import { closeSync, lstatSync, openSync, readFileSync, realpathSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import type { AgentSessionRuntime, SessionManager } from "@earendil-works/pi-coding-agent";

export class TranscriptInUseError extends Error {
	readonly code = "SESSION_IN_USE";

	constructor(path: string) {
		super(`SESSION_IN_USE: ${basename(path)} has a Native transcript writer or needs writer recovery`);
	}
}

function exists(path: string): boolean {
	try {
		lstatSync(path);
		return true;
	} catch (err) {
		if ((err as NodeJS.ErrnoException).code === "ENOENT") return false;
		throw err;
	}
}

function canonicalPath(path: string): string {
	const absolute = resolve(path);
	if (!exists(absolute)) return resolve(realpathSync(dirname(absolute)), basename(absolute));
	const canonical = realpathSync(absolute);
	const info = statSync(canonical);
	if (!info.isFile() || info.nlink !== 1) throw new Error("SESSION_FILE_NOT_A_SINGLE_REGULAR_FILE");
	return canonical;
}

function processBirth(): { bootId: string; startTicks: string } | undefined {
	try {
		const bootId = readFileSync("/proc/sys/kernel/random/boot_id", "utf8").trim();
		const stat = readFileSync("/proc/self/stat", "utf8");
		const startTicks = stat.slice(stat.lastIndexOf(")") + 2).split(" ")[19];
		if (bootId && startTicks) return { bootId, startTicks };
	} catch {
		// The birth record is diagnostic. Other platforms still retain stale claims.
	}
}

const birth = processBirth();

/** Exclusive claims for cooperating ROSClaw writers on a local filesystem. */
export class TranscriptWriter {
	private readonly token = randomUUID();
	private readonly claims = new Set<string>();

	claim(path: string): string {
		const canonical = canonicalPath(path);
		if (this.claims.has(canonical)) return canonical;
		const sidecar = `${canonical}.owner.json`;
		if (exists(`${sidecar}.reclaim`)) throw new TranscriptInUseError(canonical);
		let fd: number;
		try {
			fd = openSync(sidecar, "wx", 0o600);
		} catch (err) {
			if ((err as NodeJS.ErrnoException).code === "EEXIST") throw new TranscriptInUseError(canonical);
			throw err;
		}
		try {
			writeFileSync(fd, `${JSON.stringify({ token: this.token, pid: process.pid, birth })}\n`);
		} finally {
			closeSync(fd);
		}
		this.claims.add(canonical);
		return canonical;
	}

	/** Ownership survives a crash, undecodable record, or unconfirmed shutdown. */
	releaseExcept(...keep: Array<string | undefined>): void {
		for (const canonical of this.claims) {
			if (keep.includes(canonical)) continue;
			const sidecar = `${canonical}.owner.json`;
			const token = JSON.parse(readFileSync(sidecar, "utf8"))?.token;
			if (token !== this.token) throw new Error(`SESSION_WRITER_RELEASE_UNCONFIRMED: ${basename(canonical)}`);
			unlinkSync(sidecar);
			this.claims.delete(canonical);
		}
	}

	claimSession(manager: SessionManager): void {
		const path = manager.getSessionFile();
		if (path) this.claim(path);
	}
}

/** Keep the SDK's session and extension lifecycle, while serializing the
 * reservation handoff and requiring confirmed disposal before releasing it. */
export function managePiTranscript(runtime: AgentSessionRuntime, writer: TranscriptWriter): void {
	let replacing = false;
	let replacementUnconfirmed = false;
	let closing: Promise<void> | undefined;
	const currentFile = () => {
		const path = runtime.session.sessionManager.getSessionFile();
		return path ? canonicalPath(path) : undefined;
	};
	runtime.setBeforeSessionFileWrite((path) => writer.claim(path) === currentFile());

	const replace = async <T>(change: () => Promise<T>): Promise<T> => {
		if (replacing || closing || replacementUnconfirmed) {
			throw new Error("SESSION_WRITER_REPLACEMENT_UNAVAILABLE");
		}
		const previous = runtime.session;
		replacing = true;
		try {
			return await change();
		} finally {
			try {
				if (runtime.session !== previous && previous.isIdle !== true) {
					replacementUnconfirmed = true;
					throw new Error("SESSION_WRITER_REPLACEMENT_UNCONFIRMED");
				}
				writer.releaseExcept(currentFile());
			} finally {
				replacing = false;
			}
		}
	};
	const switchSession = runtime.switchSession.bind(runtime);
	runtime.switchSession = (...args) => replace(() => switchSession(...args));
	const newSession = runtime.newSession.bind(runtime);
	runtime.newSession = (...args) => replace(() => newSession(...args));
	const fork = runtime.fork.bind(runtime);
	runtime.fork = (...args) => replace(() => fork(...args));
	const importFromJsonl = runtime.importFromJsonl.bind(runtime);
	runtime.importFromJsonl = (...args) => replace(() => importFromJsonl(...args));
	const renameSessionFile = runtime.renameSessionFile.bind(runtime);
	runtime.renameSessionFile = (...args) => replace(() => renameSessionFile(...args));

	const dispose = runtime.dispose.bind(runtime);
	runtime.dispose = () => closing ??= Promise.resolve().then(async () => {
		if (replacing || replacementUnconfirmed) throw new Error("SESSION_WRITER_CLOSE_UNCONFIRMED");
		const session = runtime.session;
		await session.abort();
		if (session.isIdle !== true) throw new Error("SESSION_CLOSE_IDLE_UNCONFIRMED");
		await dispose();
		if (session.isIdle !== true) throw new Error("SESSION_CLOSE_IDLE_UNCONFIRMED");
		writer.releaseExcept();
	});
}
