#!/usr/bin/env node
/** rosclaw-agent 入口（PNA-0）：Pi InteractiveMode + ROSClaw 品牌。
 *
 * `rosclaw chat` 由 Python CLI 转调本入口。用户没有 engine 选择面
 * （ADR-0012A）：Pi 是唯一默认 Harness Backend，本进程不启动
 * Python AgentLoop。
 */

// PI_CODING_AGENT_DIR 必须在任何 pi 模块加载前设定（config.js 在
// import 期读取；ESM 静态 import 会被提升）——所有 pi 相关模块一律
// 动态 import。
// P0-NA-15：供应链边界——上游版本检查/自更新通道在 ROSClaw 产品里
// 一律关闭（host_managed：只有 ROSClaw signed release 能升级本产物，
// 内部 harness 不得自行更新）。同样必须在 pi 模块加载前设定。
import { VERSION } from "./version.js";
import { parseModelRequestAdmission } from "./native/model-request-policy.js";
import { loadNoToolPolicy } from "./native/tool-call-policy.js";

process.env.PI_SKIP_VERSION_CHECK = "1";

const rosclawHomeEnv = process.env.ROSCLAW_HOME ?? `${process.env.HOME}/.rosclaw`;
process.env.PI_CODING_AGENT_DIR ??= `${rosclawHomeEnv}/agent`;

// 0914 PR-1（审计 §3.6）：ROSCLAW_KIMI_API_KEY 迁移期旧别名——
// 内置 kimi-coding 期望 KIMI_API_KEY；旧用户只 export 了 ROSCLAW_
// KIMI_API_KEY 时进程内注入等价变量（只读、不落盘、不打印、
// 不覆盖已设的 KIMI_API_KEY 与 /login 的 auth.json——auth.json
// 在 Pi 解析顺序里本就优先于 env）。
if (!process.env.KIMI_API_KEY && process.env.ROSCLAW_KIMI_API_KEY) {
	process.env.KIMI_API_KEY = process.env.ROSCLAW_KIMI_API_KEY;
}

interface CliArgs {
	profile: "developer" | "robot";
	workspace?: string;
	initialMessage?: string;
	print: boolean;
	probe: boolean;
	deepProbe: boolean;
	missionId?: string;
	resumeSessionId?: string;
	resumeSessionPath?: string;
	browseSessions: boolean;
	continueLast: boolean;
	provider?: string;
	model?: string;
	validateModelSelection: boolean;
	toolCallPolicyPath?: string;
}

function parseArgs(argv: string[]): CliArgs {
	let profile: "developer" | "robot" = "developer";
	let initialMessage: string | undefined;
	let print = false;
	let probe = false;
	let deepProbe = false;
	let missionId: string | undefined;
	let resumeSessionId: string | undefined;
	let resumeSessionPath: string | undefined;
	let browseSessions = false;
	let continueLast = false;
	let workspace: string | undefined;
	let provider: string | undefined;
	let model: string | undefined;
	let validateModelSelection = false;
	let toolCallPolicyPath: string | undefined;
	for (let i = 0; i < argv.length; i += 1) {
		if (argv[i] === "--provider" || argv[i] === "--model") {
			const flag = argv[i];
			const value = argv[++i];
			if (!value || value.startsWith("-") || value.trim() !== value) throw new Error("MODEL_OVERRIDE_PAIR_REQUIRED");
			if ((flag === "--provider" ? provider : model) !== undefined) throw new Error("DUPLICATE_MODEL_OVERRIDE");
			if (flag === "--provider") provider = value;
			else model = value;
		} else if (argv[i] === "--validate-model-selection") {
			validateModelSelection = true;
		} else if (argv[i] === "--tool-call-policy" || argv[i].startsWith("--tool-call-policy=")) {
			if (toolCallPolicyPath !== undefined) throw new Error("INVALID_TOOL_CALL_POLICY: duplicate option");
			toolCallPolicyPath = argv[i] === "--tool-call-policy" ? argv[++i] : argv[i].slice("--tool-call-policy=".length);
			if (!toolCallPolicyPath || toolCallPolicyPath.startsWith("--")) throw new Error("INVALID_TOOL_CALL_POLICY: file required");
		} else if (argv[i] === "--workspace" && argv[i + 1]) {
			workspace = argv[i + 1];
			i += 1;
		} else if (argv[i] === "--profile" && argv[i + 1]) {
			profile = argv[i + 1] === "robot" ? "robot" : "developer";
			i += 1;
		} else if (argv[i] === "--message" && argv[i + 1]) {
			initialMessage = argv[i + 1];
			i += 1;
		} else if (argv[i] === "--print") {
			print = true;
		} else if (argv[i] === "--probe") {
			// P1-A1：模型探测单源——setup/doctor 经此走 Pi ModelRuntime。
			probe = true;
		} else if (argv[i] === "--deep") {
			// R0-7：严格 tool call 探测（doctor --deep 专用——默认
			// 便宜探测不烧第二次模型请求）。
			deepProbe = true;
		} else if (argv[i] === "--mission" && argv[i + 1]) {
			missionId = argv[i + 1];
			i += 1;
		} else if (argv[i] === "--resume" && argv[i + 1]) {
			resumeSessionId = argv[i + 1];
			i += 1;
		} else if (argv[i] === "--resume-path" && argv[i + 1]) {
			// WP-P0-1：Python 侧已把 ID/前缀/标题解析成真实路径——
			// 不由用户输入拼路径。
			resumeSessionPath = argv[i + 1];
			i += 1;
		} else if (argv[i] === "--browse-sessions") {
			browseSessions = true;
		} else if (argv[i] === "--continue" || argv[i] === "-c") {
			continueLast = true;
		}
	}
	if ((provider === undefined) !== (model === undefined) || (validateModelSelection && !provider)) {
		throw new Error("MODEL_OVERRIDE_PAIR_REQUIRED");
	}
	if (provider && (probe || (missionId && (resumeSessionId || resumeSessionPath || browseSessions || continueLast)))) {
		throw new Error("MODEL_OVERRIDE_INCOMPATIBLE_OPTIONS");
	}
	return {
		toolCallPolicyPath,
		provider, model, validateModelSelection,
		profile, initialMessage, print, probe, deepProbe, missionId, workspace,
		resumeSessionId, resumeSessionPath, browseSessions, continueLast,
	};
}

async function main(): Promise<number> {
	const {
		profile, initialMessage, print, probe, deepProbe, missionId, workspace,
		resumeSessionId, resumeSessionPath, browseSessions, continueLast,
		provider, model, validateModelSelection,
		toolCallPolicyPath,
	} = parseArgs(process.argv.slice(2));
	const toolCallPolicy = toolCallPolicyPath ? loadNoToolPolicy(toolCallPolicyPath) : undefined;
	if (toolCallPolicy && (probe || validateModelSelection)) throw new Error("TOOL_CALL_POLICY_SESSION_REQUIRED");
	const modelRequestAdmission = parseModelRequestAdmission(process.env.ROSCLAW_NATIVE_MODEL_REQUEST_ADMISSION);
	if (probe && modelRequestAdmission) throw new Error("MODEL_REQUEST_ADMISSION_SESSION_REQUIRED");
	// PR-HP2：Pi SDK 调用全部经 harness/pi/ 帮助函数——本文件不再
	// 直接引用 Pi 包。
	const {
		continueRecentPiSession, findRecentPiSessionPath, listAllPiSessions, listPiSessions,
		openPiSession, runPiInteractive, runPiPrint,
	} = await import("./harness/pi/pi-sessions.js");
	const { createRosclawRuntime } = await import("./harness/pi/pi-runtime.js");
	const { resolveExplicitModel, forkPiSessionForOverride } = await import("./harness/pi/pi-model-override.js");
	const rosclawHome = rosclawHomeEnv;
	const agentDir = `${rosclawHome}/agent`;
	const explicitModel = provider && model ? await resolveExplicitModel(agentDir, profile, provider, model) : undefined;
	if (validateModelSelection && explicitModel) {
		console.log(JSON.stringify({ provider: explicitModel.model.provider, model: explicitModel.model.id }));
		return 0;
	}
	if (probe) {
		// P1-A1：headless 探测通道——输出单行 JSON（无 secret），
		// Python onboarding/doctor 解析；不建会话、不进 TUI。
		const { probePiModel } = await import("./harness/pi/pi-probe.js");
		const report = await probePiModel({
			agentDir: `${rosclawHome}/agent`,
			// 探测只读全局 settings（defaultProvider/Model）——project
			// settings 无关；probe 不新增进程 cwd 读取（N1 不变量）。
			cwd: workspace ?? rosclawHome,
			profile,
			deep: deepProbe,
		});
		console.log(JSON.stringify(report));
		// 便宜探测（默认）以 chat_ok 为收敛；deep 才要求 tool call。
		return report.reachable && report.chat_ok && (deepProbe ? report.tool_call_ok : true) ? 0 : 1;
	}
	const { TranscriptWriter } = await import("./harness/pi/transcript-writer.js");
	const transcriptWriter = new TranscriptWriter();
	let disposeTranscript: () => Promise<void> = async () => transcriptWriter.releaseExcept();
	try {
		// WP-P0-1（总纲 §5.1）：恢复路径全部经 Pi SessionManager 公开
		// API——不再有手写目录扫描/mtime 排序/文件名拼接（Pi 文件名可含
		// 时间前缀，拼接 id 是格式漂移风险）。
		const { WorkspaceStore } = await import("./session/workspace.js");
		const workspaceStore = new WorkspaceStore(rosclawHome);
		// PR-N1：ActiveTaskContext 在 session 创建前解析并冻结——
		// runtime/工具/bridge/artifact/verifier/header 全从这里取路径。
		const { resolveTaskContext } = await import("./native/active-task-context.js");
		let taskContext = resolveTaskContext({
			rosclawHome,
			cwd: process.cwd(),  // 唯一允许的进程 cwd 读取（启动解析输入）
			mode: "SIMULATION",
			explicitWorkspace: workspace,
		});
		// 持久化绑定规则与旧 resolveStartupWorkspace 一致（explicit/git
		// 会 bind；restored/default 不覆盖既有绑定）。
		if (taskContext.workspaceSource === "explicit" || taskContext.workspaceSource === "git") {
			workspaceStore.bind(taskContext.workspaceRoot);
		}
		const startupWs = { bound: workspaceStore.current, auto: taskContext.workspaceSource === "git" };
		let initialSession: import("./harness/pi/pi-sessions.js").SessionManager | undefined;
		const sessionDir = `${agentDir}/sessions`;
		let fork: ReturnType<typeof forkPiSessionForOverride> | undefined;
		const selectRecorded = (path: string) => {
			if (!explicitModel) return openPiSession(path, sessionDir, transcriptWriter);
			fork = forkPiSessionForOverride(path, sessionDir, agentDir, transcriptWriter, explicitModel);
			return fork.session;
		};
		if (browseSessions) {
			const { browseSessions: openPicker } = await import("./harness/pi/pi-picker.js");
			const picked = await openPicker(
				(onProgress) => listPiSessions(taskContext.workspaceRoot, sessionDir, onProgress),
				(onProgress) => listAllPiSessions(sessionDir, onProgress),
			);
			if (!picked) return 0;  // 用户取消——干净退出，不建会话
			initialSession = selectRecorded(picked);
		} else if (resumeSessionPath) {
			initialSession = selectRecorded(resumeSessionPath);
		} else if (resumeSessionId) {
			// 兼容路径：`chat --resume <id>`——精确 ID/唯一前缀经
			// listAll 解析（拒绝路径穿越由解析保证）。
			const { resolveSessionQuery } = await import("./harness/pi/pi-resolve.js");
			const sessions = await listAllPiSessions(sessionDir);
			const hit = resolveSessionQuery(resumeSessionId, sessions);
			if (!hit.ok) {
				console.error(
					hit.error === "AMBIGUOUS"
						? `会话不唯一（${hit.candidates.length} 个候选）——请用 rosclaw resume 打开选择器`
						: `会话 ${resumeSessionId} 不存在——rosclaw sessions 查看全部`,
				);
				return 2;
			}
			initialSession = selectRecorded(hit.path);
		} else if (continueLast) {
			if (explicitModel) {
				const path = findRecentPiSessionPath(taskContext.workspaceRoot, sessionDir);
				if (!path) throw new Error("NO_RECORDED_SESSION");
				initialSession = selectRecorded(path);
			} else {
				initialSession = continueRecentPiSession(taskContext.workspaceRoot, sessionDir, transcriptWriter);
			}
		}
		const isResume = Boolean(
			resumeSessionId || resumeSessionPath || browseSessions || continueLast,
		);
		// N4.2：resume 的 workspace 以会话记录为准（优先于 cwd 推导）。
		if (isResume && initialSession) {
			const resumedCwd = initialSession.getCwd();
			if (resumedCwd) {
				taskContext = resolveTaskContext({
					rosclawHome,
					cwd: process.cwd(),  // 唯一允许的进程 cwd 读取（启动解析输入）
					mode: "SIMULATION",
					explicitWorkspace: workspace,
					resumedWorkspace: resumedCwd,
				});
			}
		}
		// 十一审 PR-D：Workspace 一等状态——显式 --workspace > cwd git 自动
		// 绑定 > 既有绑定。
		const { runtime, coordinator, leaseManager, settleOperations, ownedOperations } = await createRosclawRuntime({
			cwd: taskContext.workspaceRoot,
			taskContext,
			rosclawHome,
			profile,
			version: VERSION,
			...(modelRequestAdmission ? { modelRequestAdmission } : {}),
			...(toolCallPolicy ? { toolCallPolicy } : {}),
			...(explicitModel ? { explicitModel, explicitThinking: fork?.thinking } : {}),
			workspaceStore,
			transcriptWriter,
			workspaceAutoBound: startupWs.auto,
			...(missionId ? { missionId } : {}),
			...(initialSession ? { sessionManager: initialSession } : {}),
			...(isResume ? { resumed: true } : {}),
		});
		disposeTranscript = runtime.dispose;
		// P0-NA-12：初始绑定统一经 coordinator——lease/heartbeat/fresh
		// context/原子状态替换是一个事务，lease_token 绝不丢弃。
		// PR-SIX-1：显式 --mission 也必须经 coordinator（attachInitialMission
		// 写回 leaseState=ACTIVE）——此前直接 leaseManager.bind，header 显示
		// Action LOCKED 而动作实际可执行（假锁）。
		const sessionId = runtime.session.sessionManager.getSessionId();
		if (explicitModel) {
			const actual = runtime.session.model;
			if (actual?.provider !== provider || actual?.id !== model || (fork && runtime.session.thinkingLevel !== fork.thinking)) {
				throw new Error("MODEL_OVERRIDE_RESTORATION_MISMATCH");
			}
			console.error(`Selected ${provider}/${model} · effort ${runtime.session.thinkingLevel} · ${fork ? `source ${fork.sourceId} → ` : ""}session ${sessionId}`);
		}
		if (missionId) {
			const outcome = await coordinator.attachInitialMission(sessionId, missionId);
			if (!outcome.ok) {
				console.error(`初始 Mission 接入失败：${outcome.reason}`);
				return 2;
			}
		} else if (resumeSessionId || resumeSessionPath || browseSessions || continueLast) {
			// 恢复路径：重接既有绑定（丢失/已归档 → coordinator 新建 SIM
			// 绑定并明确告知）——不再"只看到 header 就算恢复"。
			const outcome = fork
				? await coordinator.beginNew(sessionId, "fork")
				: await coordinator.resumeInitial(sessionId);
			if (!outcome.ok) {
				console.error(`恢复绑定失败：${outcome.reason}`);
				return 2;
			}
		}
		if (print) {
			// The SDK's signal path can exit during disposal, before main's finally.
			return await runPiPrint(runtime, {
				settleOperations,
				afterDispose: () => leaseManager.release(),
				...(initialMessage ? { initialMessage } : {}),
			});
		}
		return await runPiInteractive(runtime, {
			verbose: false,
			ownedOperations,
			afterDispose: () => leaseManager.release(),
			...(initialMessage ? { initialMessage } : {}),
		});
	} finally {
		await disposeTranscript();
	}
}

main().then(
	(code) => process.exit(code),
	(err) => {
		console.error(`rosclaw-agent failed: ${(err as Error).message}`);
		process.exit(2);
	},
);
