/** Pi runtime 装配（PNA-0）：createAgentSessionRuntime + InteractiveMode。
 *
 * 安全基线（审计 §5）：noExtensions/noSkills/noPromptTemplates/noThemes/
 * noContextFiles 全关——项目 .pi、AGENTS.md、~/.agents/skills 一律不加载；
 * ROSClaw 内联扩展经 extensionFactories 注入（不受 noExtensions 影响）。
 */

import {
	createAgentSessionFromServices,
	createAgentSessionRuntime,
	createAgentSessionServices,
	ModelRuntime,
	SessionManager,
	SettingsManager,
	AgentSessionRuntime,
	createFindToolDefinition,
	createGrepToolDefinition,
	createLsToolDefinition,
	createReadToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { resourcePolicy, trustFilterContextFiles } from "../../extension/resource-policy.js";
import { verifyBundledSkills } from "../../extension/bundled-skills.js";
import { createSharedModelRuntime } from "./pi-model-runtime.js";
import type { ExplicitModel } from "./pi-model-override.js";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import { ModelRequestAdmission } from "./model-request-admission.js";
import { createNoToolPolicyExtension } from "./tool-policy-notice.js";
import { ScopedToolBudget } from "./scoped-tool-policy.js";
import type { ToolCallPolicy } from "../../native/tool-call-policy.js";
import type { ModelRequestAdmissionPolicy } from "../../native/model-request-policy.js";
import { filterModelTools, MODEL_TOOL_NAMES } from "../../tools/surface.js";
import { buildWorkspacePackTools } from "../../tools/workspace-pack.js";
import { buildProcessTools } from "../../tools/process-tools.js";
import { buildProductPackTools } from "../../tools/product-pack.js";
import { buildEmbodimentExecTools } from "../../tools/embodiment-exec.js";
import { ActiveSessionContext } from "../../session/active-context.js";
import { AgentSessionCoordinator } from "../../session/coordinator.js";
import { SessionLeaseManager } from "../../session/lease-manager.js";
import { ProductStateCenter } from "../../session/state-center.js";
import { LocaleManager } from "../../i18n/locale.js";
import { defaultOperatorSocket } from "../../bridge/operatord-client.js";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { createRosclawExtension } from "../../extension/index.js";
import { buildBridgeTools } from "../../tools/bridge-tools.js";
import { buildRequestActionTool } from "../../tools/request-action.js";
import { buildCapabilitiesTool } from "../../tools/capabilities.js";
import { buildInspectTool } from "../../tools/inspect.js";

import { buildReadOnlyTaskTools } from "../../tools/task-read.js";
import { buildStatusTool } from "../../tools/status.js";
import { managePiTranscript, TranscriptWriter } from "./transcript-writer.js";
import { OwnedOperationInterrupt } from "../../native/owned-operation-interrupt.js";

export interface RosclawRuntimeOptions {
	cwd: string;
	/** PR-N1：ActiveTaskContext（session 创建前解析并冻结——唯一
	 *  工作区事实源）。 */
	taskContext: import("../../native/active-task-context.js").ActiveTaskContext;
	rosclawHome: string;
	profile: "developer" | "robot";
	version: string;
	modelRequestAdmission?: ModelRequestAdmissionPolicy;
	toolCallPolicy?: ToolCallPolicy;
	missionId?: string;
	/** NA-FIX-2：--resume/--continue 打开的既有 session（否则新建）。 */
	sessionManager?: import("@earendil-works/pi-coding-agent").SessionManager;
	explicitModel?: ExplicitModel;
	explicitThinking?: ThinkingLevel;
	transcriptWriter?: TranscriptWriter;
	/** WP-P0-3：本次启动是恢复——session_start 展示 Resume Report。 */
	resumed?: boolean;
	/** 十一审 PR-D：Workspace 一等状态。 */
	workspaceStore?: import("../../session/workspace.js").WorkspaceStore;
	workspaceAutoBound?: boolean;
}

/** native_agent_v2.md：构建期从 Python 源树拷入 dist/prompts（单一事实源）。 */
export function loadSystemPrompt(): string {
	const here = dirname(fileURLToPath(import.meta.url));
	const candidates = [
		join(here, "..", "..", "prompts", "native_agent_v2.md"),
		join(here, "..", "..", "..", "prompts", "native_agent_v2.md"),
	];
	for (const candidate of candidates) {
		try {
			return readFileSync(candidate, "utf-8");
		} catch {
			// next candidate
		}
	}
	throw new Error("native_agent_v2.md not found in dist/prompts (stale/incomplete build?)");
}

export interface RosclawRuntime {
	settleOperations(): Promise<void>;
	ownedOperations: OwnedOperationInterrupt;
	runtime: AgentSessionRuntime;
	active: ActiveSessionContext;
	/** P0-NA-12：唯一 session/mission/lease 事务协调器——main 的初始
	 * 绑定（--mission/--resume/--continue）与扩展的生命周期 hook 共用。 */
	coordinator: AgentSessionCoordinator;
	leaseManager: SessionLeaseManager;
}

export async function createRosclawRuntime(
	options: RosclawRuntimeOptions,
): Promise<RosclawRuntime> {
	if (typeof AgentSessionRuntime.prototype.setBeforeSessionFileWrite !== "function"
		|| typeof AgentSessionRuntime.prototype.renameSessionFile !== "function") {
		throw new Error("NATIVE_TRANSCRIPT_PATCH_REQUIRED");
	}
	const writer = options.transcriptWriter ?? new TranscriptWriter();
	const admission = options.modelRequestAdmission === undefined
		? undefined : new ModelRequestAdmission(options.modelRequestAdmission);
	const toolPolicy = options.toolCallPolicy;
	const scopedPolicy = toolPolicy && "allowedTools" in toolPolicy ? toolPolicy : undefined;
	const scopedBudget = scopedPolicy && new ScopedToolBudget(options.cwd, scopedPolicy);
	await scopedBudget?.confirmExactDelivery(options.rosclawHome);
	const policyTools = toolPolicy ? scopedPolicy?.allowedTools ?? [] : undefined;
	let operationWatcher: import("../../native/operation-watcher.js").OperationWatcher | undefined;
	const active = new ActiveSessionContext({
		sessionId: "",
		missionId: options.missionId,
		contextRevision: 0,
		mode: "SIMULATION",
		profile: options.profile,
		contextState: "LOADING",
		leaseState: "NONE",
		actionsAllowed: false,
	});
	const ownedOperations = new OwnedOperationInterrupt(options.rosclawHome, () => active.current);
	// P0-NA-12：coordinator 拥有 leaseManager；扩展 hook 与 main 初始
	// 绑定都经它，lease_token 绝不丢弃、heartbeat 唯一。
	const leaseManager = new SessionLeaseManager(options.rosclawHome);
	// HOTFIX-3：heartbeat 连续失败 → LEASE_LOST——ActiveSessionContext
	// 立即禁行动作（admission 的内核校验仍是最终权威）。
	leaseManager.onLeaseLost = () => {
		active.markLeaseLost();
	};
	const coordinator = new AgentSessionCoordinator({
		rosclawHome: options.rosclawHome,
		active,
		leaseManager,
		notify: () => undefined, // UI notify 在 hook 触发时注入
	});
	// PR-SIX-1：唯一产品状态中心——Header/Footer/status tool/context 全部
	// 从它读快照；任何变化经 subscribe 统一刷新 chrome。
	const center = new ProductStateCenter({
		rosclawHome: options.rosclawHome,
		active,
		operatorSocket: defaultOperatorSocket(options.rosclawHome),
		productVersion: options.version,
	});
	const agentDir = `${options.rosclawHome}/agent`;
	// PR-SIX-5：UI/回答语言策略（持久化；launcher 可经 ROSCLAW_UI_LOCALE
	// 覆盖）。
	const locale = new LocaleManager(agentDir);
	const loadedSettings = SettingsManager.create(options.cwd, agentDir);
	const settingsManager = options.explicitModel ? SettingsManager.inMemory(loadedSettings.getGlobalSettings()) : loadedSettings;
	if (options.explicitModel) {
		settingsManager.applyOverrides(loadedSettings.getProjectSettings());
		settingsManager.applyOverrides({ retry: {
			...settingsManager.getRetrySettings(), enabled: false, maxRetries: 0,
			provider: { ...settingsManager.getProviderRetrySettings(), maxRetries: 0 },
		} });
	}
	if (admission) {
		// Runtime configuration only. Leave the operator's settings file alone.
		const retrySettings = settingsManager.getRetrySettings.bind(settingsManager);
		settingsManager.getRetrySettings = () => ({ ...retrySettings(), enabled: false, maxRetries: 0 });
	}
	// P1-1：raw reasoning 默认不显示（live + resumed history 同策；
	// debug 可在 /settings 手动打开）。
	settingsManager.setHideThinkingBlock(true);
	// P0-NA-15：quiet startup——正常启动不显示 [Extensions] inline:rosclaw、
	// 上游 changelog/资源诊断（debug/doctor 另开）。
	settingsManager.setQuietStartup(true);
	// P0-8（patch-02）：内建命令前置拦截策略。ROBOT 全禁一批；
	// 所有 profile 都禁上游自更新通道（P0-NA-15：版本所有权属于
	// ROSClaw signed release，harness 不得自行更新）。
	{
		(globalThis as Record<string, unknown>).__rosclawBuiltinPolicy = {
			disabled: new Set(["/update", "/trust", "/share", "/import", "/reload"]),
		};
	}
	// 凭据后端按 profile：developer=加固文件（0600/原子写/fsync），
	// robot=env-only（写即拒）。十审 W1：与 Worker 共用同一构造逻辑。
	const modelRuntime = options.explicitModel?.modelRuntime ?? await createSharedModelRuntime(agentDir, options.profile);
	const systemPrompt = loadSystemPrompt();
	// PR-N5D：扩展工厂先于 session 创建注册——创建后回填引用，
	// 供物化工具激活（setActiveToolsByName）。
	const lateSession: { session?: { setActiveToolsByName(names: string[]): void } } = {};

	const initialSessionManager = options.sessionManager ?? SessionManager.create(options.cwd, `${agentDir}/sessions`);
	const runtime = await createAgentSessionRuntime(
		async ({ cwd, sessionManager, sessionStartEvent }) => {
			writer.claimSession(sessionManager);
			const services = await createAgentSessionServices({
				cwd,
				agentDir,
				settingsManager,
				modelRuntime,
				resourceLoaderOptions: {
					// PNA-9：profile 化资源策略（robot 全禁；developer 仅用户
					// 主题；项目 .pi/AGENTS.md/skills 一律不加载）。
					...(function () {
						// PR-N2（N 总纲 §PR-N2）：四通道拆分——可信只读
						// 上下文恢复（trustFilterContextFiles 按根+预算
						// 过滤）；内置签名 Skill 经 digest 校验后走
						// additionalSkillPaths；任意项目扩展/模板/可执行
						// 资源仍关。
						const policy = resourcePolicy(options.profile);
						const skillsDir = new URL("../../../skills/", import.meta.url).pathname;  // harness/pi/ 深一级
						const bundled = policy.skills === "bundled-signed"
							? verifyBundledSkills(skillsDir)
							: { verified: [], excluded: [], skillPaths: [] };
						return {
							noExtensions: true,
							noSkills: policy.skills === "off",
							noPromptTemplates: true,
							noThemes: !policy.themes,
							noContextFiles: policy.contextFiles === "off",
							additionalSkillPaths: bundled.skillPaths,
							agentsFilesOverride: (base: { agentsFiles: Array<{ path: string; content: string }> }) => {
								const allowed = [
									options.taskContext.workspaceRoot,
									options.taskContext.productRoot,
								];
								const filtered = trustFilterContextFiles(base.agentsFiles, {
									allowedRoots: allowed,
									maxTotalBytes: 64 * 1024,
								});
								return { agentsFiles: filtered.kept };
							},
						};
					})(),
					extensionFactories: [
						{
							name: "rosclaw",
							factory: createRosclawExtension({
								onOperationWatcher: watcher => { operationWatcher = watcher; },
								ownedOperations,
								profile: options.profile,
								version: options.version,
								systemPrompt,
								active,
								coordinator,
								center,
								locale,
								rosclawHome: options.rosclawHome,
								resumed: options.resumed === true,
								sessionManager,
								workspaceStore: options.workspaceStore,
								workspaceAutoBound: options.workspaceAutoBound === true,
								taskContext: options.taskContext,
								lateSession,
								fixedToolSurface: policyTools !== undefined,
							}),
						},
						...(toolPolicy ? [{
							name: "rosclaw-tool-policy",
							factory: scopedBudget?.extension() ?? createNoToolPolicyExtension(toolPolicy),
						}] : []),
					],
				},
			});
			active.patch({ sessionId: sessionManager.getSessionId() });
			// PR-H1（ADR-0012，总纲 v2）：Native Agent 自己干活——主会话
			// 直接拥有策略包装的工作工具（Workspace Pack：read/grep/find/ls
			// 内建 + bash/write/edit 同名策略覆盖）+ Embodiment Pack。
			// 普通任务不再委派第二个 Pi Session；task_submit/delegate/
			// work_* 退出模型面（root task 权威在 InputController——H2）。
			const nativeTools = toolPolicy && !scopedBudget ? [] : filterModelTools([
				// 策略包装的工作工具（GUARDED_MAIN_SESSION——第一层过滤，
				// 强隔离在 PR-H6）。
				...buildWorkspacePackTools({
					root: cwd,
					bashLogPath: `${options.rosclawHome}/logs/main-bash.log`,
					// P0-6：全模式 bash bwrap 强隔离（敏感路径遮蔽——
					// 凭据/控制 token/bridge socket 不经 shell 可达）。
					mode: () => active.current.mode,
					rosclawHome: options.rosclawHome,
					assertEffectPath: scopedBudget && ((name, path) => scopedBudget.assertPath(name, path)),
					// R1-2a：任务沙箱 scratch 区是 write/edit/bash 的额外
					// 允许根（活跃任务 run dir——Pi 任务代码不写项目树）。
					extraRoots: () => {
						const runDir = active.current.taskRunDir;
						return runDir ? [join(runDir, "scratch")] : [];
					},
					// P0-C：bash/write/edit 执行前的原子 admission
					// （首个 effectful call 建 task——动机=session
					// 最新输入）。
					beforeEffect: async () => {
						await center.call("pi.task.ensure_effect", {
							mission_id: active.current.missionId ?? "",
							session_ref: active.current.sessionId ?? "",
							backend_native_id: active.current.sessionId ?? "",
							cwd,
							mode: active.current.mode ?? "SIMULATION",
						});
					},
					// 大道至简 R1-2b：SIM 任务沙箱自动执行不弹卡——
					// R1-a 的降级确认卡 apparatus 整体退役（REAL/
					// SHADOW fail closed 不变）。
				}),
				// PR-H3：process 工具（长 Operation——立即返回 operation_id）。
				...buildProcessTools({
					rosclawHome: options.rosclawHome,
					ownedOperations,
					active,
					center,
				}),
				// PR-H4：Product Pack（登记/收尾/阻塞——验收决定终态）。
				...buildProductPackTools({
					rosclawHome: options.rosclawHome,
					active,
					center,
					workspaceRoot: options.taskContext.workspaceRoot,
				}),
				// PR-H5/N5D：operation 控制（execute 已物化为精确工具）。
				...buildEmbodimentExecTools({
					rosclawHome: options.rosclawHome,
					active,
					center,
				}),
				buildStatusTool(center),
				// PR-N3：生态索引自检（inspect self/robot/capability/asset）。
				buildInspectTool({
					rosclawHome: options.rosclawHome,
					active,
					center,
				}),
				// PR-SIX-3：当前 body 的可信能力面（模型不再猜 ID）。
				buildCapabilitiesTool({
					rosclawHome: options.rosclawHome,
					active,
					center,
				}),
				// 大道至简 R0-2b：rosclaw_task（goal→recipe 确定性
				// 执行）已删除——Pi 用通用物理原语工具自己编排；
				// 固定流程只在 `rosclaw demo`（产品 CLI）。
				// 0901 P0-3：只读任务/交付物面（解释/查看已有结果——
				// 认识确定性链刚做的事，不重跑）。
				...buildReadOnlyTaskTools({
					rosclawHome: options.rosclawHome,
					active,
					center,
				}),
				// PNA-3/PNA-4/PNA-5：bridge 工具需要绑定 session/mission。
				...buildBridgeTools({
					rosclawHome: options.rosclawHome,
					active,
					center,
				}),
				// NA-FIX-4：request_action 必须真实注册（P0-4）。
				buildRequestActionTool({
					rosclawHome: options.rosclawHome,
					active,
					center,
				}),
			]);
			const customTools = scopedBudget ? [...nativeTools,
				createReadToolDefinition(cwd, { autoResizeImages: settingsManager.getImageAutoResize(), operations: scopedBudget.readOperations() }),
				createGrepToolDefinition(cwd), createFindToolDefinition(cwd), createLsToolDefinition(cwd),
			].filter(tool => policyTools?.includes(tool.name)).map(tool => scopedBudget.wrap(tool)) : nativeTools;
			if (policyTools && (customTools.length !== policyTools.length || new Set(customTools.map(tool => tool.name)).size !== policyTools.length)) {
				throw new Error("TOOL_CALL_POLICY_ENFORCEMENT_UNAVAILABLE");
			}
			const initialModel = sessionManager === initialSessionManager ? options.explicitModel : undefined;
			const result = await createAgentSessionFromServices({
				services,
				sessionManager,
				sessionStartEvent,
				...(initialModel ? { model: initialModel.model, thinkingLevel: options.explicitThinking } : {}),
				...(policyTools ? { noTools: "all" as const, tools: [...policyTools] } : {}),
				// PR-N5D：静态 allowlist 无法容纳物化工具名（snapshot
				// 在 mission 绑定后才可知）——不再传 tools allowlist；
				// 模型面由扩展在 session_start/before_agent_start 经
				// setActiveToolsByName 精确激活（MODEL_TOOL_NAMES +
				// 物化名），customTools 仍经 filterModelTools 过滤。
				customTools,
			});
			if (policyTools && (result.session.getAllTools().length !== policyTools.length
				|| result.session.getAllTools().some(tool => !policyTools.includes(tool.name)))) {
				result.session.dispose();
				throw new Error("TOOL_CALL_POLICY_ENFORCEMENT_UNAVAILABLE");
			}
			if (admission) {
				const agent = result.session.agent;
				agent.streamFunction = admission.wrap(agent.streamFunction.bind(agent));
			}
			if (scopedBudget && scopedPolicy?.visibleBudget) {
				const agent = result.session.agent;
				const transform = agent.transformContext;
				// Native's forced prompt replaces earlier SDK context projections.
				agent.transformContext = async (messages, signal) =>
					scopedBudget.decorateContext(transform ? await transform(messages, signal) : messages);
			}
			lateSession.session = result.session;
			return {
				...result,
				services,
				diagnostics: services.diagnostics,
			};
		},
		{
			cwd: options.cwd,
			agentDir,
			// 初始 session：--resume/--continue 用打开的既有 session；
			// 否则新建于默认 session 目录。
			sessionManager: initialSessionManager,
		},
	).catch((err) => {
		writer.releaseExcept();
		throw err;
	});
	managePiTranscript(runtime, writer);
	return { runtime, active, coordinator, leaseManager, ownedOperations, settleOperations: async () => {
		if (!operationWatcher) throw new Error("Native OperationWatcher is not bound");
		await operationWatcher.settle(runtime.session);
	} };
}
