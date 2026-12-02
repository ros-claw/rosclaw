import type { StreamFn } from "@earendil-works/pi-agent-core";
import { createAssistantMessageEventStream, type AssistantMessage } from "@earendil-works/pi-ai";

import { validateModelRequestAdmission, type ModelRequestAdmissionPolicy } from "../../native/model-request-policy.js";

/** A ledger shared by every SDK session created within one Native runtime. */
export class ModelRequestAdmission {
	private readonly policy: Readonly<ModelRequestAdmissionPolicy>;
	private inclusiveInput = 0;
	private output = 0;
	private pending = 0;
	private usageUnknown = false;

	constructor(policy: ModelRequestAdmissionPolicy) {
		validateModelRequestAdmission(policy);
		this.policy = Object.freeze({ ...policy });
	}

	private reserve(signal?: AbortSignal): void {
		if (signal?.aborted) throw new Error("MODEL_REQUEST_CANCELLED_BEFORE_DISPATCH");
		if (this.usageUnknown) throw new Error("MODEL_REQUEST_USAGE_UNKNOWN");
		const { inclusiveInputLimit, outputLimit, requestReserveInput, requestReserveOutput } = this.policy;
		// Reserve before the original stream runs or yields. Subtract the held
		// amounts first so a large measured total cannot overflow this test.
		if (requestReserveInput > inclusiveInputLimit - this.inclusiveInput - this.pending * requestReserveInput
			|| requestReserveOutput > outputLimit - this.output - this.pending * requestReserveOutput) {
			throw new Error("MODEL_REQUEST_ALLOWANCE_EXHAUSTED");
		}
		this.pending++;
	}

	private settle(message?: AssistantMessage): void {
		this.pending--;
		const usage = message?.usage;
		if (!message || !usage || !["stop", "length", "toolUse"].includes(message.stopReason)
			|| [usage.input, usage.output, usage.cacheRead, usage.cacheWrite].some(n => !Number.isSafeInteger(n) || n < 0)) {
			this.usageUnknown = true;
			return;
		}
		const input = usage.input + usage.cacheRead + usage.cacheWrite;
		const cumulativeInput = this.inclusiveInput + input;
		const cumulativeOutput = this.output + usage.output;
		// The retained SDK uses zero for omitted usage. A zero total for either
		// side cannot establish that the provider reported that counter.
		if (input <= 0 || usage.output <= 0 || !Number.isSafeInteger(cumulativeInput)
			|| !Number.isSafeInteger(cumulativeOutput)) {
			this.usageUnknown = true;
			return;
		}
		this.inclusiveInput = cumulativeInput;
		this.output = cumulativeOutput;
	}

	wrap(original: StreamFn): StreamFn {
		return async (model, context, options) => {
			this.reserve(options?.signal);
			let source: Awaited<ReturnType<StreamFn>>;
			try {
				source = await original(model, context, { ...options, maxRetries: 0 });
			} catch (error) {
				this.settle();
				throw error;
			}
			const output = createAssistantMessageEventStream();
			void (async () => {
				let settled = false;
				try {
					for await (const event of source) {
						if (event.type === "done" || event.type === "error") {
							settled = true;
							this.settle(event.type === "done" ? event.message : undefined);
							output.push(event);
							return;
						}
						output.push(event);
					}
				} catch {
					// The stream can no longer supply terminal usage.
				}
				if (settled) return;
				this.settle();
				const reason = options?.signal?.aborted ? "aborted" : "error";
				output.push({ type: "error", reason, error: {
					role: "assistant", api: model.api, provider: model.provider, model: model.id,
					content: [], timestamp: Date.now(), stopReason: reason,
					errorMessage: "MODEL_REQUEST_STREAM_USAGE_UNKNOWN",
					usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				} });
			})();
			return output;
		};
	}
}
