export interface ModelRequestAdmissionPolicy {
	version: 1;
	lifetime: "runtime";
	guarantee: "local_reservation";
	inclusiveInputLimit: number;
	outputLimit: number;
	requestReserveInput: number;
	requestReserveOutput: number;
}

const numericFields = ["inclusiveInputLimit", "outputLimit", "requestReserveInput", "requestReserveOutput"] as const;
const fields = ["version", "lifetime", "guarantee", ...numericFields];

export function validateModelRequestAdmission(value: unknown): asserts value is ModelRequestAdmissionPolicy {
	if (!value || typeof value !== "object" || Array.isArray(value)) {
		throw new Error("INVALID_MODEL_REQUEST_ADMISSION");
	}
	const policy = value as Record<string, unknown>;
	if (policy.guarantee === "strict_billing") {
		throw new Error("MODEL_REQUEST_BILLING_GUARANTEE_UNSUPPORTED");
	}
	if (Object.keys(policy).length !== fields.length || fields.some(key => !Object.hasOwn(policy, key))
		|| policy.version !== 1 || policy.lifetime !== "runtime" || policy.guarantee !== "local_reservation"
		|| numericFields.some(key => typeof policy[key] !== "number" || !Number.isSafeInteger(policy[key]) || policy[key] <= 0)
		|| Number(policy.requestReserveInput) > Number(policy.inclusiveInputLimit)
		|| Number(policy.requestReserveOutput) > Number(policy.outputLimit)) {
		throw new Error("INVALID_MODEL_REQUEST_ADMISSION");
	}
}

export function parseModelRequestAdmission(value: string | undefined): ModelRequestAdmissionPolicy | undefined {
	if (value === undefined) return undefined;
	let policy: unknown;
	try {
		policy = JSON.parse(value);
	} catch {
		throw new Error("INVALID_MODEL_REQUEST_ADMISSION");
	}
	validateModelRequestAdmission(policy);
	return policy;
}
