import { bridgeCall } from "../bridge/bridge-client.js";

type Turn = Readonly<{ mission_id: string; session_ref: string; turn_id: string }>;
type Receipt = Turn & Readonly<{ task_id: string; operation_id: string; idempotency_key: string }>;
type Notice = (text: string, level: "info" | "warning") => void;

export class OwnedOperationInterrupt {
	private turn?: Turn;
	private receipts = new Map<string, Receipt>();
	private pending = new Map<string, Promise<void>>();
	private inputGeneration = 0;
	private notify?: Notice;

	constructor(
		private readonly home: string,
		private readonly active: () => { missionId?: string | null; sessionId: string },
	) {}

	beginInput(): number {
		this.finishTurn();
		this.notify = undefined;
		return ++this.inputGeneration;
	}

	finishTurn(): void {
		this.turn = undefined;
		this.receipts.clear();
	}

	acceptInput(generation: number, record: unknown, notify: Notice): void {
		if (generation !== this.inputGeneration || !record || typeof record !== "object") return;
		const { mission_id, pi_session_id, turn_id } = record as Record<string, unknown>;
		const active = this.active();
		if (typeof mission_id !== "string" || !mission_id || mission_id !== active.missionId
			|| typeof pi_session_id !== "string" || pi_session_id !== active.sessionId
			|| typeof turn_id !== "string" || !turn_id) return;
		this.turn = { mission_id, session_ref: pi_session_id, turn_id };
		this.notify = notify;
	}

	currentTurn(): Turn | undefined {
		const active = this.active();
		if (this.turn?.session_ref === active.sessionId && this.turn.mission_id === active.missionId) {
			return this.turn;
		}
		return undefined;
	}

	record(turn: Turn, idempotencyKey: string, receipt: unknown): void {
		if (this.currentTurn() !== turn || !receipt || typeof receipt !== "object") return;
		const claims = receipt as Record<string, unknown>;
		const { operation_id, task_id } = claims;
		if (claims.turn_id !== turn.turn_id || claims.session_ref !== turn.session_ref
			|| claims.mission_id !== turn.mission_id || claims.idempotency_key !== idempotencyKey
			|| typeof operation_id !== "string" || !operation_id || typeof task_id !== "string" || !task_id) return;
		this.receipts.set(operation_id, { ...turn, task_id, operation_id, idempotency_key: idempotencyKey });
	}

	interrupt(): void {
		const turn = this.currentTurn();
		if (!turn) return;
		const generation = this.inputGeneration;
		const sameInput = () => {
			const active = this.active();
			return generation === this.inputGeneration
				&& turn.session_ref === active.sessionId && turn.mission_id === active.missionId;
		};
		for (const [operationId, receipt] of this.receipts) {
			if (this.pending.has(operationId)) continue;
			const work = bridgeCall(this.home, "pi.op.cancel_owned", receipt).then((result) => {
				if (!sameInput()) return;
				if (result.ok === true && result.operations_cancelled === 1) {
					this.receipts.delete(operationId);
					this.notify?.(`后台操作 ${operationId} 已停止（账本 CANCELLED）`, "info");
				} else if (result.ok !== true || result.reconciliation_required === true) {
					this.warnUnconfirmed(operationId);
				}
			}).catch(() => {
				if (sameInput()) this.warnUnconfirmed(operationId);
			}).finally(() => { this.pending.delete(operationId); });
			this.pending.set(operationId, work);
		}
	}

	async drain(): Promise<void> {
		await Promise.all(this.pending.values());
	}

	private warnUnconfirmed(operationId: string): void {
		this.notify?.(`后台操作 ${operationId} 的取消结果待确认`, "warning");
	}
}
