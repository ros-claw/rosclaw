# Native model-request admission

> **1.5 status.** Native Agent and `rosclaw chat` are retired. See
> [ADR-0024](adr/0024-native-retirement.md). Current hosts own model
> requests. The notes below describe the retired Native runtime.

Set `ROSCLAW_NATIVE_MODEL_REQUEST_ADMISSION` for a single `rosclaw chat` invocation to enable a local request allowance in Native Pi.

```sh
ROSCLAW_NATIVE_MODEL_REQUEST_ADMISSION='{
  "version":1,
  "lifetime":"runtime",
  "guarantee":"local_reservation",
  "inclusiveInputLimit":20000,
  "outputLimit":4000,
  "requestReserveInput":4000,
  "requestReserveOutput":1000
}' rosclaw chat
```

All four token counts must be positive safe integers. Each request reserves its configured input and output amounts before the SDK dispatches. The reservation shares the allowance with previous measured usage and other in-flight reservations. The CLI reports `MODEL_REQUEST_ALLOWANCE_EXHAUSTED` when either dimension has insufficient capacity.

The runtime settles each request from its terminal SDK usage. Inclusive input adds uncached input, cache reads, and cache writes. A provider error, cancellation after dispatch, or missing or ambiguous input or output usage closes further dispatch with `MODEL_REQUEST_USAGE_UNKNOWN`. The retained SDK can represent omitted usage as zero, so zero inclusive input or zero output also closes the allowance. The same ledger covers replacement sessions and SDK summaries throughout the running Native process. An operator starts a fresh runtime to use a new allowance.

Opt-in disables the SDK agent retry loop and passes zero provider retries for routed model requests. The configured values are local allowances. The provider can use more tokens than a reservation, and the SDK can report fewer tokens than the provider bills. The runtime rejects `strict_billing`. Explicit model admission also requires a Native session, so the separate model probe refuses the setting.

## Native zero-tool policy

Pass `rosclaw chat --tool-call-policy FILE` to disable model tool calls for that Native runtime, including any session the runtime opens. A minimal policy file contains `{"allowedTools":[]}`. Omit the option to keep the usual tool availability.

Policy files must be regular UTF-8 JSON files of at most 4 KiB. Duplicate keys fail with `INVALID_TOOL_CALL_POLICY`. The CLI accepts aliases that resolve to a regular policy file. This option requires the operating system's no-follow and nonblocking file-open support.

Set `"visibleBudget":true` to include a zero-budget snapshot in the system prompt for model turns. The optional `"visibleBudgetMode":"compact"` includes the policy digest and zero counters. The default `"full"` includes the zero limits as well. Both modes apply to the system prompt.

The file can also specify `"maxCalls":{}` and `"maxTotalCalls":0`. Numeric forms of exact zero, such as `-0.00e+3`, are accepted. Other policy fields, nonempty allowlists, and nonzero call budgets fail with `TOOL_CALL_POLICY_UNSUPPORTED`. Model request admission uses its own setting above.
