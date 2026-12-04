# Native model-request admission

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

The runtime settles each completed request from its terminal SDK usage. Inclusive input adds uncached input, cache reads, and cache writes. A provider error, cancellation after dispatch, or missing or ambiguous input or output usage closes further dispatch with `MODEL_REQUEST_USAGE_UNKNOWN`. Cancellation closes the allowance immediately while terminal usage is unresolved. The retained SDK can represent omitted usage as zero, so zero inclusive input or zero output also closes the allowance. The same ledger covers replacement sessions and SDK summaries throughout the running Native process. An operator starts a fresh runtime to use a new allowance.

Opt-in disables the SDK agent retry loop and passes zero provider retries for routed model requests. The configured values are local allowances. The provider can use more tokens than a reservation, and the SDK can report fewer tokens than the provider bills. The runtime rejects `strict_billing`. Explicit model admission also requires a Native session, so the separate model probe refuses the setting.

## Native tool-call policy

Pass `rosclaw chat --tool-call-policy FILE` to restrict model tool calls across every session in the Native runtime. Omit the option to keep the usual tool availability. A minimal policy file contains `{"allowedTools":[]}` and gives the model no tools. A scoped policy can allow static Native tools and set limits on their use.

```json
{
  "allowedTools": ["read", "bash"],
  "exactPaths": { "read": ["notes/fixture.txt"] },
  "exactCommands": { "bash": ["printf 'fixture\\n'"] },
  "maxCalls": { "read": 2, "bash": 1 },
  "maxTotalCalls": 2,
  "visibleBudget": true,
  "visibleBudgetMode": "compact"
}
```

Policy files must be regular UTF-8 JSON files of at most 4 KiB. Duplicate keys fail with `INVALID_TOOL_CALL_POLICY`. The CLI accepts aliases that resolve to a regular policy file. This option requires the operating system's no-follow and nonblocking file-open support.

`maxCalls` and `maxTotalCalls` accept exact nonnegative safe integers. An omitted limit leaves that dimension uncapped. An invocation uses one call from both applicable limits once it passes the tool policy, even if the tool later returns an error. Arguments rejected by the policy consume no calls. The ledger stays with the Native runtime across session replacement.

`exactCommands` applies to `bash` and `process_start` and compares the submitted command string literally before the existing command handlers run. Declare exact commands without surrounding whitespace so both handlers launch the checked string unchanged. `exactPaths` applies to `read`, `write`, `edit`, and `rosclaw_deliver` and binds individual files inside the initial workspace. Mutations recheck the workspace file after effect admission. Existing workspace, operating system, daemon, and robot authorization checks still apply. Native tools registered dynamically from body capabilities are unavailable with an explicit tool policy.

For exact `rosclaw_deliver` scopes, `rosclaw chat` freezes the approved files in agentd before starting Native. Agentd resolves requests inside that workspace and verifies the file again before copying from its descriptor into private artifact storage. New sessions, named resumes, and `--continue` use the normal Native workspace selection. To use the interactive session picker with an exact delivery scope, supply `--workspace` so agentd can freeze the policy before the picker runs. Native refuses scoped delivery if agentd cannot confirm the same workspace and files.

Set `"visibleBudget":true` on a scoped policy to include the full effective tool policy in each model turn request. The snapshot includes exact commands, canonical bound paths, configured limits, and current counters. Tools that reach the SDK's execution step also return a result notice. Set `"visibleBudgetMode":"compact"` for result notices containing the policy digest and counters. The default `"full"` includes the full snapshot in results. Result notices are part of the session transcript. The legacy zero-tool policy retains its prompt-only notice format. Model request admission uses its own setting above.
