# Native model-request admission

Set `ROSCLAW_NATIVE_MODEL_REQUEST_ADMISSION` for a single `rosclaw chat` invocation to enable a local request allowance in Native Pi 0.85.1.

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

Opt-in disables the SDK agent retry loop and passes zero provider retries for routed model requests. The configured values are local allowances. The provider can use more tokens than a reservation, and the SDK can report fewer tokens than the provider bills. The runtime rejects `strict_billing`. Explicit model admission also requires a Native session, so the separate model probe refuses the setting. `--tool-call-policy` retains its existing unsupported status in this Native release.
