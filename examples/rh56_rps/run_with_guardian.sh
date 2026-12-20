#!/usr/bin/env bash
# Never acquire serial ports as a side effect of launching an example.
echo 'The direct serial launcher has been retired. Use run_rosclaw_rps.sh --mode mock for the demo. Physical RH56 actions require a verified Robot Pack and guarded rosclawd execution.' >&2
exit 2
