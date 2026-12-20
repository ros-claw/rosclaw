# RH56 Rock-Paper-Scissors

Play against a software hand or run a reproducible recording exercise.
The second software hand signals the result. The example records the
move commitment, gestures, telemetry, round results and session evidence.
It cannot open a camera or serial device.

## One recorded round

From the repository root, install Core with the recording extra and run
the software example. The explicit ephemeral option keeps skill statistics
in memory and leaves the Practice recording on disk.

```bash
python -m pip install '.[recording]'
RPS_PYTHON="$(command -v python)" examples/rh56_rps/run_rosclaw_rps.sh \
  --ephemeral --mode mock --auto --rounds 1
```

Remove `--auto` to play by keyboard. Each round must finish and every
gesture must verify, including the referee gestures. A failed round,
an interrupted game or a missing requested recording returns a nonzero
exit status. Use the printed practice ID to [check the recording and
index it in SeekDB](docs/seekdb_tutorial.md). For persistent skill
statistics, configure the workspace SeekDB connection and omit
`--ephemeral`.

`run_demo.sh`, `run_ui.sh` and the Python module entrypoints now use
the same terminal session. The former camera and guardian launchers
exit without manipulating devices or signalling processes. A software
result cannot establish camera timing, hand temperature, physical
success or an emergency stop. REAL actions require a qualified Robot
Integration and operator approval through rosclawd.
