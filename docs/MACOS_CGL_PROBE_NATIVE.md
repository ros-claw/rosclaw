# Diagnose macOS OpenGL pixel formats

Run the diagnostic with the Python environment used by the simulation suite.
On macOS the optional `rosclaw-sandbox-mujoco` package selects MuJoCo 3.13.0
and PyOpenGL 3.1.10. The probe checks the source hashes before native use.
An incompatible installation can produce `BOUNDARY_ERROR` with no attempts.
Reinstall the plugin in a fresh environment before diagnosing GPU availability.

```bash
python tools/diagnostics/macos_cgl_probe_native.py
```

The process tries three fixed pixel formats in order. It starts with the MuJoCo
3.13.0 defaults, removes multisampling on the second attempt, and also drops
the acceleration requirement on the third. All native calls run on a fresh
thread in a subprocess. The command ends a stalled subprocess after 30 seconds.

The command writes one JSON report to stdout and bounded JSON stage events
to stderr. The report includes the exact requested attributes, native return
codes, the number of matching formats, context creation and cleanup, and the
OpenGL vendor, renderer and version whenever the context supplies them.

- `OBSERVED` means the attempt report was collected. Check `succeeded_count`
  and the individual attempt rows. Zero successes yields exit code 1.
- `NOT_APPLICABLE` means the platform is outside macOS. The command exits
  without loading graphics bindings.
- `BOUNDARY_ERROR` includes failures before native attempts, such as a mismatch
  against the pinned MuJoCo sources.
- `STOPPED_CLEANUP_FAILURE` means a native cleanup step failed. The command
  stops the remaining attempts and exits 1 even after an earlier success.
- `PROCESS_TIMEOUT` and `PROCESS_FAILED` report an interrupted or invalid
  worker result. Use the last stderr event to locate the interrupted stage.

The probe uses the installed MuJoCo declarations for CGL calls. It reads
graphics metadata through the source-checked public PyOpenGL
`GL.glGetString` interface. A successful pixel-format negotiation does not
measure the accuracy of camera output. The simulation suite verifies camera
output separately.

Related changes
[#691](https://github.com/ros-claw/rosclaw/pull/691) and
[#693](https://github.com/ros-claw/rosclaw/pull/693).
