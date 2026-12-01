# ROSClaw Harness

This plugin connects a local coding agent to ROSClaw's daemon-owned robot tools. Install the ROSClaw wheel on the machine running the host and make the `rosclaw` command available there. The host must be able to access the configured daemon socket. REAL actions use the operator confirmation flow.

Begin with the robot state and capability list. Use the action ID to follow the task, cancel it, or read the terminal receipt. Report stop evidence separately from the cancellation request.
