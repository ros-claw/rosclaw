# RH56 Rock-Paper-Scissors skill

The software example runs the player and referee with mock telemetry.
It records a commitment, the revealed move and the outcome of each round.
The controller uses six coordinates in the order little, ring, middle,
index, thumb and thumb rotation. Values range from 0 (closed) to 1000
(open). The recording cannot verify a physical pose or camera stream.

From the repository root, follow the [setup guide](../../../../README.md)
and check the package.

```bash
rosclaw skill validate examples/rh56_rps/configs/dual/skills/rh56_rps
examples/rh56_rps/run_rosclaw_rps.sh --ephemeral --mode mock --auto --rounds 1
```
