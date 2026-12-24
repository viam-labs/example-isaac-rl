# DoCommands

Every reply below was captured from a live machine (the Viam simulation sandbox, 2026-12-23); values will differ on yours.

## `train` (`<namespace>:isaac-rl:train`)

| Command | Reply |
|---|---|
| `{"command": "train"}` | `{"started": "lift-20261223-214029"}` |
| `{"command": "train"}` while a run trains | `{"error": "already training (lift-20261223-214029): wait for it to finish, or send {\"command\": \"stop\"}"}` |
| `{"command": "status"}` before any run | `{"name": null, "phase": "no run yet", "message": "send {\"command\": \"train\"} to start one"}` |
| `{"command": "status"}` while training | `{"name": "lift-20261223-214029", "phase": "training", "step": 47, "total_steps": 240, "percent": 19.6}`, plus `eta_s` (seconds left) and `success_rate` once episodes have finished |
| `{"command": "status"}` after the run | `"phase": "done"` and `"policy": "<run name>"` (also `stopped`, `failed` with an `error`, or `ended` for an older run) |
| `{"command": "stop"}` | `{"stopped": "<run name>"}`, or `{"stopped": null, "message": "no run is training"}` |
| `{"command": "runs"}` | `{"runs": [{"name": "lift-20261223-214029", "policy": true}]}` (newest first) |

Phases: `starting` (Isaac Lab is loading; the first run on a new machine also downloads the robot, a few minutes),
`training`, `done`, `stopped`, `failed`.

## `run` (`<namespace>:isaac-rl:run`)

| Command | Reply |
|---|---|
| `{"command": "run", "episodes": 10, "seed": 1}` | `{"playing": "pretrained", "episodes": 10}`; `policy` picks another: a run name or a `.pt` path |
| `{"command": "run"}` while playing | `{"error": "a policy is already playing: send {\"command\": \"stop\"} first"}` |
| `{"command": "status"}` | `{"phase": "playing" or "done" or "stopped" or "failed", "policy": ..., "episodes_asked": 10, "success_rate": 0.3, "episodes": [...]}` |
| `{"command": "stop"}` | `{"stopping": true}` (stops after the current step) |

One entry of `episodes`:

```json
{"episode": 2, "success": true, "closest_to_target_m": 0.025, "max_cube_height_m": 0.382,
 "cube_start": [0.49, 0.076, 0.02], "target": [0.558, -0.203, 0.257],
 "late_steps": 5, "read_ms_median": 25.1, "act_ms_median": 15.0}
```

`late_steps` counts the steps (of 100) that took longer than 0.05 s; `read_ms_median` and `act_ms_median` are the time
spent reading the cell and sending the joint targets each step.
