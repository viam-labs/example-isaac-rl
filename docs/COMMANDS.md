# DoCommands

Every reply below was captured from a live machine (the Viam simulation sandbox, 2026-12-23); values will differ on yours.

## `train` (`<namespace>:isaac-rl:train`)

| Command | Reply |
|---|---|
| `{"command": "train"}` | `{"started": "lift-20261223-214029"}` |
| `{"command": "train"}` while a run trains | `{"error": "already training (lift-20261223-214029): wait for it to finish, or send {\"command\": \"stop\"}"}` |
| `{"command": "status"}` before any run | `{"name": null, "phase": "no run yet", "message": "send {\"command\": \"train\"} to start one"}` |
| `{"command": "status"}` while training | `{"name": "lift-20261223-233143", "run_dir": "<module data>/runs/lift-20261223-233143", "phase": "training", "step": 2703, "total_steps": 12000, "percent": 22.5, "eta_s": 1178, "success_rate": 0.521}` (`success_rate` appears once episodes have finished) |
| `{"command": "status"}` after the run | `"phase": "done"` and `"policy": "<run name>"` (also `stopped`, `failed` with an `error`, or `ended` for an older run) |
| `{"command": "stop"}` | `{"stopped": "<run name>"}`, or `{"stopped": null, "message": "no run is training"}`. A stopped run keeps its checkpoints but has no `policy.pt` |
| `{"command": "runs"}` | `{"runs": [{"name": "lift-20261223-214029", "policy": true}]}` (newest first) |

Phases: `starting` (Isaac Lab is loading; the first run on a new machine also downloads the robot, a few minutes),
`training`, `done`, `stopped`, `failed`.

## `run` (`<namespace>:isaac-rl:run`)

| Command | Reply |
|---|---|
| `{"command": "run", "episodes": 10, "seed": 1}` | `{"playing": "pretrained", "episodes": 10}`; `policy` picks another: a run name or a `.pt` path |
| `{"command": "run"}` while playing | `{"error": "a policy is already playing: send {\"command\": \"stop\"} first"}` |
| `{"command": "status"}` | `{"phase": "idle"}` before any run; then `{"phase": "playing" or "done" or "stopped" or "failed", "policy": ..., "episodes_asked": 20, "success_rate": 0.8, "episodes": [...]}`. An episode stopped part-way isn't counted |
| `{"command": "stop"}` | `{"stopping": true}` (stops after the current step) |

One entry of `episodes`:

```json
{"episode": 2, "success": true, "closest_to_target_m": 0.025, "max_cube_height_m": 0.382,
 "cube_start": [0.49, 0.076, 0.02], "target": [0.558, -0.203, 0.257],
 "late_steps": 5, "read_ms_median": 25.1, "act_ms_median": 15.0}
```

`late_steps` counts the steps (of 100) that took longer than 0.05 s; `read_ms_median` and `act_ms_median` are the time
spent reading the cell and sending the joint targets each step.
