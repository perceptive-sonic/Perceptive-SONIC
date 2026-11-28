# Keyboard controls

[English](keyboard.md) | [简体中文](keyboard_zh.md) · [Deployment setup](../README.md)

Run the onboard commands below inside `deploy/`. Download the released model and external weights into `policy/` before launching. [Download instructions](../policy/README.md) The default model is `policy/depth_student.onnx`. Use `--policy-file` to select another model.

Run the controller in an interactive terminal: keyboard commands use standard input. The commands below pass the Depth Student policy ONNX from the deployment directory explicitly; replace that path to run a newly exported Student policy.

## Reference playback

```bash
# Select and play a converted G1 motion with the keyboard.
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type keyboard
```

| Key | Action |
|---|---|
| `]` | Start low-level control |
| `N` / `P` | Next / previous loaded reference motion |
| `T` | Play or resume the selected reference |
| `R` | Restart the reference at frame zero and pause |
| `Q` / `E` | Adjust heading |
| `I` | Reinitialize heading from the IMU |
| `O` | Stop control and exit |

The motion directory must contain CSV references prepared as described in the [deployment guide](../README.md#prepare-a-reference-motion).

## Planner mode

The planner is an optional **second ONNX model**. Prepare it using the [planner instructions](../README.md#optional-planner-model), then launch:

```bash
# The Depth Student policy controls the joints; the planner supplies motion commands.
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type keyboard \
  --planner-file "$PWD/planner/target_vel/V2/planner_sonic.onnx"
```

Press `]` to start control and `Enter` to enter or leave planner mode. The terminal prints `Planner enabled` when it is active. Planner commands have momentum: holding a direction increases motion, and releasing it decelerates. `R`, `` ` ``, or `~` clears planner momentum immediately; `O` exits the process.

| Key | Planner action |
|---|---|
| `W` / `S` | Forward / backward |
| `A` / `D` | Steer while moving |
| `Q` / `E` | Turn in place |
| `,` / `.` | Translate left / right |
| `9` / `0` | Decrease / increase speed |
| `-` / `=` | Decrease / increase height in squat modes |
| `N` / `P` | Next / previous motion set |
| `1`–`8` | Select a mode within the current set |

The four motion sets are **Locomotion**, **Squat**, **Boxing**, and **Styled Walking**. `N` and `P` change sets; `1` selects each set's first mode.

| Set | Number keys and modes |
|---|---|
| Locomotion | `1` Slow Walk · `2` Walk · `3` Run · `4` Forward Jump · `5` Stealth Walk · `6` Injured Walk |
| Squat | `1` Idle Squat · `2` Kneel (both legs) · `3` Kneel · `4` Crawling · `5` Elbow Crawling |
| Boxing | `1` Idle Boxing · `2` Walk Boxing · `3` Left Punch · `4` Right Punch · `5` Random Punch · `6` Left Hook · `7` Right Hook |
| Styled Walking | `1` Ledge Walk · `2` Object Carrying · `3` Stealth Walk 2 · `4` Happy Dance Walk · `5` Zombie Walk · `6` Gun Walk · `7` Scare Walk |

`9`/`0` adjust speed within the selected mode's range: Slow Walk approximately 0.2–0.8 m/s, Run 1.5–3.0 m/s, Crawling 0.4–1.0 m/s, Elbow Crawling 0.7–1.0 m/s, and boxing walks 0.7–1.5 m/s. `-`/`=` adjust height only in squat modes, approximately 0.2–0.8 m. Static poses do not respond to movement keys until a moving mode is selected. Available styles depend on the separately downloaded planner model.

For wireless control, see the [Unitree remote guide](gamepad.md). For PICO input, see the [VR guide](vr.md).
