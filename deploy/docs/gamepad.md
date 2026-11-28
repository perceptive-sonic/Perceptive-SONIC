# Unitree wireless remote

[English](gamepad.md) | [简体中文](gamepad_zh.md) · [Deployment setup](../README.md)

Run the onboard commands below inside `deploy/`. Download the released model and external weights into `policy/` before launching. [Download instructions](../policy/README.md) The default model is `policy/depth_student.onnx`. Use `--policy-file` to select another model.

The controller reads the G1 remote from Unitree `LowState.wireless_remote`; it does not need a separate USB gamepad. Use `gamepad` for reference playback with optional planner switching, or `gamepad_manager` for planner-first control. Both examples pass the local `depth_student.onnx` explicitly; replace its path to use a newly exported policy.

## Reference playback: `gamepad`

```bash
# Start with a loaded reference motion; the planner model is optional.
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type gamepad
```

| Button | Reference mode |
|---|---|
| **Start** | Start control |
| **A** | Play or resume the reference |
| **B** | Restart at frame zero and pause |
| **L1 / R1** | Previous / next reference |
| **Select** | Stop control |
| **F1** | Toggle planner if `--planner-file` was supplied |

## Planner-first control: `gamepad_manager`

First prepare the [separate planner model](../README.md#optional-planner-model). Pressing **Start** then starts control and enters planner mode. With the left stick centered, the default locomotion mode remains idle.

```bash
# Run the Depth Student policy with planner commands from the G1 wireless remote.
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type gamepad_manager \
  --planner-file "$PWD/planner/target_vel/V2/planner_sonic.onnx"
```

| Input | Planner action |
|---|---|
| **Start** | Start control and enable planner |
| **A** | Clear motion immediately |
| **Select** | Stop control |
| **F2** | Reinitialize heading from IMU |
| **Left stick** | Move; centered stick returns locomotion to idle |
| **Right stick** | Adjust heading |
| **D-pad up / down / left / right** | Locomotion / Squat / Boxing / Styled Walking set |
| **X / Y** | Next / previous mode within the set |
| **B** | Return to the set's default mode |
| **L2 / R2** | Slow-walk speed or squat height, depending on mode |

In the **Slow Walk** mode, L1/R1 adjust right-stick turn gain. In other moving modes they adjust heading; the boxing set assigns shoulder buttons to punches. The current planner set and mode are printed in the terminal. If the robot stands still after Start, confirm the left stick is beyond its dead zone and a moving mode is selected.

In the **Boxing** set, `B` returns to Idle Boxing, `X` selects Walk Boxing, `Y` selects Random Punch, and `L1`/`R1`/`L2`/`R2` select Left Punch, Right Punch, Left Hook, and Right Hook. In Slow Walk, `L2`/`R2` change speed by approximately 0.1 m/s per press within 0.2–0.8 m/s; `L1`/`R1` change right-stick turn gain. In Squat, `L2`/`R2` change height by approximately 0.1 m.

The simpler `gamepad` mode can also use the planner: pass `--planner-file`, press **Start**, then **F1** to toggle planner. In reference mode, `A` plays and `B` resets the motion while L1/R1 change clips. In planner mode, `B` clears motion, L1/R1 cycle a smaller mode list (Idle, Slow Walk, Walk, Run, Squat, Kneel), L2/R2 adjust speed or height, the left stick moves, and the right stick turns. `gamepad_manager` provides the four full motion sets.

The [keyboard guide](keyboard.md) lists planner speed and height keys; [VR operation](vr.md) uses a different input path.
