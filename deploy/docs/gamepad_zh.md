# 宇树无线遥控器

[English](gamepad.md) | [简体中文](gamepad_zh.md) · [部署安装](../README_zh.md)

下方机载命令在 `deploy/` 目录内执行。启动前请将发布模型及外部权重下载到 `policy/`。[下载说明](../policy/README_zh.md)默认读取 `policy/depth_student.onnx`，也可通过 `--policy-file` 指定其他模型。

程序直接读取 G1 无线遥控器的数据（`LowState.wireless_remote`），无需连接 USB 手柄。选择 `gamepad` 可以播放参考动作，并按需切换到 Planner；选择 `gamepad_manager` 则以 Planner 遥控为主。下方两种模式都显式指定部署目录内的 `depth_student.onnx`；使用其他模型时可替换该路径。

## 参考动作：`gamepad`

```bash
# 从已加载的参考动作开始；无需 Planner 模型。
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type gamepad
```

| 按键 | 参考动作模式 |
|---|---|
| **Start** | 启动控制 |
| **A** | 播放或继续参考动作 |
| **B** | 回到第 0 帧并暂停 |
| **L1 / R1** | 上一个 / 下一个参考动作 |
| **Select** | 停止控制 |
| **F1** | 已传入 `--planner-file` 时切换 Planner |

## Planner 优先：`gamepad_manager`

先按[部署说明](../README_zh.md#可选-planner-模型)下载 Planner 模型。按 **Start** 会同时启动控制和 Planner。默认选中站立行走动作集；左摇杆回中时，机器人保持站立。

```bash
# Depth Student policy 控制关节，G1 遥控器调节 Planner 指令。
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type gamepad_manager \
  --planner-file "$PWD/planner/target_vel/V2/planner_sonic.onnx"
```

| 输入 | Planner 作用 |
|---|---|
| **Start** | 启控并启用 Planner |
| **A** | 立即清除运动指令 |
| **Select** | 停止控制 |
| **F2** | 用 IMU 重新初始化航向 |
| **左摇杆** | 移动；回中后站立动作集回到空闲 |
| **右摇杆** | 调整航向 |
| **方向键上 / 下 / 左 / 右** | Locomotion / Squat / Boxing / Styled Walking 动作集 |
| **X / Y** | 当前动作集下一个 / 上一个模式 |
| **B** | 回到当前动作集默认模式 |
| **L2 / R2** | 按模式调慢走速度或蹲姿高度 |

在 **Slow Walk** 模式下，L1/R1 调整右摇杆的转向灵敏度；其他行走模式用这两个键微调航向，拳击动作集则把肩键分配给出拳动作。终端会显示当前动作集和模式。如果按下 Start 后机器人一直站立，先检查是否选中了可移动的动作，再轻推左摇杆越过死区。

在 **Boxing** 动作集中，`B` 返回拳击待机，`X` 选择拳击走，`Y` 选择随机出拳；`L1`、`R1`、`L2`、`R2` 依次对应左直拳、右直拳、左勾拳、右勾拳。Slow Walk 下，`L2` / `R2` 每按一次约改变 0.1 m/s，速度范围为 0.2–0.8 m/s；`L1` / `R1` 调整转向灵敏度。Squat 下，`L2` / `R2` 每次约改变 0.1 m 的机身高度。

简单的 `gamepad` 模式也能使用 Planner。启动时加上 `--planner-file`，先按 **Start**，再按 **F1** 切换。播放参考动作时，`A` 负责播放、`B` 负责重置、L1/R1 切换动作；进入 Planner 后，`B` 清除运动指令，L1/R1 在空闲、慢走、行走、跑步、蹲姿、跪姿等模式间切换，L2/R2 调节速度或高度，左右摇杆分别控制移动和转向。若需要完整的四组动作集，请使用 `gamepad_manager`。

键盘操作见[键盘说明](keyboard_zh.md)；PICO/VR 的输入方式另见[遥操作说明](vr_zh.md)。
