# 键盘操作

[English](keyboard.md) | [简体中文](keyboard_zh.md) · [部署安装](../README_zh.md)

下方机载命令在 `deploy/` 目录内执行。启动前请将发布模型及外部权重下载到 `policy/`。[下载说明](../policy/README_zh.md)默认读取 `policy/depth_student.onnx`，也可通过 `--policy-file` 指定其他模型。

键盘操作需要交互式终端，后台启动或没有终端输入时无法读取按键。下方命令显式指定部署目录内的 Depth Student policy ONNX；使用其他模型时可替换该路径。

## 参考动作播放

```bash
# 用键盘选择并播放转换后的 G1 参考动作。
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type keyboard
```

| 按键 | 作用 |
|---|---|
| `]` | 启动底层控制 |
| `N` / `P` | 下一个 / 上一个参考动作 |
| `T` | 播放或继续当前动作 |
| `R` | 回到第 0 帧并暂停 |
| `Q` / `E` | 微调航向 |
| `I` | 用 IMU 重新初始化航向 |
| `O` | 停止控制并退出 |

动作目录中需要有 CSV 文件；生成方法见[部署说明](../README_zh.md#准备参考动作)。

## Planner 模式

Planner 使用另一份 ONNX 模型。先按[部署说明](../README_zh.md#可选-planner-模型)下载，再用下面的命令启动：

```bash
# Depth Student policy 控制关节，Planner 生成运动指令。
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type keyboard \
  --planner-file "$PWD/planner/target_vel/V2/planner_sonic.onnx"
```

先按 `]` 启动控制，再按 `Enter` 进入 Planner；终端会显示 `Planner enabled`。再按一次 `Enter` 即可返回参考动作模式。移动按键带有动量：按住会持续加速，松开后逐渐减速。需要马上停下运动时按 `R`、`` ` `` 或 `~`；按 `O` 退出程序。

| 按键 | Planner 作用 |
|---|---|
| `W` / `S` | 前进 / 后退 |
| `A` / `D` | 行进时转向 |
| `Q` / `E` | 原地转向 |
| `,` / `.` | 左 / 右平移 |
| `9` / `0` | 降低 / 提高速度 |
| `-` / `=` | 蹲姿模式下降低 / 提高高度 |
| `N` / `P` | 下一个 / 上一个动作集 |
| `1`–`8` | 选择当前动作集中的模式 |

Planner 提供 **Locomotion、Squat、Boxing、Styled Walking** 四组动作。用 `N` / `P` 切换组别；进入一组后默认选中第一个模式，也可以按数字键直接选择。

| 动作集 | 数字键与模式 |
|---|---|
| Locomotion | `1` 慢走 · `2` 行走 · `3` 跑步 · `4` 前跳 · `5` 潜行走 · `6` 受伤步态 |
| Squat | `1` 蹲姿待机 · `2` 双膝跪 · `3` 跪姿 · `4` 爬行 · `5` 肘部爬行 |
| Boxing | `1` 拳击待机 · `2` 拳击走 · `3` 左直拳 · `4` 右直拳 · `5` 随机出拳 · `6` 左勾拳 · `7` 右勾拳 |
| Styled Walking | `1` 窄边走 · `2` 搬物走 · `3` 潜行走 2 · `4` 欢快舞步走 · `5` 僵尸走 · `6` 持枪走 · `7` 惊吓走 |

按 `9` / `0` 调速。不同动作的范围不同：慢走约 0.2–0.8 m/s，跑步 1.5–3.0 m/s，爬行 0.4–1.0 m/s，肘部爬行 0.7–1.0 m/s，拳击走 0.7–1.5 m/s。`-` / `=` 仅在蹲姿动作中调节机身高度，范围约 0.2–0.8 m。选择蹲姿待机等静态动作时，按移动键不会前进；先切换到可移动动作即可。具体可用的动作风格以下载的 Planner 模型为准。

无线遥控器和 PICO 的操作方法分别见[遥控器说明](gamepad_zh.md)和[VR 说明](vr_zh.md)。
