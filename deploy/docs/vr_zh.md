# PICO / VR 遥操作

[English](vr.md) | [简体中文](vr_zh.md) · [部署安装](../README_zh.md)

下方机载命令在 `deploy/` 目录内执行。启动前请将发布模型及外部权重下载到 `policy/`。[下载说明](../policy/README_zh.md)默认读取 `policy/depth_student.onnx`，也可通过 `--policy-file` 指定其他模型。

PICO 头显和脚部 tracker 采集动作，经 ZMQ 发送给 G1 的部署程序。发送端使用 GEAR-SONIC 提供的工具；机载程序接收动作后，由 `depth_student.onnx` 计算关节目标。XRoboToolkit、tracker 配对和 PICO 服务的安装步骤见 GEAR-SONIC 的 [VR 安装说明](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/vr_teleop_setup.md)。

## 启动发送端和部署端

PICO App 中的 **PC Service IP** 填运行发送端的机器地址，头显必须能够访问该地址。部署程序还需要连接发送端的 ZMQ 地址和端口；如果发送端与部署程序在同一台机器上，可用 `localhost:5556`。`./run.sh real` 会自动选择连接机器人的网卡；它与 PICO 所用的网络地址不是一回事。

```bash
# 终端 A：在 GEAR-SONIC 环境中发布 PICO 跟踪数据。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
cd "$GEAR_SONIC_ROOT"
source .venv_teleop/bin/activate
python gear_sonic/scripts/pico_manager_thread_server.py --manager --port 5556
```

```bash
# 终端 B：接收动作流并运行 Depth Student policy。
./run.sh real "$PWD/reference/generated" \
  --policy-file "$PWD/policy/depth_student.onnx" \
  --input-type zmq_manager --zmq-host localhost --zmq-port 5556 \
  --zmq-topic pose --planner-file "$PWD/planner/target_vel/V2/planner_sonic.onnx" \
  --network-obs-logdir "$PWD/logs/network_obs"
```

如果要使用 `PLANNER` 模式，先按[部署说明](../README_zh.md#可选-planner-模型)下载 Planner 模型。即使通过 VR 输入动作，启动程序时仍需传入参考动作目录；生成方法见部署说明。待 RealSense 深度流就绪后再启动控制。

## PICO 操作与 encoder 模式

标定时站直、双脚并拢，按 PICO 的提示摆好手臂。在 PICO App 中启用头部和手柄跟踪，将 Motion Tracker 设为 **Full body**，再开始发送数据。

| PICO 操作 | 控制状态 | ONNX encoder 模式 |
|---|---|---|
| **A+B+X+Y** | 启控、全身标定并进入 Planner | G1 (`0`) |
| **A+X** | 切到全身 `POSE`，或返回 Planner | `POSE` 下为 SMPL (`2`) |
| **按下左摇杆** | 进入上身 `VR_3PT` 并标定手腕 | Teleop (`1`) |
| 再按 **A+B+X+Y** | 停止控制 | — |
| 部署终端按 **`O`** | 停止并退出 | — |

`POSE` 使用脚部 tracker 在内的全身 SMPL 动作；`VR_3PT` 跟踪上身目标，下半身则沿用运动参考。切换模式前，先让自身姿态与机器人当前姿态对齐。ZMQ 中的 `pose` topic 发送动作，`command` 发送模式切换和启停事件，`planner` 发送规划指令。

启用观测日志后，程序会在每个控制步记录 `proprio`、`encoder_obs` 和 `depth`。查看 `encoder_mode` 可确认当前使用的是 G1、teleop 还是 SMPL 输入。日志写在 `logs/`，不会被 Git 跟踪。[无线遥控器](gamepad_zh.md)的操作方式与 PICO 输入不同。
