# Perceptive SONIC

[![Isaac Lab v2.3.2](https://img.shields.io/badge/Isaac%20Lab-v2.3.2-76B900?style=flat-square)](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2)
[![Isaac Sim 5.1](https://img.shields.io/badge/Isaac%20Sim-5.1-2E7D32?style=flat-square)](https://docs.nvidia.com/isaacsim/5.1.0/)
[![Code license Apache 2.0](https://img.shields.io/badge/Code%20license-Apache%202.0-2563EB?style=flat-square)](LICENSE)
[![Models on Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-F9AB00?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/perceptive-sonic/Perceptive-SONIC-Models)

[项目网站](https://perceptive-sonic.github.io/) · [论文](#论文) · [模型](#下载发布模型) · [数据指南](docs/DATABASE.md)

[English](README.md) | [简体中文](README_zh.md)

Perceptive SONIC 在冻结的 SONIC 全身动作跟踪器上叠加关节动作残差，让机器人能够应对复杂地形。Teacher policy 读取局部高程图，并分别从左右脚的位置查询地形；Depth Student policy 则通过在线 DAgger，从深度图学习 Teacher policy 的残差动作均值和空间特征。输入的运动参考不需要随地形修改。

仓库包含 Teacher policy 和 Depth Student policy 的训练、播放和录制脚本、机载部署程序，以及训练和测试动作的固定清单。按下方步骤下载模型到默认路径。[Hugging Face 模型仓库](https://huggingface.co/perceptive-sonic/Perceptive-SONIC-Models)

## 克隆源码

部署代码位于 `deploy/` 子模块。首次克隆时同时检出主仓库和固定版本的部署代码。

```bash
git clone --recurse-submodules https://github.com/perceptive-sonic/Perceptive-SONIC.git
cd Perceptive-SONIC
```

已克隆主仓库的用户请先更新主仓库，再在仓库根目录初始化子模块。

```bash
git submodule update --init --recursive
```

如果 GitHub 要求验证身份，请使用对两个仓库都有访问权限的账号。

从旧版本迁移时，如果 `deploy/` 中保留的本地文件导致子模块无法初始化，请先移出这些文件，初始化后再放回原路径。

## 下载发布模型

在仓库根目录执行以下命令。

```bash
python -m pip install -U huggingface_hub
hf download perceptive-sonic/Perceptive-SONIC-Models \
  policy/teacher/privilege_teacher.pt policy/student/depth_student.pt \
  deploy/policy/depth_student.onnx deploy/policy/depth_student.onnx.data \
  --revision main --local-dir .
(cd policy && sha256sum -c SHA256SUMS)
(cd deploy/policy && sha256sum -c SHA256SUMS)
```

## 效果预览

以下视频展示 Depth Student policy 在不同地形上的表现。

### 同一动作跨不同地形

同一段正常行走动作，分别放到六种地形上。

<table>
  <tr>
    <td align="center"><strong>平地</strong><br><img src="media/readme/normal_walk_flat.gif" width="260" alt="正常行走：平地"></td>
    <td align="center"><strong>下楼梯</strong><br><img src="media/readme/normal_walk_pyramid_stairs.gif" width="260" alt="正常行走：下楼梯"></td>
    <td align="center"><strong>上楼梯</strong><br><img src="media/readme/normal_walk_inverse_pyramid_stairs.gif" width="260" alt="正常行走：上楼梯"></td>
  </tr>
  <tr>
    <td align="center"><strong>斜坡</strong><br><img src="media/readme/normal_walk_rough_pyramid_slope.gif" width="260" alt="正常行走：斜坡"></td>
    <td align="center"><strong>离散障碍</strong><br><img src="media/readme/normal_walk_discrete_obstacles.gif" width="260" alt="正常行走：离散障碍"></td>
    <td align="center"><strong>粗糙地形</strong><br><img src="media/readme/normal_walk_rough.gif" width="260" alt="正常行走：粗糙地形"></td>
  </tr>
</table>

### 同一地形上的不同动作

地形固定为上楼梯，换成四段不同的全身动作。

<table width="100%">
  <tr>
    <td align="center" width="50%"><strong>正常行走</strong><br><img src="media/readme/normal_walk_inverse_pyramid_stairs.gif" width="320" alt="正常行走：上楼梯"></td>
    <td align="center" width="50%"><strong>转身起跑</strong><br><img src="media/readme/turn_start_jog_inverse_pyramid_stairs.gif" width="320" alt="转身起跑：上楼梯"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><strong>躯干受伤慢跑</strong><br><img src="media/readme/injured_torso_jog_inverse_pyramid_stairs.gif" width="320" alt="躯干受伤慢跑：上楼梯"></td>
    <td align="center" width="50%"><strong>虚弱步态</strong><br><img src="media/readme/weakened_walk_inverse_pyramid_stairs.gif" width="320" alt="虚弱步态：上楼梯"></td>
  </tr>
</table>

### 实机部署片段

实机视频展示了室内楼梯、Planner 控制下的室外楼梯，以及 VR 遥操作。

<table width="100%">
  <tr>
    <td align="center" width="50%"><strong>室内楼梯 · VR 遥操作</strong><br><img src="media/readme/real_indoor_stairs.gif" width="440" alt="VR 遥操作：室内楼梯"></td>
    <td align="center" width="50%"><strong>石阶 · Planner · 上楼</strong><br><img src="media/readme/real_planner_stone_stairs_up.gif" width="440" alt="Planner：上石阶"></td>
  </tr>
  <tr>
    <td align="center"><strong>石阶 · Planner · 下楼</strong><br><img src="media/readme/real_planner_stone_stairs_down.gif" width="440" alt="Planner：下石阶"></td>
    <td align="center"><strong>木阶 · Planner · 下楼</strong><br><img src="media/readme/real_planner_wooden_stairs_down.gif" width="440" alt="Planner：下木阶"></td>
  </tr>
  <tr>
    <td align="center"><strong>木阶 · Planner · 上楼</strong><br><img src="media/readme/real_planner_wooden_stairs_up.gif" width="440" alt="Planner：上木阶"></td>
    <td align="center"><strong>草地 · VR 遥操作</strong><br><img src="media/readme/real_vr_grass.gif" width="440" alt="VR 遥操作：草地"></td>
  </tr>
  <tr>
    <td align="center"><strong>石阶 · VR 遥操作 · 下楼</strong><br><img src="media/readme/real_vr_stone_stairs_down.gif" width="440" alt="VR 遥操作：下石阶"></td>
    <td align="center"><strong>石阶 · VR 遥操作 · 上楼</strong><br><img src="media/readme/real_vr_stone_stairs_up.gif" width="440" alt="VR 遥操作：上石阶"></td>
  </tr>
</table>

## 环境与依赖

- Linux、NVIDIA GPU、Python 3.11、Isaac Sim 5.1 和 Isaac Lab v2.3.2。请按 NVIDIA 的 [Isaac Lab 安装指南](https://docs.nvidia.com/isaaclab/2.3/isaac-lab/local-installation)配置，并检出 `v2.3.2` 标签，再安装本仓库的依赖。
- [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) 源码，以及 [NVIDIA 模型仓库](https://huggingface.co/nvidia/GEAR-SONIC)中的原始 `sonic_release` 权重。
- 三个公开动作数据源；获取和转换方法见[数据库配置](docs/DATABASE.md)。

代码已在 GEAR-SONIC 提交 `7f15131` 上验证。SONIC 官方的 G1 URDF 带有固定的灵巧手链路；这里为 Teacher policy 和 Depth Student policy 提供 [GRAIL](https://github.com/NVlabs/GRAIL) 使用的[无灵巧手版本](source/unitree_rl_lab/unitree_rl_lab/assets/robots/sonic_g1_nodex.urdf)，该文件仍遵循 [GRAIL 的 NVIDIA License](source/unitree_rl_lab/unitree_rl_lab/assets/robots/LICENSE.GRAIL)（含非商用限制）。如需带灵巧手的模型，可使用 [SONIC 原始 URDF](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic/data/assets/robot_description/urdf/g1/main.urdf)。SONIC 权重和原始动作数据集需从各自来源获取。

## 数据准备与筛选

动作数据库通过各自的数据转换流程整合 BONES-SEED、MotionDecode 和 AMASS。BONES 动作还会依次经过 GEAR-SONIC 上游质量筛选和本仓库的[脚支撑筛选](scripts/perceptive_sonic/filter_foot_supported_motions.py)，排除明确的爬行、跪姿、躺卧、坐姿、翻滚、跌倒以及用手或头支撑的地面动作。MotionDecode 和 AMASS 使用各自的转换或重定向流程，不使用这个 BONES 专用筛选器。准确的下载、转换、筛选和校验命令见[数据库配置](docs/DATABASE.md)。

发布实验不会从全部转换结果中动态发现动作，也不会静默地重新运行可能变化的质量筛选。数据库组装严格选取固定的 [`sources.jsonl`](configs/database/sources.jsonl) 清单，其中包含 18,562 段训练动作和 7,889 段测试动作；准确的动作键也分别记录在 [`train_keys.txt`](configs/database/train_keys.txt) 和 [`test_keys.txt`](configs/database/test_keys.txt) 中。

以下命令都在仓库根目录执行。先将 `/path/to/...` 改为本机路径。

```bash
# 克隆训练时使用的 SONIC 版本。
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout \
  https://github.com/NVlabs/GR00T-WholeBodyControl.git /path/to/GR00T-WholeBodyControl
GIT_LFS_SKIP_SMUDGE=1 git -C /path/to/GR00T-WholeBodyControl checkout 7f15131
git -C /path/to/GR00T-WholeBodyControl lfs pull \
  --include 'gear_sonic/data/assets/robot_description/**' --exclude ''
```

```bash
# 在 Isaac Lab / Isaac Sim 环境中安装项目依赖。
python -m pip install -U "pip>=25.3"
python -m pip install -e source/unitree_rl_lab
python -m pip install -e "rsl_rl[sonic]"
build_constraints=$(mktemp)
printf '%s\n' 'setuptools<81' > "$build_constraints"
python -m pip install --build-constraint "$build_constraints" \
  -e "/path/to/GR00T-WholeBodyControl/gear_sonic[training]" \
  "datasets==4.4.1" "pyarrow==22.0.0"
rm -f "$build_constraints"
# ONNX 导出、核验和 MP4 录制依赖。
python -m pip install onnxscript onnxruntime "imageio[ffmpeg]"
```

```bash
# 下载 SONIC 原始权重。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
python "$GEAR_SONIC_ROOT/download_from_hf.py" --training --no-smpl
```

```bash
# 设置权重和训练数据库路径。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_CHECKPOINT="$GEAR_SONIC_ROOT/sonic_release/last.pt"
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/train
source scripts/activate_perceptive_sonic_env.sh
```

数据集划分和接触标注的校验方法见[数据库配置](docs/DATABASE.md)。在仓库根目录校验录制用的动作样例。

```bash
(cd data/example_motions && sha256sum -c SHA256SUMS)
```

## 训练

Teacher policy 和 Depth Student policy 的训练入口分别是 `PerceptiveSonicTeacher-v0` 和 `PerceptiveSonicStudent-v0`。环境配置都在 `perceptive_sonic_env_cfg.py` 中；两者使用相同的 G1 29 关节动作顺序和冻结的 SONIC 权重。训练 Depth Student policy 时，监督标签由 `policy/teacher/privilege_teacher.pt` 中的 Teacher policy 生成。

下面的命令从零开始训练。若只想检查配置是否能跑通，可先减少环境数和加载的动作数。

```bash
# 从零训练 Teacher policy。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/train
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/train.py \
  --task=PerceptiveSonicTeacher-v0 --headless --seed=42 \
  --num_envs=8192 --max_iterations=28500 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false
```

```bash
# 使用 Teacher policy 权重训练 Depth Student policy。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/train
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/train.py \
  --task=PerceptiveSonicStudent-v0 --headless --seed=42 \
  --num_envs=4096 --max_iterations=30000 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false
```

使用两张 GPU 时，在相同任务参数前加上 `CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py --distributed --distributed_motion_shard`。训练日志保存在 `logs/rsl_rl/perceptive_sonic/`。

## 导出训练后的 Student policy

导出脚本读取 Student checkpoint 及同目录 `params/agent.yaml`，并从官方 SONIC checkpoint 加载遥操作编码器。它会在指定目录生成 `depth_student.onnx` 和 `depth_student.onnx.data`，输入格式与 `deploy/` 一致。

```bash
# 将训练得到的 Depth Student policy 导出为部署用 ONNX。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
python scripts/perceptive_sonic/export_student_onnx.py \
  --checkpoint /path/to/student-run/model_29999.pt \
  --sonic-release "$GEAR_SONIC_ROOT/sonic_release/last.pt" \
  --output /path/to/student-run/depth_student.onnx --cpu
```

```bash
# 对比 G1、遥操作和 SMPL 模式下的 ONNX 与 PyTorch 输出。
python -m pip install onnxruntime
python scripts/perceptive_sonic/verify_student_onnx.py \
  --checkpoint /path/to/student-run/model_29999.pt \
  --sonic-release "$GEAR_SONIC_ROOT/sonic_release/last.pt" \
  --onnx /path/to/student-run/depth_student.onnx --cpu
```

`deploy/run.sh` 默认读取下载后的 `deploy/policy/depth_student.onnx`。使用新导出的模型时，通过 `--policy-file` 指定核验后的 ONNX，并将 `.onnx.data` 保留在模型旁边。

## 交互式播放

按[数据准备指南](docs/DATABASE.md)构建测试集后，即可用发布权重交互式播放。播放时镜头会跟随机器人。

```bash
# 播放 Teacher policy。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/test
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/play.py \
  --task=PerceptiveSonicTeacher-v0 --checkpoint=policy/teacher/privilege_teacher.pt \
  --num_envs=1
```

```bash
# 播放 Depth Student policy。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/test
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/play.py \
  --task=PerceptiveSonicStudent-v0 --checkpoint=policy/student/depth_student.pt \
  --num_envs=1
```

## 录制视频

[data/example_motions/](data/example_motions/) 包含 PICO VR 采集数据及对应的 G1 和 SMPL 动作文件。默认地形是倒金字塔楼梯。

```bash
# 录制 Teacher policy 跟踪 VR 样例。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/data/example_motions/pico_vr_example/motion_lib/robot
source scripts/activate_perceptive_sonic_env.sh
python scripts/perceptive_sonic/record_videos.py --policy teacher --motion-source pico_vr_example --headless
```

```bash
# 录制 Depth Student policy 跟踪同一 VR 样例。
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/data/example_motions/pico_vr_example/motion_lib/robot
source scripts/activate_perceptive_sonic_env.sh
python scripts/perceptive_sonic/record_videos.py --policy student --motion-source pico_vr_example --headless
```

视频和元数据分别保存在 `policy/teacher/videos/`、`policy/student/videos/`。如需录制 MotionDecode 动作，请按[动作样例说明](data/example_motions/README.md)自行下载并转换。

## 机载部署

`deploy/` 对应独立的 Perceptive SONIC Deploy 仓库。只需机载部署时，可以在目标机上单独克隆该仓库。在部署仓库根目录按指南将 Student ONNX 和外部权重下载到 `policy/`，准备 CSV 参考动作，并安装平台依赖。使用 Planner 模式还需单独下载 Planner 模型。[部署说明](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/README_zh.md) · [键盘](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/docs/keyboard_zh.md) · [宇树遥控器](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/docs/gamepad_zh.md) · [PICO/VR](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/docs/vr_zh.md)

```bash
git clone https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy.git
cd Perceptive-SONIC-Deploy
```

## 仓库结构

| 路径 | 作用 |
|---|---|
| policy/ | 参数快照、校验清单及 PyTorch 权重的下载位置 |
| source/unitree_rl_lab/.../tasks/perceptive_sonic/ | 环境、观测、奖励和任务配置 |
| rsl_rl/ | 策略网络、PPO、在线 DAgger runner |
| scripts/rsl_rl/ | 训练和交互式权重播放 |
| scripts/perceptive_sonic/record_videos.py | 使用本地样例动作录制视频 |
| scripts/perceptive_sonic/retarget_amass.py | AMASS SMPL-X 到 G1 的重定向 |
| scripts/data/ 和 configs/database/ | 数据库组装和动作清单 |
| data/example_motions/ | PICO 采集数据及对应的 G1 和 SMPL 动作 |
| deploy/ | G1 部署子模块及 ONNX 模型和外部权重的下载说明 |

## 许可证

本仓库为多许可证，完整的第三方署名汇总见 [NOTICE](NOTICE)。

- Perceptive SONIC 原创实现（任务、训练与播放脚本、测试）：[Apache 2.0](LICENSE)
- `source/unitree_rl_lab/`：按其上游 `pyproject.toml` 声明为 Apache 2.0，构建于 BSD 3-Clause 许可的 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 之上
- `rsl_rl/`：BSD 3-Clause（ETH Zurich、NVIDIA），见 [`rsl_rl/LICENSE`](rsl_rl/LICENSE)
- `deploy/`：源码 Apache 2.0，模型权重 NVIDIA Open Model License，见 [`deploy/LICENSE`](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/LICENSE)
- `source/unitree_rl_lab/unitree_rl_lab/retarget/`：MIT（ScaleRetarget、GMR）与 BSD 3-Clause 的 Unitree 资产，见 [THIRD_PARTY_NOTICES.md](source/unitree_rl_lab/unitree_rl_lab/retarget/THIRD_PARTY_NOTICES.md)
- `source/unitree_rl_lab/unitree_rl_lab/assets/robots/sonic_g1_nodex.urdf`：机器人描述文件取自 [GRAIL](https://github.com/NVlabs/GRAIL)，按 [GRAIL 的 NVIDIA License](source/unitree_rl_lab/unitree_rl_lab/assets/robots/LICENSE.GRAIL) 分发（含非商用限制）

外部模型与数据集遵循各自的条款，见[数据库准备](docs/DATABASE.md)。

## 项目团队与贡献

核心算法设计、实现和实验验证由 **Zikun Zhuang** 主导，研究方向和总体系统架构由 **Malin Wang** 提出。

### 核心贡献者

- **Zikun Zhuang — 主要研究人员与开发者**

  - 设计核心算法并制定详细技术方案。
  - 实现主要软件模块并完成系统集成。
  - 设计并开展实验，包括性能评估与验证。
  - 主导算法优化、调试和迭代改进。
  - 对本项目的开发和实验验证作出了主要技术贡献。

- **Malin Wang — 研究发起与系统架构**

  - 提出最初的研究课题和总体研究方向。
  - 设计高层系统架构。
  - 提供研究监督和技术指导。

## 论文

论文正在 arXiv 审核，预印本公开后将在此补上链接。 引用信息见 [CITATION.cff](CITATION.cff)。

## 致谢

感谢 [InstinctLab](https://github.com/project-instinct/InstinctLab)、[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)、[GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) 和 [ScaleBFM](https://github.com/zengweishuai/ScaleBFM) 提供的工程参考。
