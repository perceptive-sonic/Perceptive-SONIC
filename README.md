# Perceptive SONIC

[![Isaac Lab v2.3.2](https://img.shields.io/badge/Isaac%20Lab-v2.3.2-76B900?style=flat-square)](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2)
[![Isaac Sim 5.1](https://img.shields.io/badge/Isaac%20Sim-5.1-2E7D32?style=flat-square)](https://docs.nvidia.com/isaacsim/5.1.0/)
[![Code license Apache 2.0](https://img.shields.io/badge/Code%20license-Apache%202.0-2563EB?style=flat-square)](LICENSE)
[![Models on Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-F9AB00?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/perceptive-sonic/Perceptive-SONIC-Models)

[Project website](https://perceptive-sonic.github.io/) · [Paper](#paper) · [Models](#download-released-models) · [Data guide](docs/DATABASE.md)

[English](README.md) | [简体中文](README_zh.md)

Perceptive SONIC adapts a frozen whole-body SONIC motion tracker to uneven terrain with a joint-action residual. The privileged Teacher policy reads a local height scan and queries terrain from the perspective of each foot. The Depth Student policy learns the Teacher policy's residual-action mean and spatial tokens through online DAgger. The motion reference remains independent of the terrain.

This repository contains Teacher and Depth Student training tasks, checkpoint playback, video recording, and a motion list for the database. Download the released models into their default paths using the instructions below. [Hugging Face model repository](https://huggingface.co/perceptive-sonic/Perceptive-SONIC-Models)

## Clone the repository

The `deploy/` submodule contains the G1 deployment code. Clone the repository with its pinned deployment revision.

```bash
git clone --recurse-submodules https://github.com/perceptive-sonic/Perceptive-SONIC.git
cd Perceptive-SONIC
```

For an existing checkout, update the main repository and then initialize the submodule from its root.

```bash
git submodule update --init --recursive
```

If GitHub requests authentication, use an account with access to both repositories.

When migrating an older checkout with local files under `deploy/`, move those files aside if they block submodule initialization. Restore them to their original paths after initialization.

## Download released models

Run from this repository's root.

```bash
python -m pip install -U huggingface_hub
hf download perceptive-sonic/Perceptive-SONIC-Models \
  policy/teacher/privilege_teacher.pt policy/student/depth_student.pt \
  deploy/policy/depth_student.onnx deploy/policy/depth_student.onnx.data \
  --revision main --local-dir .
(cd policy && sha256sum -c SHA256SUMS)
(cd deploy/policy && sha256sum -c SHA256SUMS)
```

## Preview

The simulated clips below show the Depth Student policy on L5 terrain around representative motion frames.

### One motion across terrains

The same normal-walking reference is played on six terrain types.

<table>
  <tr>
    <td align="center"><strong>Flat</strong><br><img src="media/readme/normal_walk_flat.gif" width="260" alt="Normal walking on flat terrain"></td>
    <td align="center"><strong>Descending stairs</strong><br><img src="media/readme/normal_walk_pyramid_stairs.gif" width="260" alt="Normal walking down stairs"></td>
    <td align="center"><strong>Ascending stairs</strong><br><img src="media/readme/normal_walk_inverse_pyramid_stairs.gif" width="260" alt="Normal walking up stairs"></td>
  </tr>
  <tr>
    <td align="center"><strong>Slope</strong><br><img src="media/readme/normal_walk_rough_pyramid_slope.gif" width="260" alt="Normal walking on a slope"></td>
    <td align="center"><strong>Discrete obstacles</strong><br><img src="media/readme/normal_walk_discrete_obstacles.gif" width="260" alt="Normal walking through discrete obstacles"></td>
    <td align="center"><strong>Rough terrain</strong><br><img src="media/readme/normal_walk_rough.gif" width="260" alt="Normal walking on rough terrain"></td>
  </tr>
</table>

### Different motions ascending stairs

With the terrain fixed, the Depth Student policy follows four whole-body references.

<table width="100%">
  <tr>
    <td align="center" width="50%"><strong>Normal walking</strong><br><img src="media/readme/normal_walk_inverse_pyramid_stairs.gif" width="320" alt="Normal walking up stairs"></td>
    <td align="center" width="50%"><strong>Turn start jog</strong><br><img src="media/readme/turn_start_jog_inverse_pyramid_stairs.gif" width="320" alt="Turn start jog up stairs"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><strong>Injured torso jog</strong><br><img src="media/readme/injured_torso_jog_inverse_pyramid_stairs.gif" width="320" alt="Injured torso jog up stairs"></td>
    <td align="center" width="50%"><strong>Weakened walking</strong><br><img src="media/readme/weakened_walk_inverse_pyramid_stairs.gif" width="320" alt="Weakened walking up stairs"></td>
  </tr>
</table>

### Real-world deployments

Selected deployment recordings show indoor traversal, planner-guided stairs, and VR teleoperation. Each GIF shows the requested segment of the original video.

<table width="100%">
  <tr>
    <td align="center" width="50%"><strong>Indoor stairs · VR teleoperation</strong><br><img src="media/readme/real_indoor_stairs.gif" width="440" alt="VR teleoperation traversing indoor stairs"></td>
    <td align="center" width="50%"><strong>Stone stairs · planner · up</strong><br><img src="media/readme/real_planner_stone_stairs_up.gif" width="440" alt="Planner-guided ascent on stone stairs"></td>
  </tr>
  <tr>
    <td align="center"><strong>Stone stairs · planner · down</strong><br><img src="media/readme/real_planner_stone_stairs_down.gif" width="440" alt="Planner-guided descent on stone stairs"></td>
    <td align="center"><strong>Wooden stairs · planner · down</strong><br><img src="media/readme/real_planner_wooden_stairs_down.gif" width="440" alt="Planner-guided descent on wooden stairs"></td>
  </tr>
  <tr>
    <td align="center"><strong>Wooden stairs · planner · up</strong><br><img src="media/readme/real_planner_wooden_stairs_up.gif" width="440" alt="Planner-guided ascent on wooden stairs"></td>
    <td align="center"><strong>Grass · VR teleoperation</strong><br><img src="media/readme/real_vr_grass.gif" width="440" alt="VR teleoperation across grass"></td>
  </tr>
  <tr>
    <td align="center"><strong>Stone stairs · VR teleoperation · down</strong><br><img src="media/readme/real_vr_stone_stairs_down.gif" width="440" alt="VR teleoperation descending stone stairs"></td>
    <td align="center"><strong>Stone stairs · VR teleoperation · up</strong><br><img src="media/readme/real_vr_stone_stairs_up.gif" width="440" alt="VR teleoperation ascending stone stairs"></td>
  </tr>
</table>

## Requirements

- Linux with an NVIDIA GPU, Python 3.11, Isaac Sim 5.1, and Isaac Lab v2.3.2. Follow NVIDIA's [Isaac Lab installation guide](https://docs.nvidia.com/isaaclab/2.3/isaac-lab/local-installation) and check out the `v2.3.2` tag before installing this repository's packages.
- [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl), with the original `sonic_release` checkpoint from [NVIDIA's model repository](https://huggingface.co/nvidia/GEAR-SONIC).
- The three source motion datasets and their own access terms, described in [Database preparation](docs/DATABASE.md).

The implementation was checked with the native GEAR-SONIC package at GR00T-WholeBodyControl commit `7f15131`.

Official SONIC uses a G1 URDF with fixed dexterous-hand links while controlling 29 joints. This project provides the [no-dex G1 URDF](source/unitree_rl_lab/unitree_rl_lab/assets/robots/sonic_g1_nodex.urdf) from the [GRAIL repository](https://github.com/NVlabs/GRAIL) for the Teacher policy and Depth Student policy; the bundled URDF remains under GRAIL's NVIDIA License, which includes non-commercial use restrictions (see the [bundled GRAIL license](source/unitree_rl_lab/unitree_rl_lab/assets/robots/LICENSE.GRAIL)). Users who need the hand-equipped model can use [SONIC's original `main.urdf`](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic/data/assets/robot_description/urdf/g1/main.urdf). The external SONIC weights and source motion datasets are not redistributed here.

## Data preparation and filtering

The motion database combines BONES-SEED, MotionDecode, and AMASS through source-specific conversion paths. BONES motions additionally pass through GEAR-SONIC's upstream quality filter and this repository's [foot-support filter](scripts/perceptive_sonic/filter_foot_supported_motions.py), which removes explicit crawling, kneeling, lying, sitting, rolling, falling, and hand- or head-supported ground actions. MotionDecode and AMASS use their own conversion and retargeting paths rather than this BONES-specific filter. See [Database preparation](docs/DATABASE.md) for the exact download, conversion, filtering, and audit commands.

The released experiments do not rediscover all converted motions or silently rerun a changing quality filter. Database assembly selects the frozen [`sources.jsonl`](configs/database/sources.jsonl) manifest: 18,562 training motions and 7,889 test motions, with the exact keys also recorded in [`train_keys.txt`](configs/database/train_keys.txt) and [`test_keys.txt`](configs/database/test_keys.txt).

Run the commands below from this repository's root. Replace `/path/to/...` with your local paths.

```bash
# Clone the validated SONIC source revision.
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout \
  https://github.com/NVlabs/GR00T-WholeBodyControl.git /path/to/GR00T-WholeBodyControl
GIT_LFS_SKIP_SMUDGE=1 git -C /path/to/GR00T-WholeBodyControl checkout 7f15131
git -C /path/to/GR00T-WholeBodyControl lfs pull \
  --include 'gear_sonic/data/assets/robot_description/**' --exclude ''
```

```bash
# Install the policy packages in the Isaac Lab and Isaac Sim environment.
python -m pip install -U "pip>=25.3"
build_constraints=$(mktemp)
printf '%s\n' 'setuptools<81' > "$build_constraints"
python -m pip install -e source/unitree_rl_lab
python -m pip install -e "rsl_rl[sonic]"
python -m pip install --build-constraint "$build_constraints" \
  -e "/path/to/GR00T-WholeBodyControl/gear_sonic[training]" \
  "datasets==4.4.1" "pyarrow==22.0.0"
rm -f "$build_constraints"
# ONNX export/verification and MP4 recording dependencies.
python -m pip install onnxscript onnxruntime "imageio[ffmpeg]"
```

```bash
# Download the original SONIC training checkpoint.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
python "$GEAR_SONIC_ROOT/download_from_hf.py" --training --no-smpl
```

```bash
# Point this shell to the checkpoint and assembled training database.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_CHECKPOINT="$GEAR_SONIC_ROOT/sonic_release/last.pt"
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/train
source scripts/activate_perceptive_sonic_env.sh
```

See [Database preparation](docs/DATABASE.md) for the exact split and contact-sidecar audit. Verify the recording examples from the repository root.

```bash
(cd data/example_motions && sha256sum -c SHA256SUMS)
```

## Train

The Teacher policy and Depth Student policy tasks are registered as `PerceptiveSonicTeacher-v0` and `PerceptiveSonicStudent-v0`. Their train and recording environment configurations are defined together in `perceptive_sonic_env_cfg.py`. Both use the 29-DoF G1 action ordering and the original frozen SONIC checkpoint. The Depth Student policy obtains Teacher policy labels from `policy/teacher/privilege_teacher.pt`.

The following commands run from scratch with this architecture and objective. `--num_envs` and motion load counts may be reduced for a smoke test.

```bash
# Train the privileged Teacher policy from scratch after completing setup above.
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
# Train the Depth Student policy with the Teacher policy checkpoint.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/train
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/train.py \
  --task=PerceptiveSonicStudent-v0 --headless --seed=42 \
  --num_envs=4096 --max_iterations=30000 \
  env.commands.motion.max_num_load_motions=4096 \
  env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=false
```

For two GPUs, use `CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py --distributed --distributed_motion_shard ...` with the same task options. Training logs are written under `logs/rsl_rl/perceptive_sonic/`.

## Export a trained Student policy

The export script reads the Student checkpoint and its adjacent `params/agent.yaml`. It also loads the official SONIC checkpoint for the teleoperation encoder. The output consists of `depth_student.onnx` and `depth_student.onnx.data` in the same directory, with the input layout expected by `deploy/`.

```bash
# Export a trained Depth Student policy for deployment.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
python scripts/perceptive_sonic/export_student_onnx.py \
  --checkpoint /path/to/student-run/model_29999.pt \
  --sonic-release "$GEAR_SONIC_ROOT/sonic_release/last.pt" \
  --output /path/to/student-run/depth_student.onnx --cpu
```

```bash
# Compare the exported ONNX with PyTorch in G1, teleop, and SMPL modes.
python -m pip install onnxruntime
python scripts/perceptive_sonic/verify_student_onnx.py \
  --checkpoint /path/to/student-run/model_29999.pt \
  --sonic-release "$GEAR_SONIC_ROOT/sonic_release/last.pt" \
  --onnx /path/to/student-run/depth_student.onnx --cpu
```

`deploy/run.sh` defaults to the downloaded model at `deploy/policy/depth_student.onnx`. To use a newly exported model, pass its verified ONNX path with `--policy-file`, keeping its `.onnx.data` companion beside it.

## Play

Use the checkpoints for interactive playback on the test split built with the [data preparation guide](docs/DATABASE.md). The camera follows the robot.

```bash
# Play the privileged Teacher policy checkpoint.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/test
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/play.py \
  --task=PerceptiveSonicTeacher-v0 --checkpoint=policy/teacher/privilege_teacher.pt \
  --num_envs=1
```

```bash
# Play the Depth Student policy checkpoint.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=/path/to/motion_database/test
source scripts/activate_perceptive_sonic_env.sh
python scripts/rsl_rl/play.py \
  --task=PerceptiveSonicStudent-v0 --checkpoint=policy/student/depth_student.pt \
  --num_envs=1
```

## Record videos

[`data/example_motions/`](data/example_motions/) contains the PICO VR capture and its paired G1 and SMPL motion files. The default terrain is inverse pyramid stairs:

```bash
# Record the Teacher policy on the local VR motion.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/data/example_motions/pico_vr_example/motion_lib/robot
source scripts/activate_perceptive_sonic_env.sh
python scripts/perceptive_sonic/record_videos.py --policy teacher --motion-source pico_vr_example --headless
```

```bash
# Record the Depth Student policy on the same VR motion.
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/data/example_motions/pico_vr_example/motion_lib/robot
source scripts/activate_perceptive_sonic_env.sh
python scripts/perceptive_sonic/record_videos.py --policy student --motion-source pico_vr_example --headless
```

Videos and run metadata are saved under `policy/teacher/videos/` or `policy/student/videos/`. To record a MotionDecode clip, download and convert it locally as described in the [example instructions](data/example_motions/README.md).

## Onboard deployment

The `deploy/` submodule points to the standalone Perceptive SONIC Deploy repository. For onboard deployment, you can also clone that repository directly on the target machine. From the deployment repository root, follow its guide to download the Student ONNX and external weights into `policy/`, prepare CSV reference motions, and install the platform dependencies. [Deployment guide](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/README.md)

```bash
git clone https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy.git
cd Perceptive-SONIC-Deploy
```

Operation guides: [keyboard](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/docs/keyboard.md), [Unitree remote](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/docs/gamepad.md), and [PICO/VR](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/docs/vr.md). Planner modes in the keyboard and remote guides require a separate planner model.

## Repository layout

| Path | Purpose |
|---|---|
| `policy/` | Parameter snapshots, checksums, and download location for the PyTorch checkpoints |
| `source/unitree_rl_lab/.../tasks/perceptive_sonic/` | Environment, observations, rewards, task configuration |
| `rsl_rl/` | Policy modules, PPO, online DAgger runner |
| `scripts/rsl_rl/` | Training and interactive checkpoint playback |
| `scripts/perceptive_sonic/record_videos.py` | Video recording from local example motions |
| `scripts/perceptive_sonic/retarget_amass.py` | AMASS SMPL-X to G1 retargeting without a ScaleBFM checkout |
| `scripts/data/` and `configs/database/` | Motion database assembly and frozen membership |
| `data/example_motions/` | PICO capture and paired G1 and SMPL motions for recording |
| `deploy/` | G1 deployment submodule and download instructions for the ONNX model and external weights |

## License

This repository is multi-licensed; see [NOTICE](NOTICE) for the complete attribution summary.

- Original Perceptive SONIC implementation (tasks, training and playback scripts, and tests): [Apache 2.0](LICENSE)
- `source/unitree_rl_lab/`: Apache 2.0 as declared by its upstream `pyproject.toml`, built on the BSD 3-Clause licensed [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- `rsl_rl/`: BSD 3-Clause (ETH Zurich, NVIDIA); see [`rsl_rl/LICENSE`](rsl_rl/LICENSE)
- `deploy/`: Apache 2.0 for source code and the NVIDIA Open Model License for model weights; see [`deploy/LICENSE`](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/LICENSE)
- `source/unitree_rl_lab/unitree_rl_lab/retarget/`: MIT (ScaleRetarget, GMR) and BSD 3-Clause Unitree assets; see [THIRD_PARTY_NOTICES.md](source/unitree_rl_lab/unitree_rl_lab/retarget/THIRD_PARTY_NOTICES.md)
- `source/unitree_rl_lab/unitree_rl_lab/assets/robots/sonic_g1_nodex.urdf`: robot description taken from [GRAIL](https://github.com/NVlabs/GRAIL), distributed under the NVIDIA License (includes non-commercial use restrictions); see the [bundled GRAIL license](source/unitree_rl_lab/unitree_rl_lab/assets/robots/LICENSE.GRAIL)

External models and datasets follow their own terms; see [Database preparation](docs/DATABASE.md).

## Project Team & Contributions

**Zikun Zhuang** led the core algorithm design, implementation, and experimental validation. **Malin Wang** proposed the research direction and overall system architecture.

### Core Contributors

- **Zikun Zhuang — Lead Researcher & Developer**

  - Designed the core algorithms and developed the detailed technical solutions.
  - Implemented the main software modules and integrated the system.
  - Designed and conducted experiments, including performance evaluation and validation.
  - Led algorithm optimization, debugging, and iterative improvements.
  - Made the primary technical contributions to the development and experimental validation of this project.

- **Malin Wang — Research Initiation & System Architecture**

  - Proposed the original research topic and overall research direction.
  - Designed the high-level system architecture.
  - Provided research supervision and technical guidance.

## Paper

The paper is under review at arXiv. The arXiv link will be added when the preprint is public. See [CITATION.cff](CITATION.cff) for citation metadata.

## Acknowledgments

The engineering implementation benefited from [InstinctLab](https://github.com/project-instinct/InstinctLab), [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab), [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl), and [ScaleBFM](https://github.com/zengweishuai/ScaleBFM).
