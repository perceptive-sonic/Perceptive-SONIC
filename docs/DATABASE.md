# Motion database

The database uses public source datasets but is not redistributed here. Its membership is frozen in [`configs/database/`](../configs/database/): 18,562 training motions, 7,889 test motions, and one 50 Hz reference-contact sidecar per motion. The `sources.jsonl` manifest fixes each motion's source, split, and family. `SHA256SUMS` records the checksums of the converted BONES-SEED and MotionDecode motions and their contact sidecars.

## Source access

Download the data under each provider's terms:

1. [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed): accept gated access, then obtain the Unitree G1 CSV motions.
2. [MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode): obtain the G1 CSV motion samples.
3. [AMASS](https://amass.is.tue.mpg.de/): register and download the **SMPL-X** release, preserving the original directory tree. The required AMASS-to-G1 retargeting path from [ScaleRetarget](https://github.com/zengweishuai/ScaleBFM/blob/main/ScaleRetarget/README.md) commit `abd6f17` is included in this repository.

The frozen SONIC model and G1 MJCF are obtained from [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) and its [model files](https://huggingface.co/nvidia/GEAR-SONIC). Dataset downloads may require authentication. Do not place raw source datasets in this Git repository.

For the Hugging Face datasets, install `huggingface_hub`, authenticate, and download into your local workspace:

```bash
pip install huggingface_hub
hf auth login
export DATA_ROOT=/path/to/data_workspace
mkdir -p "$DATA_ROOT"
hf download bones-studio/seed g1.tar.gz --repo-type dataset \
  --local-dir "$DATA_ROOT/bones" --max-workers 8
hf download CMRobot/MotionDecode --repo-type dataset \
  --revision 80b489e0378b60bb44d495d5437475ce0e084283 \
  --include 'samples/1.3.Basic_Gait_Category/**' 'samples/1.4.Constrained_Gait_Category/**' \
  --local-dir "$DATA_ROOT/motiondecode" --max-workers 8

export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
python "$GEAR_SONIC_ROOT/download_from_hf.py" --training --no-smpl
```

The BONES command selects `g1.tar.gz` (about 23.5 GB). Extract it with `tar -xzf "$DATA_ROOT/bones/g1.tar.gz" -C "$DATA_ROOT/bones"`. The session directories containing CSVs are under `$DATA_ROOT/bones/g1/csv`.

Use a separate MotionDecode download directory if you previously fetched the current release. The pinned revision contains the gait CSV paths required by the frozen manifest. [MotionDecode revision](https://huggingface.co/datasets/CMRobot/MotionDecode/tree/80b489e0378b60bb44d495d5437475ce0e084283)

### Download AMASS SMPL-X

Register or sign in at the AMASS portal and accept its dataset terms. From the repository root, run the batch downloader for the 17 AMASS subsets used by the frozen motion manifest. [AMASS portal](https://amass.is.tue.mpg.de/) · [Download script](../scripts/perceptive_sonic/download_amass_smplx.py)

```bash
python scripts/perceptive_sonic/download_amass_smplx.py \
  --output "$DATA_ROOT/amass" \
  --datasets BMLmovi BMLrub CMU CNRS EKUT EyesJapanDataset GRAB HDM05 HUMAN4D \
    HumanEva KIT SFU SOMA SSM TotalCapture Transitions WEIZMANN \
  --extract
```

Enter your AMASS email and password when prompted. The password input is hidden. The script saves archives under `$DATA_ROOT/amass/archives_smplx` and extracts the motions into `$DATA_ROOT/amass/AMASS_original_smplx`. Re-run the same command after an interruption to reuse verified archives and resume partial downloads when the server supports byte ranges.

Download the neutral SMPL-X body model separately and place it at `$DATA_ROOT/body_models/smplx/SMPLX_NEUTRAL.npz`. The default optimized-shape recipe uses this model. [SMPL-X portal](https://smpl-x.is.tue.mpg.de/)

## Convert sources

Use the same `DATA_ROOT` as in the download steps and set `GEAR_SONIC_ROOT` to the GEAR-SONIC source tree.

```bash
export DATA_ROOT=/path/to/data_workspace
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
mkdir -p "$DATA_ROOT"

# BONES G1 CSV → SONIC-compatible G1 motion PKLs.
python "$GEAR_SONIC_ROOT/gear_sonic/data_process/convert_soma_csv_to_motion_lib.py" \
  --input "$DATA_ROOT/bones/g1/csv" --output "$DATA_ROOT/bones/robot" \
  --fps 30 --fps_source 120 --individual --num_workers 32
python "$GEAR_SONIC_ROOT/gear_sonic/data_process/filter_and_copy_bones_data.py" \
  --source "$DATA_ROOT/bones/robot" --dest "$DATA_ROOT/bones/robot_filtered" --workers 32
python scripts/perceptive_sonic/filter_foot_supported_motions.py \
  --src "$DATA_ROOT/bones/robot_filtered" \
  --dst "$DATA_ROOT/bones/robot_supported" --workers 32

# MotionDecode G1 CSV → SONIC-compatible G1 motion PKLs.
python scripts/perceptive_sonic/convert_motiondecode_to_motion_lib.py \
  --input "$DATA_ROOT/motiondecode/samples" \
  --output "$DATA_ROOT/motiondecode/robot" \
  --source-fps 120 --target-fps 30 --workers 8 \
  --mjcf "$GEAR_SONIC_ROOT/gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
```

For AMASS, place the SMPL-X `.npz` files below a single root with their source hierarchy intact. Install this repository's optional retargeting dependencies, then run its included AMASS recipe. The default settings match ScaleRetarget's AMASS loader, optimized SMPL-X shape (6,000 steps), GMR inverse kinematics with `daqp`, 30 Hz resampling, and kinematic height adjustment. No ScaleBFM checkout is needed.

```bash
pip install -e "source/unitree_rl_lab[retarget]"
python scripts/perceptive_sonic/retarget_amass.py \
  --input "$DATA_ROOT/amass/AMASS_original_smplx" \
  --output "$DATA_ROOT/amass/retargeted" \
  --smplx-models "$DATA_ROOT/body_models" \
  --sonic-root "$GEAR_SONIC_ROOT" \
  --workers 16
```

The SMPL-X model must be obtained under its own license; it is not included here. The retargeter uses the byte-identical G1 mesh files from the already required GEAR-SONIC checkout.

The migration was checked against ScaleRetarget `abd6f17` with the same input and settings: a 385-frame AMASS clip produced exactly the same 97-frame G1 PKL, including fps, root position, root quaternion, and all 29 joint positions. The checked SMPL-X neutral model had SHA256 `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`. Core tested versions were PyTorch 2.7.0, SMPL-X 0.1.28, Mink 1.1.0, MuJoCo 3.7.0, qpsolvers 4.11.0, and DAQP 0.7.2.

Package the trajectories:

```bash
python scripts/perceptive_sonic/package_scalebfm_g1_motion_lib.py \
  --input "$DATA_ROOT/amass/retargeted/AMASS_original_smplx" \
  --output "$DATA_ROOT/amass/robot" --workers 32
```

## Assemble and label

The assembler selects **exactly** the checked-in motion keys; it does not silently re-run a changing quality filter. It fails if a selected converted source motion is missing. By default it creates relative links to the converted sources; use `--copy` for a self-contained database.

```bash
python scripts/data/assemble_database.py \
  --bones "$DATA_ROOT/bones/robot_supported" \
  --bones-filtered "$DATA_ROOT/bones/robot_filtered" \
  --motiondecode "$DATA_ROOT/motiondecode/robot" \
  --amass "$DATA_ROOT/amass/robot" \
  --output "$DATA_ROOT/motion_database"

for split in train test; do
  python scripts/perceptive_sonic/extract_reference_contact_events.py \
    --catalog "$DATA_ROOT/motion_database/$split" \
    --gear-root "$GEAR_SONIC_ROOT" \
    --mjcf "$GEAR_SONIC_ROOT/gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml" \
    --target-fps 50 --workers 8
done

python scripts/data/assemble_database.py \
  --output "$DATA_ROOT/motion_database" --verify --check-hashes
```

The final check verifies membership and file presence for all 26,451 motions and their contact sidecars. It also checks the contact manifest keys for each split. The SHA-256 audit covers BONES-SEED and MotionDecode. AMASS retargeting uses numerical shape fitting and inverse kinematics, and small floating-point differences can change the bytes of both the retargeted motions and their contact sidecars. AMASS files are checked for membership and presence. Relative links require the converted source directories to remain in place.

For training, use `export PERCEPTIVE_SONIC_MOTION_LIBS="$DATA_ROOT/motion_database/train"`. For playback on held-out motions, point the same variable to `.../test`. The teacher requires `reference_contact_events_manifest_v1.json` in the selected split; the extraction command above writes it.
