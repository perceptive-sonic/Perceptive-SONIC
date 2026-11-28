# Example motions

This directory contains the motion files used by the recording commands. For the full motion library, follow the [data preparation guide](../../docs/DATABASE.md).

- `pico_vr_example/` contains a full-body PICO capture recorded by the Perceptive SONIC project and paired G1 carrier and SMPL motion files. The released clip starts 5 s into the capture and has 1,986 frames at 50 fps (39.72 s). The capture and paired motion files are licensed under CC BY-NC 4.0, which permits noncommercial sharing and adaptation with attribution to Perceptive SONIC. [License](pico_vr_example/LICENSE)

From the repository root, after the installation in the main README:

```bash
export GEAR_SONIC_ROOT=/path/to/GR00T-WholeBodyControl
export PERCEPTIVE_SONIC_CHECKPOINT="$GEAR_SONIC_ROOT/sonic_release/last.pt"
export PERCEPTIVE_SONIC_MOTION_LIBS=$PWD/data/example_motions/pico_vr_example/motion_lib/robot
source scripts/activate_perceptive_sonic_env.sh
python scripts/perceptive_sonic/record_videos.py --policy teacher --motion-source pico_vr_example --headless
python scripts/perceptive_sonic/record_videos.py --policy student --motion-source pico_vr_example --headless
```

The script records from the first frame until the motion ends or the policy terminates. Outputs are under `policy/<teacher|student>/videos/<motion-source>/`. Check the motion files with `sha256sum -c SHA256SUMS` from this directory.

## Record a locally prepared MotionDecode motion

Obtain MotionDecode from its provider under the applicable access terms and follow the [MotionDecode download and conversion steps](../../docs/DATABASE.md). Set `DATA_ROOT` to your local data root and select a PKL from the converted `motiondecode/robot` directory. Pass its filename without the `.pkl` extension as the motion key.

```bash
python scripts/perceptive_sonic/record_videos.py \
  --policy teacher --motion-source G1_motions --headless \
  --motion-dir "$DATA_ROOT/motiondecode/robot" --motion-key YOUR_MOTION_KEY
```
