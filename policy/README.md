# Policy files

`teacher/privilege_teacher.pt` contains the privileged Teacher policy. `student/depth_student.pt` contains the Depth Student policy distilled from it. Each checkpoint has its `params/agent.yaml`, `params/env.yaml`, and `params/deploy.yaml` snapshot. Numeric settings are preserved; machine-specific absolute paths have been replaced with variable markers. The public task configurations are the portable training and playback entry points.

Download the Teacher and Student checkpoints from the repository root.

```bash
python -m pip install -U huggingface_hub
hf download perceptive-sonic/Perceptive-SONIC-Models \
  policy/teacher/privilege_teacher.pt policy/student/depth_student.pt \
  --revision main --local-dir .
(cd policy && sha256sum -c SHA256SUMS)
```

Initialize the deployment submodule with `git submodule update --init --recursive` from the repository root before using the deployment scripts. [Deployment model download instructions](https://github.com/perceptive-sonic/Perceptive-SONIC-Deploy/blob/02a74b6abf1e7ccddc6af59f2be639a7ddc8e0b1/policy/README.md)

After training a new Student policy, use [`export_student_onnx.py`](../scripts/perceptive_sonic/export_student_onnx.py) and [`verify_student_onnx.py`](../scripts/perceptive_sonic/verify_student_onnx.py). The export reads the checkpoint's adjacent `params/agent.yaml` and the official SONIC weights. Pass the new ONNX to `deploy/run.sh` with `--policy-file`.

`teacher/videos/` and `student/videos/` are local recording outputs ignored by Git. Each MP4 has a JSON file with its motion key, terrain, frame count, and checkpoint. Generate them with `scripts/perceptive_sonic/record_videos.py`.
