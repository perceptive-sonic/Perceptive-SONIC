# Policy files

`teacher/privilege_teacher.pt` contains the privileged Teacher policy. `student/depth_student.pt` contains the Depth Student policy distilled from it. Each checkpoint has its `params/agent.yaml`, `params/env.yaml`, and `params/deploy.yaml` snapshot. Numeric settings are preserved; machine-specific absolute paths have been replaced with variable markers. The public task configurations are the portable training and playback entry points.

Download the Teacher and Student checkpoints from the repository root.

```bash
python -m pip install -U huggingface_hub
hf download kkZhuang/Perceptive-SONIC \
  policy/teacher/privilege_teacher.pt policy/student/depth_student.pt \
  --revision 04aa79876c37288bb4fbf3faa6669241e64998ca --local-dir .
(cd policy && sha256sum -c SHA256SUMS)
```

For the Student ONNX and its external weights, follow the [deployment model download instructions](../deploy/policy/README.md).

After training a new Student policy, use [`export_student_onnx.py`](../scripts/perceptive_sonic/export_student_onnx.py) and [`verify_student_onnx.py`](../scripts/perceptive_sonic/verify_student_onnx.py). The export reads the checkpoint's adjacent `params/agent.yaml` and the official SONIC weights. Pass the new ONNX to `deploy/run.sh` with `--policy-file`.

`teacher/videos/` and `student/videos/` are local recording outputs ignored by Git. Each MP4 has a JSON file with its motion key, terrain, frame count, and checkpoint. Generate them with `scripts/perceptive_sonic/record_videos.py`.
