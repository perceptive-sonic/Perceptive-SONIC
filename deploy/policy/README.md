# Deployment policy files

[English](README.md) | [简体中文](README_zh.md)

Download the released Student ONNX and its external weights into this directory. Run these commands from `deploy/`. [Hugging Face model repository](https://huggingface.co/kkZhuang/Perceptive-SONIC)

```bash
python -m pip install -U huggingface_hub
(
  set -e
  model_dir=$(mktemp -d)
  trap 'rm -rf -- "$model_dir"' EXIT
  hf download kkZhuang/Perceptive-SONIC \
    deploy/policy/depth_student.onnx deploy/policy/depth_student.onnx.data \
    --revision 04aa79876c37288bb4fbf3faa6669241e64998ca --local-dir "$model_dir"
  checksum_file="$PWD/policy/SHA256SUMS"
  (cd "$model_dir/deploy/policy" && sha256sum -c "$checksum_file")
  cp "$model_dir/deploy/policy/depth_student.onnx" "$model_dir/deploy/policy/depth_student.onnx.data" policy/
)
```

`run.sh` defaults to `policy/depth_student.onnx` relative to its own directory. Keep the `.onnx` and `.onnx.data` files together with their exported names: the ONNX graph references the external data filename. For another model name or location, pass `--policy-file /path/to/model.onnx`, or set `PERCEPTIVE_SONIC_ONNX`; the command-line option takes precedence. The launcher expects the companion at `/path/to/model.onnx.data`.

To use a newly trained Student, export and verify it first, then select its ONNX path with `--policy-file`, keeping its data file beside it.

Add converted CSV reference motions and install platform dependencies on the target machine, then build the copied deployment directory without the training repository. See the [deployment guide](../README.md) for preparation, build, and launch commands.
