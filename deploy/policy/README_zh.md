# 部署策略文件

[English](README.md) | [简体中文](README_zh.md)

在 `deploy/` 目录内执行以下命令，将发布的 Student ONNX 和外部权重下载到本目录。[Hugging Face 模型仓库](https://huggingface.co/kkZhuang/Perceptive-SONIC)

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

`run.sh` 默认读取脚本所在目录下的 `policy/depth_student.onnx`。请将 `.onnx` 与 `.onnx.data` 一起复制，并保留导出时的文件名；ONNX 内部会引用外部权重文件名。模型名称或位置不同时，通过 `--policy-file /path/to/model.onnx` 指定，也可以设置 `PERCEPTIVE_SONIC_ONNX` 环境变量，命令行参数优先。启动脚本要求伴随文件位于 `/path/to/model.onnx.data`。

使用新训练的 Student 时，先导出并核验，再通过 `--policy-file` 指定 ONNX，并将 data 文件保留在模型旁边。

补齐转换后的 CSV 参考动作，并在目标机器安装平台依赖后，就可以独立编译复制过去的部署目录，无需训练仓库。准备、编译和运行方法见[部署说明](../README_zh.md)。
