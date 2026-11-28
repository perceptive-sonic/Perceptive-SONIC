// SPDX-License-Identifier: Apache-2.0
// See deploy/LICENSE for the full license text.

#pragma once

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include <TRTInference/InferenceEngine.h>
#include "robot_parameters.hpp"

// TensorRT runner for depth_student.onnx.
//
// Contract:
//   proprio      [1, 930]     term-major, 10 contiguous 50 Hz samples
//   encoder_obs  [1, 1751]    encoder_index(4) + unitoken_all_noz tokenizer
//   depth        [1, 10, 18, 32], oldest -> newest
//                history_skip_frames=3; default IsaacLab-lazy ≈25 Hz (~120 ms),
//                or true ~30 Hz (~100 ms) with --no-depth-isaaclab-lazy-25hz
//   action       [1, 29]      normalized Isaac articulation order
//
// Mode is selected by encoder_index one-hot (g1=0, teleop=1, smpl=2). The
// ONNX graph owns encode/FSQ/decode + Intent Δa. SDK ordering and actuator
// scaling remain in CreatePolicyCommand.
class PerceptivePolicyEngine {
 public:
  static constexpr size_t kProprioDim = 930;
  static constexpr size_t kEncoderObsDim = 1751;
  static constexpr size_t kDepthH = 18;
  static constexpr size_t kDepthW = 32;

  PerceptivePolicyEngine() = default;
  ~PerceptivePolicyEngine() { Destroy(); }

  bool Initialize(const std::string& model_path, bool use_fp16 = false) {
    Options options;
    options.deviceID = 0;
    if (use_fp16) options.precision = Precision::FP16;

    std::string trt_path;
    if (!ConvertONNXToTRT(options, model_path, trt_path,
                          use_fp16 ? "perceptive_policy_fp16_" : "perceptive_policy_",
                          false)) {
      std::cerr << "Failed to convert perceptive ONNX to TensorRT: " << model_path << '\n';
      return false;
    }
    engine_ = std::make_unique<TRTInferenceEngine>();
    if (!engine_->Initialize(trt_path, options.deviceID, options.dynamic_axes_names) ||
        !engine_->InitInputs({})) {
      Destroy();
      return false;
    }

    const std::array<std::string, 3> required_inputs = {
        "proprio", "encoder_obs", "depth"};
    const auto input_names = engine_->GetInputTensorNames();
    if (input_names.size() != required_inputs.size() ||
        !std::all_of(required_inputs.begin(), required_inputs.end(),
                     [&](const auto& name) {
                       return std::find(input_names.begin(), input_names.end(), name) != input_names.end();
                     })) {
      std::cerr << "Perceptive ONNX must expose float inputs proprio, encoder_obs, depth\n";
      Destroy();
      return false;
    }
    const auto output_names = engine_->GetOutputTensorNames();
    if (output_names.size() != 1 ||
        std::find(output_names.begin(), output_names.end(), "action") == output_names.end()) {
      std::cerr << "Perceptive ONNX must expose one action output\n";
      Destroy();
      return false;
    }
    for (const auto& name : required_inputs) {
      if (engine_->GetTensorDataType(name) != DataType::FLOAT) {
        std::cerr << "Perceptive input " << name << " must be float32\n";
        Destroy();
        return false;
      }
    }

    std::vector<int64_t> depth_shape;
    if (!engine_->GetTensorShape("depth", depth_shape) || depth_shape.size() < 3) {
      std::cerr << "Perceptive depth tensor shape unavailable or too short\n";
      Destroy();
      return false;
    }
    // Accept [T,18,32] or [B,T,18,32] (and ignore leading batch=1).
    const size_t n = depth_shape.size();
    const int64_t h = depth_shape[n - 2];
    const int64_t w = depth_shape[n - 1];
    const int64_t t = depth_shape[n - 3];
    if (h != static_cast<int64_t>(kDepthH) || w != static_cast<int64_t>(kDepthW) || t <= 0) {
      std::cerr << "Perceptive depth shape must end with [T,18,32], got";
      for (auto d : depth_shape) std::cerr << ' ' << d;
      std::cerr << '\n';
      Destroy();
      return false;
    }
    depth_frames_ = static_cast<size_t>(t);

    proprio_.resize(kProprioDim, 0.0f);
    encoder_obs_.resize(kEncoderObsDim, 0.0f);
    depth_.resize(DepthDim(), 0.0f);
    action_.resize(G1_NUM_MOTOR, 0.0f);
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
      Destroy();
      return false;
    }
    initialized_ = true;
    std::cout << "Perceptive policy initialized: " << model_path
              << " (encoder_obs=" << kEncoderObsDim
              << ", depth=Tok" << depth_frames_ << " "
              << depth_frames_ << "x" << kDepthH << "x" << kDepthW << ")\n";
    return true;
  }

  bool Infer() {
    if (!initialized_) return false;
    engine_->SetInputData("proprio", proprio_);
    engine_->SetInputData("encoder_obs", encoder_obs_);
    engine_->SetInputData("depth", depth_);
    if (!engine_->Enqueue(stream_)) return false;
    engine_->GetOutputDataAsync("action", action_, stream_);
    return cudaStreamSynchronize(stream_) == cudaSuccess;
  }

  TPinnedVector<float>& Proprio() { return proprio_; }
  TPinnedVector<float>& EncoderObs() { return encoder_obs_; }
  TPinnedVector<float>& MotionRef() { return encoder_obs_; }
  TPinnedVector<float>& Depth() { return depth_; }
  TPinnedVector<float>& Action() { return action_; }
  bool IsInitialized() const { return initialized_; }
  size_t DepthFrames() const { return depth_frames_; }
  size_t DepthDim() const { return depth_frames_ * kDepthH * kDepthW; }

  void Destroy() {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    engine_.reset();
    initialized_ = false;
  }

 private:
  std::unique_ptr<TRTInferenceEngine> engine_;
  TPinnedVector<float> proprio_;
  TPinnedVector<float> encoder_obs_;
  TPinnedVector<float> depth_;
  TPinnedVector<float> action_;
  cudaStream_t stream_ = nullptr;
  bool initialized_ = false;
  size_t depth_frames_ = 10;
};
