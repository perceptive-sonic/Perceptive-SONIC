// SPDX-License-Identifier: Apache-2.0
// See deploy/LICENSE for the full license text.

#pragma once

/**
 * @file network_obs_recorder.hpp
 * @brief Record perceptive (or native) network observation tensors each control tick.
 *
 * Layout under logdir/:
 *   meta.json          - dimensions, rates, start time
 *   proprio.f32        - N x proprio_dim float32 (perceptive) or empty
 *   encoder_obs.f32    - N x encoder_obs_dim float32 (perceptive) or empty
 *   depth.f32          - N x depth_dim float32 (perceptive TokT) or empty
 *   policy_obs.f32     - N x policy_obs_dim float32 (native SONIC obs_buffer) or empty
 *   index.csv          - tick, wall_time_ns, encoder_mode, frame, play, planner_enabled, motion_name
 *
 * Load with scripts/load_network_obs.py
 */

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

class NetworkObsRecorder {
 public:
  struct FrameMeta {
    int64_t tick = 0;
    int64_t wall_time_ns = 0;
    int encoder_mode = -1;
    int frame = 0;
    int play = 0;
    int planner_enabled = 0;
    std::string motion_name;
  };

  bool Open(const std::string& logdir,
            size_t proprio_dim,
            size_t encoder_obs_dim,
            size_t depth_dim,
            size_t policy_obs_dim,
            double control_hz,
            bool perceptive,
            size_t depth_t = 5,
            size_t depth_h = 18,
            size_t depth_w = 32) {
    namespace fs = std::filesystem;
    logdir_ = logdir;
    proprio_dim_ = proprio_dim;
    encoder_obs_dim_ = encoder_obs_dim;
    depth_dim_ = depth_dim;
    policy_obs_dim_ = policy_obs_dim;
    control_hz_ = control_hz;
    perceptive_ = perceptive;
    depth_t_ = depth_t;
    depth_h_ = depth_h;
    depth_w_ = depth_w;
    tick_ = 0;

    std::error_code ec;
    fs::create_directories(logdir_, ec);
    if (ec) {
      std::cerr << "[NetworkObsRecorder] Failed to create logdir: " << logdir_
                << " (" << ec.message() << ")" << std::endl;
      return false;
    }

    auto open_bin = [&](const std::string& name, std::ofstream& out) -> bool {
      const auto path = (fs::path(logdir_) / name).string();
      out.open(path, std::ios::binary | std::ios::trunc);
      if (!out) {
        std::cerr << "[NetworkObsRecorder] Failed to open " << path << std::endl;
        return false;
      }
      return true;
    };

    if (proprio_dim_ > 0 && !open_bin("proprio.f32", proprio_file_)) return false;
    if (encoder_obs_dim_ > 0 && !open_bin("encoder_obs.f32", encoder_file_)) return false;
    if (depth_dim_ > 0 && !open_bin("depth.f32", depth_file_)) return false;
    if (policy_obs_dim_ > 0 && !open_bin("policy_obs.f32", policy_obs_file_)) return false;

    const auto index_path = (fs::path(logdir_) / "index.csv").string();
    index_file_.open(index_path, std::ios::trunc);
    if (!index_file_) {
      std::cerr << "[NetworkObsRecorder] Failed to open " << index_path << std::endl;
      return false;
    }
    index_file_ << "tick,wall_time_ns,encoder_mode,frame,play,planner_enabled,motion_name\n";

    WriteMeta();
    active_ = true;
    std::cout << "[NetworkObsRecorder] Recording to " << logdir_
              << " (perceptive=" << (perceptive_ ? "true" : "false")
              << ", control_hz=" << control_hz_ << ")" << std::endl;
    return true;
  }

  bool active() const { return active_; }

  void Record(const float* proprio, size_t proprio_n,
              const float* encoder_obs, size_t encoder_n,
              const float* depth, size_t depth_n,
              const double* policy_obs, size_t policy_n,
              const FrameMeta& meta) {
    if (!active_) return;

    if (proprio_dim_ > 0) {
      if (!proprio || proprio_n != proprio_dim_) {
        std::cerr << "[NetworkObsRecorder] proprio size mismatch" << std::endl;
        return;
      }
      proprio_file_.write(reinterpret_cast<const char*>(proprio),
                          static_cast<std::streamsize>(proprio_dim_ * sizeof(float)));
    }
    if (encoder_obs_dim_ > 0) {
      if (!encoder_obs || encoder_n != encoder_obs_dim_) {
        std::cerr << "[NetworkObsRecorder] encoder_obs size mismatch" << std::endl;
        return;
      }
      encoder_file_.write(reinterpret_cast<const char*>(encoder_obs),
                          static_cast<std::streamsize>(encoder_obs_dim_ * sizeof(float)));
    }
    if (depth_dim_ > 0) {
      if (!depth || depth_n != depth_dim_) {
        std::cerr << "[NetworkObsRecorder] depth size mismatch" << std::endl;
        return;
      }
      depth_file_.write(reinterpret_cast<const char*>(depth),
                        static_cast<std::streamsize>(depth_dim_ * sizeof(float)));
    }
    if (policy_obs_dim_ > 0) {
      if (!policy_obs || policy_n != policy_obs_dim_) {
        std::cerr << "[NetworkObsRecorder] policy_obs size mismatch" << std::endl;
        return;
      }
      // Store as float32 for uniform loading.
      scratch_.resize(policy_obs_dim_);
      for (size_t i = 0; i < policy_obs_dim_; ++i) {
        scratch_[i] = static_cast<float>(policy_obs[i]);
      }
      policy_obs_file_.write(reinterpret_cast<const char*>(scratch_.data()),
                             static_cast<std::streamsize>(policy_obs_dim_ * sizeof(float)));
    }

    // Escape commas in motion name for CSV.
    std::string name = meta.motion_name;
    for (char& c : name) {
      if (c == ',' || c == '\n' || c == '\r') c = '_';
    }
    index_file_ << meta.tick << ","
                << meta.wall_time_ns << ","
                << meta.encoder_mode << ","
                << meta.frame << ","
                << meta.play << ","
                << meta.planner_enabled << ","
                << name << "\n";

    ++tick_;
    if (tick_ % flush_every_ == 0) {
      Flush();
    }
  }

  int64_t tick() const { return tick_; }

  void Flush() {
    if (proprio_file_) proprio_file_.flush();
    if (encoder_file_) encoder_file_.flush();
    if (depth_file_) depth_file_.flush();
    if (policy_obs_file_) policy_obs_file_.flush();
    if (index_file_) index_file_.flush();
  }

  void Close() {
    if (!active_) return;
    Flush();
    WriteMeta();  // rewrite with final num_frames
    proprio_file_.close();
    encoder_file_.close();
    depth_file_.close();
    policy_obs_file_.close();
    index_file_.close();
    active_ = false;
    std::cout << "[NetworkObsRecorder] Closed after " << tick_ << " frames → "
              << logdir_ << std::endl;
  }

  ~NetworkObsRecorder() { Close(); }

 private:
  void WriteMeta() {
    const auto path = (std::filesystem::path(logdir_) / "meta.json").string();
    std::ofstream meta(path, std::ios::trunc);
    if (!meta) return;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    meta << "{\n"
         << "  \"format\": \"network_obs_v1\",\n"
         << "  \"perceptive\": " << (perceptive_ ? "true" : "false") << ",\n"
         << "  \"control_hz\": " << control_hz_ << ",\n"
         << "  \"proprio_dim\": " << proprio_dim_ << ",\n"
         << "  \"encoder_obs_dim\": " << encoder_obs_dim_ << ",\n"
         << "  \"depth_dim\": " << depth_dim_ << ",\n"
         << "  \"depth_shape\": [" << depth_t_ << ", " << depth_h_ << ", "
         << depth_w_ << "],\n"
         << "  \"policy_obs_dim\": " << policy_obs_dim_ << ",\n"
         << "  \"num_frames\": " << tick_ << ",\n"
         << "  \"dtype\": \"float32\",\n"
         << "  \"updated_wall_time_ns\": " << ns << "\n"
         << "}\n";
  }

  bool active_ = false;
  bool perceptive_ = false;
  std::string logdir_;
  size_t proprio_dim_ = 0;
  size_t encoder_obs_dim_ = 0;
  size_t depth_dim_ = 0;
  size_t policy_obs_dim_ = 0;
  size_t depth_t_ = 5;
  size_t depth_h_ = 18;
  size_t depth_w_ = 32;
  double control_hz_ = 50.0;
  int64_t tick_ = 0;
  int64_t flush_every_ = 50;  // ~1 s at 50 Hz
  std::ofstream proprio_file_;
  std::ofstream encoder_file_;
  std::ofstream depth_file_;
  std::ofstream policy_obs_file_;
  std::ofstream index_file_;
  std::vector<float> scratch_;
};
