// SPDX-License-Identifier: Apache-2.0
// See deploy/LICENSE for the full license text.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "depth/depth_provider.h"

struct DepthCameraConfig
{
  bool enable_realsense = false;
  /** RealSense capture rate / IsaacLab camera update_period (=1/fps). */
  int fps = 30;
  float depth_max_m = perceptive_deploy::DepthProviderConfig::kDepthMaxM;
  /** Depth history length; synchronized with the ONNX input shape at startup. */
  size_t history_frames = 10;
  /** Camera-frame stride between Tok slots (training history_skip_frames). */
  size_t history_skip_frames = 3;
  /**
   * Default ON: the depth ring advances at the effective training cadence.
   * With 50 Hz control reads and update_period=1/30 s, last_update snaps to
   * "now" → effective history rate ≈ 25 Hz (40 ms). RealSense still captures
   * at ``fps``; only the history ring is gated. Set false for true ~30 Hz
   * history (one ring push per new RealSense / stub frame).
   */
  bool isaaclab_lazy_25hz = true;
};

struct DepthCameraHealth {
  bool healthy = false;
  bool has_frame = false;
  double measured_fps = 0.0;
  double seconds_since_frame = 1e9;
  uint64_t frame_seq = 0;
  uint64_t push_count = 0;
  size_t history_size = 0;
  std::string message;
};

/**
 * Tok depth ring for the perceptive bypass (18×32, normalized [0, 1]).
 *
 * History is indexed by **camera-history updates**, not 50 Hz control ticks.
 * Default ``isaaclab_lazy_25hz`` reproduces the training camera cadence: requested
 * update_period=1/30 s, but under 50 Hz control the ring advances ≈25 Hz
 * (skip=3 → ≈120 ms spacing). Disable that flag for true ~30 Hz history
 * (skip=3 → ≈100 ms). The released model uses ten depth frames.
 *
 * Per-frame post-process (in DepthProvider): inpaint(<0.2m) →
 * GaussianBlur(3,σ=1) → crop → clamp/normalize — matching the Student
 * blur-before-crop order (inpaint is deploy-only). Unchanged by timing mode.
 * No temporal median filter.
 */
class DepthCameraInterface {
 public:
  static constexpr size_t kHeight =
      static_cast<size_t>(perceptive_deploy::DepthProviderConfig::kOutHeight);
  static constexpr size_t kWidth =
      static_cast<size_t>(perceptive_deploy::DepthProviderConfig::kOutWidth);
  static constexpr size_t kFrameSize = kHeight * kWidth;
  static constexpr size_t kDefaultOutputFrames = 10;
  static constexpr size_t kDefaultStride = 3;  // history_skip_frames @ camera rate
  /// Default history dimensions before reading the ONNX input shape.
  static constexpr size_t kOutputFrames = kDefaultOutputFrames;
  static constexpr size_t kStride = kDefaultStride;
  static constexpr size_t kHistoryFrames =
      1 + (kDefaultOutputFrames - 1) * kDefaultStride;  // 28

  bool Initialize(const DepthCameraConfig& config = {}) {
    config_ = config;
    output_frames_ = std::max<size_t>(1, config_.history_frames);
    stride_ = std::max<size_t>(1, config_.history_skip_frames);
    history_capacity_ = 1 + (output_frames_ - 1) * stride_;
    history_.clear();
    has_latest_.store(false, std::memory_order_release);
    frame_seq_.store(0, std::memory_order_release);
    last_pushed_seq_ = 0;
    push_count_ = 0;
    last_stub_tick_ = {};
    stub_phase_s_ = 0.0;
    last_frame_tp_ = {};
    lazy_last_update_ = {};
    return true;
  }

  bool isaaclab_lazy_25hz() const { return config_.isaaclab_lazy_25hz; }

  size_t output_frames() const { return output_frames_; }
  size_t stride() const { return stride_; }
  size_t history_capacity() const { return history_capacity_; }

  void StartCapture() {
    if (!config_.enable_realsense || capture_started_) {
      return;
    }
    perceptive_deploy::DepthProviderConfig provider;
    provider.depth_max_m = config_.depth_max_m;
    provider.fps = config_.fps;
    provider.normalize_to_unit = true;
    provider.inpaint_gaussian_blur = true;

    depth_provider_.start(
        [this](const std::vector<float>& depth) {
          if (depth.size() != kFrameSize) {
            return;
          }
          std::lock_guard<std::mutex> lock(latest_mutex_);
          std::copy(depth.begin(), depth.end(), latest_frame_.begin());
          has_latest_.store(true, std::memory_order_release);
          frame_seq_.fetch_add(1, std::memory_order_release);
          last_frame_tp_ = std::chrono::steady_clock::now();
        },
        provider);
    capture_started_ = true;
    const double hist_hz =
        config_.isaaclab_lazy_25hz ? 25.0 : static_cast<double>(config_.fps);
    std::cout << "Depth camera: RealSense → 64x36 (fovy=58.29°) → "
              << "inpaint(<0.2m,r=3) → GaussianBlur(3,σ=1) → crop(18,0,16,16) → "
              << kWidth << "x" << kHeight << " / " << config_.depth_max_m
              << "m → [0,1]; capture ~" << config_.fps << " Hz; Tok"
              << output_frames_ << " history ~" << hist_hz << " Hz ("
              << (config_.isaaclab_lazy_25hz ? "IsaacLab-lazy 25Hz DEFAULT"
                                             : "true camera-rate")
              << "), skip=" << stride_ << " (~"
              << (1000.0 * stride_ / hist_hz) << " ms spacing, span ~"
              << (1000.0 * (output_frames_ - 1) * stride_ / hist_hz)
              << " ms); temporal_median=off" << std::endl;
  }

  void StopCapture() {
    if (capture_started_) {
      depth_provider_.stop();
      capture_started_ = false;
    }
  }

  ~DepthCameraInterface() { StopCapture(); }

  /**
   * Blocking readiness test used before WAIT_FOR_CONTROL / Start.
   * Requires sustained callback FPS (not just a single frame).
   */
  bool WaitUntilHealthy(double timeout_s = 20.0,
                        double min_fps = 20.0,
                        double sample_s = 2.0,
                        std::string* error_out = nullptr) {
    if (!config_.enable_realsense) {
      if (error_out) {
        *error_out = "RealSense not enabled (--depth-camera missing)";
      }
      return false;
    }
    if (!capture_started_) {
      if (error_out) {
        *error_out = "StartCapture() was not called";
      }
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::cout << "[DepthCamera] Waiting for first RealSense frame (timeout "
              << timeout_s << "s)..." << std::endl;
    while (!has_latest_.load(std::memory_order_acquire)) {
      const double waited =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (waited > timeout_s) {
        if (error_out) {
          *error_out =
              "No RealSense depth frame received within timeout (device missing, "
              "USB busy, or librealsense failed to start)";
        }
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    const uint64_t seq0 = frame_seq_.load(std::memory_order_acquire);
    const auto sample_start = std::chrono::steady_clock::now();
    std::cout << "[DepthCamera] First frame OK (seq=" << seq0
              << "). Sampling FPS for " << sample_s << "s (need ≥" << min_fps
              << " Hz)..." << std::endl;
    while (true) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - sample_start)
              .count();
      if (elapsed >= sample_s) {
        break;
      }
      const double total_waited =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (total_waited > timeout_s) {
        if (error_out) {
          *error_out = "Depth FPS sample timed out before completing";
        }
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    const uint64_t seq1 = frame_seq_.load(std::memory_order_acquire);
    const double sample_elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - sample_start)
            .count();
    const double fps =
        sample_elapsed > 1e-6
            ? static_cast<double>(seq1 - seq0) / sample_elapsed
            : 0.0;

    if (fps < min_fps) {
      std::ostringstream oss;
      oss << "Depth callback FPS too low: measured " << fps << " Hz over "
          << sample_elapsed << "s (seq " << seq0 << "→" << seq1 << "), need ≥"
          << min_fps
          << " Hz. Camera may have stalled after a few frames (USB/CPU contention).";
      if (error_out) {
        *error_out = oss.str();
      }
      return false;
    }

    std::cout << "[DepthCamera] READY: measured " << fps << " Hz over " << sample_elapsed
              << "s (seq " << seq0 << "→" << seq1 << ")" << std::endl;
    return true;
  }

  DepthCameraHealth GetHealth(double max_frame_age_s = 0.5,
                              double min_recent_fps = 15.0) const {
    DepthCameraHealth h;
    h.frame_seq = frame_seq_.load(std::memory_order_acquire);
    h.push_count = push_count_;
    h.history_size = history_.size();
    h.has_frame = has_latest_.load(std::memory_order_acquire);

    std::chrono::steady_clock::time_point last_tp;
    {
      std::lock_guard<std::mutex> lock(latest_mutex_);
      last_tp = last_frame_tp_;
    }
    if (last_tp.time_since_epoch().count() == 0) {
      h.seconds_since_frame = 1e9;
      h.message = "no frame received yet";
      h.healthy = false;
      return h;
    }
    h.seconds_since_frame =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - last_tp).count();

    h.measured_fps = h.seconds_since_frame > 1e-6 ? (1.0 / h.seconds_since_frame) : 0.0;
    if (!config_.enable_realsense) {
      h.message = "RealSense disabled";
      h.healthy = false;
      return h;
    }
    if (!h.has_frame) {
      h.message = "no depth frame yet";
      h.healthy = false;
      return h;
    }
    if (h.seconds_since_frame > max_frame_age_s) {
      std::ostringstream oss;
      oss << "depth stalled: last frame " << h.seconds_since_frame
          << "s ago (seq=" << h.frame_seq << ")";
      h.message = oss.str();
      h.healthy = false;
      return h;
    }
    const double age_limit = 1.0 / std::max(min_recent_fps, 1.0);
    if (h.seconds_since_frame > age_limit) {
      std::ostringstream oss;
      oss << "depth too slow: frame age " << h.seconds_since_frame
          << "s (need <" << age_limit << "s ≈" << min_recent_fps << " Hz)";
      h.message = oss.str();
      h.healthy = false;
      return h;
    }
    h.healthy = true;
    h.message = "ok";
    return h;
  }

  /**
   * Called once per 50 Hz control step. Advances the Tok history ring at the
   * configured camera-history cadence (not once per control tick).
   *
   * Default (``isaaclab_lazy_25hz``): mimic IsaacLab lazy sensor reads —
   * update_period = 1/fps, and ``last_update`` is set to the read time (no
   * remainder). Under 50 Hz reads this yields ≈25 Hz history pushes while
   * RealSense capture stays at ``fps``.
   *
   * When lazy is off: push on every new RealSense frame (~fps), or stub zeros
   * on a wall-clock ``1/fps`` gate.
   */
  void PushControlTick() {
    if (config_.isaaclab_lazy_25hz) {
      PushControlTickIsaacLabLazy();
      return;
    }
    PushControlTickTrueCameraRate();
  }

  void PushZeroFrame() { PushControlTick(); }

  void PushFrame(const float* frame, size_t count) {
    std::array<float, kFrameSize> stored{};
    if (frame != nullptr && count == kFrameSize) {
      std::copy(frame, frame + kFrameSize, stored.begin());
    }
    history_.push_back(stored);
    while (history_.size() > history_capacity_) {
      history_.pop_front();
    }
    ++push_count_;
  }

  /**
   * Oldest → newest depth stack with camera-frame skip. Ten frames with
   * skip=3 cover camera samples t-27 through t.
   */
  void GetTokStack(std::vector<float>& output) const {
    output.assign(output_frames_ * kFrameSize, 0.0f);
    if (history_.empty()) {
      return;
    }
    const size_t n = history_.size();
    for (size_t i = 0; i < output_frames_; ++i) {
      const size_t lookback = (output_frames_ - 1 - i) * stride_;
      const size_t source = (lookback < n) ? (n - 1 - lookback) : 0;
      std::copy(history_[source].begin(), history_[source].end(),
                output.begin() + i * kFrameSize);
    }
  }

  /** @deprecated Prefer GetTokStack; kept for call-site compatibility. */

  bool using_realsense() const { return config_.enable_realsense; }
  bool capture_started() const { return capture_started_; }
  size_t history_size() const { return history_.size(); }
  uint64_t push_count() const { return push_count_; }
  uint64_t frame_seq() const { return frame_seq_.load(std::memory_order_acquire); }

  /**
   * True when the newest normalized depth frame is almost entirely far-plane
   * (≈1.0). Catches DepthProvider fallback after RealSense dies — GetHealth()
   * alone misses this because fallback still emits frames on schedule.
   */
  bool IsLatestFarPlane(float value_threshold = 0.999f,
                        float min_fraction = 0.95f) const {
    if (!has_latest_.load(std::memory_order_acquire)) {
      return false;
    }
    std::array<float, kFrameSize> frame{};
    {
      std::lock_guard<std::mutex> lock(latest_mutex_);
      frame = latest_frame_;
    }
    size_t far = 0;
    for (float v : frame) {
      if (v >= value_threshold) {
        ++far;
      }
    }
    return static_cast<float>(far) >= min_fraction * static_cast<float>(kFrameSize);
  }

 private:
  /** True ~30 Hz path: one history push per new provider/stub frame. */
  void PushControlTickTrueCameraRate() {
    if (config_.enable_realsense) {
      if (!has_latest_.load(std::memory_order_acquire)) {
        return;
      }
      const uint64_t seq = frame_seq_.load(std::memory_order_acquire);
      if (seq == last_pushed_seq_) {
        return;
      }
      last_pushed_seq_ = seq;
      std::array<float, kFrameSize> frame{};
      {
        std::lock_guard<std::mutex> lock(latest_mutex_);
        frame = latest_frame_;
      }
      PushFrame(frame.data(), frame.size());
      return;
    }

    const auto now = std::chrono::steady_clock::now();
    const double period_s = 1.0 / static_cast<double>(std::max(1, config_.fps));
    if (last_stub_tick_.time_since_epoch().count() == 0) {
      last_stub_tick_ = now;
      stub_phase_s_ = 0.0;
      std::array<float, kFrameSize> zeros{};
      PushFrame(zeros.data(), zeros.size());
      return;
    }
    stub_phase_s_ += std::chrono::duration<double>(now - last_stub_tick_).count();
    last_stub_tick_ = now;
    if (stub_phase_s_ < period_s) {
      return;
    }
    stub_phase_s_ -= period_s;
    std::array<float, kFrameSize> zeros{};
    PushFrame(zeros.data(), zeros.size());
  }

  /**
   * IsaacLab lazy path: on each control read, update only if
   * (now - last_update) >= 1/fps, then set last_update = now (drop remainder).
   * At 50 Hz control this is ≈25 Hz history; capture thread is unchanged.
   */
  void PushControlTickIsaacLabLazy() {
    const auto now = std::chrono::steady_clock::now();
    const double period_s = 1.0 / static_cast<double>(std::max(1, config_.fps));

    if (config_.enable_realsense &&
        !has_latest_.load(std::memory_order_acquire)) {
      return;
    }

    if (lazy_last_update_.time_since_epoch().count() == 0) {
      // Anchor like sim t=0 last_update; first real append waits for period.
      lazy_last_update_ = now;
      return;
    }

    const double elapsed =
        std::chrono::duration<double>(now - lazy_last_update_).count();
    if (elapsed < period_s) {
      return;
    }

    if (config_.enable_realsense) {
      const uint64_t seq = frame_seq_.load(std::memory_order_acquire);
      last_pushed_seq_ = seq;
      std::array<float, kFrameSize> frame{};
      {
        std::lock_guard<std::mutex> lock(latest_mutex_);
        frame = latest_frame_;
      }
      PushFrame(frame.data(), frame.size());
    } else {
      std::array<float, kFrameSize> zeros{};
      PushFrame(zeros.data(), zeros.size());
    }
    // Snap to read time (IsaacLab lazy): no leftover toward next period.
    lazy_last_update_ = now;
  }

  DepthCameraConfig config_;
  perceptive_deploy::DepthProvider depth_provider_;
  bool capture_started_ = false;
  mutable std::mutex latest_mutex_;
  std::array<float, kFrameSize> latest_frame_{};
  std::atomic<bool> has_latest_{false};
  std::atomic<uint64_t> frame_seq_{0};
  uint64_t last_pushed_seq_ = 0;
  uint64_t push_count_ = 0;
  std::chrono::steady_clock::time_point last_stub_tick_{};
  double stub_phase_s_ = 0.0;
  std::chrono::steady_clock::time_point last_frame_tp_{};
  /** last_update for IsaacLab-lazy history gating (control-read timeline). */
  std::chrono::steady_clock::time_point lazy_last_update_{};
  size_t output_frames_ = kDefaultOutputFrames;
  size_t stride_ = kDefaultStride;
  size_t history_capacity_ = kHistoryFrames;
  std::deque<std::array<float, kFrameSize>> history_;
};
