// SPDX-License-Identifier: Apache-2.0
// See deploy/LICENSE for the full license text.

// RealSense capture and Student depth preprocessing.
// Resample path adapted from vision_loco_deploy; crop geometry matches
// the Isaac pipeline 64×36 → (18,0,16,16). Order: inpaint + GaussianBlur on the
// full 64×36 buffer, then crop, then clamp/normalize.

#include "depth/depth_provider.h"

#include "depth/depth_inpaint_blur.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#ifdef WITH_REALSENSE
#include <librealsense2/rs.hpp>
#endif

namespace perceptive_deploy
{
namespace
{

inline float clamp_depth_m(float v, float depth_max)
{
  if (!std::isfinite(v) || v <= 0.0f) {
    return depth_max;
  }
  if (v > depth_max) {
    return depth_max;
  }
  return v;
}

/** Bilinear sample; invalid/zero neighbors skipped. All-invalid → 0 (hole). */
float bilinear_z_depth(const float* src, int src_w, int src_h, float x, float y)
{
  if (x < 0.0f || y < 0.0f || x > static_cast<float>(src_w - 1) ||
      y > static_cast<float>(src_h - 1)) {
    return 0.0f;
  }

  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = std::min(x0 + 1, src_w - 1);
  const int y1 = std::min(y0 + 1, src_h - 1);
  const float tx = x - static_cast<float>(x0);
  const float ty = y - static_cast<float>(y0);

  const float weights[4] = {
      (1.0f - tx) * (1.0f - ty), tx * (1.0f - ty),
      (1.0f - tx) * ty, tx * ty,
  };
  const int offsets[4] = {
      y0 * src_w + x0, y0 * src_w + x1,
      y1 * src_w + x0, y1 * src_w + x1,
  };

  float value = 0.0f;
  float weight_sum = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const float v = src[offsets[i]];
    // Keep RealSense 0 / non-finite as holes for inpaint (do not map to max).
    if (std::isfinite(v) && v > 0.0f) {
      value += weights[i] * v;
      weight_sum += weights[i];
    }
  }
  if (weight_sum <= 1.0e-6f) {
    return 0.0f;
  }
  return value / weight_sum;
}

}  // namespace

struct DepthProviderImpl
{
  DepthProviderConfig config;
  std::atomic<bool> running{false};
  std::thread capture_thread;
  DepthProvider::DepthCallback callback;
  DepthProvider::RawDepthCallback raw_callback;
  std::vector<float> raw_buf;  // 64×36 metric Z-depth (holes may be 0)
  std::vector<float> crop_buf;  // 18×32 metric after inpaint/blur/crop
  std::vector<float> out_buf;   // 18×32 normalized (or metric if normalize=false)
  std::vector<float> src_float_buf;

#ifdef WITH_REALSENSE
  rs2::pipeline pipe;

  void resample_to_raw_buffer(const float* src, int src_w, int src_h,
                              const rs2_intrinsics& src_intrin)
  {
    raw_buf.resize(static_cast<size_t>(DepthProviderConfig::kRawWidth) *
                   DepthProviderConfig::kRawHeight);
    const float fx = DepthProviderConfig::kFx;
    const float fy = DepthProviderConfig::kFy;
    const float cx = DepthProviderConfig::kCx;
    const float cy = DepthProviderConfig::kCy;

    for (int row = 0; row < DepthProviderConfig::kRawHeight; ++row) {
      for (int col = 0; col < DepthProviderConfig::kRawWidth; ++col) {
        const float x_norm = (static_cast<float>(col) + 0.5f - cx) / fx;
        const float y_norm = (static_cast<float>(row) + 0.5f - cy) / fy;
        const float src_x = x_norm * src_intrin.fx + src_intrin.ppx;
        const float src_y = y_norm * src_intrin.fy + src_intrin.ppy;
        raw_buf[static_cast<size_t>(row) * DepthProviderConfig::kRawWidth + col] =
            bilinear_z_depth(src, src_w, src_h, src_x, src_y);
      }
    }
  }
#endif

  // (optional inpaint+blur on 64×36) → crop → clamp → optional normalize
  void crop_and_finalize()
  {
    const int W = DepthProviderConfig::kRawWidth;
    const int H = DepthProviderConfig::kRawHeight;
    const int out_w = DepthProviderConfig::kOutWidth;
    const int out_h = DepthProviderConfig::kOutHeight;
    const int top = DepthProviderConfig::kCropTop;
    const int left = DepthProviderConfig::kCropLeft;
    const float depth_max = config.depth_max_m;
    const float inv = 1.0f / std::max(depth_max, 1.0e-6f);
    const size_t out_n = static_cast<size_t>(out_w) * out_h;

    // Work on a copy so repeated emit (fallback) does not re-blur, and so
    // raw_buf stays the post-resample metric frame.
    std::vector<float> work = raw_buf;
    if (config.inpaint_gaussian_blur) {
      // Student training: GaussianBlur on full 64×36 before crop.
      // Deploy additionally inpaints holes (<0.2 m) on that same buffer.
      depth_post::inpaint_then_gaussian_blur(work, W, H);
    }

    crop_buf.resize(out_n);
    for (int r = 0; r < out_h; ++r) {
      for (int c = 0; c < out_w; ++c) {
        crop_buf[static_cast<size_t>(r) * out_w + c] =
            work[static_cast<size_t>(r + top) * W + (c + left)];
      }
    }

    out_buf.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
      float v = clamp_depth_m(crop_buf[i], depth_max);
      if (config.normalize_to_unit) {
        v *= inv;
      }
      out_buf[i] = v;
    }
  }

  void emit_output()
  {
    crop_and_finalize();
    if (callback) {
      callback(out_buf);
    }
  }

#ifdef WITH_REALSENSE
  void capture_with_realsense()
  {
    try {
      const std::vector<std::pair<int, int>> profile_candidates = {
          {848, 480}, {640, 360}, {640, 480}, {480, 270},
      };

      rs2::pipeline_profile profile;
      bool started = false;
      std::string last_error;
      for (const auto& [width, height] : profile_candidates) {
        try {
          rs2::config cfg;
          cfg.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, config.fps);
          profile = pipe.start(cfg);
          started = true;
          break;
        } catch (const rs2::error& e) {
          last_error = e.what();
        }
      }
      if (!started) {
        throw std::runtime_error(
            "Failed to start RealSense depth profile at " + std::to_string(config.fps) +
            " FPS. Last error: " + last_error);
      }

      auto sensor = profile.get_device().first<rs2::depth_sensor>();
      if (sensor.supports(RS2_OPTION_VISUAL_PRESET)) {
        sensor.set_option(RS2_OPTION_VISUAL_PRESET, 5);
      }
      const float depth_scale = sensor.get_depth_scale();
      if (sensor.supports(RS2_OPTION_LASER_POWER)) {
        auto range = sensor.get_option_range(RS2_OPTION_LASER_POWER);
        sensor.set_option(RS2_OPTION_LASER_POWER, range.max);
      }
      if (sensor.supports(RS2_OPTION_ENABLE_AUTO_EXPOSURE)) {
        sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1.0f);
      }

      auto depth_stream = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
      const rs2_intrinsics src_intrin = depth_stream.get_intrinsics();

      std::cerr << "[DepthProvider] RealSense depth pipeline: "
                << "source=" << src_intrin.width << "x" << src_intrin.height
                << " → raw " << DepthProviderConfig::kRawWidth << "x"
                << DepthProviderConfig::kRawHeight
                << " (fovy=" << DepthProviderConfig::kFovyDeg
                << " fx=fy=" << DepthProviderConfig::kFx
                << " cx=" << DepthProviderConfig::kCx
                << " cy=" << DepthProviderConfig::kCy << ")"
                ;
      if (config.inpaint_gaussian_blur) {
        std::cerr << " → inpaint(<0.2m,r=3) → GaussianBlur(3,σ=1)";
#ifdef WITH_OPENCV
        std::cerr << " [OpenCV]";
#else
        std::cerr << " [builtin]";
#endif
      }
      std::cerr << " → crop(18,0,16,16) → "
                << DepthProviderConfig::kOutWidth << "x"
                << DepthProviderConfig::kOutHeight
                << " → clamp / " << config.depth_max_m << "m"
                << " (normalize=" << (config.normalize_to_unit ? "[0,1]" : "meters") << ")"
                << ", depth_scale=" << depth_scale
                << std::endl;

      int consecutive_timeouts = 0;
      uint64_t emitted = 0;
      while (running.load(std::memory_order_acquire)) {
        rs2::frameset frames;
        if (!pipe.try_wait_for_frames(&frames, 1000)) {
          ++consecutive_timeouts;
          std::cerr << "[DepthProvider] WARNING: no depth frame for ≥1s "
                    << "(stall #" << consecutive_timeouts
                    << ", emitted_so_far=" << emitted
                    << "). Check USB bandwidth / hub / device lock."
                    << std::endl;
          continue;
        }
        consecutive_timeouts = 0;

        rs2::depth_frame depth = frames.get_depth_frame();
        if (!depth) {
          continue;
        }

        const int src_w = depth.get_width();
        const int src_h = depth.get_height();
        const uint16_t* src_raw = reinterpret_cast<const uint16_t*>(depth.get_data());
        const size_t src_n = static_cast<size_t>(src_w) * static_cast<size_t>(src_h);
        src_float_buf.resize(src_n);
        // Keep 0 as hole for inpaint; do not remap miss → depth_max here.
        for (size_t i = 0; i < src_n; ++i) {
          const float v = src_raw[i] * depth_scale;
          src_float_buf[i] = (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
        }

        if (raw_callback) {
          raw_callback(src_float_buf, src_w, src_h);
        }

        resample_to_raw_buffer(src_float_buf.data(), src_w, src_h, src_intrin);
        emit_output();
        ++emitted;
      }

      pipe.stop();
    } catch (const rs2::error& e) {
      std::cerr << "[DepthProvider] RealSense error: " << e.what() << std::endl;
      fallback_loop();
    } catch (const std::exception& e) {
      std::cerr << "[DepthProvider] Error: " << e.what() << std::endl;
      fallback_loop();
    }
  }
#endif

  void fallback_loop()
  {
    // Far-plane fill (= depth_max → normalized 1.0). No holes → inpaint no-op.
    raw_buf.assign(static_cast<size_t>(DepthProviderConfig::kRawWidth) *
                       DepthProviderConfig::kRawHeight,
                   config.depth_max_m);
    std::cerr << "[DepthProvider] WARNING: RealSense unavailable. "
              << "Emitting far-plane depth (normalized 1.0)." << std::endl;

    while (running.load(std::memory_order_acquire)) {
      emit_output();
      if (raw_callback) {
        raw_callback(out_buf, DepthProviderConfig::kOutWidth,
                     DepthProviderConfig::kOutHeight);
      }
      std::this_thread::sleep_for(
          std::chrono::milliseconds(std::max(1, 1000 / std::max(1, config.fps))));
    }
  }
};

DepthProvider::DepthProvider() = default;
DepthProvider::~DepthProvider() { stop(); }

void DepthProvider::start(DepthCallback callback, DepthProviderConfig config,
                          RawDepthCallback raw_callback)
{
  if (impl_ && impl_->running.load()) {
    std::cerr << "[DepthProvider] Already running." << std::endl;
    return;
  }

  impl_ = std::make_unique<DepthProviderImpl>();
  impl_->config = config;
  impl_->callback = std::move(callback);
  impl_->raw_callback = std::move(raw_callback);
  impl_->running.store(true, std::memory_order_release);

  impl_->capture_thread = std::thread([this]() {
#ifdef WITH_REALSENSE
    impl_->capture_with_realsense();
#else
    impl_->fallback_loop();
#endif
  });
}

void DepthProvider::stop()
{
  if (impl_) {
    impl_->running.store(false, std::memory_order_release);
    if (impl_->capture_thread.joinable()) {
      impl_->capture_thread.join();
    }
    impl_.reset();
  }
}

bool DepthProvider::is_running() const
{
  return impl_ && impl_->running.load();
}

}  // namespace perceptive_deploy
