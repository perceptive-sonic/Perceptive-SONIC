// SPDX-License-Identifier: Apache-2.0
// See deploy/LICENSE for the full license text.

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <vector>

namespace perceptive_deploy
{

class DepthProviderImpl;

/**
 * RealSense deployment depth preprocessing aligned with the Perceptive SONIC Student noise pipeline.
 *
 * Pipeline::
 *
 *   distance_to_image_plane (Z-depth metres; holes kept as 0)
 *     → resample to full 64×36 training pinhole (fovy=58.29°)
 *     → inpaint holes (depth < 0.2 m, radius=3, INPAINT_NS / Telea-style)
 *     → GaussianBlur ksize=3, σ=1          # same position as Student training
 *     → crop (top,bottom,left,right)=(18,0,16,16)  → 18×32
 *     → clamp [0, depth_max]
 *     → / depth_max  → 18×32 in [0, 1]
 *
 * Blur-before-crop matches the order of the Student noise pipeline.
 * Inpaint is deploy-only (training uses stereo/artifact noise instead).
 * Training-time stereo/artifact noise is NOT applied on the robot.
 *
 * The RealSense frame is first resampled onto the full 64×36 training pinhole
 * (fovy=58.29°, fx=fy=H/(2 tan(fovy/2)), cx=W/2, cy=H/2), then cropped —
 * never resampled directly onto the cropped 18×32 FOV.
 */
struct DepthProviderConfig
{
  // Full onboard buffer before InstinctLab crop (RAW_WIDTH × RAW_HEIGHT).
  static constexpr int kRawWidth = 64;
  static constexpr int kRawHeight = 36;
  static constexpr int kCropTop = 18;
  static constexpr int kCropBottom = 0;
  static constexpr int kCropLeft = 16;
  static constexpr int kCropRight = 16;
  static constexpr int kOutWidth = kRawWidth - kCropLeft - kCropRight;    // 32
  static constexpr int kOutHeight = kRawHeight - kCropTop - kCropBottom;  // 18
  static constexpr float kFovyDeg = 58.29f;
  // fy = H / (2 * tan(fovy/2)); pure-fovy → fx == fy.
  static constexpr float kFx = 32.2799303530f;
  static constexpr float kFy = 32.2799303530f;
  static constexpr float kCx = 32.0f;  // W/2
  static constexpr float kCy = 18.0f;  // H/2
  static constexpr float kDepthMaxM = 2.5f;
  static constexpr float kDepthMinM = 0.0f;

  float depth_max_m = kDepthMaxM;
  int fps = 30;
  /** When true (deploy default), output is clamp then / depth_max → [0,1]. */
  bool normalize_to_unit = true;
  /** Deploy inpaint (depth < 0.2) + GaussianBlur(3, σ=1) on full 64×36 before crop. */
  bool inpaint_gaussian_blur = true;
};

/** Background RealSense capture; callback receives H*W=18*32 floats. */
class DepthProvider
{
 public:
  using DepthCallback = std::function<void(const std::vector<float>&)>;
  using RawDepthCallback = std::function<void(const std::vector<float>&, int, int)>;

  DepthProvider();
  ~DepthProvider();

  void start(DepthCallback callback,
             DepthProviderConfig config = {},
             RawDepthCallback raw_callback = nullptr);

  void stop();
  bool is_running() const;

 private:
  std::unique_ptr<DepthProviderImpl> impl_;
};

}  // namespace perceptive_deploy
