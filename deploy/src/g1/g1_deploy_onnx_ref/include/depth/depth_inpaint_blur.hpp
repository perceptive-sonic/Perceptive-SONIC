// SPDX-License-Identifier: Apache-2.0
// See deploy/LICENSE for the full license text.

#pragma once

// Student depth preprocessing in metric units before cropping:
//   mask = (depth < 0.2)
//   depth = cv2.inpaint(depth, mask, 3, cv2.INPAINT_NS)     # deploy-only hole fill
//   depth = cv2.GaussianBlur(depth, (3, 3), sigma, sigma)   # training: k=3, σ=1
//   then crop (18,0,16,16) → clamp / normalize
//
// When OpenCV is available at build time (WITH_OPENCV), call the real APIs.
// Otherwise use a self-contained Telea-style fill + the same 3×3 Gaussian
// kernel as torchvision/OpenCV for σ=1.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef WITH_OPENCV
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#endif

namespace perceptive_deploy
{
namespace depth_post
{

inline constexpr float kInpaintHoleThreshM = 0.2f;
inline constexpr int kInpaintRadius = 3;
inline constexpr int kGaussianKsize = 3;
inline constexpr double kGaussianSigma = 1.0;

inline bool is_hole_m(float v, float thresh = kInpaintHoleThreshM)
{
  return !std::isfinite(v) || v < thresh;
}

#ifdef WITH_OPENCV

inline void inpaint_ns(std::vector<float>& img, int width, int height,
                       float hole_thresh = kInpaintHoleThreshM,
                       int radius = kInpaintRadius)
{
  cv::Mat depth(height, width, CV_32FC1, img.data());
  cv::Mat mask(height, width, CV_8UC1);
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      mask.at<uint8_t>(r, c) =
          is_hole_m(depth.at<float>(r, c), hole_thresh) ? 255 : 0;
    }
  }
  cv::Mat out;
  cv::inpaint(depth, mask, out, radius, cv::INPAINT_NS);
  out.copyTo(depth);
}

inline void gaussian_blur_3x3_sigma1(std::vector<float>& img, int width,
                                    int height)
{
  cv::Mat depth(height, width, CV_32FC1, img.data());
  cv::GaussianBlur(depth, depth, cv::Size(kGaussianKsize, kGaussianKsize),
                   kGaussianSigma, kGaussianSigma);
}

#else

/** Telea-style / harmonic fill for holes (mask = depth < thresh), radius R. */
inline void inpaint_ns(std::vector<float>& img, int width, int height,
                       float hole_thresh = kInpaintHoleThreshM,
                       int radius = kInpaintRadius)
{
  const int n = width * height;
  std::vector<uint8_t> hole(static_cast<size_t>(n), 0);
  int hole_count = 0;
  for (int i = 0; i < n; ++i) {
    if (is_hole_m(img[static_cast<size_t>(i)], hole_thresh)) {
      hole[static_cast<size_t>(i)] = 1;
      ++hole_count;
    }
  }
  if (hole_count == 0) {
    return;
  }

  // Outside-in fill: each pass only samples pixels that were known at the
  // start of the pass (distance-weighted disk of ``radius``).
  const int R = std::max(1, radius);
  const int R2 = R * R;
  std::vector<float> next(static_cast<size_t>(n));
  std::vector<uint8_t> fill_mask(static_cast<size_t>(n), 0);
  for (int iter = 0; iter < n && hole_count > 0; ++iter) {
    int filled_this = 0;
    std::fill(fill_mask.begin(), fill_mask.end(), 0);
    next = img;
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int idx = y * width + x;
        if (!hole[static_cast<size_t>(idx)]) {
          continue;
        }
        double sum = 0.0;
        double wsum = 0.0;
        for (int dy = -R; dy <= R; ++dy) {
          for (int dx = -R; dx <= R; ++dx) {
            if (dx * dx + dy * dy > R2) {
              continue;
            }
            const int yy = y + dy;
            const int xx = x + dx;
            if (yy < 0 || yy >= height || xx < 0 || xx >= width) {
              continue;
            }
            const int j = yy * width + xx;
            if (hole[static_cast<size_t>(j)]) {
              continue;
            }
            const double d2 = static_cast<double>(dx * dx + dy * dy);
            const double w = 1.0 / (d2 + 1e-3);
            sum += w * static_cast<double>(img[static_cast<size_t>(j)]);
            wsum += w;
          }
        }
        if (wsum > 0.0) {
          next[static_cast<size_t>(idx)] = static_cast<float>(sum / wsum);
          fill_mask[static_cast<size_t>(idx)] = 1;
          ++filled_this;
        }
      }
    }
    if (filled_this == 0) {
      // Isolated holes with no known neighbors: leave as-is; caller clamp maps
      // residual invalids to depth_max.
      break;
    }
    for (int i = 0; i < n; ++i) {
      if (fill_mask[static_cast<size_t>(i)]) {
        hole[static_cast<size_t>(i)] = 0;
        --hole_count;
      }
    }
    img.swap(next);
  }
}

/** OpenCV/torchvision GaussianBlur ksize=3, σ=1 separable kernel. */
inline void gaussian_blur_3x3_sigma1(std::vector<float>& img, int width,
                                    int height)
{
  // exp(-0.5) / (1 + 2*exp(-0.5)) ≈ 0.2740686191
  static constexpr float k0 = 0.2740686191f;
  static constexpr float k1 = 0.4518627619f;
  const int n = width * height;
  std::vector<float> tmp(static_cast<size_t>(n));

  // Horizontal (reflect pad).
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto at = [&](int xx) -> float {
        xx = xx < 0 ? -xx : xx;
        xx = xx >= width ? (2 * width - 2 - xx) : xx;
        xx = std::clamp(xx, 0, width - 1);
        return img[static_cast<size_t>(y * width + xx)];
      };
      tmp[static_cast<size_t>(y * width + x)] =
          k0 * at(x - 1) + k1 * at(x) + k0 * at(x + 1);
    }
  }
  // Vertical (reflect pad).
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto at = [&](int yy) -> float {
        yy = yy < 0 ? -yy : yy;
        yy = yy >= height ? (2 * height - 2 - yy) : yy;
        yy = std::clamp(yy, 0, height - 1);
        return tmp[static_cast<size_t>(yy * width + x)];
      };
      img[static_cast<size_t>(y * width + x)] =
          k0 * at(y - 1) + k1 * at(y) + k0 * at(y + 1);
    }
  }
}

#endif

/** Full-res metric depth → inpaint + blur (before crop; matches Student blur position). */
inline void inpaint_then_gaussian_blur(std::vector<float>& metric_m, int width,
                                      int height)
{
  inpaint_ns(metric_m, width, height, kInpaintHoleThreshM, kInpaintRadius);
  gaussian_blur_3x3_sigma1(metric_m, width, height);
}

}  // namespace depth_post
}  // namespace perceptive_deploy
