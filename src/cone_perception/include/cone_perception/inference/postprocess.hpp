#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "cone_perception/types.hpp"

namespace cone_perception::postprocess {

inline int roundHalfEven(double v) { return static_cast<int>(std::nearbyint(v)); }

struct Candidate {
  float x1, y1, x2, y2;
  float score;
  int cls;
};

struct Letterbox {
  int src_w{0}, src_h{0};
  int dst_w{0}, dst_h{0};
  int new_w{0}, new_h{0};
  int pad_left{0}, pad_top{0};
  float gain{1.f};
};

inline Letterbox makeLetterbox(int src_w, int src_h, int dst_w, int dst_h) {
  Letterbox lb;
  lb.src_w = src_w;
  lb.src_h = src_h;
  lb.dst_w = dst_w;
  lb.dst_h = dst_h;
  lb.gain = std::min(static_cast<float>(dst_h) / static_cast<float>(src_h),
                     static_cast<float>(dst_w) / static_cast<float>(src_w));
  lb.new_w = roundHalfEven(static_cast<double>(src_w) * lb.gain);
  lb.new_h = roundHalfEven(static_cast<double>(src_h) * lb.gain);
  const double dw = (dst_w - lb.new_w) / 2.0;
  const double dh = (dst_h - lb.new_h) / 2.0;
  lb.pad_left = roundHalfEven(dw - 0.1);
  lb.pad_top = roundHalfEven(dh - 0.1);
  return lb;
}

inline float iou(const Candidate& a, const Candidate& b) {
  const float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
  const float inter = std::max(0.f, ix2 - ix1) * std::max(0.f, iy2 - iy1);
  const float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

inline void nmsAndRescale(std::vector<Candidate>& cands, const Letterbox& lb, float iou_thr,
                          int max_det, std::vector<Detection>& out) {
  out.clear();
  std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
    return a.score != b.score ? a.score > b.score : a.x1 < b.x1;
  });
  std::vector<char> suppressed(cands.size(), 0);
  const float inv_gain = 1.f / lb.gain;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    if (suppressed[i]) continue;
    const Candidate& c = cands[i];
    Detection d;
    d.x1 = std::clamp((c.x1 - lb.pad_left) * inv_gain, 0.f, static_cast<float>(lb.src_w));
    d.x2 = std::clamp((c.x2 - lb.pad_left) * inv_gain, 0.f, static_cast<float>(lb.src_w));
    d.y1 = std::clamp((c.y1 - lb.pad_top) * inv_gain, 0.f, static_cast<float>(lb.src_h));
    d.y2 = std::clamp((c.y2 - lb.pad_top) * inv_gain, 0.f, static_cast<float>(lb.src_h));
    d.score = c.score;
    d.cls = c.cls;
    out.push_back(d);
    if (static_cast<int>(out.size()) >= max_det) break;
    for (std::size_t j = i + 1; j < cands.size(); ++j) {
      if (!suppressed[j] && cands[j].cls == c.cls && iou(c, cands[j]) > iou_thr) suppressed[j] = 1;
    }
  }
}

struct IntBox {
  unsigned x1, y1, x2, y2;
};

inline IntBox expandAndClamp(const Detection& d, double expand_per_side, int img_w, int img_h) {
  const double k = -2.0 * expand_per_side;
  const double dx = static_cast<double>(d.x2) - static_cast<double>(d.x1);
  const double dy = static_cast<double>(d.y2) - static_cast<double>(d.y1);
  const double sx = roundHalfEven(k * dx * 0.5);
  const double sy = roundHalfEven(k * dy * 0.5);
  auto clampi = [](double v, int hi) {
    return static_cast<unsigned>(std::clamp(static_cast<int>(v), 0, hi));
  };
  return IntBox{clampi(d.x1 + sx, img_w - 1), clampi(d.y1 + sy, img_h - 1),
                clampi(d.x2 - sx, img_w - 1), clampi(d.y2 - sy, img_h - 1)};
}

}
