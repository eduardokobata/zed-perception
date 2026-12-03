#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cone_perception {

struct GpuImageView {
  const std::uint8_t* data{nullptr};
  int width{0};
  int height{0};
  std::size_t pitch_bytes{0};
};

struct Frame {
  GpuImageView image;
  std::int64_t timestamp_ns{0};
};

struct Detection {
  float x1{0}, y1{0}, x2{0}, y2{0};
  float score{0};
  int cls{-1};
};

enum class ConeColor : std::uint8_t { kBlue = 0, kOther = 1 };

struct Cone {
  float x{0}, y{0}, z{0};
  float confidence{0};
  int raw_label{-1};
  ConeColor color{ConeColor::kOther};
};

struct StageTimings {
  double grab_ms{0}, infer_ms{0}, project_ms{0};
};

struct PerceptionResult {
  std::int64_t timestamp_ns{0};
  std::size_t num_detections{0};
  std::vector<Cone> cones;
  StageTimings timings;
};

}
