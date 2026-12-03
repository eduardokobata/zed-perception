#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cone_perception/types.hpp"

namespace cone_perception {

struct TrtDetectorConfig {
  std::string engine_path;
  std::string input_name{"images"};
  std::string output_name{"output0"};
  float conf_threshold{0.25f};
  float iou_threshold{0.7f};
  int max_detections{300};
  int max_candidates{4096};
  int warmup_iterations{3};
};

class TrtDetector {
 public:
  explicit TrtDetector(const TrtDetectorConfig& cfg);
  ~TrtDetector();
  TrtDetector(const TrtDetector&) = delete;
  TrtDetector& operator=(const TrtDetector&) = delete;

  void detect(const GpuImageView& image, std::vector<Detection>& out);

  int inputWidth() const;
  int inputHeight() const;
  int numClasses() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
