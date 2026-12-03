#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cone_perception/capture/zed_capture.hpp"
#include "cone_perception/inference/trt_detector.hpp"
#include "cone_perception/spatial/spatial_projector.hpp"
#include "cone_perception/spatial/zed_object_projector.hpp"
#include "cone_perception/types.hpp"

namespace cone_perception {

struct PipelineConfig {
  ZedCaptureConfig capture;
  TrtDetectorConfig detector;
  ZedObjectProjectorConfig projector;
};

enum class PipelineStatus { kOk, kSkipped };

class PerceptionPipeline {
 public:
  explicit PerceptionPipeline(const PipelineConfig& cfg);

  PipelineStatus process(PerceptionResult& out);

  const std::string& lastError() const noexcept { return last_error_; }

 private:
  ZedCapture capture_;
  TrtDetector detector_;
  std::unique_ptr<ISpatialProjector> projector_;
  std::vector<Detection> detections_;
  std::string last_error_;
};

}
