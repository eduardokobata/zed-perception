#pragma once

#include <sl/Camera.hpp>

#include <string>
#include <vector>

#include "cone_perception/spatial/spatial_projector.hpp"

namespace cone_perception {

struct ZedObjectProjectorConfig {
  double box_expand_per_side{0.05};
  int blue_class_id{2};
  float min_confidence{0.65f};
};

class ZedObjectProjector final : public ISpatialProjector {
 public:
  ZedObjectProjector(sl::Camera& camera, const ZedObjectProjectorConfig& cfg);
  ~ZedObjectProjector() override;
  ZedObjectProjector(const ZedObjectProjector&) = delete;
  ZedObjectProjector& operator=(const ZedObjectProjector&) = delete;

  bool project(const Frame& frame, const std::vector<Detection>& detections,
               std::vector<Cone>& cones) override;
  const std::string& lastError() const noexcept override { return last_error_; }

 private:
  sl::Camera& camera_;
  ZedObjectProjectorConfig cfg_;
  sl::ObjectDetectionRuntimeParameters runtime_params_;
  std::vector<sl::CustomBoxObjectData> boxes_;
  sl::Objects objects_;
  std::string last_error_;
};

}
