#pragma once

#include <string>
#include <vector>

#include "cone_perception/types.hpp"

namespace cone_perception {

class ISpatialProjector {
 public:
  virtual ~ISpatialProjector() = default;

  virtual bool project(const Frame& frame, const std::vector<Detection>& detections,
                       std::vector<Cone>& cones) = 0;

  virtual const std::string& lastError() const noexcept = 0;
};

}
