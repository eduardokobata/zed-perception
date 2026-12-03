#pragma once

#include <sl/Camera.hpp>

#include <string>

#include "cone_perception/types.hpp"

namespace cone_perception {

struct ZedCaptureConfig {
  int camera_fps{30};
  std::string resolution{"HD720"};
  std::string depth_mode{"ULTRA"};
  std::string coordinate_system{"image"};
  int sdk_verbose{1};
};

class ZedCapture {
 public:
  explicit ZedCapture(const ZedCaptureConfig& cfg);
  ~ZedCapture();
  ZedCapture(const ZedCapture&) = delete;
  ZedCapture& operator=(const ZedCapture&) = delete;

  bool grab(Frame& frame);

  sl::Camera& camera() noexcept { return zed_; }
  int width() const noexcept { return width_; }
  int height() const noexcept { return height_; }
  const std::string& lastError() const noexcept { return last_error_; }

 private:
  sl::Camera zed_;
  sl::Mat left_gpu_;
  sl::RuntimeParameters runtime_params_;
  int width_{0}, height_{0};
  std::string last_error_;
};

}
