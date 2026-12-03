#include "cone_perception/capture/zed_capture.hpp"

#include <stdexcept>

namespace cone_perception {
namespace {

sl::RESOLUTION parseResolution(const std::string& s) {
  if (s == "VGA") return sl::RESOLUTION::VGA;
  if (s == "HD720") return sl::RESOLUTION::HD720;
  if (s == "HD1080") return sl::RESOLUTION::HD1080;
  if (s == "HD2K") return sl::RESOLUTION::HD2K;
  throw std::invalid_argument("Invalid zed_resolution '" + s + "' (VGA|HD720|HD1080|HD2K)");
}

sl::DEPTH_MODE parseDepthMode(const std::string& s) {
  if (s == "PERFORMANCE") return sl::DEPTH_MODE::PERFORMANCE;
  if (s == "QUALITY") return sl::DEPTH_MODE::QUALITY;
  if (s == "ULTRA") return sl::DEPTH_MODE::ULTRA;
  if (s == "NEURAL") return sl::DEPTH_MODE::NEURAL;
  throw std::invalid_argument("Invalid zed_depth_mode '" + s +
                              "' (PERFORMANCE|QUALITY|ULTRA|NEURAL)");
}

sl::COORDINATE_SYSTEM parseCoordinateSystem(const std::string& s) {
  if (s == "image") return sl::COORDINATE_SYSTEM::IMAGE;
  if (s == "ros") return sl::COORDINATE_SYSTEM::RIGHT_HANDED_Z_UP_X_FWD;
  throw std::invalid_argument("Invalid coordinate_system '" + s + "' (image|ros)");
}

}

ZedCapture::ZedCapture(const ZedCaptureConfig& cfg) {
  const int fps = cfg.camera_fps;
  if (fps != 15 && fps != 30 && fps != 60 && fps != 100) {

    std::cerr << "[WARNING]: Invalid FPS value " << fps << ". Setting FPS to 30." << std::endl;

  }

  sl::InitParameters init;
  init.sdk_verbose = cfg.sdk_verbose;
  init.camera_fps = fps;
  init.camera_resolution = parseResolution(cfg.resolution);
  init.depth_mode = parseDepthMode(cfg.depth_mode);
  init.coordinate_units = sl::UNIT::METER;
  init.coordinate_system = parseCoordinateSystem(cfg.coordinate_system);

  const sl::ERROR_CODE err = zed_.open(init);
  if (err != sl::ERROR_CODE::SUCCESS) {
    throw std::runtime_error(std::string("Failed to open ZED camera: ") + sl::toString(err).c_str());
  }

  const auto res = zed_.getCameraInformation().camera_configuration.resolution;
  width_ = static_cast<int>(res.width);
  height_ = static_cast<int>(res.height);

  left_gpu_.alloc(static_cast<std::size_t>(width_), static_cast<std::size_t>(height_),
                  sl::MAT_TYPE::U8_C4, sl::MEM::GPU);
}

ZedCapture::~ZedCapture() {
  if (zed_.isOpened()) zed_.close();
}

bool ZedCapture::grab(Frame& frame) {
  sl::ERROR_CODE err = zed_.grab(runtime_params_);
  if (err != sl::ERROR_CODE::SUCCESS) {
    last_error_ = std::string("grab: ") + sl::toString(err).c_str();
    return false;
  }
  err = zed_.retrieveImage(left_gpu_, sl::VIEW::LEFT, sl::MEM::GPU);
  if (err != sl::ERROR_CODE::SUCCESS) {
    last_error_ = std::string("retrieveImage: ") + sl::toString(err).c_str();
    return false;
  }

  frame.image.data = reinterpret_cast<const std::uint8_t*>(left_gpu_.getPtr<sl::uchar4>(sl::MEM::GPU));
  frame.image.width = static_cast<int>(left_gpu_.getWidth());
  frame.image.height = static_cast<int>(left_gpu_.getHeight());
  frame.image.pitch_bytes = left_gpu_.getStepBytes(sl::MEM::GPU);
  frame.timestamp_ns =
      static_cast<std::int64_t>(zed_.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds());
  return true;
}

}
