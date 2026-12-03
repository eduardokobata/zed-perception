#include "cone_perception/spatial/zed_object_projector.hpp"

#include <stdexcept>
#include <cmath>

#include "cone_perception/inference/postprocess.hpp"

namespace cone_perception {

ZedObjectProjector::ZedObjectProjector(sl::Camera& camera, const ZedObjectProjectorConfig& cfg)
    : camera_(camera), cfg_(cfg) {
  sl::ObjectDetectionParameters params;
  params.detection_model = sl::OBJECT_DETECTION_MODEL::CUSTOM_BOX_OBJECTS;
  params.enable_tracking = false;

  const sl::ERROR_CODE err = camera_.enableObjectDetection(params);
  if (err != sl::ERROR_CODE::SUCCESS) {
    throw std::runtime_error(std::string("enableObjectDetection failed: ") +
                             sl::toString(err).c_str());
  }
  boxes_.reserve(64);
}

ZedObjectProjector::~ZedObjectProjector() { camera_.disableObjectDetection(); }

bool ZedObjectProjector::project(const Frame& frame, const std::vector<Detection>& detections,
                                 std::vector<Cone>& cones) {
  cones.clear();
  boxes_.clear();

  for (const Detection& d : detections) {
    const postprocess::IntBox b = postprocess::expandAndClamp(
        d, cfg_.box_expand_per_side, frame.image.width, frame.image.height);
    if (b.x2 <= b.x1 || b.y2 <= b.y1) continue;

    sl::CustomBoxObjectData obj;
    obj.unique_object_id = sl::generate_unique_id();
    obj.probability = d.score;
    obj.label = d.cls;
    obj.is_grounded = true;
    obj.bounding_box_2d = {sl::uint2(b.x1, b.y1), sl::uint2(b.x2, b.y1), sl::uint2(b.x2, b.y2),
                           sl::uint2(b.x1, b.y2)};
    boxes_.push_back(std::move(obj));
  }

  sl::ERROR_CODE err = camera_.ingestCustomBoxObjects(boxes_);
  if (err != sl::ERROR_CODE::SUCCESS) {
    last_error_ = std::string("ingestCustomBoxObjects: ") + sl::toString(err).c_str();
    return false;
  }
  err = camera_.retrieveObjects(objects_, runtime_params_);
  if (err != sl::ERROR_CODE::SUCCESS) {
    last_error_ = std::string("retrieveObjects: ") + sl::toString(err).c_str();
    return false;
  }

  for (const sl::ObjectData& o : objects_.object_list) {
    if (o.confidence < cfg_.min_confidence) continue;
    Cone c;
    sl::float3 p = o.position;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue; //removes NaN cases
    c.x = p[0];
    c.y = p[1];
    c.z = p[2];
    c.confidence = o.confidence;
    c.raw_label = o.raw_label;
    c.color = (o.raw_label == cfg_.blue_class_id) ? ConeColor::kBlue : ConeColor::kOther;
    cones.push_back(c);
  }
  return true;
}

}
