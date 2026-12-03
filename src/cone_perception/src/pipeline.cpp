#include "cone_perception/pipeline.hpp"

#include <chrono>

namespace cone_perception {

PerceptionPipeline::PerceptionPipeline(const PipelineConfig& cfg)
    : capture_(cfg.capture),
      detector_(cfg.detector),
      projector_(std::make_unique<ZedObjectProjector>(capture_.camera(), cfg.projector)) {
  detections_.reserve(cfg.detector.max_detections);
}

PipelineStatus PerceptionPipeline::process(PerceptionResult& out) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  const auto t0 = Clock::now();
  Frame frame;
  if (!capture_.grab(frame)) {
    last_error_ = capture_.lastError();
    return PipelineStatus::kSkipped;
  }
  const auto t1 = Clock::now();

  detector_.detect(frame.image, detections_);
  const auto t2 = Clock::now();

  if (!projector_->project(frame, detections_, out.cones)) {
    last_error_ = projector_->lastError();
    return PipelineStatus::kSkipped;
  }
  const auto t3 = Clock::now();

  out.timestamp_ns = frame.timestamp_ns;
  out.num_detections = detections_.size();
  out.timings = StageTimings{ms(t0, t1), ms(t1, t2), ms(t2, t3)};
  return PipelineStatus::kOk;
}

}
