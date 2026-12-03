#include "cone_perception/ros/cone_perception_node.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <utility>

#include <cstdio>
#include <string>
#include <vector>

#include "cone_perception/pipeline.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "rclcpp_components/register_node_macro.hpp"

using namespace std::chrono_literals;

namespace cone_perception {

ConePerceptionNode::ConePerceptionNode(const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode("cone_perception",
                                      rclcpp::NodeOptions(options).use_intra_process_comms(false)) {
  declareParameters();

  if (get_parameter("autostart").as_bool()) {
    autostart_timer_ = create_wall_timer(0ms, [this]() {
      autostart_timer_->cancel();
      if (configure().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
        activate();
      } else {
        RCLCPP_ERROR(get_logger(), "autostart: configure failed, staying unconfigured");
      }
    });
  }
}

ConePerceptionNode::~ConePerceptionNode() { stopWorker(); }

void ConePerceptionNode::declareParameters() {
  declare_parameter("autostart", true);

  declare_parameter("engine_path", std::string{});
  declare_parameter("input_name", std::string{"images"});
  declare_parameter("output_name", std::string{"output0"});
  declare_parameter("conf_threshold", 0.25);
  declare_parameter("iou_threshold", 0.7);
  declare_parameter("max_detections", 300);


  declare_parameter("zed_fps", 30);
  declare_parameter("zed_resolution", std::string{"HD720"});
  declare_parameter("zed_depth_mode", std::string{"ULTRA"});
  declare_parameter("zed_sdk_verbose", 1);
  declare_parameter("coordinate_system", std::string{"image"});

  declare_parameter("box_expand_per_side", 0.05);
  declare_parameter("blue_class_id", 0);
  declare_parameter("min_confidence", 65.0);

  declare_parameter("publish_legacy", true);
  declare_parameter("legacy_topic", std::string{"camera_cones"});
  declare_parameter("publish_cones", true);
  declare_parameter("cones_topic", std::string{"cones"});
  declare_parameter("publish_test_topic", false);
  declare_parameter("test_topic", std::string{"camera_cones_test"});
  declare_parameter("frame_id", std::string{"zed_left_camera_optical_frame"});
  declare_parameter("use_zed_timestamp", true);
  declare_parameter("qos_reliability", std::string{"best_effort"});
  declare_parameter("qos_depth", 10);

  declare_parameter("max_consecutive_failures", 500);
}

bool ConePerceptionNode::loadConfig(PipelineConfig& cfg) {
  const auto str = [this](const char* n) { return get_parameter(n).as_string(); };
  const auto i32 = [this](const char* n) { return static_cast<int>(get_parameter(n).as_int()); };
  const auto f32 = [this](const char* n) { return static_cast<float>(get_parameter(n).as_double()); };

  cfg.detector.engine_path = str("engine_path");
  if (cfg.detector.engine_path.empty()) {
    RCLCPP_ERROR(get_logger(), "Parameter 'engine_path' is required");
    return false;
  }
  cfg.detector.input_name = str("input_name");
  cfg.detector.output_name = str("output_name");
  cfg.detector.conf_threshold = f32("conf_threshold");
  cfg.detector.iou_threshold = f32("iou_threshold");
  cfg.detector.max_detections = i32("max_detections");

  cfg.capture.camera_fps = i32("zed_fps");
  cfg.capture.resolution = str("zed_resolution");
  cfg.capture.depth_mode = str("zed_depth_mode");
  cfg.capture.sdk_verbose = i32("zed_sdk_verbose");
  cfg.capture.coordinate_system = str("coordinate_system");

  cfg.projector.box_expand_per_side = get_parameter("box_expand_per_side").as_double();
  cfg.projector.blue_class_id = i32("blue_class_id");
  cfg.projector.min_confidence = f32("min_confidence");

  publish_legacy_ = get_parameter("publish_legacy").as_bool();
  publish_cones_ = get_parameter("publish_cones").as_bool();
  publish_test_topic_ = get_parameter("publish_test_topic").as_bool();
  frame_id_ = str("frame_id");
  use_zed_timestamp_ = get_parameter("use_zed_timestamp").as_bool();
  max_consecutive_failures_ = i32("max_consecutive_failures");

  if (publish_legacy_ && cfg.capture.coordinate_system != "image") {
    RCLCPP_ERROR(get_logger(),
                 "publish_legacy requires coordinate_system:=image (legacy layout is [x, z, color] "
                 "in the ZED image frame)");
    return false;
  }
  const std::string rel = str("qos_reliability");
  if (rel != "reliable" && rel != "best_effort") {
    RCLCPP_ERROR(get_logger(), "qos_reliability must be 'reliable' or 'best_effort'");
    return false;
  }
  return true;
}

ConePerceptionNode::CallbackReturn ConePerceptionNode::on_configure(
    const rclcpp_lifecycle::State&) {
  PipelineConfig cfg;
  if (!loadConfig(cfg)) return CallbackReturn::FAILURE;

  try {
    pipeline_ = std::make_unique<PerceptionPipeline>(cfg);
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_logger(), "Pipeline initialisation failed: %s", e.what());
    pipeline_.reset();
    return CallbackReturn::FAILURE;
  }

  const auto depth = static_cast<std::size_t>(get_parameter("qos_depth").as_int());
  rclcpp::QoS qos{rclcpp::KeepLast(depth)};
  qos.durability_volatile();
  if (get_parameter("qos_reliability").as_string() == "best_effort") {
    qos.best_effort();
  } else {
    qos.reliable();
  }
  if (publish_cones_) {
    cones_pub_ = create_publisher<ConeArrayMsg>(get_parameter("cones_topic").as_string(), qos);
  }
  if (publish_legacy_) {
    legacy_pub_ = create_publisher<LegacyMsg>(get_parameter("legacy_topic").as_string(), qos);
  }
  if (publish_test_topic_) {
    test_pub_ = create_publisher<LegacyMsg>(get_parameter("test_topic").as_string(), qos);
  }

  const auto name = [](const auto& p) { return p ? std::string(p->get_topic_name()) : std::string("-"); };
  RCLCPP_INFO(get_logger(), "Publishers: legacy=%s cones=%s test=%s reliability=%s depth=%zu",
              name(legacy_pub_).c_str(), name(cones_pub_).c_str(), name(test_pub_).c_str(),
              get_parameter("qos_reliability").as_string().c_str(), depth);
  RCLCPP_INFO(get_logger(), "Configured (engine: %s)", cfg.detector.engine_path.c_str());
  return CallbackReturn::SUCCESS;
}

ConePerceptionNode::CallbackReturn ConePerceptionNode::on_activate(
    const rclcpp_lifecycle::State& state) {
  rclcpp_lifecycle::LifecycleNode::on_activate(state);
  if (cones_pub_) cones_pub_->on_activate();
  if (legacy_pub_) legacy_pub_->on_activate();
  if (test_pub_) test_pub_->on_activate();

  if (test_pub_) {
    test_timer_ = create_wall_timer(100ms, [this]() {
      if (!test_pub_ || !test_pub_->is_activated()) return;
      auto msg = std::make_unique<LegacyMsg>();
      msg->data = {1.0f, 2.0f, 0.0f};
      test_pub_->publish(std::move(msg));
    });
  }

  worker_failed_ = false;
  startWorker();

  watchdog_timer_ = create_wall_timer(1s, [this]() {
    if (worker_failed_) {
      RCLCPP_ERROR(get_logger(), "Worker thread died, deactivating");
      deactivate();
    }
  });
  RCLCPP_INFO(get_logger(), "Activated (legacy publisher activated: %d, cones publisher activated: %d)",
              legacy_pub_ ? static_cast<int>(legacy_pub_->is_activated()) : -1,
              cones_pub_ ? static_cast<int>(cones_pub_->is_activated()) : -1);
  return CallbackReturn::SUCCESS;
}

ConePerceptionNode::CallbackReturn ConePerceptionNode::on_deactivate(
    const rclcpp_lifecycle::State& state) {
  watchdog_timer_.reset();
  test_timer_.reset();
  stopWorker();
  rclcpp_lifecycle::LifecycleNode::on_deactivate(state);
  RCLCPP_INFO(get_logger(), "Deactivated");
  return CallbackReturn::SUCCESS;
}

ConePerceptionNode::CallbackReturn ConePerceptionNode::on_cleanup(const rclcpp_lifecycle::State&) {
  test_timer_.reset();
  stopWorker();
  cones_pub_.reset();
  legacy_pub_.reset();
  test_pub_.reset();
  pipeline_.reset();
  return CallbackReturn::SUCCESS;
}

ConePerceptionNode::CallbackReturn ConePerceptionNode::on_shutdown(const rclcpp_lifecycle::State&) {
  watchdog_timer_.reset();
  test_timer_.reset();
  stopWorker();
  cones_pub_.reset();
  legacy_pub_.reset();
  test_pub_.reset();
  pipeline_.reset();
  return CallbackReturn::SUCCESS;
}

void ConePerceptionNode::startWorker() {
  running_ = true;
  worker_ = std::thread([this]() { workerLoop(); });
}

void ConePerceptionNode::stopWorker() {
  running_ = false;
  if (worker_.joinable()) worker_.join();
}

void ConePerceptionNode::workerLoop() {
  PerceptionResult result;
  int consecutive_skips = 0;

  while (running_) {
    try {
      if (pipeline_->process(result) == PipelineStatus::kOk) {
        consecutive_skips = 0;
        publishResult(result);
        logTimings(result.timings);
      } else {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Frame skipped: %s",
                             pipeline_->lastError().c_str());
        if (++consecutive_skips >= max_consecutive_failures_) {
          throw std::runtime_error("too many consecutive failures; last: " +
                                   pipeline_->lastError());
        }
        std::this_thread::sleep_for(10ms);
      }
    } catch (const std::exception& e) {
      RCLCPP_FATAL(get_logger(), "Perception worker stopped: %s", e.what());
      worker_failed_ = true;
      return;
    }
  }
}


void ConePerceptionNode::publishResult(const PerceptionResult& r) {
  rclcpp::Time stamp = (use_zed_timestamp_ && r.timestamp_ns > 0)
                           ? rclcpp::Time(r.timestamp_ns, RCL_ROS_TIME)
                           : now();


    static const char* kNames[] = {"blue", "yellow", "large_orange", "orange"};
    if (r.cones.empty()) {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                           "no cones (YOLO detections before ZED filter: %zu, subscribers: %zu)",
                           r.num_detections, legacy_pub_ ? legacy_pub_->get_subscription_count() : 0);
    } else {
      std::vector<const Cone*> sorted;
      for (const Cone& c : r.cones) sorted.push_back(&c);
      std::sort(sorted.begin(), sorted.end(),
                [](const Cone* a, const Cone* b) { return a->z < b->z; });  // nearest first
      std::string out;
      char buf[160];
      for (const Cone* c : sorted) {
        const char* name = (c->raw_label >= 0 && c->raw_label < 4) ? kNames[c->raw_label] : "?";
        std::snprintf(buf, sizeof(buf), "\n    %-12s x=%+6.2f  z=%5.2f m   conf=%3.0f", name,
                      c->x, c->z, c->confidence);
        out += buf;
      }
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000, "%zu cone(s) (subscribers: %zu):%s",
                        r.cones.size(), legacy_pub_ ? legacy_pub_->get_subscription_count() : 0,
                        out.c_str());
    }


  if (cones_pub_ && !cones_pub_->is_activated()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "cones publisher is NOT activated: dropping messages on %s",
                         cones_pub_->get_topic_name());
  }
  if (cones_pub_ && cones_pub_->is_activated()) {
    auto msg = std::make_unique<ConeArrayMsg>();
    msg->header.stamp = stamp;
    msg->header.frame_id = frame_id_;
    msg->cones.resize(r.cones.size());
    for (std::size_t i = 0; i < r.cones.size(); ++i) {
      auto& m = msg->cones[i];
      const Cone& c = r.cones[i];
      m.position.x = c.x;
      m.position.y = c.y;
      m.position.z = c.z;
      m.confidence = c.confidence;
      m.raw_label = c.raw_label;
      m.color = static_cast<uint8_t>(c.color);
    }
    cones_pub_->publish(std::move(msg));
    ++cones_published_;
  }

  if (legacy_pub_ && !legacy_pub_->is_activated()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "legacy publisher is NOT activated: dropping messages on %s",
                         legacy_pub_->get_topic_name());
  }
  if (legacy_pub_ && legacy_pub_->is_activated()) {
    auto msg = std::make_unique<LegacyMsg>();
    msg->data.reserve(r.cones.size() * 3);
    for (const Cone& c : r.cones) {
      msg->data.push_back(c.x);
      msg->data.push_back(c.z);
      msg->data.push_back(static_cast<float>(static_cast<int>(c.color)));
    }
    legacy_pub_->publish(std::move(msg));
    ++legacy_published_;
  }

  if (legacy_pub_) {
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
                         "legacy_pub: topic=%s activated=%d matched_subscribers=%zu published=%llu",
                         legacy_pub_->get_topic_name(), legacy_pub_->is_activated() ? 1 : 0,
                         legacy_pub_->get_subscription_count(),
                         static_cast<unsigned long long>(legacy_published_));
  }

  RCLCPP_DEBUG(get_logger(), "Published %zu cones (%zu detections, max conf %.2f)",
               r.cones.size(), r.num_detections,
               r.cones.empty() ? 0.f : std::max_element(r.cones.begin(), r.cones.end(),
                                                        [](const Cone& a, const Cone& b) {
                                                          return a.confidence < b.confidence;
                                                        })->confidence);
}

void ConePerceptionNode::logTimings(const StageTimings& t) {
  timing_sum_.grab_ms += t.grab_ms;
  timing_sum_.infer_ms += t.infer_ms;
  timing_sum_.project_ms += t.project_ms;
  if (++timing_count_ >= 100) {
    const double n = timing_count_;
    RCLCPP_INFO(get_logger(), "avg over %d frames: grab+depth %.1f ms | detect %.1f ms | project %.1f ms",
                timing_count_, timing_sum_.grab_ms / n, timing_sum_.infer_ms / n,
                timing_sum_.project_ms / n);
    timing_sum_ = StageTimings{};
    timing_count_ = 0;
  }
}

}

RCLCPP_COMPONENTS_REGISTER_NODE(cone_perception::ConePerceptionNode)
