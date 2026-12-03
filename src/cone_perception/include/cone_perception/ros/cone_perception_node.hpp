#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#include "cone_perception/types.hpp"
#include "cone_perception_msgs/msg/cone_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "rclcpp_lifecycle/lifecycle_publisher.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

namespace cone_perception {

class PerceptionPipeline;
struct PipelineConfig;

class ConePerceptionNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
  using ConeArrayMsg = cone_perception_msgs::msg::ConeArray;
  using LegacyMsg = std_msgs::msg::Float32MultiArray;

  explicit ConePerceptionNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~ConePerceptionNode() override;

  CallbackReturn on_configure(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& state) override;

 private:
  void declareParameters();
  bool loadConfig(PipelineConfig& cfg);

  void startWorker();
  void stopWorker();
  void workerLoop();
  void publishResult(const PerceptionResult& result);
  void logTimings(const StageTimings& t);

  std::unique_ptr<PerceptionPipeline> pipeline_;

  rclcpp_lifecycle::LifecyclePublisher<ConeArrayMsg>::SharedPtr cones_pub_;
  rclcpp_lifecycle::LifecyclePublisher<LegacyMsg>::SharedPtr legacy_pub_;
  rclcpp_lifecycle::LifecyclePublisher<LegacyMsg>::SharedPtr test_pub_;
  rclcpp::TimerBase::SharedPtr test_timer_;
  rclcpp::TimerBase::SharedPtr autostart_timer_;
  rclcpp::TimerBase::SharedPtr watchdog_timer_;

  std::thread worker_;
  std::atomic<bool> running_{false};
  std::atomic<bool> worker_failed_{false};

  std::string frame_id_;
  bool use_zed_timestamp_{true};
  bool publish_legacy_{true};
  bool publish_cones_{true};
  bool publish_test_topic_{false};
  int max_consecutive_failures_{500};

  std::uint64_t legacy_published_{0};
  std::uint64_t cones_published_{0};

  StageTimings timing_sum_;
  int timing_count_{0};
};

}
