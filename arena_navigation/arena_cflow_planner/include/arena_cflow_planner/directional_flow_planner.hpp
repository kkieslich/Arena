#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "arena_cflow_planner/flow_grid.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "tf2_ros/buffer.h"

namespace arena_cflow_planner
{

/// Nav2 global planner plugin routing over directed 9-channel crowd-flow edge costs (FLOWEDIT Eq. 3).
class DirectionalFlowPlanner : public nav2_core::GlobalPlanner
{
public:
  DirectionalFlowPlanner() = default;
  ~DirectionalFlowPlanner() override = default;

  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
    std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;

  void cleanup() override;
  void activate() override;
  void deactivate() override;

  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    std::function<bool()> cancel_checker) override;

  EdgeLambdas lastPlanLambdas() const;
  double lastPlanCost() const;

private:
  void subscribeFlowTopic(const rclcpp_lifecycle::LifecycleNode::SharedPtr & node);
  void flowTopicCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
  bool reloadFlowFileLocked(const std::string & path, const std::string & key, std::string * err_out);
  std::pair<double, double> resolveEnvOffset(
    double costmap_origin_x,
    double costmap_origin_y,
    const FlowGrid * flow,
    const std::string & env_map_frame,
    const std::string & flow_topic,
    double manual_off_x,
    double manual_off_y,
    bool * tf_pending_out = nullptr) const;
  rcl_interfaces::msg::SetParametersResult dynamicParametersCallback(
    std::vector<rclcpp::Parameter> parameters);

  rclcpp_lifecycle::LifecycleNode::WeakPtr node_;
  std::string name_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  nav2_costmap_2d::Costmap2D * costmap_{nullptr};
  std::string global_frame_;
  rclcpp::Logger logger_{rclcpp::get_logger("DirectionalFlowPlanner")};

  mutable std::mutex mutex_;
  FlowParams params_{};
  std::string flow_map_path_;
  std::string flow_key_{"p_hat"};
  std::string flow_topic_{"flow_grid"};
  std::string env_map_frame_;
  bool flow_topic_transient_local_{true};
  double override_t_base_{-1.0};
  double override_duration_{-1.0};
  bool orient_to_path_{true};

  std::shared_ptr<const FlowGrid> flow_grid_;
  std::vector<std::pair<int, int>> previous_cells_;
  bool has_previous_goal_{false};
  double previous_goal_x_{0.0};
  double previous_goal_y_{0.0};

  EdgeLambdas last_lambdas_{};
  double last_cost_{0.0};

  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr flow_sub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr dyn_params_handler_;
};

}  // namespace arena_cflow_planner
