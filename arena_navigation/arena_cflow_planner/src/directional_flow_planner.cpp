#include "arena_cflow_planner/directional_flow_planner.hpp"

#include <cmath>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <utility>

#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2/time.h"

namespace arena_cflow_planner
{

namespace
{

std::string normalizeTopicPath(const std::string & raw)
{
  if (raw.empty()) {
    return "";
  }
  std::string out;
  out.reserve(raw.size());
  bool prev_slash = false;
  for (char ch : raw) {
    if (ch == '/') {
      if (!prev_slash) {
        out.push_back(ch);
      }
      prev_slash = true;
    } else {
      out.push_back(ch);
      prev_slash = false;
    }
  }
  if (out.size() > 1U && out.back() == '/') {
    out.pop_back();
  }
  return out;
}

std::string inferEnvMapFrameFromTopic(const std::string & topic)
{
  static const std::regex env_re(R"((?:^|/)(env_[0-9A-Za-z_]+)(?:/|$))");
  std::smatch m;
  if (std::regex_search(topic, m, env_re)) {
    return m[1].str() + "/map";
  }
  return "";
}

}  // namespace

void DirectionalFlowPlanner::configure(
  const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
  std::string name,
  std::shared_ptr<tf2_ros::Buffer> tf,
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros)
{
  node_ = parent;
  auto node = parent.lock();
  if (!node) {
    throw std::runtime_error("DirectionalFlowPlanner::configure failed: expired LifecycleNode");
  }
  name_ = std::move(name);
  tf_ = std::move(tf);
  costmap_ros_ = std::move(costmap_ros);
  costmap_ = costmap_ros_->getCostmap();
  global_frame_ = costmap_ros_->getGlobalFrameID();
  logger_ = node->get_logger();

  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".flow_map_path", rclcpp::ParameterValue(std::string("")));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".flow_key", rclcpp::ParameterValue(std::string("p_hat")));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".flow_topic", rclcpp::ParameterValue(std::string("flow_grid")));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".env_map_frame", rclcpp::ParameterValue(std::string("")));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".env_offset_x", rclcpp::ParameterValue(0.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".env_offset_y", rclcpp::ParameterValue(0.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".flow_topic_transient_local", rclcpp::ParameterValue(true));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".t_base", rclcpp::ParameterValue(-1.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".duration", rclcpp::ParameterValue(-1.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".alpha_parallel", rclcpp::ParameterValue(2.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".alpha_opposing", rclcpp::ParameterValue(5.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".alpha_standing", rclcpp::ParameterValue(5.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".isotropic_mode", rclcpp::ParameterValue(false));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".isotropic_alpha", rclcpp::ParameterValue(-1.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".surcharge_cap_per_m", rclcpp::ParameterValue(kDefaultCapPerM));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".costmap_weight", rclcpp::ParameterValue(0.016));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".unknown_cost", rclcpp::ParameterValue(0.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".lethal_cost_threshold", rclcpp::ParameterValue(253));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".allow_unknown", rclcpp::ParameterValue(true));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".prevent_corner_cutting", rclcpp::ParameterValue(false));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".tolerance", rclcpp::ParameterValue(0.5));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".orient_to_path", rclcpp::ParameterValue(true));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".enable_branch_hysteresis", rclcpp::ParameterValue(true));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".branch_separation_m", rclcpp::ParameterValue(1.5));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".corridor_tube_radius_m", rclcpp::ParameterValue(2.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".hysteresis_abs_margin", rclcpp::ParameterValue(0.75));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".hysteresis_rel_margin", rclcpp::ParameterValue(0.10));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".hysteresis_max_margin", rclcpp::ParameterValue(3.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".hysteresis_uturn_margin", rclcpp::ParameterValue(1.0));
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".goal_reset_distance_m", rclcpp::ParameterValue(0.5));

  {
    std::lock_guard<std::mutex> lock(mutex_);
    node->get_parameter(name_ + ".flow_map_path", flow_map_path_);
    node->get_parameter(name_ + ".flow_key", flow_key_);
    std::string raw_topic;
    node->get_parameter(name_ + ".flow_topic", raw_topic);
    flow_topic_ = normalizeTopicPath(raw_topic);
    node->get_parameter(name_ + ".env_map_frame", env_map_frame_);
    node->get_parameter(name_ + ".env_offset_x", params_.env_offset_x);
    node->get_parameter(name_ + ".env_offset_y", params_.env_offset_y);
    node->get_parameter(name_ + ".flow_topic_transient_local", flow_topic_transient_local_);
    node->get_parameter(name_ + ".t_base", override_t_base_);
    node->get_parameter(name_ + ".duration", override_duration_);
    node->get_parameter(name_ + ".alpha_parallel", params_.alpha_parallel);
    node->get_parameter(name_ + ".alpha_opposing", params_.alpha_opposing);
    node->get_parameter(name_ + ".alpha_standing", params_.alpha_standing);
    node->get_parameter(name_ + ".isotropic_mode", params_.isotropic_mode);
    node->get_parameter(name_ + ".isotropic_alpha", params_.isotropic_alpha);
    node->get_parameter(name_ + ".surcharge_cap_per_m", params_.surcharge_cap_per_m);
    node->get_parameter(name_ + ".costmap_weight", params_.costmap_weight);
    node->get_parameter(name_ + ".unknown_cost", params_.unknown_cost);
    node->get_parameter(name_ + ".lethal_cost_threshold", params_.lethal_cost_threshold);
    node->get_parameter(name_ + ".allow_unknown", params_.allow_unknown);
    node->get_parameter(name_ + ".prevent_corner_cutting", params_.prevent_corner_cutting);
    node->get_parameter(name_ + ".tolerance", params_.tolerance);
    node->get_parameter(name_ + ".orient_to_path", orient_to_path_);
    node->get_parameter(name_ + ".enable_branch_hysteresis", params_.enable_branch_hysteresis);
    node->get_parameter(name_ + ".branch_separation_m", params_.branch_separation_m);
    node->get_parameter(name_ + ".corridor_tube_radius_m", params_.corridor_tube_radius_m);
    node->get_parameter(name_ + ".hysteresis_abs_margin", params_.hysteresis_abs_margin);
    node->get_parameter(name_ + ".hysteresis_rel_margin", params_.hysteresis_rel_margin);
    node->get_parameter(name_ + ".hysteresis_max_margin", params_.hysteresis_max_margin);
    node->get_parameter(name_ + ".hysteresis_uturn_margin", params_.hysteresis_uturn_margin);
    node->get_parameter(name_ + ".goal_reset_distance_m", params_.goal_reset_distance_m);

    previous_cells_.clear();
    has_previous_goal_ = false;

    if (!flow_map_path_.empty()) {
      std::string err;
      if (!reloadFlowFileLocked(flow_map_path_, flow_key_, &err)) {
        // Zero flow here would silently turn a flow-map run into a shortest-path run.
        throw std::runtime_error(
          "DirectionalFlowPlanner (" + name_ + "): cannot load flow map '" + flow_map_path_ +
          "' [key=" + flow_key_ + "]: " + err);
      }
    }
  }

  subscribeFlowTopic(node);
  RCLCPP_INFO(
    logger_,
    "Configured DirectionalFlowPlanner '%s' (alpha_par=%.2f, alpha_opp=%.2f, alpha_s=%.2f, isotropic=%s, topic='%s', env_frame='%s')",
    name_.c_str(), params_.alpha_parallel, params_.alpha_opposing, params_.alpha_standing,
    params_.isotropic_mode ? "true" : "false", flow_topic_.c_str(), env_map_frame_.c_str());
}

void DirectionalFlowPlanner::subscribeFlowTopic(const rclcpp_lifecycle::LifecycleNode::SharedPtr & node)
{
  flow_sub_.reset();
  std::string topic;
  bool transient_local = true;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    topic = flow_topic_;
    transient_local = flow_topic_transient_local_;
  }
  if (topic.empty()) {
    return;
  }
  rclcpp::QoS qos(1);
  if (transient_local) {
    qos.transient_local().reliable();
  }
  flow_sub_ = node->create_subscription<std_msgs::msg::Float32MultiArray>(
    topic, qos,
    std::bind(&DirectionalFlowPlanner::flowTopicCallback, this, std::placeholders::_1));
}

void DirectionalFlowPlanner::flowTopicCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
{
  try {
    auto loaded = std::make_shared<FlowGrid>(FlowGrid::fromFloat32MultiArray(*msg));
    std::lock_guard<std::mutex> lock(mutex_);
    flow_grid_ = std::move(loaded);
    previous_cells_.clear();
    RCLCPP_INFO(
      logger_, "DirectionalFlowPlanner '%s': updated live flow grid (%dx%d @ %.3f m)",
      name_.c_str(), flow_grid_->nx, flow_grid_->ny, flow_grid_->resolution);
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(
      logger_, "DirectionalFlowPlanner '%s': rejected invalid flow_topic message: %s",
      name_.c_str(), ex.what());
  }
}

bool DirectionalFlowPlanner::reloadFlowFileLocked(
  const std::string & path,
  const std::string & key,
  std::string * err_out)
{
  if (path.empty()) {
    flow_grid_.reset();
    return true;
  }
  try {
    flow_grid_ = std::make_shared<FlowGrid>(
      FlowGrid::loadFromFile(path, key, override_t_base_, override_duration_));
    RCLCPP_INFO(
      logger_, "DirectionalFlowPlanner '%s': loaded flow map '%s' [key=%s] (%dx%d @ %.3f m)",
      name_.c_str(), path.c_str(), key.c_str(),
      flow_grid_->nx, flow_grid_->ny, flow_grid_->resolution);
    return true;
  } catch (const std::exception & ex) {
    if (err_out != nullptr) {
      *err_out = ex.what();
    }
    return false;
  }
}

std::pair<double, double> DirectionalFlowPlanner::resolveEnvOffset(
  double costmap_origin_x,
  double costmap_origin_y,
  const FlowGrid * flow,
  const std::string & env_map_frame,
  const std::string & flow_topic,
  double manual_off_x,
  double manual_off_y,
  bool * tf_pending_out) const
{
  if (tf_pending_out != nullptr) {
    *tf_pending_out = false;
  }
  if (flow != nullptr && flow->frame_is_global) {
    return {0.0, 0.0};
  }

  // 1. Authoritative runtime anchor TF published by WorldManagerROS after ConfirmWorld: `map` -> `<env_N>/map`.
  std::string candidate_frame = env_map_frame;
  while (!candidate_frame.empty() && candidate_frame.front() == '/') {
    candidate_frame.erase(candidate_frame.begin());
  }
  if (candidate_frame.empty()) {
    candidate_frame = inferEnvMapFrameFromTopic(flow_topic);
  }
  if (!candidate_frame.empty() && candidate_frame != global_frame_ && tf_ != nullptr) {
    try {
      if (tf_->canTransform(global_frame_, candidate_frame, tf2::TimePointZero)) {
        const auto tf_msg = tf_->lookupTransform(global_frame_, candidate_frame, tf2::TimePointZero);
        return {tf_msg.transform.translation.x, tf_msg.transform.translation.y};
      }
    } catch (const tf2::TransformException &) {
      // Fall through to authored-map-origin or manual offset.
    }
    if (tf_pending_out != nullptr) {
      *tf_pending_out = true;
    }
    if (auto node = node_.lock()) {
      RCLCPP_WARN_THROTTLE(
        logger_, *node->get_clock(), 2000,
        "DirectionalFlowPlanner '%s': TF '%s' -> '%s' not ready yet; using fallback offset without caching branch hysteresis",
        name_.c_str(), global_frame_.c_str(), candidate_frame.c_str());
    }
  }

  // 2. Exact runtime vs authored map origin delta (`shifted_map_origin - authored_map_origin`).
  if (flow != nullptr && flow->has_authored_map_origin) {
    return {
      costmap_origin_x - flow->authored_map_origin_x,
      costmap_origin_y - flow->authored_map_origin_y
    };
  }

  // 3. Explicit parameter offset (0, 0 by default).
  return {manual_off_x, manual_off_y};
}

void DirectionalFlowPlanner::activate()
{
  auto node = node_.lock();
  if (node) {
    dyn_params_handler_ = node->add_on_set_parameters_callback(
      std::bind(&DirectionalFlowPlanner::dynamicParametersCallback, this, std::placeholders::_1));
  }
}

void DirectionalFlowPlanner::deactivate()
{
  auto node = node_.lock();
  if (node && dyn_params_handler_) {
    node->remove_on_set_parameters_callback(dyn_params_handler_.get());
  }
  dyn_params_handler_.reset();
}

void DirectionalFlowPlanner::cleanup()
{
  deactivate();
  flow_sub_.reset();
  std::lock_guard<std::mutex> lock(mutex_);
  flow_grid_.reset();
  previous_cells_.clear();
  has_previous_goal_ = false;
}

rcl_interfaces::msg::SetParametersResult DirectionalFlowPlanner::dynamicParametersCallback(
  std::vector<rclcpp::Parameter> parameters)
{
  rcl_interfaces::msg::SetParametersResult res;
  res.successful = true;
  const std::string prefix = name_ + ".";
  bool reload_file = false;
  bool resubscribe_topic = false;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string next_path = flow_map_path_;
    std::string next_key = flow_key_;

    for (const auto & param : parameters) {
      const auto & pname = param.get_name();
      if (pname.rfind(prefix, 0) != 0) {
        continue;
      }
      const std::string key = pname.substr(prefix.size());
      if (key == "alpha_parallel") {
        if (param.as_double() < 0.0) {
          res.successful = false;
          res.reason = "alpha_parallel must be >= 0";
          return res;
        }
        params_.alpha_parallel = param.as_double();
      } else if (key == "alpha_opposing") {
        if (param.as_double() < 0.0) {
          res.successful = false;
          res.reason = "alpha_opposing must be >= 0";
          return res;
        }
        params_.alpha_opposing = param.as_double();
      } else if (key == "alpha_standing") {
        if (param.as_double() < 0.0) {
          res.successful = false;
          res.reason = "alpha_standing must be >= 0";
          return res;
        }
        params_.alpha_standing = param.as_double();
      } else if (key == "isotropic_mode") {
        params_.isotropic_mode = param.as_bool();
      } else if (key == "isotropic_alpha") {
        params_.isotropic_alpha = param.as_double();
      } else if (key == "surcharge_cap_per_m") {
        params_.surcharge_cap_per_m = param.as_double();
      } else if (key == "costmap_weight") {
        if (param.as_double() < 0.0) {
          res.successful = false;
          res.reason = "costmap_weight must be >= 0";
          return res;
        }
        params_.costmap_weight = param.as_double();
      } else if (key == "unknown_cost") {
        params_.unknown_cost = param.as_double();
      } else if (key == "lethal_cost_threshold") {
        params_.lethal_cost_threshold = static_cast<int>(param.as_int());
      } else if (key == "allow_unknown") {
        params_.allow_unknown = param.as_bool();
      } else if (key == "prevent_corner_cutting") {
        params_.prevent_corner_cutting = param.as_bool();
      } else if (key == "tolerance") {
        params_.tolerance = param.as_double();
      } else if (key == "orient_to_path") {
        orient_to_path_ = param.as_bool();
      } else if (key == "env_map_frame") {
        env_map_frame_ = param.as_string();
      } else if (key == "env_offset_x") {
        params_.env_offset_x = param.as_double();
      } else if (key == "env_offset_y") {
        params_.env_offset_y = param.as_double();
      } else if (key == "enable_branch_hysteresis") {
        params_.enable_branch_hysteresis = param.as_bool();
      } else if (key == "branch_separation_m") {
        params_.branch_separation_m = param.as_double();
      } else if (key == "corridor_tube_radius_m") {
        params_.corridor_tube_radius_m = param.as_double();
      } else if (key == "hysteresis_abs_margin") {
        params_.hysteresis_abs_margin = param.as_double();
      } else if (key == "hysteresis_rel_margin") {
        params_.hysteresis_rel_margin = param.as_double();
      } else if (key == "hysteresis_max_margin") {
        params_.hysteresis_max_margin = param.as_double();
      } else if (key == "hysteresis_uturn_margin") {
        params_.hysteresis_uturn_margin = param.as_double();
      } else if (key == "goal_reset_distance_m") {
        params_.goal_reset_distance_m = param.as_double();
      } else if (key == "t_base") {
        override_t_base_ = param.as_double();
        reload_file = !next_path.empty();
      } else if (key == "duration") {
        override_duration_ = param.as_double();
        reload_file = !next_path.empty();
      } else if (key == "flow_map_path") {
        next_path = param.as_string();
        reload_file = true;
      } else if (key == "flow_key") {
        next_key = param.as_string();
        reload_file = !next_path.empty();
      } else if (key == "flow_topic") {
        flow_topic_ = normalizeTopicPath(param.as_string());
        resubscribe_topic = true;
      } else if (key == "flow_topic_transient_local") {
        flow_topic_transient_local_ = param.as_bool();
        resubscribe_topic = true;
      }
    }

    if (reload_file) {
      std::string err;
      if (!reloadFlowFileLocked(next_path, next_key, &err)) {
        res.successful = false;
        res.reason = "Failed to load flow_map_path: " + err;
        return res;
      }
    }
    // kept without a reload too: a key set before its file must be the one the file loads with
    flow_map_path_ = std::move(next_path);
    flow_key_ = std::move(next_key);
  }

  if (resubscribe_topic) {
    if (auto node = node_.lock()) {
      subscribeFlowTopic(node);
    }
  }
  return res;
}

nav_msgs::msg::Path DirectionalFlowPlanner::createPlan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal,
  std::function<bool()> cancel_checker)
{
  nav_msgs::msg::Path global_path;
  auto node = node_.lock();
  if (!node || costmap_ == nullptr) {
    return global_path;
  }

  global_path.header.stamp = node->now();
  global_path.header.frame_id = global_frame_;

  if (!start.header.frame_id.empty() && start.header.frame_id != global_frame_) {
    RCLCPP_ERROR(
      logger_, "DirectionalFlowPlanner requires start pose in '%s' frame, got '%s'",
      global_frame_.c_str(), start.header.frame_id.c_str());
    return global_path;
  }
  if (!goal.header.frame_id.empty() && goal.header.frame_id != global_frame_) {
    RCLCPP_ERROR(
      logger_, "DirectionalFlowPlanner requires goal pose in '%s' frame, got '%s'",
      global_frame_.c_str(), goal.header.frame_id.c_str());
    return global_path;
  }

  unsigned int size_x = 0U;
  unsigned int size_y = 0U;
  double res = 0.0;
  double origin_x = 0.0;
  double origin_y = 0.0;

  FlowParams params_snapshot;
  std::shared_ptr<const FlowGrid> flow_snapshot;
  std::string env_frame_snapshot;
  std::string flow_topic_snapshot;
  std::vector<std::pair<int, int>> prev_cells_snapshot;
  bool orient_path = true;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    params_snapshot = params_;
    flow_snapshot = flow_grid_;
    env_frame_snapshot = env_map_frame_;
    flow_topic_snapshot = flow_topic_;
    orient_path = orient_to_path_;
    if (has_previous_goal_ &&
      std::hypot(goal.pose.position.x - previous_goal_x_, goal.pose.position.y - previous_goal_y_) <=
      params_snapshot.goal_reset_distance_m)
    {
      prev_cells_snapshot = previous_cells_;
    }
  }

  std::vector<unsigned char> local_costmap;
  {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> cmap_lock(*(costmap_->getMutex()));
    size_x = costmap_->getSizeInCellsX();
    size_y = costmap_->getSizeInCellsY();
    res = costmap_->getResolution();
    origin_x = costmap_->getOriginX();
    origin_y = costmap_->getOriginY();
    const std::size_t n = static_cast<std::size_t>(size_x) * static_cast<std::size_t>(size_y);
    local_costmap.resize(n);
    if (n > 0U && costmap_->getCharMap() != nullptr) {
      std::memcpy(local_costmap.data(), costmap_->getCharMap(), n);
    }
  }

  if (size_x == 0U || size_y == 0U || res <= 0.0) {
    return global_path;
  }

  bool tf_pending = false;
  const auto [resolved_off_x, resolved_off_y] = resolveEnvOffset(
    origin_x, origin_y, flow_snapshot.get(),
    env_frame_snapshot, flow_topic_snapshot,
    params_snapshot.env_offset_x, params_snapshot.env_offset_y,
    &tf_pending);
  params_snapshot.env_offset_x = resolved_off_x;
  params_snapshot.env_offset_y = resolved_off_y;

  const int start_mx = static_cast<int>(std::floor((start.pose.position.x - origin_x) / res));
  const int start_my = static_cast<int>(std::floor((start.pose.position.y - origin_y) / res));
  const int goal_mx = static_cast<int>(std::floor((goal.pose.position.x - origin_x) / res));
  const int goal_my = static_cast<int>(std::floor((goal.pose.position.y - origin_y) / res));

  const PlanResult plan = planOnCostmapWithHysteresis(
    local_costmap.data(), size_x, size_y, res, origin_x, origin_y,
    start_mx, start_my, goal_mx, goal_my,
    flow_snapshot.get(), params_snapshot, prev_cells_snapshot, cancel_checker);

  if (!plan.success || plan.cells.empty()) {
    RCLCPP_WARN(
      logger_, "DirectionalFlowPlanner '%s': no valid path from (%.2f, %.2f) to (%.2f, %.2f)",
      name_.c_str(), start.pose.position.x, start.pose.position.y,
      goal.pose.position.x, goal.pose.position.y);
    return global_path;
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    last_lambdas_ = plan.lambdas;
    last_cost_ = plan.total_cost;
    if (!tf_pending) {
      previous_cells_ = plan.cells;
      has_previous_goal_ = true;
      previous_goal_x_ = goal.pose.position.x;
      previous_goal_y_ = goal.pose.position.y;
    }
  }

  global_path.poses.reserve(plan.cells.size());
  for (std::size_t i = 0; i < plan.cells.size(); ++i) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = global_path.header;
    const auto [cx, cy] = plan.cells[i];
    pose.pose.position.x = origin_x + (static_cast<double>(cx) + 0.5) * res;
    pose.pose.position.y = origin_y + (static_cast<double>(cy) + 0.5) * res;
    pose.pose.position.z = 0.0;
    pose.pose.orientation.w = 1.0;
    global_path.poses.push_back(pose);
  }

  const auto [last_cx, last_cy] = plan.cells.back();
  if (last_cx == goal_mx && last_cy == goal_my) {
    global_path.poses.back().pose.position.x = goal.pose.position.x;
    global_path.poses.back().pose.position.y = goal.pose.position.y;
  }
  global_path.poses.back().pose.orientation = goal.pose.orientation;

  if (orient_path && global_path.poses.size() >= 2U) {
    for (std::size_t i = 0; i + 1U < global_path.poses.size(); ++i) {
      const double dx = global_path.poses[i + 1U].pose.position.x - global_path.poses[i].pose.position.x;
      const double dy = global_path.poses[i + 1U].pose.position.y - global_path.poses[i].pose.position.y;
      if (std::hypot(dx, dy) > 1e-9) {
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, std::atan2(dy, dx));
        global_path.poses[i].pose.orientation.x = q.x();
        global_path.poses[i].pose.orientation.y = q.y();
        global_path.poses[i].pose.orientation.z = q.z();
        global_path.poses[i].pose.orientation.w = q.w();
      }
    }
  }

  return global_path;
}

EdgeLambdas DirectionalFlowPlanner::lastPlanLambdas() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return last_lambdas_;
}

double DirectionalFlowPlanner::lastPlanCost() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return last_cost_;
}

}  // namespace arena_cflow_planner

PLUGINLIB_EXPORT_CLASS(arena_cflow_planner::DirectionalFlowPlanner, nav2_core::GlobalPlanner)
