#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "std_msgs/msg/float32_multi_array.hpp"

namespace arena_cflow_planner
{

constexpr int kHeadingBins = 8;
constexpr int kStandingBin = 8;
constexpr int kTotalBins = 9;
constexpr double kDefaultCapPerM = 3.25;
constexpr float kWireMagic = 202703.0F;
constexpr float kWireMagicV2 = 202704.0F;
constexpr std::size_t kWireHeaderFloats = 8;
constexpr std::size_t kWireHeaderFloatsV2 = 11;

/// Parameters controlling FLOWEDIT Eq. (3) directional edge-cost routing.
struct FlowParams
{
  double alpha_parallel{2.0};
  double alpha_opposing{5.0};
  double alpha_standing{5.0};
  bool isotropic_mode{false};
  double isotropic_alpha{-1.0};
  double surcharge_cap_per_m{kDefaultCapPerM};
  double costmap_weight{0.016};
  double unknown_cost{0.0};
  int lethal_cost_threshold{253};
  bool allow_unknown{true};
  bool prevent_corner_cutting{false};
  double tolerance{0.5};

  double env_offset_x{0.0};
  double env_offset_y{0.0};

  bool enable_branch_hysteresis{true};
  double branch_separation_m{1.5};
  double corridor_tube_radius_m{2.0};
  double hysteresis_abs_margin{0.75};
  double hysteresis_rel_margin{0.10};
  double hysteresis_max_margin{3.0};
  double hysteresis_uturn_margin{1.0};
  double goal_reset_distance_m{0.5};

  double effectiveAlphaParallel() const noexcept
  {
    if (!isotropic_mode) {
      return alpha_parallel;
    }
    return isotropic_alpha > 0.0 ? isotropic_alpha : alpha_opposing;
  }

  double effectiveAlphaOpposing() const noexcept
  {
    if (!isotropic_mode) {
      return alpha_opposing;
    }
    return isotropic_alpha > 0.0 ? isotropic_alpha : alpha_opposing;
  }

  double effectiveAlphaStanding() const noexcept
  {
    if (!isotropic_mode) {
      return alpha_standing;
    }
    return isotropic_alpha > 0.0 ? isotropic_alpha : alpha_standing;
  }
};

/// Decomposed crowd-flow line integrals (people-metres) along an edge or route.
struct EdgeLambdas
{
  double co{0.0};
  double opp{0.0};
  double stand{0.0};
};

/// Result of a directed 8-connected A* search over a Nav2 costmap.
struct PlanResult
{
  bool success{false};
  std::vector<std::pair<int, int>> cells;  // Ordered (mx, my) cells from start to goal.
  double total_cost{0.0};
  double geometric_length{0.0};
  EdgeLambdas lambdas{};
  std::size_t expansions{0};
  bool kept_previous_branch{false};
};

/// Heading bin centres in radians: -pi + (b + 0.5) * 2*pi / 8, matching f2_cflow.bin_centres().
std::array<double, kHeadingBins> binCenters() noexcept;

/// Convert raw 9-bin ped-seconds m (ny * nx * 9) into expected people per cell & bin, matching f2_cflow.people_bins().
std::vector<double> computePeopleBins(
  const std::vector<double> & raw_bins,
  int ny,
  int nx,
  double t_base,
  double duration);

/// Evaluate Eq. (3) edge cost and people-metre lambdas for a single directed edge u -> v.
double computeEdgeWeight(
  double length_m,
  double theta_rad,
  const double * pb_u,
  const double * pb_v,
  double base_u,
  double base_v,
  const FlowParams & params,
  EdgeLambdas * out_lambdas = nullptr) noexcept;

/// Spatial 9-channel crowd-flow grid aligned in world coordinates (map frame).
struct FlowGrid
{
  double origin_x{0.0};
  double origin_y{0.0};
  double resolution{0.5};
  int ny{0};
  int nx{0};
  bool frame_is_global{false};
  bool has_authored_map_origin{false};
  double authored_map_origin_x{0.0};
  double authored_map_origin_y{0.0};
  std::vector<double> pb;          // Row-major (ny, nx, 9) expected people per cell & bin.
  std::vector<uint8_t> room_mask;  // Optional (ny, nx) active room mask; empty = all cells active.

  bool empty() const noexcept
  {
    return ny <= 0 || nx <= 0 || pb.size() != static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx) * kTotalBins;
  }

  const double * sampleLocal(double lx, double ly) const noexcept;

  /// Return pointer to 9-bin density under world point (wx, wy), or static zeros outside active cells.
  const double * sampleWorld(double wx, double wy, double env_offset_x = 0.0, double env_offset_y = 0.0) const noexcept
  {
    if (frame_is_global) {
      return sampleLocal(wx, wy);
    }
    return sampleLocal(wx - env_offset_x, wy - env_offset_y);
  }

  /// Decode a FlowGrid from a ROS Float32MultiArray wire message.
  static FlowGrid fromFloat32MultiArray(const std_msgs::msg::Float32MultiArray & msg);

  /// Encode this FlowGrid into a ROS Float32MultiArray wire message.
  std_msgs::msg::Float32MultiArray toFloat32MultiArray() const;

  /// Load a FlowGrid from .json/.yaml, .npy, or .npz (with automatic <stem>.json metadata sidecar lookup).
  static FlowGrid loadFromFile(
    const std::string & path,
    const std::string & flow_key = "p_hat",
    double override_t_base = -1.0,
    double override_duration = -1.0);
};

/// Run optimal directed 8-connected A* with Euclidean lower-bound heuristic over a raw Costmap2D buffer.
PlanResult planOnCostmap(
  const unsigned char * costmap,
  unsigned int size_x,
  unsigned int size_y,
  double resolution,
  double origin_x,
  double origin_y,
  int start_mx,
  int start_my,
  int goal_mx,
  int goal_my,
  const FlowGrid * flow_grid,
  const FlowParams & params,
  const std::function<bool()> & cancel_checker = {},
  const std::vector<uint8_t> * allowed_mask = nullptr);

/// Plan with homotopic current-branch continuity hysteresis against `previous_cells` (when replanning toward the same goal).
PlanResult planOnCostmapWithHysteresis(
  const unsigned char * costmap,
  unsigned int size_x,
  unsigned int size_y,
  double resolution,
  double origin_x,
  double origin_y,
  int start_mx,
  int start_my,
  int goal_mx,
  int goal_my,
  const FlowGrid * flow_grid,
  const FlowParams & params,
  const std::vector<std::pair<int, int>> & previous_cells,
  const std::function<bool()> & cancel_checker = {});

}  // namespace arena_cflow_planner
