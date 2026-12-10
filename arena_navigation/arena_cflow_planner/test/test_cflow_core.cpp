#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

#include "arena_cflow_planner/directional_flow_planner.hpp"
#include "arena_cflow_planner/flow_grid.hpp"
#include "nav2_core/global_planner.hpp"
#include "pluginlib/class_loader.hpp"

namespace
{

using arena_cflow_planner::binCenters;
using arena_cflow_planner::computeEdgeWeight;
using arena_cflow_planner::computePeopleBins;
using arena_cflow_planner::EdgeLambdas;
using arena_cflow_planner::FlowGrid;
using arena_cflow_planner::FlowParams;
using arena_cflow_planner::kDefaultCapPerM;
using arena_cflow_planner::kHeadingBins;
using arena_cflow_planner::kStandingBin;
using arena_cflow_planner::kTotalBins;
using arena_cflow_planner::planOnCostmap;

constexpr double kPi = 3.141592653589793238462643383279502884;

int eastBin()
{
  const auto centres = binCenters();
  int best = 0;
  double best_diff = 1e9;
  for (int b = 0; b < kHeadingBins; ++b) {
    const double d = std::abs(centres[b] - kPi / 8.0);
    if (d < best_diff) {
      best_diff = d;
      best = b;
    }
  }
  return best;
}

std::vector<unsigned char> makeTwoCorridorsWithSouthDip(int & width, int & height)
{
  height = 50;
  width = 80;
  std::vector<unsigned char> cmap(static_cast<std::size_t>(width * height), 254U);
  const auto carve = [&](int r0, int r1, int c0, int c1) {
      for (int r = r0; r < r1; ++r) {
        for (int c = c0; c < c1; ++c) {
          cmap[static_cast<std::size_t>(r * width + c)] = 0U;
        }
      }
    };
  carve(35, 45, 5, 75);   // Straight north corridor.
  carve(10, 20, 5, 75);   // South corridor.
  for (int r = 10; r < 20; ++r) {
    for (int c = 38; c < 42; ++c) {
      cmap[static_cast<std::size_t>(r * width + c)] = 254U;  // Block middle of south corridor.
    }
  }
  carve(0, 10, 30, 50);   // Dip around south block (~2 m longer).
  carve(10, 45, 5, 15);   // West connector.
  carve(10, 45, 65, 75);  // East connector.
  return cmap;
}

std::vector<unsigned char> makeSymmetricLoop(int & width, int & height)
{
  height = 50;
  width = 80;
  std::vector<unsigned char> cmap(static_cast<std::size_t>(width * height), 254U);
  const auto carve = [&](int r0, int r1, int c0, int c1) {
      for (int r = r0; r < r1; ++r) {
        for (int c = c0; c < c1; ++c) {
          cmap[static_cast<std::size_t>(r * width + c)] = 0U;
        }
      }
    };
  carve(5, 15, 5, 75);
  carve(35, 45, 5, 75);
  carve(5, 45, 5, 15);
  carve(5, 45, 65, 75);
  return cmap;
}

}  // namespace

TEST(CFlowMath, EqualAlphasMatchScalarFlowCostAndConservePeople)
{
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> angle_dist(-kPi, kPi);
  std::uniform_real_distribution<double> pb_dist(0.0, 0.08);
  std::uniform_real_distribution<double> base_dist(1.0, 2.0);

  for (int i = 0; i < 250; ++i) {
    const double len = (i % 2 == 0) ? 0.05 : 0.05 * std::sqrt(2.0);
    const double theta = angle_dist(rng);
    std::array<double, kTotalBins> pu{};
    std::array<double, kTotalBins> pv{};
    double sum_u = 0.0;
    double sum_v = 0.0;
    for (int b = 0; b < kTotalBins; ++b) {
      pu[b] = pb_dist(rng);
      pv[b] = pb_dist(rng);
      sum_u += pu[b];
      sum_v += pv[b];
    }
    const double bu = base_dist(rng);
    const double bv = base_dist(rng);

    for (double a : {0.0, 2.0, 5.0, 10.0}) {
      FlowParams p{};
      p.alpha_parallel = a;
      p.alpha_opposing = a;
      p.alpha_standing = a;
      p.surcharge_cap_per_m = -1.0;  // Uncapped for exact identity check.
      EdgeLambdas lam{};
      const double w = computeEdgeWeight(len, theta, pu.data(), pv.data(), bu, bv, p, &lam);
      const double expected = len * 0.5 * (bu + bv) + a * len * 0.5 * (sum_u + sum_v);
      EXPECT_NEAR(w, expected, 1e-12);
      EXPECT_NEAR(lam.co + lam.opp + lam.stand, len * 0.5 * (sum_u + sum_v), 1e-12);
      EXPECT_GE(lam.co, 0.0);
      EXPECT_GE(lam.opp, 0.0);
    }
  }
}

TEST(CFlowMath, CoFlowIsCheaperThanOpposingAndCapApplies)
{
  std::array<double, kTotalBins> p{};
  p[eastBin()] = 0.5;
  FlowParams params{};
  params.alpha_parallel = 1.0;
  params.alpha_opposing = 5.0;
  params.alpha_standing = 5.0;

  EdgeLambdas lam_e{};
  EdgeLambdas lam_w{};
  const double w_east = computeEdgeWeight(1.0, 0.0, p.data(), p.data(), 1.0, 1.0, params, &lam_e);
  const double w_north = computeEdgeWeight(1.0, kPi / 2.0, p.data(), p.data(), 1.0, 1.0, params, nullptr);
  const double w_west = computeEdgeWeight(1.0, kPi, p.data(), p.data(), 1.0, 1.0, params, &lam_w);

  EXPECT_LT(w_east, w_north);
  EXPECT_LT(w_north, w_west);
  EXPECT_NEAR(lam_e.co, lam_w.opp, 1e-12);
  EXPECT_NEAR(lam_e.co, 0.5 * 0.5 * (1.0 + std::cos(kPi / 8.0)), 1e-12);

  std::array<double, kTotalBins> sat{};
  sat.fill(1.0);
  FlowParams heavy{};
  heavy.alpha_parallel = 10.0;
  heavy.alpha_opposing = 10.0;
  heavy.alpha_standing = 10.0;
  const double w_capped = computeEdgeWeight(1.0, 0.3, sat.data(), sat.data(), 1.0, 1.0, heavy, nullptr);
  EXPECT_NEAR(w_capped, 1.0 + kDefaultCapPerM, 1e-12);
}

TEST(CFlowMath, PeopleBinsMatchesReferenceCapAndShares)
{
  const int ny = 6;
  const int nx = 8;
  std::mt19937 rng(42);
  std::gamma_distribution<double> gamma(0.5, 4.0);
  std::vector<double> raw(static_cast<std::size_t>(ny * nx * kTotalBins), 0.0);
  double total = 0.0;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    if (i / kTotalBins == 11U) {
      continue;  // Leave one cell empty.
    }
    raw[i] = gamma(rng);
    total += raw[i];
  }
  const double t_base = 6000.0;
  const double dur = 300.0;
  const auto pb = computePeopleBins(raw, ny, nx, t_base, dur);

  for (int c = 0; c < ny * nx; ++c) {
    double raw_cell = 0.0;
    double pb_cell = 0.0;
    for (int b = 0; b < kTotalBins; ++b) {
      raw_cell += raw[static_cast<std::size_t>(c * kTotalBins + b)];
      pb_cell += pb[static_cast<std::size_t>(c * kTotalBins + b)];
    }
    const double expected_p = std::min(1.0, t_base * (raw_cell / total) / dur);
    EXPECT_NEAR(pb_cell, expected_p, 1e-12);
    EXPECT_LE(pb_cell, 1.0 + 1e-12);
  }
}

TEST(CFlowRouting, ZeroFlowMatchesEightConnectedShortestPath)
{
  const unsigned int W = 20;
  const unsigned int H = 20;
  const double res = 0.1;
  std::vector<unsigned char> cmap(W * H, 0U);
  FlowParams params{};
  params.costmap_weight = 0.016;

  // Pure diagonal (2, 2) -> (12, 12): 10 diagonal steps of 0.1 * sqrt(2).
  const auto diag_plan = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 2, 2, 12, 12, nullptr, params);
  ASSERT_TRUE(diag_plan.success);
  ASSERT_EQ(diag_plan.cells.size(), 11U);
  EXPECT_NEAR(diag_plan.total_cost, 10.0 * res * std::sqrt(2.0), 1e-12);

  // Octile path (2, 2) -> (12, 7): 5 diagonal + 5 straight steps.
  const auto oct_plan = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 2, 2, 12, 7, nullptr, params);
  ASSERT_TRUE(oct_plan.success);
  const double expected_oct = (5.0 * std::sqrt(2.0) + 5.0) * res;
  EXPECT_NEAR(oct_plan.total_cost, expected_oct, 1e-12);
  EXPECT_NEAR(oct_plan.geometric_length, expected_oct, 1e-12);
}

TEST(CFlowRouting, DirectionalAsymmetryAndIsotropicFallback)
{
  int W = 0;
  int H = 0;
  const auto cmap = makeTwoCorridorsWithSouthDip(W, H);
  const double res = 0.1;

  // Populate eastbound crowd flow along the shorter north corridor (rows 35..44, cols 20..59).
  FlowGrid flow;
  flow.origin_x = 0.0;
  flow.origin_y = 0.0;
  flow.resolution = res;
  flow.ny = H;
  flow.nx = W;
  flow.pb.assign(static_cast<std::size_t>(H * W * kTotalBins), 0.0);
  const int eb = eastBin();
  for (int r = 35; r < 45; ++r) {
    for (int c = 20; c < 60; ++c) {
      flow.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + eb)] = 0.3;
    }
  }

  FlowParams params{};
  params.alpha_parallel = 0.5;
  params.alpha_opposing = 5.0;
  params.alpha_standing = 5.0;
  params.costmap_weight = 0.016;

  // Zero-flow takes the shorter straight north corridor (y > 27).
  const auto empty_ab = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 10, 27, 70, 27, nullptr, params);
  ASSERT_TRUE(empty_ab.success);
  int north_empty = 0;
  int south_empty = 0;
  for (const auto & [cx, cy] : empty_ab.cells) {
    if (cy > 27) {++north_empty;}
    if (cy < 27) {++south_empty;}
  }
  EXPECT_GT(north_empty, south_empty);

  // Eastbound (A -> B) walks WITH the eastbound crowd -> keeps shorter north corridor!
  const auto east_ab = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 10, 27, 70, 27, &flow, params);
  ASSERT_TRUE(east_ab.success);
  int north_east = 0;
  int south_east = 0;
  for (const auto & [cx, cy] : east_ab.cells) {
    if (cy > 27) {++north_east;}
    if (cy < 27) {++south_east;}
  }
  EXPECT_GT(north_east, south_east);

  // Westbound (B -> A) would meet eastbound crowd HEAD-ON -> detours through south corridor!
  const auto west_ba = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 70, 27, 10, 27, &flow, params);
  ASSERT_TRUE(west_ba.success);
  int north_west = 0;
  int south_west = 0;
  for (const auto & [cx, cy] : west_ba.cells) {
    if (cy > 27) {++north_west;}
    if (cy < 27) {++south_west;}
  }
  EXPECT_GT(south_west, north_west);

  // Isotropic mode treats both directions identically and detours both ways via south corridor!
  FlowParams iso = params;
  iso.isotropic_mode = true;
  const auto iso_ab = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 10, 27, 70, 27, &flow, iso);
  const auto iso_ba = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 70, 27, 10, 27, &flow, iso);
  ASSERT_TRUE(iso_ab.success);
  ASSERT_TRUE(iso_ba.success);
  EXPECT_NEAR(iso_ab.total_cost, iso_ba.total_cost, 1e-12);
  int south_iso = 0;
  for (const auto & [cx, cy] : iso_ab.cells) {
    if (cy < 27) {++south_iso;}
  }
  EXPECT_GT(south_iso, 0);
}

TEST(CFlowRouting, StandingQueueAvoidanceAndWireRoundTrip)
{
  int W = 0;
  int H = 0;
  const auto cmap = makeSymmetricLoop(W, H);
  const double res = 0.1;

  FlowParams params{};
  params.alpha_parallel = 2.0;
  params.alpha_opposing = 5.0;
  params.alpha_standing = 5.0;

  const auto base_plan = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 10, 25, 70, 25, nullptr, params);
  ASSERT_TRUE(base_plan.success);
  int north_base = 0;
  int south_base = 0;
  for (const auto & [cx, cy] : base_plan.cells) {
    if (cy > 25) {++north_base;}
    if (cy < 25) {++south_base;}
  }
  const bool took_north = north_base > south_base;

  FlowGrid flow;
  flow.origin_x = 0.0;
  flow.origin_y = 0.0;
  flow.resolution = res;
  flow.ny = H;
  flow.nx = W;
  flow.pb.assign(static_cast<std::size_t>(H * W * kTotalBins), 0.0);
  const int r_lo = took_north ? 35 : 5;
  const int r_hi = took_north ? 45 : 15;
  for (int r = r_lo; r < r_hi; ++r) {
    for (int c = 38; c < 42; ++c) {
      flow.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + kStandingBin)] = 0.6;
    }
  }

  // Round-trip through ROS Float32MultiArray wire format.
  const auto wire_msg = flow.toFloat32MultiArray();
  const auto decoded = FlowGrid::fromFloat32MultiArray(wire_msg);
  ASSERT_FALSE(decoded.empty());

  const auto flipped = planOnCostmap(cmap.data(), W, H, res, 0.0, 0.0, 10, 25, 70, 25, &decoded, params);
  ASSERT_TRUE(flipped.success);
  int north_flip = 0;
  int south_flip = 0;
  for (const auto & [cx, cy] : flipped.cells) {
    if (cy > 25) {++north_flip;}
    if (cy < 25) {++south_flip;}
  }
  const bool now_north = north_flip > south_flip;
  EXPECT_NE(took_north, now_north);
}

TEST(CFlowPluginlib, LoadsDirectionalFlowPlannerViaNav2Core)
{
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core", "nav2_core::GlobalPlanner");
  ASSERT_TRUE(loader.isClassAvailable("arena_cflow_planner::DirectionalFlowPlanner"));
  auto instance = loader.createSharedInstance("arena_cflow_planner::DirectionalFlowPlanner");
  ASSERT_NE(instance, nullptr);
}

TEST(CFlowMultiEnv, ExactCoordinateLookupInEnv0AndEnv1)
{
  int W = 0;
  int H = 0;
  const auto cmap = makeSymmetricLoop(W, H);
  const double res = 0.1;
  const double authored_ox = 0.025;
  const double authored_oy = 0.025;

  FlowGrid flow;
  flow.origin_x = authored_ox;
  flow.origin_y = authored_oy;
  flow.resolution = res;
  flow.ny = H;
  flow.nx = W;
  flow.has_authored_map_origin = true;
  flow.authored_map_origin_x = authored_ox;
  flow.authored_map_origin_y = authored_oy;
  flow.pb.assign(static_cast<std::size_t>(H * W * kTotalBins), 0.0);

  // Place strong westbound opposing crowd in the North corridor so an eastbound leg detours South.
  for (int r = 34; r < 46; ++r) {
    for (int c = 15; c < 65; ++c) {
      flow.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + 0)] = 0.75;  // heading = -3pi/4
      flow.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + 7)] = 0.75;  // heading = +3pi/4
    }
  }

  const auto wire = flow.toFloat32MultiArray();
  const auto decoded = FlowGrid::fromFloat32MultiArray(wire);
  ASSERT_TRUE(decoded.has_authored_map_origin);
  EXPECT_NEAR(decoded.authored_map_origin_x, authored_ox, 1e-6);
  EXPECT_NEAR(decoded.authored_map_origin_y, authored_oy, 1e-6);

  // Direct sampleWorld check at cell (c=25, r=40) across local (0,0), env_0 (+5.225,+5.300), and env_1 (+65.0,+5.300).
  const double lx = authored_ox + 25.5 * res;
  const double ly = authored_oy + 40.5 * res;
  const double * pb_local = decoded.sampleWorld(lx, ly, 0.0, 0.0);
  const double * pb_env0 = decoded.sampleWorld(lx + 5.225, ly + 5.300, 5.225, 5.300);
  const double * pb_env1 = decoded.sampleWorld(lx + 65.0, ly + 5.300, 65.0, 5.300);
  for (int b = 0; b < kTotalBins; ++b) {
    EXPECT_NEAR(pb_env0[b], pb_local[b], 1e-12);
    EXPECT_NEAR(pb_env1[b], pb_local[b], 1e-12);
  }
  EXPECT_GT(pb_env0[0], 0.7);
  EXPECT_GT(pb_env1[7], 0.7);

  // Full A* plan parity across local, env_0 (+5.225, +5.300), and env_1 (+65.0, +5.300).
  FlowParams p_local{};
  const auto plan_local = planOnCostmap(
    cmap.data(), W, H, res, authored_ox, authored_oy, 10, 25, 70, 25, &decoded, p_local);
  ASSERT_TRUE(plan_local.success);

  FlowParams p_env0 = p_local;
  p_env0.env_offset_x = 5.225;
  p_env0.env_offset_y = 5.300;
  const auto plan_env0 = planOnCostmap(
    cmap.data(), W, H, res, authored_ox + 5.225, authored_oy + 5.300, 10, 25, 70, 25, &decoded, p_env0);
  ASSERT_TRUE(plan_env0.success);

  FlowParams p_env1 = p_local;
  p_env1.env_offset_x = 65.0;
  p_env1.env_offset_y = 5.300;
  const auto plan_env1 = planOnCostmap(
    cmap.data(), W, H, res, authored_ox + 65.0, authored_oy + 5.300, 10, 25, 70, 25, &decoded, p_env1);
  ASSERT_TRUE(plan_env1.success);

  EXPECT_EQ(plan_env0.cells, plan_local.cells);
  EXPECT_EQ(plan_env1.cells, plan_local.cells);
  EXPECT_NEAR(plan_env0.total_cost, plan_local.total_cost, 1e-12);
  EXPECT_NEAR(plan_env1.total_cost, plan_local.total_cost, 1e-12);
}

TEST(CFlowBranchHysteresis, InitialSwitchMidCorridorStabilityAndOnlineBayesianFlip)
{
  int W = 0;
  int H = 0;
  const auto cmap = makeSymmetricLoop(W, H);
  const double res = 0.1;

  FlowParams params{};
  params.alpha_parallel = 2.0;
  params.alpha_opposing = 5.0;
  params.alpha_standing = 5.0;
  params.enable_branch_hysteresis = true;
  params.branch_separation_m = 1.0;
  params.corridor_tube_radius_m = 0.8;
  params.hysteresis_abs_margin = 0.75;
  params.hysteresis_rel_margin = 0.10;
  params.hysteresis_uturn_margin = 1.0;

  auto makeFlow = [&](double north_standing, double south_standing) {
    FlowGrid g;
    g.origin_x = 0.0;
    g.origin_y = 0.0;
    g.resolution = res;
    g.ny = H;
    g.nx = W;
    g.pb.assign(static_cast<std::size_t>(H * W * kTotalBins), 0.0);
    for (int r = 35; r < 45; ++r) {
      for (int c = 25; c < 55; ++c) {
        g.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + kStandingBin)] = north_standing;
      }
    }
    for (int r = 5; r < 15; ++r) {
      for (int c = 25; c < 55; ++c) {
        g.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + kStandingBin)] = south_standing;
      }
    }
    return g;
  };

  const auto countNorthSouth = [](const arena_cflow_planner::PlanResult & pr) {
    int north = 0;
    int south = 0;
    for (const auto & [cx, cy] : pr.cells) {
      if (cy > 25) {++north;}
      if (cy < 25) {++south;}
    }
    return std::make_pair(north, south);
  };

  // (a) Initial route choice at leg start (empty previous_cells): switches cleanly between p_old and p_hat!
  const auto p_old = makeFlow(0.55, 0.0);  // North congested under p_old -> chooses South
  const auto p_hat = makeFlow(0.0, 0.55);  // South congested under p_hat -> chooses North
  const std::vector<std::pair<int, int>> no_prev;

  const auto init_old = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 10, 25, 70, 25, &p_old, params, no_prev);
  const auto init_hat = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 10, 25, 70, 25, &p_hat, params, no_prev);
  ASSERT_TRUE(init_old.success);
  ASSERT_TRUE(init_hat.success);
  EXPECT_GT(countNorthSouth(init_old).second, countNorthSouth(init_old).first);
  EXPECT_GT(countNorthSouth(init_hat).first, countNorthSouth(init_hat).second);

  // (b) Robot advances into North corridor (x=20, y=40). Minor jitter makes South marginally cheaper
  // than North by ~0.5 m-eq (< hysteresis + U-turn margin), which without hysteresis would U-turn west.
  const auto p_jitter = makeFlow(0.26, 0.0);
  const auto raw_unconstrained = planOnCostmap(
    cmap.data(), W, H, res, 0.0, 0.0, 20, 40, 70, 25, &p_jitter, params);
  ASSERT_TRUE(raw_unconstrained.success);
  // Confirm unconstrained search would indeed flip back through South!
  ASSERT_GT(countNorthSouth(raw_unconstrained).second, 0);

  const auto mid_stable = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 20, 40, 70, 25, &p_jitter, params, init_hat.cells);
  ASSERT_TRUE(mid_stable.success);
  EXPECT_TRUE(mid_stable.kept_previous_branch);
  EXPECT_EQ(countNorthSouth(mid_stable).second, 0);
  ASSERT_GE(mid_stable.cells.size(), 5U);
  EXPECT_GE(mid_stable.cells[4].first, mid_stable.cells.front().first);

  // (c) Real online Bayesian /flow_grid update (k = 0 -> 20) reveals heavy queue/counterflow in North
  // exceeding hysteresis margin -> planner switches routes cleanly to South!
  const auto p_bayesian_k20 = makeFlow(0.95, 0.0);
  const auto mid_rerouted = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 20, 40, 70, 25, &p_bayesian_k20, params, mid_stable.cells);
  ASSERT_TRUE(mid_rerouted.success);
  EXPECT_FALSE(mid_rerouted.kept_previous_branch);
  EXPECT_GT(countNorthSouth(mid_rerouted).second, 0);
}

TEST(CFlowBranchHysteresis, MaxMarginCapsRelativeHysteresisOnLongRoutes)
{
  // Build a wide 500x50 symmetric loop (50 m long at 0.1 m/cell) so continuation cost exceeds 50 m-eq
  // (where uncapped 10% relative margin > 5.0 m-eq would suppress a 4.0 m-eq branch improvement).
  const int W = 500;
  const int H = 50;
  std::vector<unsigned char> cmap(static_cast<std::size_t>(W * H), 0);
  // Central obstacle island separating North (y > 25) and South (y < 25) corridors across x in [30, 470)
  for (int r = 18; r < 32; ++r) {
    for (int c = 30; c < 470; ++c) {
      cmap[static_cast<std::size_t>(r * W + c)] = 254;
    }
  }
  const double res = 0.1;

  FlowParams params{};
  params.alpha_standing = 5.0;
  params.enable_branch_hysteresis = true;
  params.branch_separation_m = 1.0;
  params.corridor_tube_radius_m = 0.8;
  params.hysteresis_abs_margin = 0.75;
  params.hysteresis_rel_margin = 0.10;
  params.hysteresis_max_margin = 3.0;
  params.hysteresis_uturn_margin = 1.0;

  FlowGrid p_south_congested;
  p_south_congested.resolution = res;
  p_south_congested.ny = H;
  p_south_congested.nx = W;
  p_south_congested.pb.assign(static_cast<std::size_t>(H * W * kTotalBins), 0.0);
  for (int r = 0; r < 18; ++r) {
    for (int c = 60; c < 180; ++c) {
      p_south_congested.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + kStandingBin)] = 0.60;
    }
  }

  // Initial route from (15, 25) -> (485, 25) takes North corridor (~50 m-eq total cost).
  const std::vector<std::pair<int, int>> no_prev;
  const auto init_north = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 15, 25, 485, 25, &p_south_congested, params, no_prev);
  ASSERT_TRUE(init_north.success);
  EXPECT_GT(init_north.total_cost, 45.0);

  // Before entering the split (at x=20, y=25, forward fork into South with zero U-turn penalty),
  // North develops ~4.2 m-eq standing queue (> max_margin=3.0, but < uncapped 0.10 * 50 = 5.0!).
  FlowGrid p_north_moderate;
  p_north_moderate.resolution = res;
  p_north_moderate.ny = H;
  p_north_moderate.nx = W;
  p_north_moderate.pb.assign(static_cast<std::size_t>(H * W * kTotalBins), 0.0);
  for (int r = 32; r < 50; ++r) {
    for (int c = 60; c < 145; ++c) {
      p_north_moderate.pb[static_cast<std::size_t>((r * W + c) * kTotalBins + kStandingBin)] = 0.10;
    }
  }

  // With hysteresis_max_margin = 3.0, planner switches cleanly to South!
  const auto capped = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 20, 25, 485, 25, &p_north_moderate, params, init_north.cells);
  ASSERT_TRUE(capped.success);
  EXPECT_FALSE(capped.kept_previous_branch);

  // Without the cap (hysteresis_max_margin = 100.0), relative margin ~5.2 m-eq suppresses the switch.
  FlowParams uncapped_params = params;
  uncapped_params.hysteresis_max_margin = 100.0;
  const auto uncapped = arena_cflow_planner::planOnCostmapWithHysteresis(
    cmap.data(), W, H, res, 0.0, 0.0, 20, 25, 485, 25, &p_north_moderate, uncapped_params, init_north.cells);
  ASSERT_TRUE(uncapped.success);
  EXPECT_TRUE(uncapped.kept_previous_branch);
}


TEST(CFlowCore, ScratchPoolBitExactAcrossRepeatedAndResizedCalls)
{
  int W = 0;
  int H = 0;
  const auto cmap = makeTwoCorridorsWithSouthDip(W, H);
  FlowParams params{};
  const auto first = planOnCostmap(cmap.data(), W, H, 0.1, 0.0, 0.0, 5, 20, 75, 20, nullptr, params);
  ASSERT_TRUE(first.success);

  // Interleave a larger grid to exercise scratch buffer growth + generation reuse.
  std::vector<unsigned char> big(300U * 200U, 0U);
  const auto big_res = planOnCostmap(big.data(), 300, 200, 0.05, 0.0, 0.0, 10, 10, 280, 180, nullptr, params);
  ASSERT_TRUE(big_res.success);

  for (int i = 0; i < 8; ++i) {
    const auto again = planOnCostmap(cmap.data(), W, H, 0.1, 0.0, 0.0, 5, 20, 75, 20, nullptr, params);
    ASSERT_TRUE(again.success);
    EXPECT_DOUBLE_EQ(again.total_cost, first.total_cost);
    EXPECT_EQ(again.expansions, first.expansions);
    EXPECT_EQ(again.cells, first.cells);
  }
}
