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
