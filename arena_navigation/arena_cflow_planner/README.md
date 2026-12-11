# `arena_cflow_planner`

Nav2 `nav2_core::GlobalPlanner` plugin (`arena_cflow_planner::DirectionalFlowPlanner`) implementing FLOWEDIT Stage 2 directional crowd-flow edge-cost routing:

$$c_{\text{flow}}(e) = \ell_e + \alpha_\parallel \bar\lambda_{\text{co}}(e) + \alpha_{\text{opp}} \bar\lambda_{\text{opp}}(e) + \alpha_s \bar\lambda_{\text{stand}}(e) + w_{\text{cost}} c_{\text{costmap}}(e)$$

## Features

- **Exact 8-heading-bin directional projection + standing queue channel**: matches the 9-channel Stage 2 reference (`8` movement-direction bins centered at $-\pi + (b + 0.5)\frac{2\pi}{8}$ plus `1` standing channel).
- **Optimal directed 8-connected A\***: admissible Euclidean lower-bound heuristic over `nav2_costmap_2d::Costmap2D` with lethal/inscribed obstacle rejection and configurable costmap inflation traversal penalty (`costmap_weight`, default `0.016`).
- **Isotropic ablation mode**: `isotropic_mode: true` forces $\alpha_\parallel = \alpha_{\text{opp}}$ for symmetric scalar-mask parity ablations.
- **Multi-format file loading & online reload**: loads `.npz`, `.npy`, and `.json`/`.yaml` flow maps (with automatic `<stem>.json` metadata sidecar discovery) and supports live runtime updates via dynamic ROS parameters or latched `std_msgs/Float32MultiArray` messages on `flow_topic`.

## Launch Usage

With Nav2 local planners (`mppi`, `cohan` / `hateb`, `crowdnav`):

```bash
ros2 launch arena_bringup arena_runtime.launch.py \
  robot.mobile.global_planner:=cflow \
  robot.mobile.local_planner:=mppi
```

Each contestant of a benchmark can bring its own flow map. `flow_map` is the file, `flow_key` the map inside it. Without
`flow_map` the planner starts with zero flow (the shortest path) until a grid arrives on `flow_topic`. A `flow_map` that
does not load fails the launch:

```yaml
contestants:
  - {name: mppi_p_old, mobile: {driver: nav2, global_planner: cflow, local_planner: mppi, flow_map: /maps/edit.npz, flow_key: p_old}}
  - {name: mppi_p_hat, mobile: {driver: nav2, global_planner: cflow, local_planner: mppi, flow_map: /maps/edit.npz, flow_key: p_hat}}
  - {name: mppi_no_flow, mobile: {driver: nav2, global_planner: cflow, local_planner: mppi}}
```

With external `drl` local planners (`crowdnav`):

```bash
ros2 launch arena_bringup arena_runtime.launch.py \
  robot.mobile:=drl \
  robot.mobile.planner:=crowdnav \
  robot.mobile.global_planner:=nav2/cflow
```

## Do two flow maps give different routes?

`cflow_route_check` asks the robot's own planner stack (footprint, inflation, flow weights), without a simulation, in a few
seconds per world. It fails an edit whose maps give the same route, or that sends the robot through a gap it does not fit:

```bash
ros2 run arena_cflow_planner cflow_route_check <world dir> --start 10.2 3.25 --goal 31.4 18.1 --keys p_old p_hat
```
