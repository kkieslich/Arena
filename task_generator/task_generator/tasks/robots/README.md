# task_generator robots

Task-dispatch side of Arena's robot stack. This is the runtime counterpart
to [`arena_robots`](../../../../arena_robots/README.md): that package ships
per-robot config (URDFs, model_params, mappings) and the launch halves of
navigation adapters; this dir owns the Python that turns scenario-level
intent into goals sent at a specific robot through its bound adapter.

## Guides

- [Navigation adapters](../../../../arena_runtime/arena_runtime/arena_runtime/env/adapters/README.md): `Adapter` ABC, `AdapterCtx`,
  registration, how `RobotManager` binds one, dispatch and teardown flow,
  adding a new adapter. Paired with the launch-side
  [`arena_robots/launch/adapters/README.md`](../../../../arena_robots/arena_robots/launch/adapters/README.md).
- [Fleet manager](#fleet-manager) (below): `TaskModeSpec` schema,
  allocation rules, the `null` sink and `composite` fan-out.

## Package structure

Each `TM_Robots` subclass is a package:

- `__init__.py` (eager): declares `_NS` and (optionally) a `ParamGroup` schema, then registers the mode on `ROBOTS_MODES` (a `TaskModeRegistry` from `tasks/registry.py`) with `namespace=_NS` and `schema=<Group>`. Imported at node startup.
- `impl.py` (lazy): contains the class body. Imported only on first activation.

Parameters live under `task.<mode>.<leaf>`. Mode names are shared across the
three axes; e.g. `task.scenario.file` is read by both `TM_Robots.scenario` and
`TM_Obstacles.scenario`, which intentionally load the same scenario file.

`reset()` computes the next episode and returns a `ResetPlan`: one `RobotReset`
per robot in `robots` (its `start_pose`, `task` and `humans`) and the
`forbidden_zones`. `EpisodeNode` submits the tasks, forbids the zones and places
the robots.

## Mid-episode assignment

`tick(ended, assigned)` runs every sim tick of a running episode after the
robots are judged. `ended` maps a robot name to the `PhaseState` that ended on
this tick, `assigned` holds the robots given a task from outside (RunTask,
SubmitTask) since the last tick, and the base class does nothing. A mode reassigns a robot from there through
`RobotManager.submit_task` (drops the robot's unfinished phases and appends the
new ones), `RobotManager.stop_task` or `move`. `explore` hands a robot whose task
just ended a fresh random goal and teleports a robot that ran into
`task.episode.timeout`, except a robot assigned from outside, which it leaves
alone until the next reset. Its `done` is always `False`. `guided` assigns from
its own goal clicks. `TM_Composite.tick` hands each sub-mode the part of `ended`
and `assigned` that belongs to its robots, runs every sub-mode even when one
raises, then raises the first error. A robot's runner state is reachable as
`ctx.robots[name].runner` (`active_state`, `outcomes`).

## Level selection

`TM_Robots` is level-agnostic: it places robots on the whole compacted map (all loaded
levels), with start and goal sampled anywhere. Which levels exist is set at load time
(`world:=name` loads all, `world:=name[0,3]` loads only 0 and 3), not per reset.

Crossing floors is handled below the task mode, in `RobotManager.submit_task`:
[`route_phases`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/elevator_routing.py) expands the explicit
`via` entries of a `GoToPhase` (elevator or stair half names), then, when the goal is on a
different level than the one the robot ends up on, the fewest-hop route over the elevators
and the stairs the robot climbs (`WorldManager.level_hops`). A tie in hop count goes to the
route with fewer elevator rides. Each ride becomes a door-aligned approach leg
(`ElevatorLegPhase`), an `ElevatorRidePhase` and a door-aligned exit leg. The ride is a
goto phase whose `target` is the boarding cabin, whose dispatch pose sits at the cabin's
back wall and whose `until` atom is `robot in <destination cabin>`, so it is met once the
robot has boarded and the elevator has delivered it, and replay judges it like any other
phase. The starting level comes from the `start` pose a task mode passes along with the
request (a reset submits before the robot is moved there), or from the robot's live pose
when none is given. The mechanism shim teleports the robot across while it waits inside
the cabin.

A stair is routable only through a boarding half (one with `to`: every stair half, the
boarding half of an escalator) and only for a robot whose mobile cap lists its kind in
`climbs` (see the [robots README](../../../../arena_robots/arena_robots/robots/README.md)).
A robot without it never routes through stairs, and a `via` naming a stair it does not
climb, or an exit-only escalator half, is an error. A stopped escalator stays routable, the
robot walks it. Each crossing becomes three phases, all in the abstract frame:

1. a `StairsLegPhase` on the axis outside the boarding mouth, facing the seam, 1 m or the
   robot radius plus 0.1 m out, met within 0.25 m once facing the seam within 0.3 rad
2. a `StairsRidePhase` with its dispatch pose past the trigger line (`STAIRS_SEAM_INSET`
   before the seam) as deep as the robot's disc fits 0.05 m short of the seam wall, at least
   0.05 m past the line, and a tolerance of half that overshoot, so a planner stopping within
   it has crossed. Its `target` is the partner half, so it arrives once the runtime has teleported
   the robot there
3. a `StairsLegPhase` on the axis outside the partner's mouth, facing out, met only with the
   robot centre 0.1 m past the mouth

Steps and treads are solid geometry every sensor sees, the robot climbs them under its own
physics and its planner gets no hint that they are passable. A ramp stays on its level, so a
goal across it is an ordinary goto, though nav2 can stall on the slope
([Ramps](../../../../arena_simulation_setup/AUTHORING.md#ramps)).

## Task modes (`TM_Robots` subclasses)

`TM_Robots` ([`__init__.py`](__init__.py)) is the base: one instance drives
all robots in its scope, exposing `reset`, `tick`, `set_position`, `set_goal`,
and an async `done` flag. Shipped modes:

| Kind | File | Behavior |
| --- | --- | --- |
| `random` | [`random/`](random/) | one random reachable goal and one start per robot per episode, each drawn from the whole map, or from the zone (`task.robots_random.goal_zone`, `task.robots_random.start_zone`) or the disc (`task.robots_random.goal_center_x`/`goal_center_y` within `goal_radius`, `start_center_x`/`start_center_y` within `start_radius`, 1.5 m by default) when one is declared. A goal is reached inside its target disc, the goal tolerance `task.episode.goto_pose.tolerance.radius` (1.0 m by default), never by entering the zone it was sampled from. With `task.robots_random.hold_s` above 0, each robot must stay in that disc for `hold_s` seconds after reaching its goal, before its arm phases. Parameters live under `task.robots_random.*`, since `task.random.*` belongs to the obstacles mode |
| `explore` | [`explore/`](explore/) | extends the `random` base on the whole map, without the `task.robots_random.*` areas and hold; in `tick`, a robot whose task just ended gets a fresh random goal and a timed-out robot is teleported |
| `guided` | [`guided/`](guided/) | external controller drives the goal sequence. 2D Nav Goal clicks append waypoints, which show as numbered drag handles with Delete, Insert after and Clear chain menus |
| `stationary` | [`stationary/`](stationary/) | robot stays parked without goal dispatch, at `pos_x`/`pos_y`/`pos_theta` or a free pose sampled per episode |
| `scenario` | [`scenario/`](scenario/) | reads `start`/`goal` pairs from the world's scenario YAML. A robot past the `robots:` entries, or on an entry without `phases`, stays parked, and an episode with only parked robots runs until `task.episode.timeout` |
| `search` | [`search/`](search/) | `scenario` for a hidden human: each robot gets one goto judged on the human (`task.search.target`, default the scenario's only human) within `task.search.radius` (1.5 m), with `task.search.line_of_sight` also without a wall between them and with `task.search.dwell_s` for that long without a break, judge-only (`dispatch: false`), so neither the human's pose nor any other goal reaches the planner and a search driver owns the robot's navigation. Reads `task.scenario.file`, runs with `task.obstacles:=scenario`, refuses scenario robot phases. Example: [`hospital_1/scenarios/search_caller`](../../../../arena_simulation_setup/worlds/hospital_1/scenarios/search_caller/scenario.yaml) |
| `characterization` | [`characterization/`](characterization/) | open-loop maneuver sweep: publishes exact `cmd_vel` profiles through the rated envelope of the robot instance's effective caps (no nav goals), tags each maneuver with `characterization_phase` markers, odom stall watchdog |
| `fleet` | [`fleet/`](fleet/) | deliveries and pickups released at a fixed rate, handed to free robots, with charging trips below a battery level and top-ups at chargers whose holders are away, see [Fleet task stream](#fleet-task-stream) |
| `null` | [`composite.py`](composite.py) | idle sink for robots unallocated by the fleet manager |
| `composite` | [`composite.py`](composite.py) | fan-out: each sub-TM sees a scoped `TaskContext` covering only its allocated robots |

Modes are registered by `Modes.TM_Robots` enum value in
[`tasks/registry.py`](../registry.py). `null` and `composite` are not in
the enum, they are only reachable via `set_tm_robots_composite`.

## Adding a TM_Robots mode

1. Create `tasks/robots/<name>/` as a package.
2. In `__init__.py`: declare `_NS = _REGISTRY_NAMESPACE("<name>")`, define a `ParamGroup` subclass if the mode has parameters (see [tasks/README.md](../README.md#tm-package-structure)), and register it on `ROBOTS_MODES` with `schema=<Group>`.
3. In `impl.py`: define the class extending `TM_Robots`; override `reset` to return a `ResetPlan`.
4. Add `<NAME> = "<name>"` to `Modes.TM_Robots` in [`modes.py`](../../modes.py).
5. `declare_mode_schemas(layer, node)` picks up your schema automatically at node init.

`reset` runs with the sim paused and fills these fields of the plan, leaving the
obstacle fields to the obstacle mode:

| Field | Meaning |
|---|---|
| `robots` | A `RobotReset` per robot. A robot left out keeps its adapter's own placement. |
| `robots[name].start_pose` | Where the robot starts. |
| `robots[name].task` | The `TaskRequest` it runs. Without one it stays parked. |
| `robots[name].humans` | Names its task may refer to. |
| `forbidden_zones` | Zones later placement keeps out of, in the map frame. |

`reset` submits nothing and moves nothing: `EpisodeNode` submits the tasks, forbids
the zones, resets the obstacle mode and places the robots, in that order. Sampling
through `get_positions_on_map` still reserves what it samples at once. In a
`composite`, each sub-mode's zones apply before the next sub-mode resets, so list
modes with declared positions first. `ResetPlan.merge` is last-one-wins: a later
plan's `RobotReset` replaces that robot's whole entry, its other fields add up.
Assign during the episode with `RobotManager.submit_task` and `move`.

## Request types

`TM_Robots` subclasses build `TaskRequest` values and hand them to
`RobotManager.submit_task`. The types live in
[`arena_simulation_setup.shared.task`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/task.py)
so scenario YAML, runtime generators, the episode record and arena_evaluation
share one definition. [`request.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/request.py) re-exports them with
`kind_of(phase) -> TaskKind`, the action kind an adapter dispatches.

- `TaskPhase`: one step. Every phase takes `on_failure`
  (`continue` | `stop_task` | `abort_episode`), `until` (clauses joined by
  ` or `, each atoms of the `conditions:` grammar joined by ` and ` with an
  optional ` for <seconds>` dwell; the phase completes once any clause has
  held, its atoms together, for its dwell, counted from arrival for a goto,
  or a structured condition node with `for:` holds, numeric comparisons and
  `some`/`each` over a field family, see
  [worlds/README.md](../../../../arena_simulation_setup/worlds/README.md)),
  `conditions` (clauses judged over the phase only)
  and `text` (an authored instruction overriding the rendered one).
- `LoopPhase(phases, until?)`: the phases repeated in order; the `until` is
  judged on every tick and, once it holds, drops the running phase and
  continues with the phase after the loop.
- `GoToPhase(pose | target, tolerance_radius?, tolerance_angle?, hold_time?, signal?, dispatch?)`:
  navigate to a pose, or to a zone, door, elevator, docked object or pedestrian
  by name. A zone target dispatches to a free map cell inside the zone with the
  robot's spawn clearance, at least `ZONE_GOAL_MARGIN_M` (0.3 m) inside its
  edge when the zone has such a cell, so nav2's 0.25 m goal tolerance cannot
  stop the robot outside the zone, a docked object (a world object with a `dock:`
  polygon) to such a cell within half the dock's inner radius of its deepest
  point (a planner's goal tolerance then cannot stop the robot outside the
  dock), facing the object, or its annotated front where the dock covers the
  object's own origin, a door or
  elevator to a point inside its polygon, and a
  `pose` authored next to the name (`{goto: pharmacy, pose: [4.0, 27.5, 0.0]}`)
  is kept as the dispatch pose.
  A pedestrian target dispatches to a standoff pose 0.8 m short of the
  pedestrian on the robot's side, facing them, taken from the judge's sample
  when the phase starts (`standoff_pose` in the task runner).
  Arrival on a named zone or docked object is `robot in <name>`, on a pedestrian
  `robot within tolerance_radius of <ped>`. `hold_time` is the park time
  (stationary within 5 cm and 5 degrees) before the phase counts as met. With
  a `signal` such as `arrived` the robot itself ends the phase by sending that
  signal (read from `Adapter.signal`) and is judged against the tolerance at
  that moment: within it the phase is met, elsewhere the phase fails and the
  episode is aborted as `signaled <signal> <d> m from goal`. `submit_task`
  rejects a signal the robot's adapter cannot send (`Adapter.signals`). With
  neither pose nor target the phase holds the robot where it stands once the
  reset has placed it.
  With `dispatch: false` the phase is judged as usual but never sent to the
  robot's adapter, so no planner sees its pose and another node drives the
  robot (the `search` mode uses it).
- `ReachPhase`, `PlayGesturePhase`: arm phases, completed by their action
  result. A reach pose's `frame` (the base frame by default) is a robot link,
  put under the robot's TF prefix unless it already carries it, an episode
  object (`chest`) or one of its articulated links (`chest/drawer02_44`),
  resolved once at dispatch at the object's current joint values. Every reach
  plans against the episode's objects within the arm's `scene_radius`.
  `motion: linear` moves the tool along a straight line (Pilz LIN) instead of
  a free OMPL path, and a linear reach in an object's frame may touch that
  object with the arm. `speed` in (0, 1] scales velocity and
  acceleration. `relative: true` adds the target to the current tool pose in
  `frame`. `stop` takes the `until` grammar and, unlike `until` (judged after
  the action ends), meets the phase on the tick it holds while the arm still
  moves and cancels the motion, for example a push that ends once
  `{field: chest.openness.prismatic_joint_left_02, le: 0.02}` holds. A reach
  whose arm stalls or reports a non-finite joint state fails as
  `arm blocked` or `arm state not finite`. Any phase that ends while its
  action still runs (a `stop`, a loop `until`, an abort) cancels the action
  before the next phase is dispatched.
- `GraspPhase(action, object?, instance?)`: closes or opens a gripper (`action`
  `close` or `open`, YAML `{grasp: close, object: cup_1}`), completed by the
  `GripperCommand` action result. A close with an `object` is met only once
  the `Sample` shows the robot holding it (`Sample.holding`, the `robot holds
  <object>` atom). A sample without `holding` leaves it unmeasured and the
  close is judged on the action alone. An open, or a close without `object`,
  is met when the action returns. A close that stalls on an object counts as
  returned.
- `TaskRequest(phases, conditions?)`: ordered phase list plus clauses judged
  over the whole request.

Unset tolerances, hold time and signal take the `task.episode.goto_pose.*` launch
parameters at submit. Phase indices are episode-wide: a second `submit_task`
appends its phases and marks the unfinished ones of the previous request
dropped. A `LoopPhase` is expanded at submit: its first iteration takes the
indices where the loop stands, every further iteration is appended at the end
of the list when the previous one ends, and the loop's `until` is judged on
every tick a loop phase is active. Once it holds, the running phase and the
rest of its iteration are marked dropped and the phase after the loop becomes
active. A loop without `until` repeats until the episode ends. Everything is judged by the task runner
([`env/robot_manager/task_runner.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/task_runner.py))
on the node's 30 Hz sim tick from a `Sample` of robot poses, ped positions and
semantic fields, with the same predicate code arena_evaluation replays offline
([`shared/judge.py`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/judge.py)).
The robot's progress is published as a `robot` semantic entity (`phase`, `met`,
`failed`, `dropped`, `violated`), its judged pose on `<robot_ns>/task_pose` (stamped
`<prefix>/map`, the flattened env-local frame the judge and the compacted world
share, the env's map frame less the env offset, published once the episode's reset has landed the robot and a phase is
active), and the resolved phases in `EpisodeRecord.phases` together with
`map_poses`, the realized map-frame goto pose per phase.
[`shared/render.py`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/render.py)
renders any phase list to one instruction sentence per phase, and
[`shared/route.py`](../../../../arena_simulation_setup/src/arena_simulation_setup/shared/route.py)
words a goto as walking directions through the world's doors and openings.

## Fleet task stream

`fleet` ([`fleet/impl.py`](fleet/impl.py)) hands a stream of jobs to a fleet, configured under `task.fleet`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `homes` | | zone or docked object each robot starts and parks at, one per robot in robot order, no spot twice |
| `loading`, `locker` | | zone or docked object where a delivery loads, docked object where it unloads, a pickup the other way round; one robot at a time each |
| `rate`, `pickup_share` | 12, 0.3 | jobs released per hour of sim time, share of pickups |
| `load_s`, `unload_s` | 15, 10 | seconds held where a job loads and unloads |
| `charge_below`, `charge_until` | 30, 100 | battery percent that sends a free robot to a charger, and that frees it again; `charge_below <= charge_until` |
| `top_up` | true | opportunistic charging: a free robot under `charge_until` tops up at a charger whose holder is away on a job (see **Top-ups** below); `false` turns it off |
| `reserve` | 10 | battery percent a job must leave by its energy estimate, else the robot charges first |
| `wh_per_m` | 0.026 | Wh per metre driven, standby while driving included; 0 derives it from the robot's power profile |
| `detour` | 1.2 | route length over straight-line distance, for the energy estimate |
| `jam_window_s`, `jam_progress_m`, `jam_goal_m` | 60, 0.5, 1 | the jam rule (INFRA §8): a robot on a job leg or a charging trip that moves less than `jam_progress_m` within `jam_window_s`, further than `jam_goal_m` from its target, is jammed; `jam_window_s: 0` turns it off |
| `jam_home` | true | the jam rule also watches a robot on its way home (see **Jams** below); `false` leaves trips home unwatched |
| `approach_m` | 5 | metres from the loading point or locker within which a robot takes that dock, or holds in place before it while another robot has it |
| `job_timeout`, `job_timeout_per_m` | 300, 5 | seconds a job leg may drive from its start, its waits before a busy dock apart, and a trip to a charger from its dispatch, before it is abandoned and the robot goes home: `job_timeout` plus `job_timeout_per_m` per metre of its route estimate; `job_timeout: 0` for none |
| `leg_timeout_moving` | true | a job leg past its timeout is abandoned even while the robot moves; `false`: it drives on while it moves and ends once the robot stands at its dock without docking, stands elsewhere (jam rule) or reaches `leg_timeout_cap` (see **Ends**) |
| `leg_timeout_cap` | 2 | with `leg_timeout_moving: false`: a leg ends at this many times its timeout whatever the robot does; 0 for no cap |
| `pick` | `fullest` | which free robot a queued job is offered to first: `fullest` battery, `nearest` to the job's first dock, or `fewest` jobs taken this episode (see **Jobs**) |
| `stuck_s` | 0 | the job guard: a free robot away from its home must have moved `jam_progress_m` within this many seconds to take a job (see **Stuck robots**); 0 turns it off |

- Jobs are drawn from `RNG.stream("robots", "fleet")` alone, so a seed releases the same jobs at the same times in
  every world. Released jobs queue until a robot is free.
- **Docks.** A job has two legs, one goto per dock, each `on_failure: stop_task`. A robot drives towards its leg's
  dock without holding it; within `approach_m` of the dock it takes it if no robot has it and none waits for it, and
  holds it until it has loaded or unloaded there. Otherwise it holds in place where it is and queues for the dock;
  a freed dock goes to the robot waiting longest. So the loading point and the locker are held only for the final
  approach and the hold, not for the whole drive, and a robot waiting in the walkway before a busy dock is part of
  the traffic. A loaded robot drives straight on to its second dock. Queued jobs go to free robots oldest first,
  whether or not their first dock is busy.
- **Jobs.** Each tick, queued jobs go to free robots at or above `charge_below`, in `pick` order, a robot whose charge
  is unknown last in every order. `fullest` (the default) offers a job to the fullest battery first; robots parked on
  chargers stay fullest, so with the default they take most jobs, and of equals the first in robot order. `nearest`
  offers it to the shortest route estimate to the job's first dock (straight line times `detour`), ties by the
  fullest. `fewest` offers it to the robot that has taken the fewest jobs this episode, ties by the nearest, then the
  fullest, which spreads the jobs over the fleet. Before a robot takes a job the mode estimates its energy: the straight-line distance from
  the robot to the first dock, on to the second and on to the charger nearest the second, times `detour`, at
  `wh_per_m` (so the reserve is what is left once the robot could be at a charger), plus the robot's standby power
  (the power profile's `static_power_w`) over `load_s + unload_s`. When that would leave less than `reserve` percent
  of the robot's battery capacity (`task.episode.battery.capacity_wh`, else its power.yaml), the robot joins the
  charger queue instead, unless it is at `charge_until` already. The default 0.026 Wh/m is the jackal's 42.2 W
  standby plus 50 W per m/s and 17 W per rad/s at 1.14 m/s and 0.39 rad/s, the jackals' mean speed and turn rate while
  driving in twin recordings with the crowd (`DRIVE_SPEED_MPS`, `DRIVE_TURN_RADPS`); `wh_per_m: 0` computes the same from each
  robot's power profile. The default `detour` 1.2 is about the 90th percentile of geodesic over straight-line distance
  on the `smu_link_full` map (mean 1.09, 0.25 m grid, 0.3 m clearance).
- **Ends.** A leg that ends failed fails its job; a leg driving longer than its timeout, or a job whose robot is
  assigned a task from outside, is abandoned. Each leg's timer starts when the leg does and stops while the robot
  waits before a busy dock, so queueing never abandons a job (the waits stay in the task time `ended - released`,
  and `job.<i>.wait_s` sums them). A leg's timeout scales with its route: `job_timeout` plus `job_timeout_per_m`
  times the straight line from where the leg starts to its dock, times `detour` (for a charging trip, to the
  charger), so a 313 m leg across the twin gets about 300 + 5 x 1.2 x 313 = 2,180 s and a short one about 360 s.
  The holder's own timeout frees a dock nobody reaches. A leg that cannot be submitted (its dock has no free cell for
  the robot) is sent again each tick until it goes out, or abandoned once its timer runs out; it never counts as done. A job that did not complete is not queued again: it ends
  there, its docks are freed and the robot goes home (or runs the outside task, and goes home once that is done).
  With `leg_timeout_moving: false` a leg past its timeout is not cut off while the robot moves: the time it passed
  is logged (`job.<i>.overdue_<leg>`), and the leg is abandoned (reason `timeout`) only once the robot has moved less
  than `jam_progress_m` over `jam_window_s`, counted from then, within `jam_goal_m` of its dock, where the jam rule
  does not look (docking that does not finish). A robot past its timeout that stands anywhere else is caught by the
  jam rule (teleported home, navigation reset), but its job ends as the timeout would have ended it: `abandoned`,
  reason `timeout`, with `jam.<k>.overdue` logged, so `failed`/`jam` keeps meaning a leg that stalled within its time.
  At `leg_timeout_cap` times its timeout (default 2) a leg ends `abandoned`/`timeout` whatever the robot does, so a
  robot that keeps moving and never arrives cannot hold its dock for good. A tick without a pose, or while the robot
  holds before a busy dock, decides nothing. A leg that cannot be submitted and every leg with `jam_window_s: 0` keep
  the plain timeout; charging trips keep theirs. In a crowd a leg can drive more than twice its
  straight-line route and still arrive, so the plain timeout cut off robots that were making progress.
- **Jams.** Each tick the mode keeps the positions of the robots on a job leg or a charging trip. A robot whose
  positions over the last `jam_window_s` all lie within `jam_progress_m` of the first is jammed: its job fails with
  reason `jam` (its charge is abandoned with reason `jam`), its docks are freed and it is teleported to its home,
  where it parks; a robot jammed on its way to a charger goes back to the bay it had before the trip, and the charger
  to its holder (or, if that holder has taken another charger since, to the robot that has the bay now). Within
  `jam_goal_m` of its dock or charger it is docking or holding, and its window starts again.
  Each jam is logged with the distance to the nearest other robot, so robot-robot jams can be told apart.
  With `jam_home` a robot on its way home is watched the same way (same window, distance and `jam_goal_m` to its
  home): a robot parked but not yet arrived, sent home after a job ended (completed, failed, jammed or abandoned on
  its timeout), after a charge, or as a holder leaving its charger to a queued robot. The window starts when the trip
  home does, not with the leg or trip before it. A jam there ends no job and no charge (`jam.<k>.trip` is `home`, no
  `jam.<k>.job`): the robot is teleported to its home, its navigation is reset, and its park there goes on. Where its
  home has no free cell for it, only its navigation is reset where it stands (`jam.<k>.action` `reset`). A robot is
  jammed at most once per trip home: after its reset it is not watched again until it has moved `jam_progress_m` from
  where it stood after the reset, or the trip ends (so a home that stays blocked gives one row, not one a minute). Without this
  a robot whose navigation died on a leg that timed out stood where it was until its next job. Robots parked at their
  home (arrived), holding before a dock or a charger, running a task from outside, or stopped at 0 % are not watched.
- **Stuck robots** (`stuck_s`). A robot on its way home is free, and the jam rule resets one that stands there only
  after `jam_window_s`, so a robot whose navigation died where a job ended (Stage 1's locker_2 trap: no plan after
  unloading) took the next job, which then jammed in turn. With `stuck_s` above 0 a free robot away from its home takes a job only if it has moved
  `jam_progress_m` within the last `stuck_s` seconds: one just off a job, a charge or a task from outside takes the
  next only once it has moved that far on its way home, or is home. A robot is home when it is parked there (arrived)
  or within `jam_goal_m` of it. One that stands the whole window is stuck (`stuck.<k>`, a warning) and takes no job until
  it has moved on or is home; the jam rule's reset on its way home (`jam_home`) brings it home and resets its
  navigation. A tick without the robot's pose decides nothing. Charging trips and top-ups are not affected.
- **Charging.** Free robots under `charge_below` join the charger queue and wait at their home. Queued robots go to
  a charger lowest battery first (ties by queue time, then name): a robot parked on its charger home charges there,
  any other takes, in this order, a charger whose holder is away (on a job, or freed), one whose holder yields, or one
  a robot is still driving to for a top-up (first the one taken from this robot), and swaps homes with the holder. A
  holder yields when it is parked on the charger, not queued itself, and charged to `charge_until`, or holds the
  charger by a top-up (below). A holder that yields stays on the charger until the queued robot holds in place within
  `approach_m` of it, then leaves for its new home, so the two do not meet head-on along the way. A robot driving to
  top up gives its top-up up at once and heads for its new home. Chargers are the world's objects with
  `charge_power_w`. A robot is free again at `charge_until`.
- **Top-ups** (`top_up`). Once no robot is queued, a free robot (parked or on its way home) whose battery is under
  `charge_until` and whose home is no charger takes as its home a charger whose holder is away on a job (on a leg, or
  holding before a dock), lowest battery first, and the holder gets its old home. A charger that is no robot's home is
  not topped up at. The trip is a charging trip: the trip timeout and the jam rule apply, and only a jam gives the
  charger back and resets the robot to its old home; after a timeout, a failed trip or a task from outside the robot
  keeps the charger as its home and parks there. Docked, the robot is free for jobs again and charges while parked
  there; if it arrives under `charge_below` it queues and charges at once like any robot at its charger home. Until
  it has charged there to `charge_until`, it holds the charger by its top-up: parked on it, it yields to a queued
  robot at once, not only at `charge_until`, and a jam that gives the charger back to it gives it back as such.
  Top-ups are logged in their own table, so `charge` keeps only the charges the charger queue sent.
- **Battery.** The charge is `RobotManager.soc`; the mode makes no charging decision on a robot whose charge is
  unknown. A robot whose battery reaches 0 % is logged and counted (it keeps driving: the power publisher clamps at 0).
- No zone is forbidden at the homes, since a forbidden zone stays in the map for the whole episode. The reset fails
  when a name is no goto target of the world, a home repeats or is a dock, or `charge_below > charge_until`. `done`
  is always `False`.

### Fleet task log

The mode publishes its log as a semantic entity `<env>/fleet` of kind `fleet` on the env's `state/semantics`
snapshot, which the recorder keeps (`semantic_snapshot`, one row per field). Every field is a discrete string,
written once and never changed, so the episode's last snapshot holds the whole log. Times are seconds since `t0`,
with 3 decimals; battery charges are percent with 2.

| Field | Value |
| --- | --- |
| `t0` | sim time in s the episode's job clock starts at (the reset) |
| `job.<i>.kind` | `delivery` or `pickup` |
| `job.<i>.released` | release time from the seed's stream |
| `job.<i>.robot`, `job.<i>.assigned` | robot that took the job, and when |
| `job.<i>.energy_wh` | the energy estimate it was taken on |
| `job.<i>.timeout_0`, `job.<i>.timeout_1` | seconds each leg may drive, waits for its dock apart, before the job is abandoned (0: none) |
| `job.<i>.overdue_0`, `job.<i>.overdue_1` | with `leg_timeout_moving: false`: when the leg passed its timeout while the robot still moved |
| `job.<i>.wait_s` | seconds the robot held in place before busy docks over the job, written when it ends (part of `ended - released`) |
| `job.<i>.loaded` | when the robot finished loading |
| `job.<i>.ended`, `job.<i>.outcome` | when the job ended, as `completed`, `failed` or `abandoned` |
| `job.<i>.reason` | for `failed`, the failed phase's reason; for `abandoned`, `timeout` or `assigned from outside` |
| `charge.<n>.robot`, `charge.<n>.trigger` | robot, and why it joined the charger queue: `charge_below`; `job <i>` for a job its battery would not last; `floor` (at or under `idle_floor`); `start` (`charge_at_start`); `no_power` (its previous charge got no power and ended `no_power`, and it charges again for the same jobs; or it was parked on its charger home under `charge_until` and the dock did not charge it, the battery not rising by `no_power_rise` within `no_power_s`) |
| `charge.<n>.queued` | when it joined the charger queue |
| `charge.<n>.soc_queued` | its charge then (written with `idle_floor`, `one_need_charge` or `charge_at_start`) |
| `charge.<n>.charger`, `charge.<n>.dispatched` | charger it was sent to (or charges at, at home), and when |
| `charge.<n>.yielded_by` | the holder that gave the charger up to it: parked on it (charged to `charge_until`, or holding it by a top-up), or on its way there to top up |
| `charge.<n>.holder_left`, `charge.<n>.held_s` | when a holder parked on the charger had cleared it, and how long the robot held in place before the charger for it |
| `charge.<n>.started`, `charge.<n>.soc_start` | when it arrived at the charger, and its charge then |
| `charge.<n>.ended`, `charge.<n>.outcome`, `charge.<n>.soc_end` | when the charge ended, as `charged` (reached `charge_until`), `abandoned`, `withdrawn` (queued for a job another robot took; never dispatched) or `no_power` (started, but the battery did not rise by `no_power_rise` within `no_power_s`), and the charge then |
| `charge.<n>.reason` | for `abandoned`: the failed trip's reason, `timeout`, `jam`, `empty` or `assigned from outside`; for `withdrawn`: `job <i> taken by <robot>`; for `no_power`: `charge rose <x> points in <s> s` |
| `top_up.<m>.robot`, `top_up.<m>.soc_dispatched` | a top-up: the robot, and its charge when it was sent |
| `top_up.<m>.charger`, `top_up.<m>.dispatched` | the charger it took as its home, and when it was sent there |
| `top_up.<m>.started`, `top_up.<m>.soc_start` | when it docked, and its charge then |
| `top_up.<m>.ended`, `top_up.<m>.outcome`, `top_up.<m>.soc_end` | when the trip ended, as `docked` (at `started`) or `abandoned`, and the charge then |
| `top_up.<m>.reason` | for `abandoned`: the failed trip's reason, `timeout`, `jam`, `assigned from outside`, or `yielded` (it gave the charger up on its way to a queued robot) |
| `top_up.<m>.yielded_to` | for `yielded`: the queued robot that took the charger |
| `empty.<k>.robot`, `empty.<k>.at` | a robot whose battery reached 0 %, and when |
| `empty.<k>.job`, `empty.<k>.charge` or `empty.<k>.top_up` | with `stop_empty`: the job, charge or top-up abandoned when it stopped |
| `empty.<k>.in_dock` | with `stop_empty`: the charger (or chargers, comma-joined) in whose dock the stopped robot stands, written once; no robot is sent to that charger while it stands there |
| `jam.<k>.robot`, `jam.<k>.at`, `jam.<k>.target` | a jammed robot, when, and the dock, charger or home it was headed for |
| `jam.<k>.job`, `jam.<k>.charge` or `jam.<k>.top_up` | the job that failed, the charge or the top-up abandoned, by the jam |
| `jam.<k>.overdue` | with `leg_timeout_moving: false`: the leg (0 or 1) of a job leg past its timeout that stalled; the job ends `abandoned`, reason `timeout` |
| `jam.<k>.trip` | `home` for a robot jammed on its way home (`jam_home`): no job or charge ended |
| `jam.<k>.action` | `retry` for a charging trip that goes on to its charger (`charge_jam: retry`); `reset` for a trip home whose home had no free cell: the navigation was reset where the robot stood, no teleport |
| `jam.<k>.robot_m` | the distance to the nearest other robot then (a robot-robot jam is one within a robot's length) |
| `stuck.<k>.robot`, `stuck.<k>.at` | with `stuck_s`: a free robot that stood `stuck_s` away from its home, and when |
| `stuck.<k>.ended` | when it had moved on, was home or had left the free robots (a job is not among them) |

`<i>` is the job's index in the stream, `<n>`, `<m>` and `<k>` count from 0 per episode. A job without `ended` was still
queued or running when the episode ended; a job without `robot` was never assigned. For the robot service measures (kkieslich/arena-evaluation `evaluation infra`, its metrics README): task time T is the restricted mean of `ended - released` up to a horizon fixed per study, from the Kaplan-Meier estimate over the jobs released after the warm-up, a job not completed (open at the episode end, failed or abandoned) censored at its elapsed time, so the slow jobs an episode cuts off still count; success rate is completed jobs over ended ones; charger queue time is `dispatched - queued`; tasks per hour count completed jobs per hour of `ended`; the premise check's fleet capacity is the robots times 3600 over the busy time per completed job plus the time out of service per completed job, counting each `charged` charge from `dispatched` to `ended` and each top-up's trip from `dispatched` to `started` (to `ended` for one abandoned on its way). The mode also logs each release, assignment, end, refusal, charge and empty battery at info or warning level.

## Fleet manager

[`fleet_manager.py`](fleet_manager.py) resolves episode-level
`task_modes:` entries (from scenario config) to the live
`RobotManager` instances.

### `TaskModeSpec`

```yaml
task_modes:
  - kind: random              # TM_Robots kind (or "null")
    produces: goto_pose       # default; matched against robot.accepts
    assignments: [jackal_0]   # pin specific robots by name; [] = pool
    config: { ... }           # pass-through to the TM loader
```

### Allocation (`FleetManager.match`)

1. **Pinned first.** Every `name` in each spec's `assignments` must exist in
   the robot set and must not appear on multiple specs. The spec's
   `produces` kind must be in that robot's `accepts`; otherwise error.
2. **Pool next.** Each unpinned robot joins the first unpinned spec whose
   `produces` is in the robot's `accepts`. Greedy / first-fit, specs
   earlier in the list get priority.
3. **Null sink.** If a spec with `kind == "null"` exists, every still-
   unallocated robot joins it. Without a null spec, unallocated robots
   receive no TM (they sit idle).

Result: `dict[TaskModeSpec, list[RobotManager]]`, one entry per spec, in
the input order.

### Composite wiring

[`Task.set_tm_robots_composite`](../task.py) takes the `FleetManager`
allocation and:

1. For each `(spec, robots)` pair, resolves the loader:
   `Modes.TM_Robots(spec.kind)` via the standard registry,
   falling back to `get_extra_tm_loader(spec.kind)` for sentinel kinds
   (`null`).
2. Builds a scoped `TaskContext` via `_scoped_ctx` that exposes only the
   allocated robots through `ctx.robots`.
3. Instantiates one sub-TM per spec and wraps them all in
   [`TM_Composite`](composite.py), whose `done` is `all(sub.done)` and
   whose `tick` / `set_position` / `set_goal` fan out.

Entry point: the `task.config` node param, read by
`Task.create` and at every reset. A set config takes precedence over
`task.robots`. The composite is rebound when the config path changes or the
fleet's robot names differ from the last allocation.

## Integration points

- **`RobotManager`** ([`env/robot_manager/robot_manager.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/robot_manager.py)):
  one per spawned robot. Owns the bound adapters, the task runner with this
  episode's phases, the goal-republish loop, and the tf-backed `pose`
  property. Entry points used from here: `submit_task`, `stop_task`, `move`,
  `is_done`, `accepts`.
- **`RobotsManager`** ([`env/robot_manager/robots_manager.py`](../../../../arena_runtime/arena_runtime/arena_runtime/env/robot_manager/robots_manager.py)):
  diff-driven fleet lifecycle. Parses the `robot` ROS param (comma-
  separated list of robot names, `model[count]`, or `.yaml` setup refs),
  reconciles against existing `RobotManager` instances, and creates /
  destroys / updates to match. Reset-time entry is `set_up`.
- **`TaskContext.robots`**: the mapping `TM_Robots` subclasses iterate;
  `TM_Composite` replaces it with a scoped view so each sub-TM only sees
  its fleet slice.
