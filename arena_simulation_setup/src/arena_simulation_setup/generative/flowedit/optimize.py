"""INFRA's layout optimizer: the layout of every movable object and every station of a site that costs the worst-off walker
group least while the robots drive at most a margin longer than in one fixed reference layout (Eq. 1 of the paper).

A layout moves any number of movable objects (`movable.classify_site`), each anywhere in its own room its requirements
allow, and places the stations (`stations.Stations`). Per walker group it costs, in seconds a member loses per hour on
the site:

- *stations*: the time near driving and standing robots and the walk to the parcel lockers (`stations`);
- *trips*: the time the group's own trips between the entrances take longer than in the building empty of movable
  objects and stations (`trips`), on the ways HumanSim routes them and with the waits where they take turns;
- *stops*: the detour to the nearest fountain, counter, seat... of a kind, for `Settings.stops_per_h` stops an hour;
- *guidance* (long-cane users): the time they walk where an object or a station stands in their way along a wall or a
  tactile path (`movable.shoreline_exposure`).

Before any cost, a layout is ranked by the share of each group's trips without a way at its planning width (`trips`:
those HumanSim sends down a narrow way, or none), the worst-off group's first: a layout that opens such a way beats any
that does not. None may leave more of a group's trips without one than its stations leave with every object where it
stands. This is a ranking, not a bar: a site where some trips have no such way in any layout (office_1's wheelchair
users) still gets its layouts.

The reference is the station layout with the least drive seconds on the site as it is: one number for every search.

The search is a large-neighbourhood search on the site emptied of its movable objects (`Building`), where what an object
in a pose costs and whether two things get in each other's way are each worked out once. A step takes some objects and
stations out and puts them back: an object at the best pose that fits, the stations by the exact search over the spots
still free (`stations.Stations.best`). It accepts by simulated annealing. Runs restart in parallel, each from the best of a few short ones; the same seeds and
steps give the same layouts, whatever the number of processes. The layouts it offers are rebuilt on the site itself and
held to every rule of `place`, `clearance`, `walkway` and NAV@r there (`Building.certify`), and scored anew; one that
breaks a rule is forbidden and the search goes on without it."""

from __future__ import annotations

import fnmatch
import heapq
import itertools
import math
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import attrs

from . import clearance, furnishing, place
from . import demand as DE
from . import generate as gen
from . import movable as MV
from . import rows as RO
from . import trips as TR
from . import walkway as WK
from .edit import EditType, Site, apply_all
from .processes import spread
from .search import LOADING, PATH_SNAP_M, SEARCHED, Occupancy, Search
from .stations import Key, Stations

if TYPE_CHECKING:
    import numpy as np
    from shapely.geometry.base import BaseGeometry

    from arena_simulation_setup.metrics.navr_filter import NavrBase, NavrVerdict

    from .place import Layout, Spot

#: The robots' paths of the search run on this grid; a certified layout's on the search's own [m]
SCREEN_PATH_M = 0.2
#: A step takes out at most this many objects
MAX_OUT = 6
#: The share of the first layout's cost a step may get worse by at the start of a run, and at its end
HOT, COLD = 0.02, 0.0002
#: A run starts from the best of so many trials, each this share of its steps long
TRIALS, TRIAL_SHARE = 8, 16
#: The share of the spots a random choice of them keeps, from and to
THIN = (0.3, 1.0)
#: Two costs closer than this are the same [s per h per member]: what an object is not moved for
RESOLUTION_S_H = 0.1
#: What breaks a rule there is forbidden together with everything within this of it: how far the rules look [m]
RULE_REACH_M = WK.WINDOW_M
#: Where long-cane users' guidance counts, by group (`all`: a crowd recorded as one group)
CANE_GROUPS = ("long_cane", "all")
TERMS = ("stations", "trips", "stops", "guidance")
#: Shares of trips closer than this many decimals are the same: sums of trip weights, which differ by their rounding
PLANNED_DIGITS = 9


def planned_rank(unplanned: Collection[float]) -> tuple[float, ...]:
    """The shares of the groups' trips without a planning way, the largest first, as layouts are ranked by them."""
    return tuple(round(max(float(u), 0.0), PLANNED_DIGITS) + 0.0 for u in sorted(unplanned, reverse=True))


@attrs.frozen
class Settings:
    """How hard the search looks: the drive `margins` over the reference, the `restarts` per margin and the `steps` of
    each, the `seed`; the most objects the layouts of the curve move (`curve`), the size of the `shortlist` and how far
    two of its layouts differ in at least one station or object (`distinct_m`); the stops an hour a walker makes
    (`stops_per_h`, the one weight without a source: at a stay of 3 minutes, 1 is one walker in 20 stopping once) and the
    processes (`jobs`)."""

    margins: tuple[float, ...] = DE.MARGINS
    restarts: int = 8
    steps: int = 2000
    seed: int = 0
    curve: tuple[int, ...] = (0, 1, 2, 3, 5, 8, 13, 21)
    shortlist: int = 20
    distinct_m: float = 5.0
    stops_per_h: float = 1.0
    rounds: int = 3
    jobs: int = attrs.field(factory=lambda: os.cpu_count() or 1)


# --- the second step's interface ----------------------------------------------------------------------------------------


@attrs.frozen(eq=False)
class LayoutCandidate:
    """A layout for the crowd-response step: the `site` with every moved object and every station in place, the
    stations (`layout`) and the objects that moved."""

    site: Site
    layout: Layout
    relocations: tuple[MV.ObjectRelocation, ...] = ()


@attrs.frozen(eq=False)
class CrowdResponse:
    """How the crowd walks in a layout: the density of each walker group, and where known the seconds per hour each
    group's members lose against the site as is with the same crowd (`delay_s_h`), which replace the trips' term."""

    density: Mapping[str, Occupancy]
    delay_s_h: Mapping[str, float] = attrs.field(factory=dict)


#: What breaks a rule: what is wrong, and which objects and spots (kind, index, pose) break it together
Wrong = tuple[str, frozenset[tuple[str, int, int]]]
#: Predicts the crowd's response to every layout of a shortlist
StepB = Callable[[Sequence[LayoutCandidate]], Sequence[CrowdResponse]]
#: Scores the station layouts of a search space with a crowd; `screened`: whether its spots have still to be checked
StationsOf = Callable[[Search, Mapping[str, Occupancy], bool], Stations]


# --- the building -------------------------------------------------------------------------------------------------------


@attrs.frozen(eq=False)
class Pose:
    """Where a movable object may stand: its pose and footprint, the floor its users stand on (`service`) and where
    they come to (`use`); the seconds per hour per member of each group it costs there by itself (`trips`,
    `guidance`), and the share of each group's trips it leaves without a planning way (`unplanned`)."""

    x: float
    y: float
    z: float
    yaw: float
    footprint: BaseGeometry
    service: BaseGeometry | None = None
    use: place.Point | None = None
    guidance_s_h: float = 0.0
    trips_s_h: tuple[float, ...] = ()
    unplanned: tuple[float, ...] = ()


class Building:
    """The site of `search` as the optimizer sees it: emptied of its movable objects, with the poses each may take, the
    station spots and the group's trips on the empty floor. `stations_of` scores its station layouts for the walkers
    `groups`; `scenario` is the crowd's, for its trips (without sources they run between the site's entrances), `links`
    the site's stairs and escalators, `exclude` the zones it leaves alone. The objects of a name or pattern in `fixed`
    stay, and those of each of `together` move as one. With `relaid`, the site is that one's: its desks stay in their
    new rows, what stood there makes way, and nobody loses a seat they reach on the site as it was."""

    def __init__(
        self,
        search: Search,
        stations_of: StationsOf,
        groups: Mapping[str, Occupancy],
        *,
        scenario: Mapping[str, Any] | None = None,
        links: Sequence[Mapping[str, Any]] = (),
        exclude: Sequence[str] = place.EXCLUDED_ZONES,
        step_m: float = place.STEP_M,
        settings: Settings | None = None,
        fixed: Sequence[str] = (),
        together: Sequence[Sequence[str]] = (),
        relaid: RO.Relaid | None = None,
    ) -> None:

        self.settings = Settings() if settings is None else settings
        self.search, self.site, self.level = search, search.site, search.loading.level
        self.groups = dict(groups)
        self.stations_of = stations_of
        self.exclude = tuple(exclude)
        self._links = tuple(links)
        before = self.site if relaid is None else relaid.before
        known = MV.classify_site(before, level_id=self.level, exclude_zones=self.exclude)
        as_was, moves = known, {m.name: m for m in relaid.moves} if relaid is not None else {}
        known = [c if (m := moves.get(c.name)) is None else attrs.evolve(c, x=m.to_x, y=m.to_y, yaw=m.to_yaw, z=m.z, footprint=m.new_footprint) for c in known]
        #: The objects the optimizer moves, and the ones that stay but walkers stop at
        self.objects = MV.as_groups([c for c in known if c.is_movable and not any(fnmatch.fnmatchcase(c.name, pattern) for pattern in fixed)], together)
        #: Every object the classifier calls movable: whether the search moves it, why not, how much of it stands in its
        #: home zone, and (once the poses are known) how many other poses it may take
        self.census = self._census(known, fixed)
        self._locked = frozenset(o for o, c in enumerate(self.objects) if c.name in moves)
        gone = {name for c in self.objects for name in (c.name, *c.rigid_children)}
        self.fixed_stops = [c for c in known if c.name not in gone and c.has_demand and c.footprint is not None]
        self.empty = apply_all(self.site, [(EditType.REMOVE, f"obj:{name}", {}) for name in sorted(gone)]) if gone else self.site
        self.env = MV._build_movable_level_env(self.empty, self.level, facts=search.facts, band_m=MV.SHORELINE_BAND_M)
        self.space = self._search(self.empty, jobs=self.settings.jobs, path_resolution=max(SCREEN_PATH_M, search.path_resolution))
        self.stations = stations_of(self.space, self.groups, True)
        self.names = self.stations.groups
        #: Whether the trips are a crowd's: where walkers take turns they wait for those coming the other way (`trips`);
        #: between the entrances there is no one to wait for
        self.trips, self._crowd = self._trips(scenario)
        self._cane = next((self.names.index(g) for g in CANE_GROUPS if g in self.names), None)
        self._price_spots()
        self._price_poses(step_m)
        unit = {name: o for o, c in enumerate(self.objects) for name in (c.name, *c.rigid_children)}
        for row in self.census:
            if row["searched"]:
                row["other_poses"] = len(self.poses[unit[row["name"]]]) - 1
        self._price_stops()
        self._loading_failed = set(self._spot_on(self.site, LOADING, search.loading).failed)
        #: The seats at the tables, and who reaches them on the site as it is
        self._seats = furnishing.seat_places(as_was)
        self._home_seats = furnishing.usable_seats(before, self.level, self._seats) if self._seats else {}
        self._home_cut_off = [t.cut_off(w) for t, w in zip(self.trips, self._home, strict=True)]
        self._clash: dict[tuple[int, int, int, int], bool] = {}
        #: The objects that cannot stay where they are
        self.displaced = frozenset(o for o in range(len(self.objects)) if o not in self._locked and any(self._near(self.poses[o][0], self.objects[o].name, self.poses[x][0], self.objects[x].name) for x in self._locked))
        # the spots the objects take as they stand, once for every process
        self._spot_clash: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        every = range(len(self.objects))
        self._spot_clash = {(o, 0): found for o, found in zip(every, spread(lambda o: self.spots_in_the_way(o, 0), every, self.settings.jobs), strict=True)}
        #: What broke a rule together (`certify`): no layout holds all of one
        self.forbidden: list[frozenset[tuple[str, int, int]]] = []

    # --- setting up -----------------------------------------------------------------------------------------------------

    def _census(self, known: Sequence[MV.ClassifiedObject], fixed: Sequence[str]) -> list[dict[str, Any]]:
        """Per object the classifier calls movable: `searched`, else every reason it is `left_out` (the site config
        fixes it, it has no footprint, its home zone is an excluded one, it lies in no zone), and the share of its
        footprint in its home zone (`in_home_zone`), where the search keeps it."""
        shapes = {z.name: z.shape() for z in self.site.world.levels[self.level].zones if len(z.polygon) >= 3}
        searched = {name for c in self.objects for name in (c.name, *c.rigid_children)}
        rows = []
        for c in known:
            if not c.category.is_movable:
                continue
            fp = c.footprint
            reasons = []
            if c.name not in searched:
                if any(fnmatch.fnmatchcase(c.name, pattern) for pattern in fixed):
                    reasons.append("site config fixes it")
                if fp is None or c.local_footprint is None:
                    reasons.append("no footprint")
                elif c.home_zone is None:
                    zone = MV._home_zone(shapes, c.x, c.y, fp)
                    reasons.append(f"its zone {zone} is excluded" if zone is not None else "it lies in no zone")
            share = round(fp.intersection(shapes[c.home_zone]).area / fp.area, 3) if fp is not None and fp.area > 0 and c.home_zone in shapes else None
            rows.append({"name": c.name, "category": str(c.category), "home_zone": c.home_zone, "in_home_zone": share, "searched": c.name in searched, "left_out": reasons})
        return rows

    def _price_spots(self) -> None:
        """What every station spot costs the groups beside its robots: their trips and the long-cane users' guidance."""
        import numpy as np

        # the trips on the site as it is; what a spot or a pose costs them is counted from there
        self._home = [t.walk([t.floor.covered(c.footprint) for c in self.objects if c.footprint is not None]) for t in self.trips]
        if self._crowd:
            # the crowd walks the site as it is
            TR.crowd(self.trips, self._home)
            self._home = [t.walk([t.floor.covered(c.footprint) for c in self.objects if c.footprint is not None]) for t in self.trips]
        self._home_s_h = np.array([t.lost_s_h(w) for t, w in zip(self.trips, self._home, strict=True)])
        self._home_unplanned = np.array([t.unplanned(w) for t, w in zip(self.trips, self._home, strict=True)])
        changes = {name: spread(lambda s: self.trip_change(None, [self.station_floor(s)])[0], list(pool), self.settings.jobs) for name, pool in self.stations.pools.items()}
        self._trip_cost = {name: np.array([lost for lost, _ in found]).reshape(-1, len(self.names)).T for name, found in changes.items()}
        #: Per station spot and group, the share of the group's trips it leaves without a planning way
        self._spot_unplanned = {name: np.array([share for _, share in found]).reshape(-1, len(self.names)).T for name, found in changes.items()}
        self._guide_cost = {name: np.array([[self._guidance(self.station_floor(s)) if i == self._cane else 0.0 for s in pool] for i in range(len(self.names))]).reshape(len(self.names), -1) for name, pool in self.stations.pools.items()}
        self.stations.obstruct(self._trip_cost)
        self.stations.obstruct(self._guide_cost)
        self._spot_at = {name: np.array([(float(c.x), float(c.y)) for c in (s.keep_clear.centroid for s in pool)]).reshape(-1, 2) for name, pool in self.stations.pools.items()}
        self._spot_radius = {name: np.array([s.keep_clear.hausdorff_distance(s.keep_clear.centroid) for s in pool]) for name, pool in self.stations.pools.items()}

    def _price_poses(self, step_m: float) -> None:
        """The objects' poses and what each costs the groups' trips and the long-cane users' guidance."""
        import numpy as np

        #: Per object its poses, the first the one it has on the site; per object, pose and group, what it costs
        self.poses = self._poses(step_m)
        self._cost = [np.array([p.trips_s_h for p in poses]) for poses in self.poses]
        self._rest = self._home_s_h - sum((costs[0] for costs in self._cost), np.zeros(len(self.names)))
        self._unplanned = [np.array([p.unplanned for p in poses]) for poses in self.poses]
        self._rest_unplanned = self._home_unplanned - sum((shares[0] for shares in self._unplanned), np.zeros(len(self.names)))
        if self._cane is not None:
            for costs, poses in zip(self._cost, self.poses, strict=True):
                costs[:, self._cane] += [p.guidance_s_h for p in poses]
        # every object's poses in one list, object by object from `_first` on
        every = [p for poses in self.poses for p in poses]
        self._first = np.cumsum([0, *(len(poses) for poses in self.poses)])[:-1]
        self._all_cost = np.concatenate(self._cost) if every else np.zeros((0, len(self.names)))
        self._all_unplanned = np.concatenate(self._unplanned) if every else np.zeros((0, len(self.names)))
        self._centres = np.array([(p.x, p.y) for p in every]).reshape(-1, 2)
        self._reach = np.array([_reach_of(p) for p in every])
        #: How far from where its object stands on the site each pose lies [m]
        self._away = np.array([math.dist((p.x, p.y), (poses[0].x, poses[0].y)) for poses in self.poses for p in poses])

    def _price_stops(self) -> None:
        """What a stop at each object, in each of its poses, adds to the groups' trips."""
        import numpy as np

        #: The objects walkers stop at, by kind; per group and object, the seconds a stop in each pose adds to each trip,
        #: and per group and kind at the objects of it that stay
        self._kinds: dict[str, list[int]] = {}
        for o, c in enumerate(self.objects):
            if c.has_demand:
                self._kinds.setdefault(c.demand_class, []).append(o)
        self._stop_s = [{o: np.stack([self._stop_seconds(i, p.use) for p in self.poses[o]]) for members in self._kinds.values() for o in members} for i in range(len(self.names))]
        self._stays_s = [{kind: self._staying_s(i, kind) for kind in self._kinds} for i in range(len(self.names))]
        # a kind a group reaches on no trip even on the site as it is judges no layout
        home = [0] * len(self.objects)
        self._reached = [[kind for kind in self._kinds if math.isfinite(self._kind_s(i, kind, home))] for i in range(len(self.names))]

    def _search(self, site: Site, **more: Any) -> Search:  # noqa: ANN401 - `Search`'s arguments
        s = self.search
        return Search(site, **{"loading": s.loading, "pins": s.pins, "exclude": self.exclude, "placements": s.placements, "keep_out": s.keep_out, "mix": s.mix, "facts": s.facts, "elements": s.elements, **more})

    def _trips(self, scenario: Mapping[str, Any] | None) -> tuple[list[TR.Trips], bool]:
        """The trips of each group on the empty floor, and whether they are a crowd's."""
        flows = TR.group_flows(scenario or {}, self.names)
        crowd = all(d.flows for d in flows.values())
        if not crowd:
            flows = dict.fromkeys(self.names, TR.all_pairs(self._entrances()))
        walks = DE.site_walks(self.empty, self.level, self._links)
        return [TR.Trips(TR.Floor.of(self.space.base, walks, g), flows[g]) for g in self.names], crowd

    def _entrances(self) -> list[place.Point]:
        """Where walkers come in: the site's entrances on the level, else its doors."""
        facts = self.search.facts
        named = [e.anchor for e in facts.entrances if e.level in (None, self.level)] if facts is not None else []
        return named or [((d.start.x + d.end.x) / 2.0, (d.start.y + d.end.y) / 2.0) for d in self.site.world.levels[self.level].doors]

    def _poses(self, step_m: float) -> list[list[Pose]]:
        """Every object's poses: the one it has, then those its requirements allow in the empty building."""
        tried = [[(q.x, q.y, q.yaw) for q in MV.relocation_places(c, self.env, step_m=step_m)] if o not in self._locked else [] for o, c in enumerate(self.objects)]
        homes = [self._stands(c) for c in self.objects]
        if self.search.facts is not None and self.objects:
            # the outlets' distances over the floor, once for every process
            self.env.walk.lengths(list(self.search.facts.outlets), [homes[0].footprint.centroid.coords[0]])
        # two objects alike (a room's cabinets) may stand in the same places: each place is looked at once
        alike = [_kind_of(c) for c in self.objects]
        places: dict[tuple[Any, ...], dict[tuple[float, float, float], None]] = {}
        for kind, poses in zip(alike, tried, strict=True):
            places.setdefault(kind, {}).update(dict.fromkeys(poses))
        looks = [(alike.index(kind), list(chunk)) for kind, poses in places.items() for chunk in itertools.batched(poses, 8)]
        found = {(alike[o], (p.x, p.y, p.yaw)): p for (o, _), free in zip(looks, spread(lambda look: self.allowed(*look), looks, self.settings.jobs), strict=True) for p in free}
        free = [[found[kind, pose] for pose in poses if (kind, pose) in found] for kind, poses in zip(alike, tried, strict=True)]
        items = [(o, chunk) for o, poses in enumerate(free) for chunk in itertools.batched(poses, 8)]
        out = [self._with_trips(o, [home]) for o, home in enumerate(homes)]
        for (o, _), priced in zip(items, spread(lambda item: self._with_trips(*item), items, self.settings.jobs), strict=True):
            out[o] += priced
        return out

    def _stands(self, c: MV.ClassifiedObject) -> Pose:
        assert c.footprint is not None
        use, service = None, None
        if c.needs_floor:
            use, _, service, _, _ = MV._demand_service_geometry(c, c.footprint, c.x, c.y, c.yaw)
        return Pose(c.x, c.y, c.z, c.yaw, c.footprint, service, use if c.has_demand else None, self._guidance(c.footprint))

    def allowed(self, o: int, poses: Sequence[tuple[float, float, float]]) -> list[Pose]:
        """Those of `poses` object `o` may take in the empty building, leaving the loading point free."""
        c = self.objects[o]
        found = MV.candidate_relocations(self.empty, c, facts=self.search.facts, keep_out=self.search.keep_out, poses=poses, level_env=self.env)
        free = [Pose(sp.x, sp.y, sp.z, sp.yaw, sp.footprint, sp.body_zone, sp.use_point, self._guidance(sp.footprint)) for sp in found if sp.valid]
        return [p for p in free if not self._spot_near(p, c.name, self.search.loading)]

    def _guidance(self, floor: BaseGeometry) -> float:
        """The seconds per hour a long-cane user walks where `floor` stands in the way along a wall or tactile path."""
        occupancy = next((self.groups[g] for g in CANE_GROUPS if g in self.groups), None)
        if occupancy is None:
            return 0.0
        return MV.shoreline_exposure(self.empty, self.level, floor, long_cane=occupancy, facts=self.search.facts).cane_exposure_s_h  # type: ignore[arg-type]

    @staticmethod
    def station_floor(spot: Spot) -> BaseGeometry:
        """The floor `spot` takes from walkers for good: its footprints and the slots of the robots that park there."""
        import shapely

        return shapely.union_all([p.geometry for p in clearance.spot_pieces([spot]) if not p.intermittent])

    def walked(self, floors: Sequence[BaseGeometry]) -> list[TR.Walked]:
        """Per group, its trips past `floors`."""
        return [t.walk([t.floor.covered(f) for f in floors if not f.is_empty]) for t in self.trips]

    def trip_change(self, o: int | None, floors: Sequence[BaseGeometry]) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
        """Per floor of `floors`, what each group's trips lose to it on the site as it is, object `o` taken out: the
        seconds per hour per member, and the share of the trips it leaves without a planning way."""
        before = self._home
        if o is not None and (mine := self.objects[o].footprint) is not None:
            before = [t.moved(w, [t.floor.covered(mine)], ()) for t, w in zip(self.trips, before, strict=True)]
        lost = [t.lost_s_h(w) for t, w in zip(self.trips, before, strict=True)]
        shares = [t.unplanned(w) for t, w in zip(self.trips, before, strict=True)]
        out = []
        for f in floors:
            after = [t.moved(w, (), [t.floor.covered(f)]) for t, w in zip(self.trips, before, strict=True)]
            out.append((tuple(t.lost_s_h(a) - was for t, a, was in zip(self.trips, after, lost, strict=True)), tuple(t.unplanned(a) - was for t, a, was in zip(self.trips, after, shares, strict=True))))
        return out

    def _with_trips(self, o: int, poses: Sequence[Pose]) -> list[Pose]:
        """Poses of object `o` with what they cost the trips."""
        return [attrs.evolve(p, trips_s_h=lost, unplanned=share) for p, (lost, share) in zip(poses, self.trip_change(o, [p.footprint for p in poses]), strict=True)]

    def placed_s_h(self, at: Sequence[int]) -> np.ndarray:
        """Per group, what the objects cost its trips, its stops and its guidance, as the search reckons it."""
        return self._rest + self._all_cost[self.rows(at)].sum(axis=0) + self.stops_s_h(at)

    def placed_unplanned(self, at: Sequence[int], key: Key) -> np.ndarray:
        """Per group, the share of its trips without a planning way, as the search reckons it."""
        return self._rest_unplanned + self._all_unplanned[self.rows(at)].sum(axis=0) + self.spots_unplanned(key)

    def spots_unplanned(self, key: Key) -> np.ndarray:
        """Per group, the share of its trips the stations of `key` leave without a planning way."""
        import numpy as np

        return sum((self._spot_unplanned[name][:, k] for name, k in self.stations.members(key)), np.zeros(len(self.names)))

    def rows(self, at: Sequence[int]) -> np.ndarray:
        """Where the poses of `at` stand among every object's (`_first`)."""
        import numpy as np

        return self._first + np.asarray(at, dtype=np.int64)

    # --- stops ----------------------------------------------------------------------------------------------------------

    def _stop_seconds(self, i: int, use: place.Point | None) -> np.ndarray:
        """Per trip of group `i`, the seconds a stop at `use` adds (inf where the group cannot come to it)."""
        import numpy as np

        trips = self.trips[i]
        cell = None if use is None else trips.floor.cell(use, PATH_SNAP_M)
        return np.full(len(trips.weight), np.inf) if cell is None else trips.detour_s(cell)

    def _staying_s(self, i: int, kind: str) -> np.ndarray:
        """Per trip of group `i`, the seconds a stop at the nearest object of `kind` that stays adds."""
        import numpy as np

        here = [self._stop_seconds(i, MV._demand_service_geometry(c, c.footprint, c.x, c.y, c.yaw)[0]) for c in self.fixed_stops if c.demand_class == kind and c.footprint is not None]
        return np.minimum.reduce([np.full(len(self.trips[i].weight), np.inf), *here])

    def _nearest_s(self, i: int, kind: str, at: Sequence[int], but: int | None = None) -> np.ndarray:
        """Per trip of group `i`, the seconds a stop at the nearest object of `kind` adds (but not object `but`)."""
        import numpy as np

        return np.minimum.reduce([self._stays_s[i][kind], *(self._stop_s[i][o][at[o]] for o in self._kinds[kind] if o != but)])

    def _kind_s(self, i: int, kind: str, at: Sequence[int]) -> float:
        """The mean seconds a stop at the nearest object of `kind` adds to a trip of group `i`."""
        return float(self.trips[i].weight @ self._nearest_s(i, kind, at))

    def stops_s_h(self, at: Sequence[int]) -> np.ndarray:
        """Per group, the seconds per hour its stops cost: `stops_per_h` of them, shared alike by the kinds."""
        import numpy as np

        return np.array([self.settings.stops_per_h * sum(self._kind_s(i, kind, at) for kind in kinds) / max(1, len(kinds)) for i, kinds in enumerate(self._reached)])

    def least_stops_s_h(self) -> np.ndarray:
        """`stops_s_h` were every object in its every pose at once: no layout's stops cost less."""
        import numpy as np

        out = np.zeros(len(self.names))
        for i, kinds in enumerate(self._reached):
            for kind in kinds:
                out[i] += self.trips[i].weight @ np.minimum.reduce([self._stays_s[i][kind], *(self._stop_s[i][o].min(axis=0) for o in self._kinds[kind])])
            out[i] *= self.settings.stops_per_h / max(1, len(kinds))
        return out

    def stops_by_pose(self, at: Sequence[int], o: int) -> np.ndarray:
        """`stops_s_h` with object `o` in each of its poses (rows), the others as in `at`."""
        import numpy as np

        out = np.zeros((len(self.poses[o]), len(self.names)))
        mine = self.objects[o].demand_class
        for i, kinds in enumerate(self._reached):
            for kind in kinds:
                if kind == mine:
                    out[:, i] += np.minimum(self._nearest_s(i, kind, at, but=o)[None, :], self._stop_s[i][o]) @ self.trips[i].weight
                else:
                    out[:, i] += self._kind_s(i, kind, at)
            out[:, i] *= self.settings.stops_per_h / max(1, len(kinds))
        return out

    # --- what gets in the way of what -----------------------------------------------------------------------------------

    def clash(self, o: int, p: int, o2: int, p2: int) -> bool:
        """Whether two objects get in each other's way; not where both stand as on the site."""
        if p == 0 and p2 == 0:
            return False
        if o > o2:
            o, p, o2, p2 = o2, p2, o, p
        key = (o, p, o2, p2)
        if key not in self._clash:
            self._clash[key] = self._near(self.poses[o][p], self.objects[o].name, self.poses[o2][p2], self.objects[o2].name)
        return self._clash[key]

    def _near(self, a: Pose, name_a: str, b: Pose, name_b: str) -> bool:
        if place._overlaps(a.footprint.buffer(gen.MARGIN_M), b.footprint):
            return True
        if any(s is not None and place._overlaps(s, f) for s, f in ((a.service, b.footprint), (b.service, a.footprint))):
            return True
        if a.footprint.distance(b.footprint) >= clearance.MEASURE_M:
            return False
        return self._gap([clearance.Piece(name_a, a.footprint), clearance.Piece(name_b, b.footprint)], name_a, name_b)

    def _gap(self, pieces: Sequence[clearance.Piece], mine: str, other: str) -> bool:
        """Whether `mine` leaves a gap beside a piece of `other` narrower than the clearance rule asks."""
        facts = self.search.facts
        found = clearance.gaps(pieces, self.env.base_obs, facts.base_flow if facts is not None else None, only={mine})
        return any(other in {n.split(":")[0] for part in g.what.split(" - ") for n in part.split("+")} for g in found)

    def spots_in_the_way(self, o: int, p: int) -> dict[str, np.ndarray]:
        """Per element, the spots that object `o` in pose `p` gets in the way of."""
        import numpy as np

        if (o, p) not in self._spot_clash:
            pose = self.poses[o][p]
            out = {}
            for name, pool in self.stations.pools.items():
                off = np.hypot(*(self._spot_at[name] - (pose.x, pose.y)).T) - self._spot_radius[name] - self._reach[self._first[o] + p]
                out[name] = np.array([k for k in np.flatnonzero(off < clearance.MEASURE_M) if self._spot_near(pose, self.objects[o].name, pool[int(k)])], dtype=np.int64)
            self._spot_clash[(o, p)] = out
        return self._spot_clash[(o, p)]

    def _spot_near(self, pose: Pose, name: str, spot: Spot) -> bool:
        taken, f = spot.taken, pose.footprint
        if f.intersects(spot.keep_clear) or any(f.distance(x.footprint) < gen.MARGIN_M for x in spot.objects) or place._overlaps(f.buffer(gen.MARGIN_M), taken):
            return True
        if pose.service is not None and place._overlaps(pose.service, taken):
            return True
        if f.distance(taken) >= clearance.MEASURE_M:
            return False
        return self._gap([clearance.Piece(name, f), *clearance.spot_pieces([spot])], name, spot.element.name)

    def blocked(self, at: Sequence[int], o: int, out: Collection[int] = ()) -> bool:
        """Whether object `o` gets in the way of another or another in its, as they stand in `at`, those `out` aside."""
        import numpy as np

        rows = self.rows(at)
        off = np.hypot(*(self._centres[rows] - self._centres[rows[o]]).T)
        near = np.flatnonzero(off < self._reach[rows] + self._reach[rows[o]] + clearance.MEASURE_M)
        return any(self.clash(o, at[o], int(x), at[int(x)]) for x in near if x != o and int(x) not in out)

    # --- layouts --------------------------------------------------------------------------------------------------------

    def relocations(self, at: Sequence[int]) -> tuple[MV.ObjectRelocation, ...]:
        """The objects a layout moves, children included."""
        out = []
        for o, p in enumerate(at):
            if p == 0:
                continue
            c, pose = self.objects[o], self.poses[o][p]
            assert c.footprint is not None
            out.append(
                MV.ObjectRelocation(
                    name=c.name,
                    model=c.model,
                    category=c.category,
                    level=c.level,
                    zone=c.home_zone or "",
                    from_x=c.x,
                    from_y=c.y,
                    from_yaw=c.yaw,
                    to_x=pose.x,
                    to_y=pose.y,
                    to_yaw=pose.yaw,
                    z=pose.z,
                    old_footprint=c.footprint,
                    new_footprint=pose.footprint,  # type: ignore[arg-type]
                    shoreline_before_s_h=self.poses[o][0].guidance_s_h,
                    shoreline_after_s_h=pose.guidance_s_h,
                    child_relocations=MV._build_child_relocations(self.site, c, pose.x, pose.y, pose.yaw),
                    demand_class=c.demand_class,
                )
            )
        return tuple(out)

    def floors(self, at: Sequence[int], spots: Sequence[Spot]) -> list[BaseGeometry]:
        """The floor everything a layout places takes."""
        return [self.poses[o][p].footprint for o, p in enumerate(at)] + [self.station_floor(s) for s in spots]

    def certify(self, state: State) -> Certified | Broken:
        """The layout of `state` on the site itself, held to every rule there and scored anew."""
        from arena_simulation_setup.metrics.navr_filter import navr_check

        relocations = self.relocations(state.at)
        site = MV.apply_relocations(self.site, relocations)
        spots = self._spots_on(site, state.key)
        wrong = [*self._wrong_objects(state, site), *self._wrong_spots(state, spots)]
        if not wrong:
            loading, charger, bay, *lockers = spots
            layout = place.Layout.of([loading, charger, bay, *(DE.numbered(s, i + 1) for i, s in enumerate(lockers))])
            base = MV._incremental_navr_base(self.space.base, site, self.level)
            verdict = navr_check(base, place.placed_elements(layout))
            wrong = self._wrong_together(state, [*place.check_layout(site, layout), *(verdict.reasons if not verdict.ok else ())], spots) or self._wrong_seats(state, place.apply_layout(site, layout, check=False), spots)
            if not wrong:
                return self._scored(state, relocations, layout, verdict, self._search_at(site, layout, base), self.groups, None)
        return Broken(state, tuple(what for what, _ in wrong), tuple(why for _, why in wrong))

    def _spot_on(self, site: Site, name: str, spot: Spot) -> Spot:
        """`spot` of element `name` as the rules find it on `site`."""
        return place.recompute_spots_in_region(site, self.search.elements.get(name, name), [spot], self.level, spot.taken, facts=self.search.facts)[0]

    def _spots_on(self, site: Site, key: Key) -> list[Spot]:
        """The loading point's, charger, bay and locker spots of `key` as the rules find them on `site`. The loading
        point is the site's, no layout's choice: it has to keep the rules it keeps on the site as it is."""
        loading = self._spot_on(site, LOADING, self.search.loading)
        if set(loading.failed) <= self._loading_failed:
            loading = self.search.loading
        return [loading, *(self._spot_on(site, name, self.stations.pools[name][k]) for name, k in self.stations.members(key))]

    def _wrong_objects(self, state: State, site: Site) -> list[Wrong]:
        """The moved objects that break a rule on `site`."""
        moved = [o for o, p in enumerate(state.at) if p]
        if not moved:
            return []
        env = MV._build_movable_level_env(site, self.level, facts=self.search.facts, band_m=MV.SHORELINE_BAND_M)
        out = []
        for o in moved:
            pose = self.poses[o][state.at[o]]
            (found,) = MV.candidate_relocations(site, self.objects[o], facts=self.search.facts, keep_out=self.search.keep_out, poses=[(pose.x, pose.y, pose.yaw)], level_env=env)
            if not found.valid:
                out.append((f"{self.objects[o].name}: {', '.join(found.problems)}", self._around(state, (pose.x, pose.y), ("obj", o, state.at[o]))))
        return out

    def _wrong_spots(self, state: State, spots: Sequence[Spot]) -> list[Wrong]:
        """The stations that break a rule."""
        out = []
        for (name, k), spot in zip([(LOADING, -1), *self.stations.members(state.key)], spots, strict=True):
            if not spot.valid:
                at = spot.taken.centroid
                out.append((f"{name}: {', '.join(spot.failed)}", self._around(state, (float(at.x), float(at.y)), ("spot_" + name, k, 0))))
        return out

    def _wrong_together(self, state: State, problems: Sequence[str], spots: Sequence[Spot]) -> list[Wrong]:
        """What the stations (`problems`) or the moved objects break together: floor cut off, a trip with no way."""
        from arena_simulation_setup.metrics.navr_filter import FLOOR_TOLERANCE_M2, navr_check

        stations = frozenset(("spot_" + n, k, 0) for n, k in self.stations.members(state.key))
        moved = {o: frozenset({("obj", o, p)}) for o, p in enumerate(state.at) if p}
        out = []
        if problems:
            near = [why for o, why in moved.items() if any(s.taken.distance(self.poses[o][state.at[o]].footprint) < RULE_REACH_M for s in spots)]
            out.append(("; ".join(problems), stations.union(*near)))
        walked = self.walked(self.floors(state.at, spots))
        if any(after > before + 1e-9 for before, after in zip(self._home_cut_off, [t.cut_off(w) for t, w in zip(self.trips, walked, strict=True)], strict=True)):
            out.append(("no way left for a group's trip", stations.union(*moved.values())))
        if moved:
            # the stations as they are, every object where it stands
            home = self.walked(self.floors([0] * len(state.at), spots))
            worse = [g for g, t, w, h in zip(self.names, self.trips, walked, home, strict=True) if t.unplanned(w) > t.unplanned(h) + 1e-9]
            if worse:
                out.append((f"the moved objects leave more trips of {', '.join(worse)} without a way at the planning width", frozenset().union(*moved.values())))

        def stranded(at: Sequence[int]) -> float:
            return navr_check(self.space.base, [place.PlacedElement(c.name, self.poses[o][at[o]].footprint, None, True) for o, c in enumerate(self.objects)]).floor_loss_m2  # type: ignore[arg-type]

        if moved and (loss := stranded(state.at)) > stranded([0] * len(state.at)) + FLOOR_TOLERANCE_M2:
            out.append((f"the moved objects strand {loss:.2f} m2 of floor", frozenset().union(*moved.values())))
        return out

    def _wrong_seats(self, state: State, site: Site, spots: Sequence[Spot]) -> list[Wrong]:
        """The seats at tables someone reached on the site as it is and no longer does, room by room: by the moved
        objects of the room that take one away by themselves, else by everything placed in it, or anywhere."""
        if not self._seats:
            return []
        moved = [o for o, p in enumerate(state.at) if p]
        placed = [(("obj", o, state.at[o]), self.objects[o].home_zone) for o in moved]
        placed += [(("spot_" + n, k, 0), s.zone) for (n, k), s in zip(self.stations.members(state.key), spots[1:], strict=True)]
        out = []
        for room, lost in self._lost_seats(site).items():
            alone = [o for o in moved if self.objects[o].home_zone == room and room in self._lost_seats(MV.apply_relocations(self.site, self.relocations([p if x == o else 0 for x, p in enumerate(state.at)])))]
            why = [frozenset({("obj", o, state.at[o])}) for o in alone] or [frozenset(x for x, zone in placed if zone == room) or frozenset(x for x, _ in placed)]
            out += [("; ".join(lost), things) for things in why]
        return out

    def _lost_seats(self, site: Site) -> dict[str, list[str]]:
        """Per room that has some, the seats a layout takes from the people who reach them on the site as it is."""
        now = furnishing.usable_seats(site, self.level, self._seats)
        rooms = sorted({s.room for s in self._home_seats.values()})
        lost = {room: furnishing.lost_seats(*({name: s for name, s in seats.items() if s.room == room} for seats in (self._home_seats, now))) for room in rooms}
        return {room: problems for room, problems in lost.items() if problems}

    def _search_at(self, site: Site, layout: Layout, base: NavrBase) -> Search:
        """The search space of `layout`'s stations alone on `site`, on the paths of the search the optimizer was given."""
        names = (LOADING, *SEARCHED)
        spots: dict[str, list[Spot]] = {name: [] for name in names}
        for s in layout.spots:
            if s.element.name in names:
                spots[s.element.name].append(s)
            else:
                # a numbered locker, as the search knows it
                first = spots[SEARCHED[2]][0]
                spots[SEARCHED[2]].append(attrs.evolve(s, element=first.element, objects=tuple(attrs.evolve(x, name=y.name) for x, y in zip(s.objects, first.objects, strict=True))))
        return self._search(site, loading=spots[LOADING][0], pins={}, placements={}, precomputed_spots=spots, base=base, path_resolution=self.search.path_resolution)

    def _scored(self, state: State, relocations: tuple[MV.ObjectRelocation, ...], layout: Layout, navr: NavrVerdict, search: Search, groups: Mapping[str, Occupancy], response: CrowdResponse | None) -> Certified:
        """A layout that passes every rule, with its costs; `response` how the crowd walks in it."""
        import numpy as np

        stations = self.stations_of(search, groups, False)
        key: Key = (0, 0, tuple(range(len(search.spots[SEARCHED[2]]))))
        floors = self.floors(state.at, [self.stations.pools[n][k] for n, k in self.stations.members(state.key)])
        walked = self.walked(floors)
        terms = {"stations": stations.cost(key), "trips": np.array([t.lost_s_h(w) for t, w in zip(self.trips, walked, strict=True)]), "stops": self.stops_s_h(state.at), "guidance": np.zeros(len(self.names))}
        unplanned = {g: t.unplanned(w) for g, t, w in zip(self.names, self.trips, walked, strict=True)}
        if response is not None:
            terms["trips"] = np.array([response.delay_s_h.get(g, t) for g, t in zip(self.names, terms["trips"], strict=True)])
        if self._cane is not None:
            cane = groups[self.names[self._cane]]
            terms["guidance"][self._cane] = sum(MV.shoreline_exposure(self.empty, self.level, f, long_cane=cane, facts=self.search.facts).cane_exposure_s_h for f in floors)  # type: ignore[arg-type]
        by_group = {name: {g: float(v) for g, v in zip(self.names, values, strict=True)} for name, values in terms.items()}
        return Certified(state, layout, relocations, navr, by_group, stations.seconds(key), stations.metres(key), stations.record(key), unplanned)

    def site_of(self, certified: Certified) -> Site:
        """The site with the objects `certified` moves moved."""
        return MV.apply_relocations(self.site, certified.relocations)

    def respond(self, certified: Certified, response: CrowdResponse) -> Certified:
        """`certified` scored with the crowd as it walks in it."""
        site = self.site_of(certified)
        search = self._search_at(site, certified.layout, MV._incremental_navr_base(self.space.base, site, self.level))
        return self._scored(certified.state, certified.relocations, certified.layout, certified.navr, search, response.density, response)

    def _around(self, state: State, at: place.Point, own: tuple[str, int, int]) -> frozenset[tuple[str, int, int]]:
        """`own` and everything of `state` within the rules' reach of `at`."""
        objects = {("obj", o, p) for o, p in enumerate(state.at) if math.dist(at, self._centres[self._first[o] + p]) < RULE_REACH_M}
        spots = {("spot_" + n, k, 0) for n, k in self.stations.members(state.key) if math.dist(at, self._spot_at[n][k]) < RULE_REACH_M}
        return frozenset({own} | objects | spots)

    def forbid(self, broken: Broken) -> None:
        self.forbidden += [why for why in broken.why if why not in self.forbidden]

    def broken(self, at: Sequence[int], key: Key) -> bool:
        """Whether a layout holds something `certify` found to break a rule."""
        if not self.forbidden:
            return False
        spots = {("spot_" + n, k, 0) for n, k in self.stations.members(key)} | {("spot_" + LOADING, -1, 0)}
        return any(all(v in spots if v[0] != "obj" else at[v[1]] == v[2] for v in why) for why in self.forbidden)


def _kind_of(c: MV.ClassifiedObject) -> tuple[Any, ...]:
    """What the places an object may take depend on: equal for two objects that may take the same ones."""
    import shapely

    def shape(g: BaseGeometry | None) -> bytes | None:
        return None if g is None else shapely.to_wkb(shapely.normalize(shapely.set_precision(g, 1e-3)))

    use = None if c.use_at is None else (round(c.use_at[0], 3), round(c.use_at[1], 3))
    # a cable may come from where the object stands today
    cable = (c.x, c.y) if c.powered else None
    return (shape(c.local_footprint), round(c.front_angle, 3), c.home_zone, round(c.z_rel, 3), c.demand_class, repr(c.humansim_block), shape(c.use_local), use, cable)


def _reach_of(pose: Pose) -> float:
    """How far an object and its users reach from where it stands."""
    import shapely

    return max(g.hausdorff_distance(shapely.Point(pose.x, pose.y)) for g in (pose.footprint, pose.service) if g is not None)


@attrs.frozen(eq=False)
class State:
    """A layout of the search: per object the pose it takes (0: the one it has) and the station layout; per group what
    it costs and the robots' drive seconds per job, as the search reckons them; how far it moves objects in all [m]."""

    at: tuple[int, ...]
    key: Key
    cost: tuple[float, ...]
    seconds: float
    metres_moved: float = 0.0
    unplanned: tuple[float, ...] = ()

    @property
    def moved(self) -> int:
        return sum(p != 0 for p in self.at)

    @property
    def rank(self) -> tuple[float, ...]:
        """What a better layout has less of: the share of the worst-off group's trips without a planning way, the next
        group's and so on (`planned_rank`); the worst-off group's cost, the next group's and so on, the drive seconds, the
        moved objects and how far they move."""
        return (*planned_rank(self.unplanned), *(round(c / RESOLUTION_S_H) for c in sorted(self.cost, reverse=True)), round(self.seconds, 2), self.moved, round(self.metres_moved, 1))


@attrs.frozen(eq=False)
class Broken:
    """A layout of the search that breaks a rule on the site: what, and what of it is in it together."""

    state: State
    problems: tuple[str, ...]
    why: tuple[frozenset[tuple[str, int, int]], ...]


@attrs.frozen(eq=False)
class Certified:
    """A layout that passes every rule on the site: its stations and their NAV@r verdict, the objects it moves, its
    `terms` (`TERMS`) per group [s per h per member], the robots' drive seconds and metres per job, and its stations
    as their search reports them; per group the share of its trips without a way at its planning width (`unplanned`)."""

    state: State
    layout: Layout
    relocations: tuple[MV.ObjectRelocation, ...]
    navr: NavrVerdict
    terms: Mapping[str, Mapping[str, float]]
    seconds: float
    metres: float
    stations: Mapping[str, Any]
    unplanned: Mapping[str, float] = attrs.field(factory=dict)

    @property
    def joint(self) -> MV.JointLayout:
        return MV.JointLayout(self.layout, self.relocations)

    @property
    def joint_id(self) -> str:
        return self.joint.joint_id

    @property
    def cost(self) -> dict[str, float]:
        return {g: sum(self.terms[t][g] for t in TERMS) for g in self.terms[TERMS[0]]}

    @property
    def worst(self) -> tuple[str, float]:
        return max(self.cost.items(), key=lambda item: item[1])

    @property
    def rank(self) -> tuple[float, ...]:
        return (*planned_rank(self.unplanned.values()), *(round(c / RESOLUTION_S_H) for c in sorted(self.cost.values(), reverse=True)), round(self.seconds, 2), len(self.relocations), round(self.state.metres_moved, 1))

    def record(self) -> dict[str, Any]:
        """The layout as its station search reports one, with the objects it moves and what it costs."""
        return {
            **self.stations,
            **self.joint.record(),
            "worst_group": self.worst[0],
            "cost": {g: round(v, 4) for g, v in self.cost.items()},
            "terms": {t: {g: round(v, 4) for g, v in by.items()} for t, by in self.terms.items()},
            "unplanned": {g: round(v, 4) for g, v in self.unplanned.items()},
            "drive_s": round(self.seconds, 3),
            "travel_m": round(self.metres, 3),
            "moved": len(self.relocations),
        }


# --- the search ---------------------------------------------------------------------------------------------------------


@attrs.frozen
class Run:
    """One run of the search: from where, at most how many drive seconds per job and moved objects, its steps and its
    seed. With `key` None the run picks its first stations itself: on the spots free in the site as it is, or with
    `eject` on any, the objects making way; with `thin` on a random share of those only."""

    at: tuple[int, ...]
    key: Key | None
    cap_s: float
    steps: int
    seed: tuple[int, ...]
    most: int | None = None
    eject: bool = False
    thin: bool = False


class Walk:
    """A walk of the search through `building`'s layouts (see the module doc)."""

    def __init__(self, building: Building, run: Run) -> None:
        import numpy as np

        self.b, self.run = building, run
        self.rng = np.random.default_rng(list(run.seed))
        self.n = len(building.objects)

    def state(self, at: Sequence[int], key: Key) -> State:
        b = self.b
        cost = b.stations.cost(key) + b.placed_s_h(at)
        return State(tuple(int(p) for p in at), key, tuple(float(c) for c in cost), b.stations.seconds(key), float(b._away[b.rows(at)].sum()), tuple(float(u) for u in b.placed_unplanned(at, key)))

    @staticmethod
    def score(cost: Sequence[float] | np.ndarray) -> float:
        """A layout's cost as one number, in the order of `State.rank`: the worst-off group's, the others' far behind."""
        return sum(c * 0.01**i for i, c in enumerate(sorted(cost, reverse=True)))

    # --- the stations ---

    def spots_left(self, at: Sequence[int], objects: Sequence[int]) -> dict[str, np.ndarray]:
        """The spots the `objects` leave free."""
        free = self.b.stations.everywhere()
        for o in objects:
            for name, taken in self.b.spots_in_the_way(o, at[o]).items():
                free[name][taken] = False
        return free

    def fits(self, at: Sequence[int], key: Key, o: int) -> bool:
        taken = self.b.spots_in_the_way(o, at[o])
        return not any(k in taken[name] for name, k in self.b.stations.members(key))

    # --- one step ---

    def taken_out(self, state: State) -> list[int]:
        """Some objects to take out: any, some that stand together, or those that cost most."""
        import numpy as np

        if not self.n:
            return []
        k = int(self.rng.integers(1, min(MAX_OUT, self.n) + 1))
        how = int(self.rng.integers(3))
        if how == 0:
            return [int(o) for o in self.rng.permutation(self.n)[:k]]
        if how == 1:
            centres = self.b._centres[self.b.rows(state.at)]
            off = np.hypot(*(centres - centres[int(self.rng.integers(self.n))]).T)
            return [int(o) for o in np.argsort(off, kind="stable")[:k]]
        weight = np.maximum(self.b._all_cost[self.b.rows(state.at)].max(axis=1), 0.0) + RESOLUTION_S_H
        return [int(o) for o in self.rng.choice(self.n, size=k, replace=False, p=weight / weight.sum())]

    def put_back(self, at: list[int], key: Key, out: Sequence[int]) -> list[int] | None:
        """`at` with the objects `out` put back one by one, each at the best pose that fits with everything in place;
        None where one fits nowhere."""
        import numpy as np

        b = self.b
        left = set(out)
        stays = np.array([o not in left for o in range(self.n)])
        moved = int(np.count_nonzero(np.asarray(at)[stays]))
        rest = b.stations.cost(key) + b._rest + b._all_cost[b.rows(at)[stays]].sum(axis=0)
        rest_unplanned = b._rest_unplanned + b._all_unplanned[b.rows(at)[stays]].sum(axis=0) + b.spots_unplanned(key)
        for o in self.rng.permutation(np.asarray(out, dtype=np.int64)).tolist():
            full = self.run.most is not None and moved >= self.run.most
            tries = np.zeros(1, dtype=np.int64) if full else np.arange(len(b.poses[o]))
            if not full and len(tries) > 1 and self.rng.random() < 0.5:
                # half the time some poses sit out, so the same object need not land on the same pose
                tries = np.concatenate([tries[:1], tries[1:][self.rng.random(len(tries) - 1) < 0.5]])
            if o in b.displaced:
                tries = tries[tries > 0]
            cost = rest[None, :] + b._cost[o][tries]
            cost = cost + (b.stops_by_pose(at, o)[tries] if b.objects[o].has_demand else b.stops_s_h(at)[None, :])
            worst = -np.sort(-cost, axis=1)
            shares = -np.sort(-(rest_unplanned[None, :] + b._unplanned[o][tries]), axis=1)
            away = b._away[b._first[o] + tries]
            keys = (*(np.round(worst[:, g] / RESOLUTION_S_H) for g in reversed(range(worst.shape[1]))), *(np.round(shares[:, g], PLANNED_DIGITS) for g in reversed(range(shares.shape[1]))))
            for i in np.lexsort((away, *keys)).tolist():
                if not math.isfinite(worst[i, 0]):
                    return None
                at[o] = int(tries[i])
                if self.fits(at, key, o) and not b.blocked(at, o, left):
                    break
            else:
                return None
            left.discard(o)
            moved += at[o] != 0
            rest = rest + b._cost[o][at[o]]
            rest_unplanned = rest_unplanned + b._unplanned[o][at[o]]
        return at

    def new_stations(self, state: State, *, eject: bool) -> tuple[Key, list[int]] | None:
        """Other stations: some of them placed anew, exactly, on some of the spots free (with `eject` the objects
        make way); and the objects that now stand in the way."""
        b = self.b
        members = b.stations.members(state.key)
        free = b.stations.everywhere() if eject else self.spots_left(state.at, range(self.n))
        kept = {str(name) for name in b.stations.pools if self.rng.random() < 0.5}
        share = self.rng.uniform(*THIN)
        for name, pool in b.stations.pools.items():
            mine = [k for n, k in members if n == name]
            if name in kept:
                free[name][:] = False
            elif len(pool) > 1:
                free[name] &= self.rng.random(len(pool)) < share
            free[name][mine] = True
        key = b.stations.best(free, b.placed_s_h(state.at), self.run.cap_s)
        if key is None:
            return None
        return key, [o for o in range(self.n) if not self.fits(state.at, key, o)]

    def step(self, state: State) -> State | None:
        """A layout near `state`, None where the step leads to none."""
        at, key = list(state.at), state.key
        out: list[int] = []
        if self.rng.random() < 0.3:
            found = self.new_stations(state, eject=bool(self.rng.random() < 0.5))
            if found is None:
                return None
            key, out = found
        out = list(dict.fromkeys([*out, *(self.taken_out(state) if not out or self.rng.random() < 0.5 else [])]))
        placed = self.put_back(at, key, out)
        if placed is None or (self.run.most is not None and sum(p != 0 for p in placed) > self.run.most) or self.b.broken(placed, key):
            return None
        return self.state(placed, key)

    def begin(self) -> State | None:
        """The layout the run starts from."""

        b, run = self.b, self.run
        at = list(run.at)
        key = run.key
        if key is None:
            free = b.stations.everywhere() if run.eject else self.spots_left(at, range(self.n))
            if run.thin:
                for spots in free.values():
                    spots &= len(spots) == 1 or self.rng.random(len(spots)) < self.rng.uniform(*THIN)
            key = b.stations.best(free, b.placed_s_h(at), run.cap_s)
        if key is None:
            return None
        out = [o for o in range(self.n) if not self.fits(at, key, o) or (o in b.displaced and not at[o])]
        placed = self.put_back(at, key, out)
        if placed is None or (run.most is not None and sum(p != 0 for p in placed) > run.most) or b.broken(placed, key):
            return None
        return self.state(placed, key)

    def tidied(self, state: State) -> State:
        """`state` with every moved object as near as can be to where it was without the layout getting worse."""
        import numpy as np

        b = self.b
        for o in sorted((o for o, p in enumerate(state.at) if p), key=lambda o: -b._away[b._first[o] + state.at[o]]):
            away = b._away[b._first[o] : b._first[o] + len(b.poses[o])]
            for p in np.argsort(away, kind="stable").tolist():
                if away[p] >= away[state.at[o]]:
                    break
                if p == 0 and o in b.displaced:
                    continue
                at = [*state.at[:o], p, *state.at[o + 1 :]]
                nearer = self.state(at, state.key)
                if nearer.rank < state.rank and self.fits(at, state.key, o) and not b.blocked(at, o) and not b.broken(at, state.key):
                    state = nearer
                    break
        return state

    def first(self) -> State | None:
        """Where the run starts: `begin`, or with no stations given the best end of `TRIALS` short runs, which start
        from different stations. A walk rarely leaves the stations that suit its objects, so it starts from good ones."""
        if self.run.key is not None or not self.run.steps:
            return self.begin()
        best: State | None = None
        for t in range(TRIALS):
            trial = attrs.evolve(self.run, steps=max(1, self.run.steps // TRIAL_SHARE), seed=(*self.run.seed, t), eject=self.run.eject != bool(t % 2), thin=t >= 2)
            walk = Walk(self.b, trial)
            end = walk.walk(walk.begin())
            if end and (best is None or end[0].rank < best.rank):
                best = end[0]
        return best

    def go(self) -> list[State]:
        """The run: the layouts worth keeping, the best first, and how the best cost fell (`trace`)."""
        return self.walk(self.first())

    def walk(self, state: State | None) -> list[State]:
        self.trace: list[tuple[int, float]] = []
        if state is None:
            return []
        best = state
        keep: dict[tuple[tuple[int, ...], Key], State] = {(state.at, state.key): state}
        self.trace.append((0, max(best.cost)))
        hot, cold = HOT * self.score(state.cost), COLD * self.score(state.cost)
        for i in range(self.run.steps):
            new = self.step(state)
            if new is None:
                continue
            heat = hot * (cold / hot) ** (i / max(1, self.run.steps - 1)) if hot > 0 else 0.0
            worse = self.score(new.cost) - self.score(state.cost)
            ahead, behind = planned_rank(new.unplanned), planned_rank(state.unplanned)
            # fewer trips without a planning way first, whatever the cost; as many, by the cost
            if ahead < behind or (ahead == behind and (worse <= 0 or (heat > 0 and self.rng.random() < math.exp(-worse / heat)))):
                state = new
                keep[(new.at, new.key)] = new
            if new.rank < best.rank:
                best = new
                self.trace.append((i + 1, max(best.cost)))
        tidy = self.tidied(best)
        keep[(tidy.at, tidy.key)] = tidy
        front = pareto(list(keep.values()))
        return [tidy, *(s for s in sorted([*front, *sorted(keep.values(), key=lambda s: s.rank)[:50]], key=lambda s: s.rank) if s is not tidy)]


def pareto(states: Sequence[State]) -> list[State]:
    """The layouts of `states` none of the others beats in both the worst-off group's cost and the drive seconds."""
    out: list[State] = []
    for s in sorted(states, key=lambda s: (s.seconds, s.rank)):
        if not out or max(s.cost) < max(out[-1].cost) - RESOLUTION_S_H:
            out.append(s)
    return out


@attrs.frozen(eq=False)
class Found:
    """What an optimization found, every layout certified: the `reference` (the quickest stations on the site as it is),
    the best stations there (`stations_only`), the best layout per drive margin (`picks`), the `front` between the
    worst-off group's cost and the drive seconds, the best layout per number of moved objects (`curve`) and the
    `shortlist` for the crowd-response step, the best first; `bound` is a cost no layout of the search can have less of,
    per margin; `traces` the runs' best cost by step; `broken` the layouts refused; `objects` the building's census of
    the objects the classifier calls movable (`Building.census`)."""

    reference: Certified
    stations_only: Certified
    picks: Mapping[float, Certified]
    front: Sequence[Certified]
    curve: Mapping[int, Certified]
    shortlist: Sequence[Certified]
    bound: Mapping[float, float]
    traces: Mapping[float, Sequence[Sequence[tuple[int, float]]]]
    broken: int
    objects: Sequence[Mapping[str, Any]] = ()

    def change(self, layout: Certified) -> dict[str, float]:
        """Per group, the seconds an hour its members lose more than with the best stations on the site as it is."""
        return {g: round(v - self.stations_only.cost[g], 4) for g, v in layout.cost.items()}


class Optimizer:
    """The optimization of `building` (see the module doc); `against` is the reference of another, whose site with other
    furniture `building` is."""

    def __init__(self, building: Building, against: Certified | None = None) -> None:
        self.b = building
        self.against = against
        self.s = building.settings
        self.seen: dict[tuple[tuple[int, ...], Key], Certified | Broken] = {}
        self.home = (0,) * len(building.objects)
        self.reference: Certified
        #: What the search's runs came to
        self.ends: set[tuple[tuple[int, ...], Key]] = set()

    def _search(self, runs: Sequence[Run]) -> list[tuple[list[State], list[tuple[int, float]]]]:
        def walk(run: Run) -> tuple[list[State], list[tuple[int, float]]]:
            w = Walk(self.b, run)
            return w.go(), w.trace

        out = spread(walk, runs, self.s.jobs)
        self.ends |= {(found[0].at, found[0].key) for found, _ in out if found}
        return out

    def _certify(self, states: Sequence[State]) -> list[Certified | Broken]:
        new = [s for s in states if (s.at, s.key) not in self.seen]
        for s, result in zip(new, spread(self.b.certify, new, self.s.jobs), strict=True):
            self.seen[(s.at, s.key)] = result
            if isinstance(result, Broken):
                self.b.forbid(result)
        return [self.seen[(s.at, s.key)] for s in states]

    def _stations(self, cap_s: float, *, quickest: bool) -> Certified:
        """The best stations on the site as it is."""
        import numpy as np

        b = self.b
        walk = Walk(b, Run(self.home, None, cap_s, 0, (self.s.seed,)))
        fixed = b.placed_s_h(self.home)
        left: list[tuple[float, int, State, dict[str, np.ndarray]]] = []

        def look(free: dict[str, np.ndarray]) -> None:
            key = b.stations.best(free, fixed, cap_s, quickest=quickest)
            if key is not None and all(key != s.key for _, _, s, _ in left):
                state = walk.state(self.home, key)
                heapq.heappush(left, (state.seconds if quickest else max(state.cost), len(self.seen) + len(left), state, free))

        look(walk.spots_left(self.home, range(len(self.home))))
        for _ in range(MAX_REFUSED):
            if not left:
                break
            _, _, state, free = heapq.heappop(left)
            (result,) = self._certify([state])
            if isinstance(result, Certified):
                return result
            # the next best does without one of the spots that broke a rule together
            for name, k, _ in min(([v for v in why if v[0] != "obj" and v[1] >= 0] for why in result.why), key=len):
                name = name.removeprefix("spot_")
                look({**free, name: free[name] & (np.arange(len(free[name])) != k)})
        raise ValueError("no valid station layout on the site as it is")

    def _bound(self, cap_s: float) -> float:
        """A cost no layout within `cap_s` is reckoned to have less of: the best stations on the empty floor, no trip
        or stop longer than it has to be, every object where it is least in a long-cane user's way."""
        b = self.b
        least = b.least_stops_s_h()
        if b._cane is not None:
            least[b._cane] += sum(min(p.guidance_s_h for p in poses) for poses in b.poses)
        b.stations.obstruct({name: -cost for name, cost in b._trip_cost.items()})
        key = b.stations.best(b.stations.everywhere(), least, cap_s)
        bound = float((b.stations.cost(key) + least).max()) if key is not None else math.inf
        b.stations.obstruct(b._trip_cost)
        return bound

    def within(self, layout: State | Certified, margin: float) -> bool:
        """Whether a layout's robots drive at most `margin` times as long as in the reference: as the search reckons
        both, or on the site."""
        reference = self.reference.state if isinstance(layout, State) else self.reference
        return layout.seconds <= margin * reference.seconds + 1e-6

    def run(self, step_b: StepB | None = None) -> Found:
        s, b = self.s, self.b
        self.reference = self.against or self._stations(math.inf, quickest=True)
        caps = {m: m * self.reference.state.seconds for m in s.margins}
        primary = sorted(s.margins)[len(s.margins) // 2]
        stations_only = self.reference
        if self.against is None:
            try:
                stations_only = self._stations(caps[primary], quickest=False)
            except ValueError:
                pass
        start = [x.state for x in (self.reference, stations_only) if self.against is None and b.stations.wanted(x.state.key)]
        states = {(x.at, x.key): x for x in start}
        traces: dict[float, list[list[tuple[int, float]]]] = {m: [] for m in s.margins}
        picks: dict[float, Certified] = {}
        for turn in range(s.rounds):
            runs = []
            for i, m in enumerate(s.margins):
                for r in range(s.restarts):
                    # a later round's first run goes on from the pick so far
                    at, key = (picks[m].state.at, picks[m].state.key) if m in picks and r == 0 else (self.home, None)
                    runs.append((m, Run(at, key, caps[m], s.steps, (s.seed, 1, turn, i, r), eject=bool(r % 2))))
            for (m, _), (found, trace) in zip(runs, self._search([run for _, run in runs]), strict=True):
                traces[m].append(trace)
                states.update({(x.at, x.key): x for x in found})
            every = list(states.values())
            picks = {m: best for m in s.margins if (best := self._best(every, m) or self._known(m)) is not None}
            if all(m in picks and not self._leads(every, picks[m], m) for m in s.margins):
                break
        missing = [m for m in s.margins if m not in picks]
        if missing:
            raise ValueError(f"no valid layout within the drive margins {missing}")
        if self.against is None:
            self._few_moves(picks[primary], stations_only, primary)
        widest = max(s.margins)
        self._certify(self._distinct([x for x in states.values() if self.within(x, widest)], 2 * s.shortlist))
        # on the site a layout may turn out better than one the search ranks before it: the best of all that were checked
        valid = self._valid()
        picks = {m: best for m in s.margins if (best := self._known(m)) is not None}
        most = len(picks[primary].relocations)
        curve = {k: min((c for c in valid if self.within(c, primary) and len(c.relocations) <= k), key=lambda c: c.rank, default=stations_only) for k in sorted({0, most, *(k for k in s.curve if k < most)})}
        shortlist = self._distinct([c for c in valid if self.within(c, widest)], s.shortlist)
        if step_b is not None:
            responses = step_b([LayoutCandidate(place.apply_layout(b.site_of(c), c.layout, check=False), c.layout, c.relocations) for c in shortlist])
            shortlist = sorted(spread(lambda pair: b.respond(*pair), list(zip(shortlist, responses, strict=True)), s.jobs), key=lambda c: c.rank)
        return Found(self.reference, stations_only, picks, _front(valid), curve, shortlist, {m: self._bound(cap) for m, cap in caps.items()}, traces, sum(isinstance(c, Broken) for c in self.seen.values()), tuple(b.census))

    def _best(self, states: Sequence[State], margin: float, most: int | None = None) -> Certified | None:
        """The best of `states` that passes every rule within `margin` and, with `most`, moves at most that many:
        the best on the site of the first `BATCH`, the runs' results before what they passed, else of the next."""
        left = sorted((x for x in states if self.within(x, margin) and (most is None or x.moved <= most)), key=lambda x: ((x.at, x.key) not in self.ends, x.rank))
        for k in range(0, min(len(left), MAX_REFUSED), BATCH):
            batch = [x for x in left[k : k + BATCH] if (x.at, x.key) in self.seen or not self.b.broken(x.at, x.key)]
            found = [c for c in self._certify(batch) if isinstance(c, Certified) and self.within(c, margin)]
            if found:
                return min(found, key=lambda c: c.rank)
        return None

    def _valid(self) -> list[Certified]:
        """Every layout found to pass the rules so far."""
        return [c for c in self.seen.values() if isinstance(c, Certified) and self.b.stations.wanted(c.state.key)]

    def _known(self, margin: float) -> Certified | None:
        """The best of them within `margin`."""
        return min((c for c in self._valid() if self.within(c, margin)), key=lambda c: c.rank, default=None)

    def _leads(self, states: Sequence[State], pick: Certified, margin: float) -> bool:
        """Whether the search reckons a layout not refused yet clearly better than `pick`."""
        left = [max(x.cost) for x in states if self.within(x, margin) and (x.at, x.key) not in self.seen and not self.b.broken(x.at, x.key)]
        return bool(left) and min(left) < 0.99 * max(pick.state.cost)

    def _few_moves(self, full: Certified, stations_only: Certified, margin: float) -> None:
        """Look for the best layout that moves at most k objects, for each k of `Settings.curve` under those `full`
        moves."""
        last = stations_only.state
        for k in (k for k in sorted(set(self.s.curve)) if 0 < k < len(full.relocations)):
            some = self._fewer(full.state, k)
            starts = [some if some is not None and r % 2 else last for r in range(self.s.restarts)]
            runs = [Run(x.at, x.key, margin * self.reference.state.seconds, self.s.steps // 2, (self.s.seed, 2, k, r), most=k) for r, x in enumerate(starts)]
            best = self._best([*(x for found, _ in self._search(runs) for x in found), last, *([some] if some is not None else [])], margin, most=k)
            if best is not None:
                last = best.state

    def _fewer(self, state: State, k: int) -> State | None:
        """`state` with objects put back one by one, each time the one that gains least by its move, until `k` move."""
        walk = Walk(self.b, Run(state.at, state.key, math.inf, 0, (self.s.seed,)))
        while state.moved > k:
            backs = []
            for o in (o for o, p in enumerate(state.at) if p and o not in self.b.displaced):
                at = list(state.at)
                at[o] = 0
                if walk.fits(at, state.key, o) and not self.b.blocked(at, o) and not self.b.broken(at, state.key):
                    backs.append(walk.state(at, state.key))
            if not backs:
                return None
            state = min(backs, key=lambda x: x.rank)
        return state

    def _distinct[L: (State, Certified)](self, ranked: Sequence[L], top: int) -> list[L]:
        """The first `top` of `ranked` (best first) that differ by `Settings.distinct_m` in a station or an object from
        every one before."""
        import numpy as np

        def points(x: L) -> np.ndarray:
            state = x if isinstance(x, State) else x.state
            spots = [self.b._spot_at[n][k] for n, k in self.b.stations.members(state.key)]
            return np.array([*spots, *self.b._centres[self.b.rows(state.at)]])

        out: list[tuple[L, np.ndarray]] = []
        for x in sorted(ranked, key=lambda x: x.rank):
            if len(out) >= top:
                break
            here = points(x)
            if all(len(here) != len(there) or float(np.hypot(*(here - there).T).max()) >= self.s.distinct_m for _, there in out):
                out.append((x, here))
        return [x for x, _ in out]


#: Layouts that break a rule before a search for a valid one gives up, and how many are checked at a time
MAX_REFUSED, BATCH = 200, 16


def _front(found: Sequence[Certified]) -> list[Certified]:
    """The layouts none of the others beats in both the worst-off group's cost and the drive seconds."""
    out: list[Certified] = []
    for c in sorted(found, key=lambda c: (round(c.seconds, 2), c.rank)):
        if not out or c.worst[1] < out[-1].worst[1] - RESOLUTION_S_H:
            out.append(c)
    return out


def exhaustive(building: Building, cap_s: float = math.inf, most: int = 100_000) -> State:
    """The best layout of the search space, every one looked at: for small sites, to check the search against."""

    count = math.prod(len(p) for p in building.poses)
    if count > most:
        raise ValueError(f"{count} ways to place the objects, over {most}")
    walk = Walk(building, Run((0,) * len(building.objects), None, cap_s, 0, (0,)))
    best: State | None = None
    for at in itertools.product(*(range(len(p)) for p in building.poses)):
        if any(building.clash(o, at[o], x, at[x]) for o in range(walk.n) for x in range(o)):
            continue
        key = building.stations.best(walk.spots_left(at, range(walk.n)), building.placed_s_h(at), cap_s)
        if key is not None and not building.broken(at, key):
            state = walk.state(at, key)
            if best is None or state.rank < best.rank:
                best = state
    if best is None:
        raise ValueError("no layout")
    return best


__all__ = ["RESOLUTION_S_H", "TERMS", "Broken", "Building", "Certified", "CrowdResponse", "Found", "LayoutCandidate", "Optimizer", "Pose", "Run", "Settings", "State", "StepB", "Walk", "exhaustive", "pareto"]
