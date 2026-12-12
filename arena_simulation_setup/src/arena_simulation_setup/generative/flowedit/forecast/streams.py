"""The forecaster on a crowd that passes through: a concourse's, between its entrances, as INFRA's crowds are.

One scene and one forecast per walker group (`crowd_runs.GROUPS`): each source of the crowd's scenario sends its
walkers to its sinks at the group's walking speed, wheelchair users on step-free floor alone. The rest is the
forecaster's own: the shortest-path model of those walks (`model`), the raster of the place (`raster`) and the network
on both (`net`). A forecast is a change to anchor on the crowd simulated in the building as it stands (`change`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs

from ..crowd_runs import GROUPS, group_index
from ..demand import STEP_FREE, WALK_SPEED_MPS
from .maps import FlowGrid
from .model import Params, Scene, Stream, layers, predict

if TYPE_CHECKING:
    import numpy as np
    from shapely.geometry.base import BaseGeometry

    from ..edit import Site
    from .raster import Raster

#: Points of a source's area its walkers start from, per side of a square over it
STARTS = 3


def streams(scenario: Mapping[str, Any], group: str) -> tuple[Stream, ...]:
    """The walkers of `group` in an arena-scenario/2 document: from points over each source's area to its sinks' middles."""
    import shapely

    from ..walkway import WalkerDemand

    demand = WalkerDemand.from_scenario(scenario)
    areas = {name: shapely.Polygon(points) for name, points in demand.regions}
    kinds = {name: str((region.get("config") or {}).get("agent", {}).get("agent_type", "")) for name, region in (scenario.get("regions") or {}).items()}
    out = []
    for flow in demand.flows:
        if GROUPS[group_index(kinds[flow.source])] != group:
            continue
        starts = _points(areas[flow.source])
        end = areas[flow.sink].representative_point()
        out.extend(Stream(start=p, end=(end.x, end.y), speed=WALK_SPEED_MPS[group], rate=flow.rate / len(starts)) for p in starts)
    return tuple(out)


def _points(area: BaseGeometry) -> list[tuple[float, float]]:
    """Points spread over `area`."""
    import numpy as np
    import shapely

    x0, y0, x1, y1 = area.bounds
    shares = (np.arange(STARTS) + 0.5) / STARTS
    points = [(float(x0 + u * (x1 - x0)), float(y0 + v * (y1 - y0))) for u in shares for v in shares]
    middle = area.representative_point()
    return [p for p in points if area.covers(shapely.Point(p))] or [(middle.x, middle.y)]


def stream_scene(site: Site, scenario: Mapping[str, Any], group: str, *, grid: FlowGrid, duration: float, closed: Sequence[BaseGeometry] = ()) -> Scene:
    """`site` as `group` walks it: on the base building's `grid`, with the `closed` floor (parked robots') walled off."""
    import shapely

    from .. import read as R
    from .scene import NAV_SUB, _close_locked, _connector_links, _free

    graph = R.read_graph(site.graph)
    floor = R._floor(site.root, site.world, graph)
    free = _close_locked(_free(grid, floor), grid, site, floor, [])
    if closed:
        free &= ~shapely.contains_xy(shapely.union_all(list(closed)), *grid.centres(NAV_SUB))
    links = () if group in STEP_FREE else _connector_links(site, grid)
    return Scene(grid=grid, free=free, sub=NAV_SUB, people=[], demands=[], needs={}, duration=float(duration), name=site.name, links=links, streams=streams(scenario, group))


@attrs.frozen(eq=False)
class Place:
    """A world to forecast: its site, its crowd's scenario, its building's grid and the floor closed to the crowd."""

    site: Site
    scenario: Mapping[str, Any]
    grid: FlowGrid
    closed: tuple[BaseGeometry, ...] = ()


@attrs.define
class StreamRasters:
    """The forecaster's inputs for worlds crowds pass through, in place of `learn.Rasters`; a world here is
    `<name>|<group>` (`key`)."""

    places: Mapping[str, Place]
    duration: float
    _scenes: dict[str, Scene] = attrs.Factory(dict)
    _rasters: dict[tuple[str, bool, tuple[float, ...] | None], Raster] = attrs.Factory(dict)

    @staticmethod
    def key(name: str, group: str) -> str:
        return f"{name}|{group}"

    def scene(self, world: str) -> Scene:
        if world not in self._scenes:
            name, _, group = world.rpartition("|")
            place = self.places[name]
            self._scenes[world] = stream_scene(place.site, place.scenario, group, grid=place.grid, duration=self.duration, closed=place.closed)
        return self._scenes[world]

    def shortest(self, world: str, params: Params) -> np.ndarray:
        """The shortest-path forecast of `world`, (row, column, bin) pedestrian-seconds."""
        return predict(layers(self.scene(world)), params)

    def __call__(self, world: str, demand: bool = True, demand_model: Params | None = None) -> Raster:
        import numpy as np

        from .raster import raster

        at = (world, demand, None if demand_model is None else tuple(demand_model.vector()))
        if at not in self._rasters:
            if demand_model is not None:
                plain = self(world, demand)
                extra = np.moveaxis(self.shortest(world, demand_model), -1, 0) / max(plain.scale, 1e-9)
                self._rasters[at] = attrs.evolve(plain, extra=extra.astype(np.float32))
            else:
                self._rasters[at] = raster(self.places[world.rpartition("|")[0]].site, self.scene(world), {}, demand=demand)
        return self._rasters[at]


def closed_at(site: Site, parked: Sequence[str]) -> tuple[BaseGeometry, ...]:
    """The docks of `site`'s `parked` objects, where robots stand."""
    import shapely

    docks = {o.name: o.dock_polygon() for level in site.world.levels.values() for o in level.objects}
    missing = sorted(name for name in parked if docks.get(name) is None)
    if missing:
        raise ValueError(f"{site.base}: {missing} are no docked objects of it")
    return tuple(shapely.Polygon([(p.x, p.y) for p in corners]) for name in parked if (corners := docks[name]) is not None)


def open_place(root: Path, scenario: str, grid: FlowGrid, parked: Sequence[str] = ()) -> Place:
    """The world at `root` on its building's grid, the docks of the `parked` objects closed to the crowd."""
    import yaml

    from ..edit import open_site

    site = open_site(root)
    doc = yaml.safe_load((root / "scenarios" / scenario / "scenario.yaml").read_text())
    return Place(site, doc, grid, closed_at(site, parked))


__all__ = ["Place", "StreamRasters", "closed_at", "open_place", "stream_scene", "streams"]
