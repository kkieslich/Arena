"""The geometry gate of the Stage 2 building pool: how many pairs of rooms have a real second way for the robot.

Geometry only: the robot map (walls and furniture, `write_costmap`), the rooms, the doors and the spots people queue at.
No flow map, no forecast, no network is read. The route model is the cflow planner without flow: 8-connected, the edge
length times 1 + `COST_WEIGHT` x the Nav2 inflation cost of the Jackal (inflation radius 0.73 m)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

#: Jackal: inscribed and circumscribed radius of its footprint, and the inflation radius its planner runs with [m]
INSCRIBED_M, CIRCUMSCRIBED_M, INFLATION_M = 0.205, 0.33, 0.73
COST_SCALING, COST_WEIGHT = 3.0, 0.016
#: free space a route needs beside it: the circumscribed radius and 0.1 m, as `cflow_route_check` asks; the last metre at
#: either end, where the rule puts the endpoints, does not count [m]
FITS_M, ENDS_M = 0.43, 1.0
#: a pair's shortest route and what its second way must be [m, ratio, m2]
PAIR_M, RATIO, APART_M, AROUND_M2 = (8.0, 45.0), 1.3, 4.0, 2.0
#: the second way is the best route once a disc on the first one is closed, at these shares of its length [m]
#: the wider disc is for corridors wider than the narrow one
CLOSE_AT, CLOSE_M = (0.25, 0.5, 0.75), (1.5, 2.5)
#: what a building needs: share of its pairs with a second way, how many, and how many that cost at most `TIE_M` extra [m]
SHARE, PAIRS, TIES, TIE_M = 0.10, 10, 5, 3.0
#: endpoints: least room area, and distance from obstacles, doors, exterior doors and the spots people queue at [m2, m]
ROOM_M2, EP_OBSTACLE, EP_DOOR, EP_EXTERIOR, EP_SPOT = 6.0, 0.5, 1.0, 3.0, 1.5
#: a wall component wholly inside one room is furniture, not a wall to go round [m]
FURNITURE_MARGIN_M = 0.15
GRID_M = 0.1


def facts(root: Path, scenario: str | None = "demand") -> dict[str, Any]:
    """What the gate reads of a world on disk: robot map, rooms, doors, the first spots of each queue. Writes `map/`."""
    import yaml
    from PIL import Image

    from arena_simulation_setup.generative.flowedit import read as R
    from arena_simulation_setup.generative.flowedit.edit import open_site, write_costmap
    from arena_simulation_setup.generative.flowedit.generate import front_angle, resolve_footprints
    from arena_simulation_setup.metrics.use_points import line_slots

    site = open_site(root, None if (root / "edits.yaml").is_file() else scenario)
    write_costmap(site, root)
    graph = R.read_graph(site.graph)
    floor = R._floor(site.root, site.world, graph)
    level = site.world.levels[floor.level_id]
    doc = yaml.safe_load((root / "map" / f"{floor.level_id}.yaml").read_text())
    with Image.open(root / "map" / doc["image"]) as im:
        occupied = np.asarray(im.convert("L"))[::-1] < 128
    exterior = {d.name for d in level.exterior_doors()}
    gated = {name.partition(":")[2] for name, locked in graph.gated.items() if locked}
    doors = [{"name": d.name, "a": (d.start.x, d.start.y), "b": (d.end.x, d.end.y), "exterior": d.name in exterior, "locked": d.name in gated} for d in level.doors]
    rooms = {z["name"]: np.asarray(s.exterior.coords) for z in floor.zones if (s := floor.shape(z["name"])) is not None and not s.is_empty}
    spots = {}
    for name, t in sorted(graph.objects.items()):
        if not t.satisfies:
            continue
        resolve_footprints(site, [t.model])
        facing = t.yaw + front_angle(site.root, t.model)
        params = {k: float(v) for k, v in ((t.formation or {}).get("params") or {}).items()}
        spots[name] = [tuple(p) for p in line_slots(t.x, t.y, facing - math.pi, params, 4)]
    needs = {name: sorted(t.satisfies) for name, t in graph.objects.items() if t.satisfies}
    return {"name": root.name, "occupied": occupied, "res": float(doc["resolution"]), "origin": (float(doc["origin"][0]), float(doc["origin"][1])), "doors": doors, "rooms": rooms, "spots": spots, "needs": needs}


class Plane:
    """The robot's free space of a world as a graph of `GRID_M` cells with the planner's costs."""

    def __init__(self, f: Mapping[str, Any], closed: Sequence[tuple[float, float, float]] = ()) -> None:
        import scipy.sparse as sp
        from scipy import ndimage as ndi

        occ, res, (ox, oy) = f["occupied"].copy(), f["res"], f["origin"]
        self.fine, self.fine_res, self.origin = occ, res, (ox, oy)
        k = max(1, round(GRID_M / res))
        h, w = occ.shape[0] // k * k, occ.shape[1] // k * k
        self.ob = occ[:h, :w].reshape(h // k, k, w // k, k).any((1, 3))
        self.res = res * k
        # distance to the obstacle pixels of the fine map, at each coarse cell's centre
        d = ndi.distance_transform_edt(~occ) * res
        self.clear = d
        dist = d[k // 2 : h : k, k // 2 : w : k][: self.ob.shape[0], : self.ob.shape[1]]
        ys, xs = np.mgrid[0 : self.ob.shape[0], 0 : self.ob.shape[1]]
        self.x, self.y = ox + (xs + 0.5) * self.res, oy + (ys + 0.5) * self.res
        self.trav = (~self.ob) & (dist > INSCRIBED_M)
        self.dist = dist
        cost = np.where((dist <= INFLATION_M), np.floor(252.0 * np.exp(-COST_SCALING * (dist - INSCRIBED_M))), 0.0)
        factor = 1.0 + COST_WEIGHT * np.clip(cost, 0, 252)
        ids: np.ndarray = np.full(self.trav.shape, -1)
        ids[self.trav] = np.arange(int(self.trav.sum()))
        rows, cols, vals = [], [], []
        ny, nx = ids.shape
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = (slice(0, ny - di), slice(max(0, -dj), nx - max(0, dj)))
            b = (slice(di, ny), slice(max(0, dj), nx - max(0, -dj)))
            ok = (ids[a] >= 0) & (ids[b] >= 0)
            rows.append(ids[a][ok])
            cols.append(ids[b][ok])
            vals.append(self.res * math.hypot(di, dj) * (factor[a][ok] + factor[b][ok]) / 2)
        n = int(self.trav.sum())
        self.ids = ids
        self.rc = np.argwhere(self.trav)
        self.xy = np.column_stack([self.x[self.trav], self.y[self.trav]])
        r, c, v = map(np.concatenate, (rows, cols, vals))
        self.graph = sp.coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()

    def node(self, xy: Sequence[float]) -> int:
        return int(np.argmin(((self.xy - np.asarray(xy)) ** 2).sum(1)))

    def routes(self, source: int, closed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Cost to and predecessor of every node from `source`, the nodes of `closed` (a mask) left out."""
        import scipy.sparse as sp
        from scipy.sparse.csgraph import dijkstra

        g = self.graph
        if closed is not None:
            keep = sp.diags((~closed).astype(float))
            g = (keep @ g @ keep).tocsr()
            g.eliminate_zeros()
        return dijkstra(g, directed=True, indices=source, return_predecessors=True)

    def path(self, pred: np.ndarray, source: int, target: int) -> np.ndarray | None:
        out = [target]
        while out[-1] != source:
            p = pred[out[-1]]
            if p < 0:
                return None
            out.append(int(p))
        return np.array(out[::-1])

    def least_clear(self, xy: np.ndarray, ends: float = ENDS_M) -> float:
        along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        inner = xy[(along >= ends) & (along <= along[-1] - ends)]
        inner = inner if len(inner) else xy
        col = np.clip(((inner[:, 0] - self.origin[0]) / self.fine_res).astype(int), 0, self.clear.shape[1] - 1)
        row = np.clip(((inner[:, 1] - self.origin[1]) / self.fine_res).astype(int), 0, self.clear.shape[0] - 1)
        return float(self.clear[row, col].min())


def length(xy: np.ndarray) -> float:
    return float(np.hypot(*np.diff(xy, axis=0).T).sum())


def apart(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.spatial.distance import directed_hausdorff

    return float(max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0]))


def wall_mask(p: Plane, rooms: Mapping[str, np.ndarray]) -> np.ndarray:
    """The obstacle cells that are walls: connected obstacle components not wholly inside one room."""
    import shapely
    from scipy import ndimage as ndi

    labels, n = cast(tuple[np.ndarray, int], ndi.label(p.ob, structure=np.ones((3, 3))))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    rr, cc = np.nonzero(p.ob)
    drop = np.zeros(n + 1, dtype=bool)
    for coords in rooms.values():
        inner = shapely.Polygon(coords).buffer(0).buffer(-FURNITURE_MARGIN_M)
        if inner.is_empty:
            continue
        inside = shapely.contains_xy(inner, p.x[rr, cc], p.y[rr, cc])
        counts = np.bincount(labels[rr[inside], cc[inside]], minlength=n + 1)
        drop |= (counts > 0) & (counts == sizes)
    return p.ob & ~drop[labels]


def around(p: Plane, walls: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """The wall area between two routes with the same ends [m2]."""
    from PIL import Image, ImageDraw

    ring = np.vstack([a, b[::-1]])
    ij = np.column_stack([(ring[:, 0] - p.origin[0]) / p.res, (ring[:, 1] - p.origin[1]) / p.res])
    im = Image.new("L", (p.ob.shape[1], p.ob.shape[0]))
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in ij], fill=1)
    return float(((np.asarray(im) > 0) & walls).sum() * p.res**2)


def endpoints(f: Mapping[str, Any], p: Plane) -> list[tuple[str, tuple[float, float]]]:
    """One endpoint per room, as the route screen (CLOSED_LOOP_RULE.md) places them: the robot cell nearest the room's
    representative point that keeps clear of obstacles, doors and the spots people queue at."""
    import shapely

    pts = shapely.points(p.xy)
    ok = p.dist[p.trav] >= EP_OBSTACLE
    for d in f["doors"]:
        ok &= shapely.distance(pts, shapely.LineString([d["a"], d["b"]])) >= (EP_EXTERIOR if d["exterior"] else EP_DOOR)
    for group in f["spots"].values():
        for x, y in group:
            ok &= np.hypot(p.xy[:, 0] - x, p.xy[:, 1] - y) >= EP_SPOT
    out = []
    for name, coords in sorted(f["rooms"].items()):
        poly = shapely.Polygon(coords).buffer(0)
        if poly.area < ROOM_M2:
            continue
        keep = np.flatnonzero(ok & shapely.contains_xy(poly, p.xy[:, 0], p.xy[:, 1]))
        if not len(keep):
            continue
        rp = poly.representative_point()
        d = np.hypot(p.xy[keep, 0] - rp.x, p.xy[keep, 1] - rp.y)
        k = keep[np.lexsort((p.xy[keep, 1], p.xy[keep, 0], d.round(6)))[0]]
        out.append((name, (float(p.xy[k, 0]), float(p.xy[k, 1]))))
    return out


def pairs(f: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every pair of endpoints `PAIR_M` apart by the robot's route, with its second way when it has a real one."""
    p = Plane(f)
    walls = wall_mask(p, f["rooms"])
    eps = endpoints(f, p)
    nodes = [p.node(xy) for _, xy in eps]
    out = []
    for i, (room, xy) in enumerate(eps):
        cost, pred = p.routes(nodes[i])
        for j in range(i + 1, len(eps)):
            if not np.isfinite(cost[nodes[j]]):
                continue
            first = p.xy[p.path(pred, nodes[i], nodes[j])]
            size = length(first)
            if not PAIR_M[0] <= size <= PAIR_M[1]:
                continue
            row: dict[str, Any] = {"a": room, "b": eps[j][0], "A": xy, "B": eps[j][1], "length": round(size, 2), "clear": round(p.least_clear(first), 3), "second": None}
            out.append(row)
            if row["clear"] < FITS_M:
                continue
            along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(first, axis=0).T))]
            best = None
            for share, radius in ((s, r) for s in CLOSE_AT for r in CLOSE_M):
                c = first[int(np.searchsorted(along, share * size))]
                mask = ((p.xy - c) ** 2).sum(1) <= radius**2
                if mask[nodes[i]] or mask[nodes[j]]:
                    continue
                cost2, pred2 = p.routes(nodes[i], mask)
                if not np.isfinite(cost2[nodes[j]]):
                    continue
                second = p.xy[p.path(pred2, nodes[i], nodes[j])]
                size2, h = length(second), apart(first, second)
                if size2 > RATIO * size or h < APART_M or p.least_clear(second) < FITS_M:
                    continue
                area = around(p, walls, first, second)
                if area < AROUND_M2:
                    continue
                extra = float(cost2[nodes[j]] - cost[nodes[j]])
                if best is None or extra < best["extra"]:
                    best = {"close": [round(float(c[0]), 3), round(float(c[1]), 3), radius], "length": round(size2, 2), "extra": round(extra, 2), "apart": round(h, 2), "around_m2": round(area, 2), "clear": round(p.least_clear(second), 3), "route": second.round(2).tolist()}
            row["second"] = best
            row["route"] = first.round(2).tolist()
    return out


def summary(f: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["second"]]
    share = len(ok) / max(1, len(rows))
    ties = sum(r["second"]["extra"] <= TIE_M for r in ok)
    return {
        "world": f["name"],
        "pass": share >= SHARE and len(ok) >= PAIRS and ties >= TIES,
        "pairs": len(rows),
        "second_way": len(ok),
        "share": round(share, 3),
        "ties": ties,
        "rooms_in_pairs": len({r[k] for r in ok for k in ("a", "b")}),
        "first_way_too_narrow": sum(r["clear"] < FITS_M for r in rows),
        "needs": {n: sum(n in v for v in f["needs"].values()) for n in sorted({n for v in f["needs"].values() for n in v})},
    }


def _one(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    f = facts(root)
    rows = pairs(f)
    return summary(f, rows), rows


def main() -> int:
    """`python -m ...buildings.gate OUT.json WORLD...`: the gate of each world, its pairs into OUT.json."""
    import json
    import os
    import sys
    from multiprocessing import Pool

    out, roots = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    done = {}
    with Pool(min(int(os.environ.get("JOBS", 8)), len(roots))) as workers:
        for s, rows in workers.imap_unordered(_one, roots):
            print(json.dumps(s), flush=True)
            done[s["world"]] = {**s, "rows": rows}
    out.write_text(json.dumps(done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
