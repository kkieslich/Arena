"""Draw the Stage 2 buildings of `rule.md`: every number from a seed that is the rule's own sha256.

`python -m arena_simulation_setup.generative.flowedit.buildings.draw OUT [--rule rule.md] [--seed dev] [--only NAME ...]`"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs
import yaml

from .plan import HALF, MIN_DOOR_M, THROAT_M, Plan

if TYPE_CHECKING:
    from ..build import Duration

RULE = Path(__file__).with_name("rule.md")
CROWD = Path(__file__).with_name("crowd.yaml")
Range = tuple[float, float]
MAX_ATTEMPTS = 60
WORK_ROOMS, AREA_M2 = (8, 24), (500.0, 1800.0)
ENTRANCE_M, DOOR_MAX_M, DOOR_INSET_M = 2.2, 2.0, 1.0
BLOCK_ROOM_M: Range = (5.0, 7.0)
LOUNGE_P, FIRE_DOOR_P, SECOND_ENTRANCE_P, CORRIDOR_P = 0.5, 0.5, 0.5, 0.6
SPREAD_M = 10.0


@attrs.frozen
class Family:
    name: str
    nh: tuple[int, int]
    nv: tuple[int, int]
    corridor: Range
    block_w: Range
    block_d: Range
    side_d: Range
    side_w: Range
    block: str
    side: str
    #: need class and how many objects, from-to
    needs: tuple[tuple[str, int, int], ...]


FAMILIES = {
    f.name: f
    for f in (
        Family("office", (2, 2), (3, 4), (2.6, 3.0), (9, 13), (7, 9), (5.0, 6.5), (6, 9), "meeting", "office", (("fountain", 3, 3), ("coffee", 2, 3), ("printer", 2, 3))),
        Family("clinic", (2, 2), (3, 3), (2.8, 3.2), (11, 15), (7, 9), (5.5, 6.5), (6, 8), "treatment", "patient", (("fountain", 3, 3), ("coffee", 2, 3), ("toilet", 2, 2))),
        Family("hospital", (2, 2), (3, 4), (2.8, 3.2), (12, 16), (6, 8), (5.5, 6.5), (6, 8), "treatment", "ward", (("fountain", 3, 3), ("coffee", 2, 3), ("toilet", 2, 2))),
        Family("school", (2, 2), (2, 3), (3.0, 3.6), (11, 16), (9, 12), (6.5, 8.0), (7, 9), "courtyard", "classroom", (("fountain", 3, 3), ("snack", 2, 3), ("toilet", 2, 2))),
        Family("university", (3, 3), (2, 3), (2.6, 3.0), (10, 14), (6, 8), (5.0, 6.5), (6, 9), "seminar", "office", (("fountain", 3, 3), ("coffee", 2, 3), ("printer", 2, 3))),
        Family("library", (2, 3), (3, 3), (3.0, 3.6), (7, 10), (5, 7), (5.0, 7.0), (7, 10), "study", "reading", (("fountain", 3, 3), ("printer", 2, 3), ("snack", 2, 3))),
        Family("station", (3, 3), (3, 4), (3.6, 4.4), (7, 11), (5, 6), (5.0, 6.0), (7, 10), "shop", "service", (("ticket", 3, 3), ("snack", 3, 3), ("fountain", 2, 2))),
        Family("food_court", (2, 3), (3, 4), (3.2, 4.0), (6, 9), (5, 7), (5.0, 6.0), (7, 10), "kitchen", "shop", (("snack", 3, 3), ("coffee", 3, 3), ("toilet", 2, 2))),
    )
}
#: the model of each class's objects. The washbasin stands for its washroom: people take turns one by one at a model they can sit on
MODEL = {"fountain": "Office/Water_Cooler", "coffee": "Office/Water_Cooler", "printer": "Office/SM_Printer", "snack": "Office/SM_DrinksMachine", "ticket": "Office/SM_DrinksMachine", "toilet": "Office/SM_Washbasin"}
MEDICAL = {"fountain": "Hospital/SM_WaterDispenser_01a", "coffee": "Hospital/SM_WaterDispenser_01a"}


class Invalid(Exception):
    """An attempt that is not a valid building, for a reason of its own geometry."""


def pool(seed: str) -> list[tuple[str, int]]:
    """The families and copies in the pool's order."""
    out = []
    for copy in (1, 2):
        names = sorted(FAMILIES)
        random.Random(f"{seed}:order:{copy}").shuffle(names)
        out += [(n, copy) for n in names]
    return out


def _furnish(p: Plan, name: str, rect: tuple[float, float, float, float], door_side: str) -> None:
    """The furniture of a room, against the wall away from its door (`door_side` n or s)."""
    x0, y0, x1, y1 = rect
    mid, far = (x0 + x1) / 2, (y0 if door_side == "n" else y1)
    inward = 1.0 if door_side == "n" else -1.0
    kind = name.rsplit("_", 1)[0]
    if kind in ("office", "seminar", "meeting", "service"):
        if kind in ("seminar", "meeting"):
            p.obj(f"{name}_table", "Office/Table_B", mid, (y0 + y1) / 2 - inward * 0.6, HALF)
        else:
            p.obj(f"{name}_desk", "Office/SM_SecretaryDeskA", mid, far + inward * 0.8, HALF)
    elif kind in ("patient", "ward"):
        p.obj(f"{name}_bed", "Hospital/SM_HospitalBed_02d", x0 + 1.4, far + inward * 1.6)
    elif kind in ("treatment", "kitchen"):
        p.obj(f"{name}_bench", "Hospital/Lab_Bench", mid, far + inward * 0.8)
    elif kind == "classroom":
        for k in (1, 2):
            p.obj(f"{name}_table_{k}", "Office/Table_B", x0 + (x1 - x0) * k / 3, far + inward * 2.0)
    elif kind in ("reading", "shop"):
        for k in range(2):
            p.obj(f"{name}_shelf_{k + 1}", "Office/SM_BookcaseA", mid + (k - 0.5) * 1.9, far + inward * 0.35, inward * HALF)
    elif kind == "study":
        p.obj(f"{name}_table", "Office/Table_Round", mid, far + inward * 1.2)
    elif kind == "lounge":
        p.obj(f"{name}_table", "Office/Table_Round", x0 + 1.1, (y0 + y1) / 2)


def _door_x(rng: random.Random, x0: float, x1: float, w: float, seams: list[float], what: str) -> float:
    """The middle of a door of width `w` in x0-x1, clear of the corners and the corridor's seams."""
    reach = w / 2 + DOOR_INSET_M
    if x1 - x0 < 2 * reach:
        raise Invalid(f"{what}: no room for its door")
    for _ in range(40):
        x = rng.uniform(x0 + reach, x1 - reach)
        if all(abs(x - s) >= reach for s in seams):
            return x
    raise Invalid(f"{what}: every door spot lies at a seam")


def layout(family: Family, name: str, rng: random.Random) -> Plan:
    """The rooms, doors and furniture of one building."""

    def u(r: Range) -> float:
        return round(rng.uniform(*r), 2)

    nh, nv, cw, side_d = rng.randint(*family.nh), rng.randint(*family.nv), u(family.corridor), u(family.side_d)
    widths, depths = [u(family.block_w) for _ in range(nv - 1)], [u(family.block_d) for _ in range(nh - 1)]
    door_w = lambda: round(rng.uniform(MIN_DOOR_M, DOOR_MAX_M), 2)  # noqa: E731
    vx = [0.0]
    for w in widths:
        vx.append(round(vx[-1] + cw + w, 3))
    W = round(vx[-1] + cw, 3)
    hy = [side_d]
    for d in depths:
        hy.append(round(hy[-1] + cw + d, 3))
    top = round(hy[-1] + cw, 3)
    H = round(top + side_d, 3)
    p = Plan(name, family.name, {"corridors_ew": nh, "corridors_ns": nv, "corridor_m": cw, "blocks_m": [widths, depths], "side_rooms_m": side_d, "size_m": [W, H]})

    edges = [*vx[:-1], W]
    seams = edges[1:-1]
    for i, y in enumerate(hy):
        for k in range(len(edges) - 1):
            p.room(f"corridor_{'abc'[i]}{k + 1}", edges[k], y, edges[k + 1], y + cw, "transit", walled=False)
    for r in range(nh - 1):
        y0, y1 = hy[r] + cw, hy[r + 1]
        for k, x in enumerate(vx):
            fire = 0 < k < nv - 1 and rng.random() < FIRE_DOOR_P
            p.room(f"passage_{k + 1}{'abc'[r]}", x, y0, x + cw, y1, "transit", walled=fire)
            if fire:
                w = round(min(DOOR_MAX_M, cw - 0.6), 2)
                p.hdoor(f"passage_{k + 1}{'abc'[r]}_south", x + cw / 2, y0, w)
                p.hdoor(f"passage_{k + 1}{'abc'[r]}_north", x + cw / 2, y1, w)

    count = 0
    for r in range(nh - 1):
        y0, y1 = hy[r] + cw, hy[r + 1]
        for k, bw in enumerate(widths):
            if family.block == "courtyard":
                continue
            n = max(1, round(bw / rng.uniform(*BLOCK_ROOM_M)))
            for j in range(n):
                a, b = round(vx[k] + cw + bw * j / n, 3), round(vx[k] + cw + bw * (j + 1) / n, 3)
                count += 1
                lounge = j == 0 and rng.random() < LOUNGE_P
                room = f"{'lounge' if lounge else family.block}_{count}"
                p.room(room, a, y0, b, y1, "break" if lounge else "work")
                sides = "sn" if lounge else rng.choice("sn")
                for s in sides:
                    w = door_w()
                    p.hdoor(f"{room}_door{'_' + s if lounge else ''}", _door_x(rng, a, b, w, [], room), y0 if s == "s" else y1, w)
                _furnish(p, room, (a, y0, b, y1), sides[0])

    wc = any(c == "toilet" for c, _, _ in family.needs)
    count = 0
    for side, (y0, y1, yd) in (("s", (0.0, side_d, side_d)), ("n", (top, H, top))):
        n = max(2, round(W / rng.uniform(*family.side_w)))
        washroom = rng.randrange(n) if wc else -1
        for j in range(n):
            a, b = round(W * j / n, 3), round(W * (j + 1) / n, 3)
            count += 1
            room = f"wc_{side}" if j == washroom else f"{family.side}_{count}"
            p.room(room, a, y0, b, y1, "break" if j == washroom else "work")
            w = door_w()
            p.hdoor(f"{room}_door", _door_x(rng, a, b, w, seams, room), yd, w)
            if j != washroom:
                _furnish(p, room, (a, y0, b, y1), "n" if side == "s" else "s")

    ends = [(i, s) for i in range(nh) for s in "we"]
    rng.shuffle(ends)
    for k, (i, s) in enumerate(ends[: 1 + (rng.random() < SECOND_ENTRANCE_P)]):
        p.vdoor(f"entrance_{k + 1}", 0.0 if s == "w" else W, hy[i] + cw / 2, ENTRANCE_M, entrance=True)
    return p


def _dwell(d: Duration | None) -> dict[str, float]:
    """A class's dwell as the mapping a sequence step takes: a bare number is its mean."""
    if d is None:
        return {}
    return {"mean": float(d)} if isinstance(d, (int, float)) else {k: float(v) for k, v in d.items()}


def visitor(classes: list[str]) -> str:
    """The agent type that gives the objects their dwell, as `flowedit build` reads it. The reader draws its own people."""
    from ..prefill import load_classes

    table = load_classes()
    steps = {}
    for c in classes:
        block = table[c].block or {}
        steps[c] = {"target": block["type"], "interaction": "QUEUE_USE", "duration": _dwell(table[c].dwell), "satisfies": dict(block["satisfies"])}
    needs = {need: {"initial": {"mean": 60.0}, "decay_rate": {"mean": 0.1}} for c in classes for need in (table[c].block or {})["satisfies"]}
    doc = {"name": "visitor", "mode": "behavior_tree", "extends": "adult", "needs": needs, "utility_weights": dict.fromkeys(needs, 1.0), "initial_sequence": "use", "sequences": {"use": {"steps": steps, "then": "use"}}}
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=200)


def place(p: Plan, family: Family, root: Path, rng: random.Random) -> None:
    """The objects with a need, against walls by FLOWEDIT's own placement and refusals, at least `THROAT_M` from every door,
    into `p.demand`."""
    import shapely

    from ..edit import EditType, apply, open_site
    from ..generate import Spots, _edit_refusal, footprint, resolve_footprints
    from ..prefill import load_classes

    table = load_classes()
    site = open_site(root, "demand")
    level_id = next(iter(site.world.levels))
    rooms = {z["name"]: z for z in p.zones}
    lounges = sorted(n for n in rooms if n.startswith("lounge"))
    doors = shapely.union_all([shapely.LineString(d["span"]) for d in p.doors])
    corridors = sorted(n for n in rooms if n.startswith(("corridor", "passage")))
    for cls, low, high in family.needs:
        block, dwell = table[cls].block or {}, _dwell(table[cls].dwell)
        model = (MEDICAL if family.name in ("clinic", "hospital", "school") else {}).get(cls, MODEL[cls])
        resolve_footprints(site, [model])
        spots_here: list[tuple[float, float]] = []
        for k in range(rng.randint(low, high)):
            name = f"{block['type']}_{k + 1}"
            params = {"model": model, "level": level_id, **{key: block[key] for key in ("type", "capacity", "satisfies", "formation")}, "dwell": dwell}

            def fits(x: float, y: float, yaw: float, site: Any = site, name: str = name, params: dict[str, Any] = params) -> bool:  # noqa: ANN401
                if footprint(site.root, params["model"], x, y, yaw).distance(doors) < THROAT_M:
                    return False
                try:
                    return _edit_refusal(site, EditType.INSERT, f"obj:{name}", {**params, "x": x, "y": y, "yaw": yaw}, 1)[1] is None
                except ValueError:
                    return False

            spots = Spots(site, level_id)
            spot = None
            for tries in range(30):
                if cls == "toilet":
                    zone = f"wc_{'sn'[k]}"
                else:
                    zone = rng.choice(corridors if not lounges or rng.random() < CORRIDOR_P else lounges)
                z = next(z for z in spots.level.zones if z.name == zone)
                if cls == "toilet":
                    spot = _wc_spot(rooms[zone]["rect"], zone[-1], model)
                    spot = spot if fits(*spot) else None
                else:
                    spot = spots.against_wall(rng, model, z, lambda x, y: tries >= 20 or all(math.dist((x, y), s) >= SPREAD_M for s in spots_here), fits=fits)  # noqa: B023
                if spot is not None:
                    break
            if spot is None:
                raise Invalid(f"no spot for {name}")
            spots_here.append(spot[:2])
            site = apply(site, EditType.INSERT, f"obj:{name}", {**params, "x": spot[0], "y": spot[1], "yaw": spot[2]})
            p.demand.append({"name": name, "model": model, "pose": [round(v, 4) for v in spot], "humansim": {key: block[key] for key in ("type", "capacity", "satisfies", "formation")}})


def _wc_spot(rect: list[float], side: str, model: str) -> tuple[float, float, float]:
    """The middle of the wall across from the door, looking at the door."""
    x0, y0, x1, y1 = rect
    return (round((x0 + x1) / 2, 2), round(y0 + 0.12, 2), round(HALF, 4)) if side == "s" else (round((x0 + x1) / 2, 2), round(y1 - 0.12, 2), round(-HALF, 4))


def check(p: Plan, root: Path) -> list[str]:
    """Arena's own checks of the written world: geometry, doors, rooms, use points."""
    from arena_simulation_setup.metrics.use_points import check_scenario
    from arena_simulation_setup.tree.World.view import WorldView

    from ..edit import open_site

    view = WorldView(root)
    level = next(iter(view.load().levels.values()))
    out = []
    outer, meant = {d.name for d in level.exterior_doors()}, {d["name"] for d in p.doors if d["entrance"]}
    if outer != meant:
        out.append(f"outer doors {sorted(outer)}, meant {sorted(meant)}")
    if level.walled_doors():
        out.append(f"walls across doors {[d.name for d in level.walled_doors()]}")
    if (area := level.outside_reached(level.outside_walls())) > 0:
        out.append(f"the crowd reaches {area:.1f} m2 outside")
    out += [f"use point: {f}" for f in check_scenario(view, "demand")]
    open_site(root, "demand")
    return out


def draw(seed: str, family: Family, copy: int, out: Path) -> tuple[Path, dict[str, Any]]:
    """One building of the pool, written under `out`, and how it came about."""
    name = f"s2n_{family.name}_{copy}"
    refused = []
    for attempt in range(MAX_ATTEMPTS):
        rng = random.Random(f"{seed}:{family.name}:{copy}:{attempt}")
        try:
            p = layout(family, name, rng)
            notes = p.notes()
            work = sum(z["purpose"] == "work" for z in p.zones)
            area = p.floor().area
            if not WORK_ROOMS[0] <= work <= WORK_ROOMS[1]:
                notes.append(f"{work} work rooms")
            if not AREA_M2[0] <= area <= AREA_M2[1]:
                notes.append(f"{area:.0f} m2")
            if notes:
                raise Invalid("; ".join(notes[:3]))
            with tempfile.TemporaryDirectory() as tmp:
                files = {"visitor.yaml": visitor([c for c, _, _ in family.needs])}
                scenario = {"humans": [{"name": "visitor_1", "model": "Common/arenian", "pose": "corridor_a1", "agent": {"agent_type": "./visitor.yaml"}}]}
                empty = p.write(Path(tmp), scenario, files)
                place(p, family, empty, rng)
                root = p.write(Path(tmp), scenario, files)
                if notes := check(p, root):
                    raise Invalid("; ".join(notes[:3]))
                p.about.update(attempt=attempt, work_rooms=work, area_m2=round(area))
                final = out / name
                if final.exists():
                    shutil.rmtree(final)
                root = p.write(out, scenario, files)
            return root, {"name": name, "attempt": attempt, "work_rooms": work, "area_m2": round(area), "refused": refused, "needs": {c: sum(d["name"].startswith(b) for d in p.demand) for c, b in ((c, _type(c)) for c, _, _ in family.needs)}}
        except Invalid as exc:
            refused.append(f"{attempt}: {exc}")
    raise RuntimeError(f"{name}: no valid building in {MAX_ATTEMPTS} attempts, last {refused[-3:]}")


def _type(cls: str) -> str:
    from ..prefill import load_classes

    return (load_classes()[cls].block or {})["type"]


def _one(args: tuple[str, str, int, Path]) -> dict[str, Any]:
    seed, family, copy, out = args
    try:
        return draw(seed, FAMILIES[family], copy, out)[1]
    except Exception as exc:  # noqa: BLE001 - reported, the others go on
        return {"name": f"s2n_{family}_{copy}", "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    from multiprocessing import Pool

    ap = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--rule", type=Path, default=RULE)
    ap.add_argument("--seed", help="another seed than the rule's sha256 (`dev...` only: never part of the pool)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    sha = hashlib.sha256(a.rule.read_bytes()).hexdigest()
    if a.seed and not a.seed.startswith("dev"):
        ap.error("a seed of your own starts with `dev`")
    seed = a.seed or sha
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, f, c, a.out) for f, c in pool(seed) if not a.only or f"s2n_{f}_{c}" in a.only]
    with Pool(a.jobs) as workers:
        rows = workers.map(_one, jobs, chunksize=1)
    (a.out / "pool.json").write_text(json.dumps({"seed": seed, "rule_sha256": sha, "buildings": rows}, indent=1))
    for r in rows:
        print(json.dumps({k: v if k != "refused" else len(v) for k, v in r.items()}), flush=True)
    return 1 if any("error" in r for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
