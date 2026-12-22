"""A floor plan of axis-parallel rooms, doors and furniture, written as an Arena world. From the Stage 2 worlds' `Plan`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import shapely
import shapely.affinity
import yaml
from shapely.geometry.base import BaseGeometry

HALF = math.pi / 2
#: zones keep this from the wall line, so two zones meet in a seam twice as wide [m]
INSET_M = 0.025
MIN_DOOR_M = 1.6
THROAT_M = 0.95

#: footprint of the furniture in its own frame: x from, to; y from, to [m]
MODELS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "Office/SM_BookcaseA": ((-0.2, 0.22), (-0.92, 0.92)),
    "Office/Table_B": ((-0.45, 0.45), (-1.0, 1.0)),
    "Office/Table_Round": ((-0.62, 0.62), (-0.62, 0.62)),
    "Office/SM_SecretaryDeskA": ((-0.4, 0.4), (-1.4, 1.4)),
    "Hospital/Reception_Counter": ((-0.87, 0.87), (-0.68, 0.68)),
    "Hospital/Lab_Bench": ((-0.81, 0.81), (-0.39, 0.39)),
    "Hospital/SM_HospitalBed_02d": ((-0.55, 0.55), (-1.11, 1.11)),
}


def footprint(model: str, x: float, y: float, yaw: float) -> shapely.Polygon:
    (x0, x1), (y0, y1) = MODELS[model]
    return shapely.affinity.translate(shapely.affinity.rotate(shapely.box(x0, y0, x1, y1), yaw, origin=(0, 0), use_radians=True), x, y)


def _dump(doc: Any) -> str:  # noqa: ANN401 - YAML
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=200)


class Plan:
    def __init__(self, name: str, family: str, about: dict[str, Any]) -> None:
        self.name, self.family, self.about = name, family, about
        self.zones: list[dict[str, Any]] = []
        self.doors: list[dict[str, Any]] = []
        self.objects: list[dict[str, Any]] = []
        #: the objects with a need, as the `demand` scenario writes them
        self.demand: list[dict[str, Any]] = []

    def room(self, name: str, x0: float, y0: float, x1: float, y1: float, purpose: str = "work", *, walled: bool = True) -> None:
        self.zones.append({"name": name, "rect": [round(v, 3) for v in (x0, y0, x1, y1)], "purpose": purpose, "walled": walled})

    def hdoor(self, name: str, x: float, y: float, w: float, *, entrance: bool = False) -> None:
        self.doors.append({"name": name, "span": [[round(x - w / 2, 3), round(y, 3)], [round(x + w / 2, 3), round(y, 3)]], "entrance": entrance})

    def vdoor(self, name: str, x: float, y: float, w: float, *, entrance: bool = False) -> None:
        self.doors.append({"name": name, "span": [[round(x, 3), round(y - w / 2, 3)], [round(x, 3), round(y + w / 2, 3)]], "entrance": entrance})

    def obj(self, name: str, model: str, x: float, y: float, yaw: float = 0.0) -> None:
        self.objects.append({"name": name, "model": model, "pose": [round(x, 3), round(y, 3), round(yaw, 5)]})

    def floor(self) -> BaseGeometry:
        return shapely.unary_union([shapely.box(*z["rect"]) for z in self.zones])

    def walls(self) -> list[list[list[float]]]:
        net = shapely.unary_union([self.floor().boundary] + [shapely.box(*z["rect"]).boundary for z in self.zones if z["walled"]])
        if self.doors:
            net = net.difference(shapely.unary_union([shapely.LineString(d["span"]).buffer(0.02, cap_style="flat") for d in self.doors]))
        merged = net if isinstance(net, shapely.LineString) else shapely.line_merge(net)
        out = []
        for part in getattr(merged, "geoms", [merged]):
            path = [[round(x, 3), round(y, 3)] for x, y in shapely.simplify(part, 0.001).coords]
            if shapely.LineString(path).length >= 0.05:
                out.append(path)
        return out

    def notes(self) -> list[str]:
        """What is wrong with the plan, empty when nothing is."""
        out = []
        polys = [(z["name"], shapely.box(*z["rect"])) for z in self.zones]
        for i, (a, pa) in enumerate(polys):
            out += [f"zones {a} and {b} overlap" for b, pb in polys[i + 1 :] if pa.intersection(pb).area > 1e-6]
        lines = shapely.unary_union([p.boundary for _, p in polys])
        spans = [(d["name"], shapely.LineString(d["span"])) for d in self.doors]
        for i, (name, span) in enumerate(spans):
            if span.length < MIN_DOOR_M - 1e-3:
                out.append(f"door {name} is {span.length:.2f} m wide")
            if lines.buffer(0.03).intersection(span).length < span.length - 1e-3:
                out.append(f"door {name} is off the zone lines")
            out += [f"doors {name} and {other} are {span.distance(o):.2f} m apart" for other, o in spans[i + 1 :] if span.distance(o) < 0.5]
        walls, floor = shapely.MultiLineString(self.walls()), self.floor().buffer(-0.01)
        placed: list[tuple[str, shapely.Polygon]] = []
        for o in self.objects:
            fp = footprint(o["model"], *o["pose"])
            if not floor.contains(fp) or fp.buffer(-0.01).intersects(walls):
                out.append(f"object {o['name']} crosses a wall")
            out += [f"object {o['name']} is {fp.distance(s):.2f} m from door {d}" for d, s in spans if fp.distance(s) < THROAT_M - 1e-3]
            out += [f"object {o['name']} overlaps {n}" for n, p in placed if fp.intersection(p).area > 1e-4]
            placed.append((o["name"], fp))
        return out

    def world_doc(self) -> dict[str, Any]:
        i = INSET_M
        zones = [{"name": z["name"], "polygon": [[round(v, 4) for v in p] for p in ((x1 - i, y0 + i), (x0 + i, y0 + i), (x0 + i, y1 - i), (x1 - i, y1 - i))]} for z in self.zones for x0, y0, x1, y1 in [z["rect"]]]
        return {"format": "arena-world/2", "levels": [{"id": "0", "zones": zones, "walls": [{"path": p} for p in self.walls()], "doors": [{"name": d["name"], "span": d["span"]} for d in self.doors], "objects": [dict(o) for o in self.objects]}]}

    def write(self, out: Path, scenario: dict[str, Any], files: dict[str, str]) -> Path:
        """Write the world under `out`, with the `demand` scenario and its other `files`."""
        root = out / self.name
        (root / "scenarios" / "demand").mkdir(parents=True, exist_ok=True)
        (root / "map").mkdir(exist_ok=True)
        (root / "world.yaml").write_text(_dump(self.world_doc()))
        ents = [{"id": f"room:{z['name']}", "props": {"description": z["name"].replace("_", " ")}} for z in self.zones]
        ents += [{"id": f"purpose:{p}"} for p in sorted({z["purpose"] for z in self.zones})] + [{"id": "floor:0"}]
        ents += [{"id": f"door:{d['name']}"} for d in self.doors] + [{"id": f"obj:{o['name']}"} for o in self.objects]
        facts = [{"subject": f"room:{z['name']}", "verb": "has_purpose", "object": f"purpose:{z['purpose']}"} for z in self.zones]
        (root / "kg.yaml").write_text(_dump({"format": "arena-kg/1", "uses": ["core@2", "space@1"], "entities": ents, "facts": facts, "constraints": []}))
        (root / "plan.yaml").write_text(_dump({"family": self.family, **self.about, "zones": self.zones, "doors": self.doors}))
        (root / "scenarios" / "demand" / "scenario.yaml").write_text("format: arena-scenario/2\n# FLOWEDIT demand: the objects people seek. Their dwell is in visitor.yaml.\n" + _dump({**scenario, "objects": self.demand}))
        for name, text in files.items():
            (root / "scenarios" / "demand" / name).write_text(text)
        return root
