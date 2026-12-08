"""Fit per-object `dwell` and `capacity` priors from pre-edit base-world interaction episodes (`by: visit_fitted`)."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs
import yaml

from .edit import DEMAND_SUFFIX, DEMAND_VERBS, DWELL_KEYS, EDITS, INERT, SEPARATOR, Edit, EditType

if TYPE_CHECKING:
    from arena_simulation_setup.kg import Scene, Value

VISIT_FIT_FORMAT = "flowedit-visit-fit/1"
ACCEPTED_FORMATS = (VISIT_FIT_FORMAT, "f1-fit/1")
VISIT_FITTED = "visit_fitted"
ZERO_LEAKAGE_ASSERTION = "every run is a base world at an outdated-map seed; no scored seed; no edited world"


@attrs.frozen
class ObjectVisitPrior:
    """Fitted or fallback `(dwell, capacity)` prior for one object."""

    dwell: float
    capacity: int
    by: str = VISIT_FITTED
    why: str = ""


@attrs.frozen
class ObjectVisitDetail:
    """Empirical summary statistics for one object across pre-edit base episodes."""

    uses: int
    dwell_mean: float
    dwell_median: float
    dwell_sd: float
    max_concurrent: int
    frames_queue_while_holding: int = 0
    censored_holds: int = 0
    runs: tuple[str, ...] = ()
    shrunk_from: float | None = None


@attrs.frozen
class EpisodeRef:
    """Metadata and parquet directory of one recorded base-world episode."""

    world: str
    seed: int
    stage: str
    topics_dir: Path


@attrs.frozen
class VisitFit:
    """Fitted `dwell` and `capacity` priors by base world and object name."""

    table: dict[str, dict[str, ObjectVisitPrior]]
    detail: dict[str, dict[str, ObjectVisitDetail]] = attrs.Factory(dict)
    runs: tuple[str, ...] = ()
    base_seeds: tuple[int, ...] = ()
    split: str = ""
    shrinkage_k: float = 0.0

    def for_world(self, world: str) -> dict[str, ObjectVisitPrior]:
        base = world.split(SEPARATOR, 1)[0]
        return dict(self.table.get(world) or self.table.get(base) or {})

    def to_dict(self) -> dict[str, Any]:
        table_out: dict[str, dict[str, dict[str, Any]]] = {}
        for world, objs in sorted(self.table.items()):
            table_out[world] = {}
            for obj, p in sorted(objs.items()):
                entry: dict[str, Any] = {"dwell": float(p.dwell), "capacity": int(p.capacity)}
                if p.by != VISIT_FITTED:
                    entry["by"] = p.by
                if p.why:
                    entry["why"] = p.why
                table_out[world][obj] = entry
        detail_out: dict[str, dict[str, dict[str, Any]]] = {}
        for world, objs in sorted(self.detail.items()):
            detail_out[world] = {}
            for obj, d in sorted(objs.items()):
                item: dict[str, Any] = {
                    "uses": int(d.uses),
                    "dwell_mean": float(d.dwell_mean),
                    "dwell_median": float(d.dwell_median),
                    "dwell_sd": float(d.dwell_sd),
                    "max_concurrent": int(d.max_concurrent),
                    "frames_queue_while_holding": int(d.frames_queue_while_holding),
                    "censored_holds": int(d.censored_holds),
                    "runs": list(d.runs),
                }
                if d.shrunk_from is not None:
                    item["shrunk_from"] = float(d.shrunk_from)
                detail_out[world][obj] = item
        out: dict[str, Any] = {
            "format": VISIT_FIT_FORMAT,
            "assertion": ZERO_LEAKAGE_ASSERTION,
            "base_seeds": list(self.base_seeds),
            "runs": list(self.runs),
            "table": table_out,
            "detail": detail_out,
        }
        if self.split:
            out["split"] = self.split
        if self.shrinkage_k > 0.0:
            out["shrinkage_k"] = float(self.shrinkage_k)
        return out


def _clean_obj_name(raw: Any) -> str:  # noqa: ANN401 - parquet/YAML value
    text = str(raw)
    if "/" in text:
        text = text.split("/", 1)[1]
    if text.startswith("obj:"):
        text = text.partition(":")[2]
    return text


def max_concurrent_intervals(intervals: Sequence[tuple[int, int]]) -> int:
    """Peak simultaneous active holds; same-timestamp handovers (`end == start`) do not overlap."""
    if not intervals:
        return 0
    marks = sorted([*((int(a), 1) for a, _ in intervals), *((int(b), -1) for _, b in intervals)], key=lambda m: (m[0], m[1]))
    cur = 0
    best = 0
    for _, delta in marks:
        cur += delta
        if cur > best:
            best = cur
    return best


def parse_stage(stage: str) -> tuple[str, int]:
    """Split `<world>__s<seed>` into `(world, seed)`."""
    world, sep, seed_txt = stage.rpartition("__s")
    if not sep or not world or not seed_txt.lstrip("-").isdigit():
        raise ValueError(f"stage {stage!r} is not of the form '<world>__s<seed>'")
    return world, int(seed_txt)


def check_base_episodes(
    episodes: Sequence[EpisodeRef],
    *,
    base_worlds: Iterable[str] | None = None,
    base_seeds: Iterable[int] | None = None,
    scored_seeds: Iterable[int] = (),
    edited_worlds: Iterable[str] = (),
    strict_grid: bool = False,
) -> None:
    """Enforce zero post-edit leakage across all candidate fit episodes."""
    allowed_worlds = set(base_worlds) if base_worlds is not None else None
    allowed_seeds = set(base_seeds) if base_seeds is not None else None
    forbidden_seeds = set(scored_seeds)
    forbidden_worlds = set(edited_worlds)
    if allowed_seeds is not None and (overlap := sorted(allowed_seeds & forbidden_seeds)):
        raise ValueError(f"base_seeds overlap scored_seeds: {overlap}")
    seen: set[str] = set()
    for ep in episodes:
        if SEPARATOR in ep.world or ep.world in forbidden_worlds:
            raise ValueError(f"{ep.stage}: edited world {ep.world!r} is forbidden in pre-edit visit fitting")
        if allowed_worlds is not None and ep.world not in allowed_worlds:
            raise ValueError(f"{ep.stage}: world {ep.world!r} is outside allowed base_worlds {sorted(allowed_worlds)}")
        if ep.seed in forbidden_seeds:
            raise ValueError(f"{ep.stage}: seed {ep.seed} is a scored test seed and cannot be used for visit fitting")
        if allowed_seeds is not None and ep.seed not in allowed_seeds:
            raise ValueError(f"{ep.stage}: seed {ep.seed} is outside allowed base_seeds {sorted(allowed_seeds)}")
        stage_world = ep.stage.rpartition("__s")[0] if "__s" in ep.stage else ep.world
        if SEPARATOR in stage_world or stage_world in forbidden_worlds:
            raise ValueError(f"{ep.stage}: stage refers to edited world {stage_world!r}")
        if ep.stage in seen:
            raise ValueError(f"{ep.stage}: duplicate base episode stage")
        seen.add(ep.stage)
    if strict_grid:
        if allowed_worlds is None or allowed_seeds is None:
            raise ValueError("strict_grid requires both base_worlds and base_seeds")
        expected = {f"{w}__s{s}" for w in allowed_worlds for s in allowed_seeds}
        if seen != expected:
            missing = sorted(expected - seen)
            extra = sorted(seen - expected)
            raise ValueError(f"base episodes do not match base_worlds x base_seeds: missing={missing}, extra={extra}")


def discover_base_episodes(
    roots: Path | Sequence[Path],
    *,
    base_worlds: Iterable[str] | None = None,
    base_seeds: Iterable[int] | None = None,
    scored_seeds: Iterable[int] = (),
    edited_worlds: Iterable[str] = (),
    strict_grid: bool = False,
) -> list[EpisodeRef]:
    """Locate base-world episode directories under `roots` and validate zero post-edit leakage."""
    paths = [roots] if isinstance(roots, Path) else list(roots)
    allowed_worlds = set(base_worlds) if base_worlds is not None else None
    allowed_seeds = set(base_seeds) if base_seeds is not None else None
    found: list[EpisodeRef] = []
    for root in paths:
        ep_parent = root / "episodes" if (root / "episodes").is_dir() else root
        if not ep_parent.is_dir():
            raise FileNotFoundError(f"no episodes directory at {root}")
        for ep in sorted(p for p in ep_parent.iterdir() if p.is_dir()):
            meta_path = ep / f"{ep.name}.yaml"
            if not meta_path.is_file():
                meta_path = ep / "manifest.yaml"
            stage = ep.name
            if meta_path.is_file():
                doc = yaml.safe_load(meta_path.read_text()) or {}
                if doc.get("stage"):
                    stage = str(doc["stage"])
            if "__s" not in stage:
                continue
            world, seed = parse_stage(stage)
            if allowed_worlds is not None and world not in allowed_worlds:
                continue
            if allowed_seeds is not None and seed not in allowed_seeds:
                continue
            topics = ep / "topics" if (ep / "topics").is_dir() else ep
            if not (topics / "interactions.parquet").is_file() or not (topics / "interaction_events.parquet").is_file():
                continue
            found.append(EpisodeRef(world=world, seed=seed, stage=stage, topics_dir=topics))
    check_base_episodes(
        found,
        base_worlds=base_worlds,
        base_seeds=base_seeds,
        scored_seeds=scored_seeds,
        edited_worlds=edited_worlds,
        strict_grid=strict_grid,
    )
    return found


def fit_world_records(
    episodes: Sequence[tuple[str, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]],
    *,
    shrinkage_k: float = 0.0,
    min_uses: int = 1,
    category_priors: Mapping[str, tuple[float, int, str]] | None = None,
) -> tuple[dict[str, ObjectVisitPrior], dict[str, ObjectVisitDetail]]:
    """Fit per-object `(dwell, capacity)` priors for one base world from `(stage, interactions, events)` tuples."""
    if shrinkage_k < 0.0:
        raise ValueError(f"shrinkage_k must be >= 0, got {shrinkage_k}")
    if min_uses < 1:
        raise ValueError(f"min_uses must be >= 1, got {min_uses}")
    holds: dict[str, list[float]] = defaultdict(list)
    max_conc: dict[str, int] = defaultdict(int)
    queue_seen: dict[str, int] = defaultdict(int)
    censored: dict[str, int] = defaultdict(int)
    runs_of: dict[str, set[str]] = defaultdict(set)

    for stage, inter_rows, event_rows in episodes:
        obj_of: dict[Any, str] = {}
        queued_iids: set[Any] = set()
        for row in inter_rows:
            iid = row["interaction_id"]
            name = _clean_obj_name(row["object_id"])
            if iid in obj_of and obj_of[iid] != name:
                raise ValueError(f"{stage}: interaction {iid!r} names two objects ({obj_of[iid]!r} vs {name!r})")
            obj_of[iid] = name
            if bool(row.get("holding")) and len(row.get("queue") or ()) > 0:
                queued_iids.add(iid)
        for iid in queued_iids:
            queue_seen[obj_of[iid]] += 1

        open_holds: dict[tuple[Any, Any], int] = {}
        intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
        ordered_events = sorted(enumerate(event_rows), key=lambda pair: (int(pair[1]["time_ns"]), pair[0]))
        for _, ev in ordered_events:
            iid = ev["interaction_id"]
            obj = obj_of.get(iid)
            if obj is None:
                continue
            tns = int(ev["time_ns"])
            ename = str(ev["event_name"])
            runs_of[obj].add(stage)
            for part in ev.get("participants") or ():
                if ename == "HOLD_ONSET":
                    open_holds[(iid, part)] = tns
                elif ename in ("RELEASED", "INTERRUPTED") and (iid, part) in open_holds:
                    t0 = open_holds.pop((iid, part))
                    intervals[obj].append((t0, tns))
                    if ename == "RELEASED":
                        holds[obj].append((tns - t0) / 1e9)
        for obj, iv in intervals.items():
            conc = max_concurrent_intervals(iv)
            if conc > max_conc[obj]:
                max_conc[obj] = conc
        for iid, _ in open_holds:
            censored[obj_of[iid]] += 1

    all_objs = sorted(set(holds) | set(max_conc) | set(censored) | set(category_priors or {}))
    priors: dict[str, ObjectVisitPrior] = {}
    details: dict[str, ObjectVisitDetail] = {}
    for obj in all_objs:
        h = holds.get(obj, [])
        n = len(h)
        mc = int(max_conc.get(obj, 0))
        cat = (category_priors or {}).get(obj)
        if n >= min_uses:
            emp_mean = float(statistics.fmean(h))
            emp_med = float(statistics.median(h))
            emp_sd = float(statistics.pstdev(h)) if n > 1 else 0.0
            shrunk_from: float | None = None
            if shrinkage_k > 0.0 and cat is not None:
                w = n / (n + shrinkage_k)
                dwell_val = round(w * emp_mean + (1.0 - w) * float(cat[0]), 3)
                shrunk_from = float(cat[0])
                why = f"visits:n={n},shrink={cat[2]}(k={shrinkage_k:g})"
            else:
                dwell_val = round(emp_mean, 3)
                why = f"visits:n={n}"
            cap_val = max(1, mc)
            priors[obj] = ObjectVisitPrior(dwell=dwell_val, capacity=cap_val, by=VISIT_FITTED, why=why)
            details[obj] = ObjectVisitDetail(
                uses=n,
                dwell_mean=emp_mean,
                dwell_median=emp_med,
                dwell_sd=emp_sd,
                max_concurrent=mc,
                frames_queue_while_holding=int(queue_seen.get(obj, 0)),
                censored_holds=int(censored.get(obj, 0)),
                runs=tuple(sorted(runs_of.get(obj, ()))),
                shrunk_from=shrunk_from,
            )
        elif cat is not None:
            prior_dwell, prior_cap, cls_name = cat
            cap_val = max(1, mc) if mc > 0 else max(1, int(prior_cap))
            priors[obj] = ObjectVisitPrior(dwell=round(float(prior_dwell), 3), capacity=cap_val, by="class", why=f"fallback:{cls_name}(n={n})")
            if n > 0 or mc > 0 or obj in censored:
                emp_mean = float(statistics.fmean(h)) if n > 0 else 0.0
                emp_med = float(statistics.median(h)) if n > 0 else 0.0
                emp_sd = float(statistics.pstdev(h)) if n > 1 else 0.0
                details[obj] = ObjectVisitDetail(
                    uses=n,
                    dwell_mean=emp_mean,
                    dwell_median=emp_med,
                    dwell_sd=emp_sd,
                    max_concurrent=mc,
                    frames_queue_while_holding=int(queue_seen.get(obj, 0)),
                    censored_holds=int(censored.get(obj, 0)),
                    runs=tuple(sorted(runs_of.get(obj, ()))),
                    shrunk_from=float(prior_dwell),
                )
    return priors, details


def _read_parquet_rows(path: Path, columns: Sequence[str]) -> list[dict[str, Any]]:
    import polars as pl

    df = pl.read_parquet(path, columns=list(columns))
    return df.to_dicts()


def fit_episodes(
    episodes: Sequence[EpisodeRef],
    *,
    base_worlds: Iterable[str] | None = None,
    base_seeds: Iterable[int] | None = None,
    scored_seeds: Iterable[int] = (),
    edited_worlds: Iterable[str] = (),
    strict_grid: bool = False,
    shrinkage_k: float = 0.0,
    min_uses: int = 1,
    world_category_priors: Mapping[str, Mapping[str, tuple[float, int, str]]] | None = None,
    split: str = "",
) -> VisitFit:
    """Fit a `VisitFit` table across pre-edit base-world episodes after enforcing zero post-edit leakage."""
    check_base_episodes(
        episodes,
        base_worlds=base_worlds,
        base_seeds=base_seeds,
        scored_seeds=scored_seeds,
        edited_worlds=edited_worlds,
        strict_grid=strict_grid,
    )
    grouped: dict[str, list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]]] = defaultdict(list)
    for ep in episodes:
        inter = _read_parquet_rows(ep.topics_dir / "interactions.parquet", ("interaction_id", "object_id", "queue", "holding", "participants"))
        ev = _read_parquet_rows(ep.topics_dir / "interaction_events.parquet", ("time_ns", "interaction_id", "event_name", "participants"))
        grouped[ep.world].append((ep.stage, inter, ev))

    table: dict[str, dict[str, ObjectVisitPrior]] = {}
    detail: dict[str, dict[str, ObjectVisitDetail]] = {}
    for world in sorted(set(grouped) | set(world_category_priors or {})):
        p, d = fit_world_records(
            grouped.get(world, ()),
            shrinkage_k=shrinkage_k,
            min_uses=min_uses,
            category_priors=(world_category_priors or {}).get(world),
        )
        table[world] = p
        detail[world] = d
    seeds = tuple(sorted(set(base_seeds) if base_seeds is not None else {ep.seed for ep in episodes}))
    runs = tuple(sorted(ep.stage for ep in episodes))
    return VisitFit(table=table, detail=detail, runs=runs, base_seeds=seeds, split=split, shrinkage_k=shrinkage_k)


def load_visit_fit(path: Path) -> VisitFit:
    """Load a `flowedit-visit-fit/1` or `f1-fit/1` YAML/JSON file."""
    doc = yaml.safe_load(path.read_text()) or {}
    fmt = doc.get("format")
    if fmt not in ACCEPTED_FORMATS:
        raise ValueError(f"{path}: format: expected one of {list(ACCEPTED_FORMATS)}, got {fmt!r}")
    raw_detail = doc.get("detail") or {}
    table: dict[str, dict[str, ObjectVisitPrior]] = {}
    for world, objs in (doc.get("table") or {}).items():
        table[str(world)] = {}
        for obj, entry in (objs or {}).items():
            uses = ((raw_detail.get(world) or {}).get(obj) or {}).get("uses")
            default_why = f"visits:n={int(uses)}" if uses is not None else f"{path.name}#{obj}"
            table[str(world)][_clean_obj_name(obj)] = ObjectVisitPrior(
                dwell=float(entry["dwell"]),
                capacity=int(entry["capacity"]),
                by=str(entry.get("by", VISIT_FITTED)),
                why=str(entry.get("why") or default_why),
            )
    detail: dict[str, dict[str, ObjectVisitDetail]] = {}
    for world, objs in raw_detail.items():
        detail[str(world)] = {}
        for obj, d in (objs or {}).items():
            detail[str(world)][_clean_obj_name(obj)] = ObjectVisitDetail(
                uses=int(d.get("uses", 0)),
                dwell_mean=float(d.get("dwell_mean", 0.0)),
                dwell_median=float(d.get("dwell_median", 0.0)),
                dwell_sd=float(d.get("dwell_sd", 0.0)),
                max_concurrent=int(d.get("max_concurrent", 0)),
                frames_queue_while_holding=int(d.get("frames_queue_while_holding", 0)),
                censored_holds=int(d.get("censored_holds", 0)),
                runs=tuple(str(r) for r in (d.get("runs") or ())),
                shrunk_from=float(d["shrunk_from"]) if d.get("shrunk_from") is not None else None,
            )
    return VisitFit(
        table=table,
        detail=detail,
        runs=tuple(str(r) for r in (doc.get("runs") or ())),
        base_seeds=tuple(int(s) for s in (doc.get("base_seeds") or ())),
        split=str(doc.get("split", "")),
        shrinkage_k=float(doc.get("shrinkage_k", 0.0)),
    )


def save_visit_fit(fit: VisitFit, path: Path) -> None:
    """Write `fit` as JSON (`.json`) or YAML."""
    payload = fit.to_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(payload, indent=2) + "\n")
    else:
        path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _edit_decisions(scene: Scene, edits: Sequence[Edit], base_priors: Mapping[str, ObjectVisitPrior]) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Return `(edit_set, source_of)` so edit-modified attributes stay untouched and inserted copies inherit base priors."""
    edit_set: dict[str, set[str]] = defaultdict(set)
    inserted: list[str] = []
    for e in edits:
        if e.type == EditType.FUNCTION:
            if "capacity" in e.params:
                edit_set[e.target].add("capacity")
            if "dwell" in e.params:
                edit_set[e.target].add("dwell")
            if e.params.get("clear"):
                edit_set[e.target].update(("capacity", "dwell"))
        elif e.type == EditType.INSERT:
            inserted.append(e.target)
            if "capacity" in e.params:
                edit_set[e.target].add("capacity")
            if "dwell" in e.params:
                edit_set[e.target].add("dwell")
    for f in scene.facts:
        if f.verb == "dwells" and str(f.params.get("from", "")).startswith("edit:"):
            edit_set[f.subject].add("dwell")
    source_of: dict[str, str] = {}
    for id_ in scene.entities:
        if id_.startswith("obj:") and id_.endswith(DEMAND_SUFFIX):
            orig = id_.partition(":")[2][: -len(DEMAND_SUFFIX)]
            if orig in base_priors:
                source_of[id_] = orig
    needs_of: dict[str, set[str]] = defaultdict(set)
    for f in scene.facts:
        if f.verb == "satisfies" and f.subject.startswith("obj:"):
            needs_of[f.subject].add(str(f.object))
    for target in inserted:
        name = target.partition(":")[2]
        if name in base_priors or not needs_of.get(target):
            continue
        peers = sorted(b for b in base_priors if needs_of.get(f"obj:{b}", set()) & needs_of[target])
        if len(peers) == 1:
            source_of[target] = peers[0]
    return edit_set, source_of


def apply_visit_fit(
    scene: Scene,
    fit: VisitFit,
    *,
    world: str,
    edits: Sequence[Edit] = (),
    root: Path | None = None,
    pool_shared_needs: bool = False,
) -> Scene:
    """Apply `fit`'s priors to `scene` (`by: visit_fitted`), preserving edit-modified attributes and `inert` objects."""
    if not edits and root is not None and (root / EDITS).is_file():
        doc = yaml.safe_load((root / EDITS).read_text()) or {}
        edits = [Edit(type=EditType(e["type"]), target=str(e["target"]), params=dict(e.get("params") or {}), parent=str(e.get("parent", ""))) for e in (doc.get("edits") or ())]
    base_priors = fit.for_world(world)
    if not base_priors:
        return scene
    edit_set, source_of = _edit_decisions(scene, edits, base_priors)
    inert_objs = {f.subject for f in scene.facts if f.verb == INERT}

    needs_by_obj: dict[str, set[str]] = defaultdict(set)
    for f in scene.facts:
        if f.verb == "satisfies" and f.subject.startswith("obj:") and f.subject not in inert_objs:
            needs_by_obj[f.subject].add(str(f.object))

    resolved: dict[str, ObjectVisitPrior] = {}
    for id_ in sorted(scene.entities):
        if not id_.startswith("obj:") or id_ in inert_objs:
            continue
        if not any(f.subject == id_ and f.verb in DEMAND_VERBS for f in scene.facts):
            continue
        name = id_.partition(":")[2]
        if name in base_priors:
            resolved[id_] = base_priors[name]
        elif id_ in source_of:
            src = source_of[id_]
            p = base_priors[src]
            resolved[id_] = attrs.evolve(p, why=f"{p.why}<-{src}" if p.why else f"copy:{src}")
        elif obj_needs := needs_by_obj.get(id_):
            peers = [base_priors[b] for b in sorted(base_priors) if needs_by_obj.get(f"obj:{b}", set()) & obj_needs]
            if peers:
                mean_d = round(float(statistics.fmean(p.dwell for p in peers)), 3)
                med_c = max(1, round(float(statistics.median(p.capacity for p in peers))))
                by_val = VISIT_FITTED if any(p.by == VISIT_FITTED for p in peers) else peers[0].by
                resolved[id_] = ObjectVisitPrior(dwell=mean_d, capacity=med_c, by=by_val, why="shared_need")

    pooled_dwell: dict[str, float] = {}
    if pool_shared_needs:
        base_name = world.split(SEPARATOR, 1)[0]
        world_detail = fit.detail.get(world) or fit.detail.get(base_name) or {}
        by_need: dict[str, list[str]] = defaultdict(list)
        for id_, ns in needs_by_obj.items():
            if id_ in resolved and "dwell" not in edit_set.get(id_, ()):
                for n in ns:
                    by_need[n].append(id_)
        for _, members in by_need.items():
            if len(members) <= 1:
                continue
            weights = [max(1, world_detail[m.partition(":")[2]].uses) if m.partition(":")[2] in world_detail else 1 for m in members]
            num = sum(w * resolved[m].dwell for w, m in zip(weights, members, strict=True))
            val = round(num / sum(weights), 3)
            for m in members:
                pooled_dwell[m] = val

    for id_, prior in resolved.items():
        mark: dict[str, Value] = {"by": prior.by}
        if prior.why:
            mark["why"] = prior.why
        if "capacity" not in edit_set.get(id_, ()):
            serves = next((f for f in scene.facts if f.subject == id_ and f.verb == "serves"), None)
            if serves is not None:
                params = {k: v for k, v in serves.params.items() if k not in ("by", "why", "model", "prompt_sha")}
                params["capacity"] = int(prior.capacity)
                params.update(mark)
                scene.remove_fact(id_, "serves", serves.object, serves.params)
                scene.add_fact(id_, "serves", serves.object, params)
        if "dwell" not in edit_set.get(id_, ()):
            target_dwell = pooled_dwell.get(id_, float(prior.dwell))
            dwells = next((f for f in scene.facts if f.subject == id_ and f.verb == "dwells"), None)
            if dwells is not None:
                old_mean = float(dwells.object)  # type: ignore[arg-type]
                ratio = (target_dwell / old_mean) if old_mean > 0.0 else 1.0
                d_params: dict[str, Value] = {}
                for k, v in dwells.params.items():
                    if k in ("by", "why", "model", "prompt_sha"):
                        continue
                    if k in DWELL_KEYS and k != "mean":
                        d_params[k] = round(float(v) * ratio, 6)  # type: ignore[arg-type]
                    else:
                        d_params[k] = v
                d_params.update(mark)
                scene.remove_fact(id_, "dwells", dwells.object, dwells.params)
                scene.add_fact(id_, "dwells", float(target_dwell), d_params)
            elif needs_by_obj.get(id_):
                scene.add_fact(id_, "dwells", float(target_dwell), dict(mark))
    return scene
