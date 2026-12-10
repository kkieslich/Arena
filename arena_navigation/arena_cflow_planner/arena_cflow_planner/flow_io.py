"""9-channel flow-grid conversion, online k-track Dirichlet update, and ROS wire encoding."""

from __future__ import annotations

import array
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from std_msgs.msg import Float32MultiArray

HEADINGS = 8
STANDING = 8
BINS = 9
CAP_PER_M = 3.25
WIRE_MAGIC = 202703.0
WIRE_MAGIC_V2 = 202704.0
WIRE_HEADER_FLOATS = 8
WIRE_HEADER_FLOATS_V2 = 11

PRIOR_KEY_ALIASES: dict[str, str] = {
    "anchored": "p_hat",
    "flowedit": "p_hat",
    "anchored_flowedit": "p_hat",
    "outdated": "p_old",
    "cliff": "p_cliff",
    "anchored_queuing": "p_queuing",
    "queuing": "p_queuing",
    "oracle": "p_oracle",
}


def normalize_flow_topic(topic: str, env_namespace: str = "") -> str:
    """Resolve `topic` against `env_namespace`, collapsing duplicate slashes cleanly."""
    env_clean = env_namespace.strip().rstrip("/")
    raw = topic.strip() or "flow_grid"
    if env_clean and not raw.startswith(env_clean + "/") and raw in ("flow_grid", "/flow_grid"):
        combined = f"{env_clean}/flow_grid"
    else:
        combined = raw
    parts = [seg for seg in combined.split("/") if seg]
    if not parts:
        return "flow_grid"
    prefix = "/" if combined.startswith("/") else ""
    return prefix + "/".join(parts)


def bin_centres() -> np.ndarray:
    """Heading bin centres in radians: -pi + (b + 0.5) * 2*pi / 8."""
    return -math.pi + (np.arange(HEADINGS, dtype=np.float64) + 0.5) * 2.0 * math.pi / HEADINGS


def people_bins(m: np.ndarray, t_base: float, duration: float) -> np.ndarray:
    """Convert raw 9-bin ped-seconds (ny, nx, 9) into expected people per cell & bin."""
    arr = np.maximum(0.0, np.asarray(m, dtype=np.float64))
    if arr.ndim != 3 or arr.shape[2] != BINS:
        raise ValueError(f"Expected (ny, nx, {BINS}) flow array, got {arr.shape}")
    if duration <= 0.0:
        raise ValueError("duration must be positive")
    cell = arr.sum(axis=-1)
    total = float(cell.sum())
    if total <= 0.0 or t_base <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    q = cell / total
    p = np.minimum(1.0, t_base * q / duration)
    share = np.divide(arr, cell[..., None], out=np.zeros_like(arr), where=cell[..., None] > 0.0)
    return share * p[..., None]


def dirichlet_track_update(
    prior_dist: np.ndarray,
    track_counts: np.ndarray,
    concentration: float = 1.0e4,
) -> np.ndarray:
    """Online Bayesian k-track update (Eq. 2): p_k = (c * p^a + n_k) / (c + N_k)."""
    prior = np.maximum(0.0, np.asarray(prior_dist, dtype=np.float64))
    s = float(prior.sum())
    if s > 0.0:
        prior = prior / s
    counts = np.maximum(0.0, np.asarray(track_counts, dtype=np.float64))
    if prior.shape != counts.shape:
        raise ValueError(f"prior shape {prior.shape} != track_counts shape {counts.shape}")
    n_total = float(counts.sum())
    denom = concentration + n_total
    if denom <= 0.0:
        return prior
    return (concentration * prior + counts) / denom


@dataclass(frozen=True)
class FlowBundle:
    """Resolved 9-channel expected-people grid ready for DirectionalFlowPlanner."""

    pb: np.ndarray
    origin_x: float = 0.0
    origin_y: float = 0.0
    resolution: float = 0.5
    room_cells: np.ndarray | None = None
    authored_map_origin: tuple[float, float] | None = None
    frame_is_global: bool = False

    @property
    def ny(self) -> int:
        return int(self.pb.shape[0])

    @property
    def nx(self) -> int:
        return int(self.pb.shape[1])


def _discover_authored_map_origin(meta: dict[str, Any], fpath: Path) -> tuple[float, float] | None:
    raw_amo = meta.get("authored_map_origin")
    if isinstance(raw_amo, (list, tuple)) and len(raw_amo) >= 2:
        return (float(raw_amo[0]), float(raw_amo[1]))
    candidates: list[Path] = []
    if isinstance(meta.get("root"), str) and meta["root"]:
        candidates.append(Path(meta["root"]) / "map" / "0.yaml")
    candidates.append(fpath.parent / "map" / "0.yaml")
    for cand in candidates:
        if cand.is_file():
            doc = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            if isinstance(doc, dict) and isinstance(doc.get("origin"), (list, tuple)) and len(doc["origin"]) >= 2:
                return (float(doc["origin"][0]), float(doc["origin"][1]))
    return None


def load_flow_bundle(
    path: str | Path,
    flow_key: str = "p_hat",
    *,
    t_base: float | None = None,
    duration: float | None = None,
) -> FlowBundle:
    """Load a FlowBundle from .npz, .npy, or .json (with optional <stem>.json and map/0.yaml lookup)."""
    fpath = Path(path)
    resolved_key = PRIOR_KEY_ALIASES.get(flow_key.lower(), flow_key)
    meta: dict[str, Any] = {}
    sidecar = fpath.with_suffix(".json")
    if fpath.suffix.lower() != ".json" and sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    elif fpath.suffix.lower() == ".json":
        meta = json.loads(fpath.read_text(encoding="utf-8"))

    grid_meta = meta.get("grid", {}) if isinstance(meta.get("grid"), dict) else {}
    ox = float(meta.get("origin_x", meta.get("x0", grid_meta.get("x0", 0.0))))
    oy = float(meta.get("origin_y", meta.get("y0", grid_meta.get("y0", 0.0))))
    res = float(meta.get("resolution", meta.get("cell", grid_meta.get("cell", 0.5))))
    tb = float(t_base if t_base is not None else meta.get("T_base", meta.get("t_base", -1.0)))
    dur = float(duration if duration is not None else meta.get("duration", -1.0))
    already_pb = bool(meta.get("already_people_bins", False))
    frame_is_global = bool(meta.get("frame_is_global", False))
    authored_map_origin = _discover_authored_map_origin(meta, fpath)

    room: np.ndarray | None = None
    ext = fpath.suffix.lower()
    if ext == ".json":
        if "data" in meta:
            raw = np.asarray(meta["data"], dtype=np.float64)
            if raw.ndim == 1:
                ny = int(meta.get("ny", grid_meta.get("ny", 0)))
                nx = int(meta.get("nx", grid_meta.get("nx", 0)))
                raw = raw.reshape((ny, nx, BINS))
            if "room_cells" in meta:
                room = np.asarray(meta["room_cells"], dtype=bool).reshape(raw.shape[:2])
        elif fpath.with_suffix(".npz").is_file():
            return load_flow_bundle(fpath.with_suffix(".npz"), resolved_key, t_base=t_base, duration=duration)
        elif fpath.with_suffix(".npy").is_file():
            return load_flow_bundle(fpath.with_suffix(".npy"), resolved_key, t_base=t_base, duration=duration)
        else:
            raise FileNotFoundError(f"JSON metadata {fpath} has no inline data and no sibling .npz/.npy")
    elif ext == ".npy":
        raw = np.asarray(np.load(fpath), dtype=np.float64)
        room_path = fpath.with_name(f"{fpath.stem}.room.npy")
        if room_path.is_file():
            room = np.asarray(np.load(room_path), dtype=bool)
    elif ext == ".npz":
        with np.load(fpath) as zf:
            key_to_use = (
                resolved_key
                if resolved_key in zf.files
                else next(
                    (k for k in ("pb", "p_hat", "flow", "p_old") if k in zf.files),
                    "",
                )
            )
            if not key_to_use:
                raise KeyError(f"Flow key {resolved_key!r} not found in {fpath} (keys: {zf.files})")
            if key_to_use == "pb":
                already_pb = True
            raw = np.asarray(zf[key_to_use], dtype=np.float64)
            if "room_cells" in zf.files:
                room = np.asarray(zf["room_cells"], dtype=bool)
    else:
        raise ValueError(f"Unsupported flow file extension: {fpath}")

    if raw.ndim != 3 or raw.shape[2] != BINS:
        raise ValueError(f"Expected 3D flow tensor (ny, nx, {BINS}), got {raw.shape}")

    pb = raw if (already_pb or tb <= 0.0 or dur <= 0.0) else people_bins(raw, tb, dur)
    return FlowBundle(
        pb=pb,
        origin_x=ox,
        origin_y=oy,
        resolution=res,
        room_cells=room,
        authored_map_origin=authored_map_origin,
        frame_is_global=frame_is_global,
    )


def write_flow_json(bundle: FlowBundle, out_path: str | Path) -> Path:
    """Write a self-contained JSON flow-grid file readable by DirectionalFlowPlanner."""
    dest = Path(out_path)
    doc: dict[str, Any] = {
        "origin_x": float(bundle.origin_x),
        "origin_y": float(bundle.origin_y),
        "resolution": float(bundle.resolution),
        "ny": bundle.ny,
        "nx": bundle.nx,
        "already_people_bins": True,
        "frame_is_global": bool(bundle.frame_is_global),
        "data": np.asarray(bundle.pb, dtype=np.float64).ravel().tolist(),
    }
    if bundle.authored_map_origin is not None:
        doc["authored_map_origin"] = [float(bundle.authored_map_origin[0]), float(bundle.authored_map_origin[1])]
    if bundle.room_cells is not None:
        doc["room_cells"] = np.asarray(bundle.room_cells, dtype=bool).astype(int).ravel().tolist()
    dest.write_text(json.dumps(doc), encoding="utf-8")
    return dest


def encode_flow_grid_message(bundle: FlowBundle) -> Float32MultiArray:
    """Encode a FlowBundle into the Float32MultiArray wire format consumed by DirectionalFlowPlanner."""
    pb = np.asarray(bundle.pb, dtype=np.float32)
    if pb.ndim != 3 or pb.shape[2] != BINS:
        raise ValueError(f"Expected (ny, nx, {BINS}) pb array, got {pb.shape}")
    ny, nx, _ = pb.shape
    use_v2 = bundle.frame_is_global or (bundle.authored_map_origin is not None)
    if use_v2:
        flags = (1 if bundle.frame_is_global else 0) | (2 if bundle.authored_map_origin is not None else 0)
        amo_x = bundle.authored_map_origin[0] if bundle.authored_map_origin is not None else 0.0
        amo_y = bundle.authored_map_origin[1] if bundle.authored_map_origin is not None else 0.0
        header = np.array(
            [
                WIRE_MAGIC_V2,
                bundle.origin_x,
                bundle.origin_y,
                bundle.resolution,
                float(ny),
                float(nx),
                -1.0,
                -1.0,
                float(flags),
                amo_x,
                amo_y,
            ],
            dtype=np.float32,
        )
    else:
        header = np.array(
            [WIRE_MAGIC, bundle.origin_x, bundle.origin_y, bundle.resolution, float(ny), float(nx), -1.0, -1.0],
            dtype=np.float32,
        )
    parts = [header, pb.ravel()]
    if bundle.room_cells is not None:
        mask = np.asarray(bundle.room_cells, dtype=bool).reshape((ny, nx)).astype(np.float32).ravel()
        parts.append(mask)
    payload = np.concatenate(parts)
    msg = Float32MultiArray()
    msg.data = array.array("f", np.ascontiguousarray(payload, dtype=np.float32).tobytes())
    return msg


def decode_flow_grid_message(msg: Float32MultiArray) -> FlowBundle:
    """Decode a Float32MultiArray wire message (v1 or v2) back into a FlowBundle."""
    arr = np.asarray(msg.data, dtype=np.float64)
    is_v1 = arr.size >= WIRE_HEADER_FLOATS and abs(float(arr[0]) - WIRE_MAGIC) < 0.5
    is_v2 = arr.size >= WIRE_HEADER_FLOATS_V2 and abs(float(arr[0]) - WIRE_MAGIC_V2) < 0.5
    if not (is_v1 or is_v2):
        raise ValueError("Invalid Float32MultiArray FlowGrid header magic")
    hdr_len = WIRE_HEADER_FLOATS_V2 if is_v2 else WIRE_HEADER_FLOATS
    ox = float(arr[1])
    oy = float(arr[2])
    res = float(arr[3])
    ny = int(round(float(arr[4])))
    nx = int(round(float(arr[5])))
    tb = float(arr[6])
    dur = float(arr[7])
    frame_is_global = False
    amo: tuple[float, float] | None = None
    if is_v2:
        flags = int(round(float(arr[8])))
        frame_is_global = (flags & 1) != 0
        if (flags & 2) != 0:
            amo = (float(arr[9]), float(arr[10]))
    n_cells = ny * nx
    bins_len = n_cells * BINS
    raw = arr[hdr_len : hdr_len + bins_len].reshape((ny, nx, BINS))
    pb = people_bins(raw, tb, dur) if (tb > 0.0 and dur > 0.0) else raw
    room: np.ndarray | None = None
    if arr.size == hdr_len + bins_len + n_cells:
        room = (arr[hdr_len + bins_len :] > 0.5).reshape((ny, nx))
    return FlowBundle(
        pb=pb,
        origin_x=ox,
        origin_y=oy,
        resolution=res,
        room_cells=room,
        authored_map_origin=amo,
        frame_is_global=frame_is_global,
    )
