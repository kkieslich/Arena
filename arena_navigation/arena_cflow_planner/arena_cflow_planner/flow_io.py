"""9-channel flow-grid conversion, online k-track Dirichlet update, and ROS wire encoding."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from std_msgs.msg import Float32MultiArray

HEADINGS = 8
STANDING = 8
BINS = 9
CAP_PER_M = 3.25
WIRE_MAGIC = 202703.0
WIRE_HEADER_FLOATS = 8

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

    @property
    def ny(self) -> int:
        return int(self.pb.shape[0])

    @property
    def nx(self) -> int:
        return int(self.pb.shape[1])


def load_flow_bundle(
    path: str | Path,
    flow_key: str = "p_hat",
    *,
    t_base: float | None = None,
    duration: float | None = None,
) -> FlowBundle:
    """Load a FlowBundle from .npz, .npy, or .json (with optional <stem>.json metadata sidecar)."""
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
    return FlowBundle(pb=pb, origin_x=ox, origin_y=oy, resolution=res, room_cells=room)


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
        "data": np.asarray(bundle.pb, dtype=np.float64).ravel().tolist(),
    }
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
    msg.data = payload.tolist()
    return msg


def decode_flow_grid_message(msg: Float32MultiArray) -> FlowBundle:
    """Decode a Float32MultiArray wire message back into a FlowBundle."""
    arr = np.asarray(msg.data, dtype=np.float64)
    if arr.size < WIRE_HEADER_FLOATS or abs(float(arr[0]) - WIRE_MAGIC) >= 0.5:
        raise ValueError("Invalid Float32MultiArray FlowGrid header magic")
    ox = float(arr[1])
    oy = float(arr[2])
    res = float(arr[3])
    ny = int(round(float(arr[4])))
    nx = int(round(float(arr[5])))
    tb = float(arr[6])
    dur = float(arr[7])
    n_cells = ny * nx
    bins_len = n_cells * BINS
    raw = arr[WIRE_HEADER_FLOATS : WIRE_HEADER_FLOATS + bins_len].reshape((ny, nx, BINS))
    pb = people_bins(raw, tb, dur) if (tb > 0.0 and dur > 0.0) else raw
    room: np.ndarray | None = None
    if arr.size == WIRE_HEADER_FLOATS + bins_len + n_cells:
        room = (arr[WIRE_HEADER_FLOATS + bins_len :] > 0.5).reshape((ny, nx))
    return FlowBundle(pb=pb, origin_x=ox, origin_y=oy, resolution=res, room_cells=room)
