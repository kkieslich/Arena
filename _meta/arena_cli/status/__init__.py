"""`arena status`: one place where Arena runs, pipelines and machines report what they are doing.

Producers report records (record.py) into a per-host store, through `emit` here, `arena status emit` from shells, or a
batch over ssh (`arena status ingest`). `arena status serve` samples the host, reads the store and serves the page and
`/api/status`. Built-in samplers (samplers/) cover what does not report by itself yet.
"""

from __future__ import annotations

from typing import Any

from arena_cli.status.record import STATES, Record, Store, make

__all__ = ["STATES", "Record", "Store", "emit", "make"]


def emit(kind: str, name: str, state: str, *, store: Store | None = None, **fields: Any) -> Record:
    """Report one record, e.g. `emit("splat.train", "office9", "running", progress={"done": 900, "total": 30000, "unit": "step"})`."""
    return (store or Store()).put(make(kind, name, state, **fields))
