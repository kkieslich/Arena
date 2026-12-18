"""Work spread over forked processes."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from typing import Any

_WORK: tuple[Callable[[Any], Any], Sequence[Any]] | None = None


def _one(index: int) -> Any:  # noqa: ANN401 - what the work gives
    assert _WORK is not None
    task, items = _WORK
    return task(items[index])


def spread[T, R](task: Callable[[T], R], items: Sequence[T], jobs: int) -> list[R]:
    """`task` of every item, in order, over at most `jobs` processes forked from this one: `task` may read anything
    (it is not pickled, its results are), and what it caches stays in its process."""
    global _WORK
    if jobs <= 1 or len(items) <= 1:
        return [task(item) for item in items]
    before, _WORK = _WORK, (task, items)
    try:
        with multiprocessing.get_context("fork").Pool(min(jobs, len(items))) as pool:
            return pool.map(_one, range(len(items)), chunksize=1)
    finally:
        _WORK = before


__all__ = ["spread"]
