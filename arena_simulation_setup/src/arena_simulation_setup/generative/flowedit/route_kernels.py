"""Compiled shortest walks on a grid floor, for `trips`: a search guided by the empty floor's exact times."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

#: Moves to a neighbour cell (rows, columns): the 8 neighbours and the knight's moves
MOVES = np.array([(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (1, 2), (2, 1), (1, -2), (2, -1), (-1, 2), (-2, 1), (-1, -2), (-2, -1)], dtype=np.int64)
#: Ties between equally short ways go to the cell further along [share of its time from the start]
_TIE = 1e-7


@njit(cache=True)
def neighbours(ids: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Per floor cell and move, the cell it reaches, -1 where that cell or one the move crosses is no floor."""
    height, width = ids.shape
    out = np.full((len(rows), len(MOVES)), -1, dtype=np.int32)

    def at(r: int, c: int) -> int:
        return ids[r, c] if 0 <= r < height and 0 <= c < width else -1

    for i in range(len(rows)):
        r, c = rows[i], cols[i]
        for m in range(len(MOVES)):
            dr, dc = MOVES[m]
            to = at(r + dr, c + dc)
            if to < 0:
                continue
            if m >= 8:
                sr, sc = int(np.sign(dr)), int(np.sign(dc))
                along = at(r, c + sc) if abs(dc) == 2 else at(r + sr, c)
                if along < 0 or at(r + sr, c + sc) < 0:
                    continue
            elif m >= 4 and (at(r + dr, c) < 0 or at(r, c + dc) < 0):
                continue
            out[i, m] = to
    return out


@njit(cache=True)
def _push(key: np.ndarray, item: np.ndarray, size: int, k: float, i: int) -> int:
    at = size
    while at > 0:
        up = (at - 1) >> 1
        if key[up] <= k:
            break
        key[at], item[at] = key[up], item[up]
        at = up
    key[at], item[at] = k, i
    return size + 1


@njit(cache=True)
def _pop(key: np.ndarray, item: np.ndarray, size: int) -> tuple[float, int, int]:
    k, i = key[0], item[0]
    size -= 1
    last_k, last_i = key[size], item[size]
    at = 0
    while True:
        child = 2 * at + 1
        if child >= size:
            break
        if child + 1 < size and key[child + 1] < key[child]:
            child += 1
        if key[child] >= last_k:
            break
        key[at], item[at] = key[child], item[child]
        at = child
    key[at], item[at] = last_k, last_i
    return k, i, size


@njit(cache=True)
def search(
    nbr: np.ndarray,
    step_s: np.ndarray,
    blocked: np.ndarray,
    link_from: np.ndarray,
    link_to: np.ndarray,
    link_s: np.ndarray,
    has_link: np.ndarray,
    src: int,
    dst: int,
    guide: np.ndarray,
    best: np.ndarray,
    seen: np.ndarray,
    parent: np.ndarray,
    epoch: int,
    key: np.ndarray,
    item: np.ndarray,
) -> float:
    """The seconds of the shortest walk from cell `src` to cell `dst` (-1: to every cell, left in `best` where `seen` is
    `epoch`) past the `blocked` cells; `guide` is a lower bound of the seconds from each cell to `dst`."""
    if blocked[src] > 0 or (dst >= 0 and blocked[dst] > 0):
        return math.inf
    guided = dst >= 0
    best[src], seen[src], parent[src] = 0.0, epoch, -1
    size = _push(key, item, 0, guide[src] if guided else 0.0, src)
    while size > 0:
        k, u, size = _pop(key, item, size)
        d = best[u]
        if u == dst:
            return d
        bound = (guide[u] if guided else 0.0) + d * (1.0 - _TIE)
        if k > bound + 1e-9:
            continue
        for m in range(nbr.shape[1]):
            v = nbr[u, m]
            if v < 0 or blocked[v] > 0:
                continue
            nd = d + step_s[m]
            if seen[v] != epoch or nd < best[v] - 1e-9:
                best[v], seen[v], parent[v] = nd, epoch, u
                size = _push(key, item, size, (guide[v] if guided else 0.0) + nd * (1.0 - _TIE), v)
        if has_link[u]:
            for e in range(len(link_from)):
                if link_from[e] != u:
                    continue
                v = link_to[e]
                if blocked[v] > 0:
                    continue
                nd = d + link_s[e]
                if seen[v] != epoch or nd < best[v] - 1e-9:
                    best[v], seen[v], parent[v] = nd, epoch, u
                    size = _push(key, item, size, (guide[v] if guided else 0.0) + nd * (1.0 - _TIE), v)
    return math.inf


@njit(cache=True)
def _sees(ids: np.ndarray, blocked: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    steps = 2 * max(abs(r1 - r0), abs(c1 - c0))
    for i in range(1, steps):
        t = i / steps
        cell = ids[int(math.floor(r0 + t * (r1 - r0) + 0.5)), int(math.floor(c0 + t * (c1 - c0) + 0.5))]
        if cell < 0 or blocked[cell] > 0:
            return False
    return True


@njit(cache=True)
def _taut(ids: np.ndarray, blocked: np.ndarray, rows: np.ndarray, cols: np.ndarray, best: np.ndarray, parent: np.ndarray, dst: int, cell_s: float, path: np.ndarray) -> float:
    """The seconds of the way `search` left in `parent`, pulled taut: straight wherever the floor between is free."""
    n, at = 0, dst
    while at >= 0:
        path[n] = at
        n += 1
        at = int(parent[at])
    total, i = 0.0, 0
    while i < n - 1:
        a = int(path[i])
        # a link leads further than any move: its seconds count as they are
        if max(abs(rows[path[i + 1]] - rows[a]), abs(cols[path[i + 1]] - cols[a])) > 2:
            total += float(best[a] - best[path[i + 1]])
            i += 1
            continue
        end = i + 1
        while end < n - 1 and max(abs(rows[path[end + 1]] - rows[path[end]]), abs(cols[path[end + 1]] - cols[path[end]])) <= 2:
            end += 1
        lo, hop = i + 1, 2
        while lo < end:
            far = min(end, i + hop)
            if not _sees(ids, blocked, int(rows[a]), int(cols[a]), int(rows[path[far]]), int(cols[path[far]])):
                break
            lo, hop = far, hop * 2
        hi = min(end, i + hop)
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if _sees(ids, blocked, int(rows[a]), int(cols[a]), int(rows[path[mid]]), int(cols[path[mid]])):
                lo = mid
            else:
                hi = mid
        b = int(path[lo])
        total += cell_s * math.hypot(rows[b] - rows[a], cols[b] - cols[a])
        i = lo
    return total


@njit(cache=True)
def walk_pairs(
    nbr: np.ndarray,
    step_s: np.ndarray,
    cell_s: float,
    ids: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    blocked: np.ndarray,
    link_from: np.ndarray,
    link_to: np.ndarray,
    link_s: np.ndarray,
    has_link: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    goal_row: np.ndarray,
    to_goal: np.ndarray,
    todo: np.ndarray,
    grid_s: np.ndarray,
    taut_s: np.ndarray,
    work: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    epoch: int,
) -> int:
    """Walk the pairs `todo` (from cell `starts[p]` to `goals[p]`, its guide row `goal_row[p]` of `to_goal`): their
    seconds along the grid into `grid_s`, pulled taut into `taut_s`. Returns the last epoch used."""
    best, seen, parent, key, item, path = work
    for p in todo:
        epoch += 1
        s = search(nbr, step_s, blocked, link_from, link_to, link_s, has_link, int(starts[p]), int(goals[p]), to_goal[goal_row[p]], best, seen, parent, epoch, key, item)
        grid_s[p] = s
        taut_s[p] = _taut(ids, blocked, rows, cols, best, parent, int(goals[p]), cell_s, path) if s < math.inf else math.inf
    return epoch


@njit(cache=True)
def touched(from_start: np.ndarray, to_goal: np.ndarray, start_row: np.ndarray, goal_row: np.ndarray, grid_s: np.ndarray, cells: np.ndarray, slack_s: float) -> np.ndarray:
    """The pairs some of `cells` could lie on a walk of, as quick as theirs now: the ones a change there may change."""
    out = np.empty(len(grid_s), dtype=np.int64)
    n = 0
    for p in range(len(grid_s)):
        there, on, limit = from_start[start_row[p]], to_goal[goal_row[p]], grid_s[p] + slack_s
        for x in cells:
            if there[x] + on[x] <= limit:
                out[n] = p
                n += 1
                break
    return out[:n]


__all__ = ["MOVES", "neighbours", "search", "touched", "walk_pairs"]
