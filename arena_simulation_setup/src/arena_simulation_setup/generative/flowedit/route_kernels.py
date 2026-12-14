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
    off: float = 0.0,
) -> float:
    """The seconds of the shortest walk from cell `src` to cell `dst` (-1: to every cell, left in `best` where `seen` is
    `epoch`) past the `blocked` cells; `guide` less `off` is a lower bound of the seconds from each cell to `dst`."""
    if blocked[src] > 0 or (dst >= 0 and blocked[dst] > 0):
        return math.inf
    guided = dst >= 0
    best[src], seen[src], parent[src] = 0.0, epoch, -1
    size = _push(key, item, 0, max(guide[src] - off, 0.0) if guided else 0.0, src)
    while size > 0:
        k, u, size = _pop(key, item, size)
        d = best[u]
        if u == dst:
            return d
        bound = (max(guide[u] - off, 0.0) if guided else 0.0) + d * (1.0 - _TIE)
        if k > bound + 1e-9:
            continue
        for m in range(nbr.shape[1]):
            v = nbr[u, m]
            if v < 0 or blocked[v] > 0:
                continue
            nd = d + step_s[m]
            if seen[v] != epoch or nd < best[v] - 1e-9:
                best[v], seen[v], parent[v] = nd, epoch, u
                size = _push(key, item, size, (max(guide[v] - off, 0.0) if guided else 0.0) + nd * (1.0 - _TIE), v)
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
                    size = _push(key, item, size, (max(guide[v] - off, 0.0) if guided else 0.0) + nd * (1.0 - _TIE), v)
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
def _trace(parent: np.ndarray, dst: int, path: np.ndarray) -> int:
    """The cells of the way `search` left in `parent`, from `dst` back to where it began, into `path`; their number."""
    n, at = 0, dst
    while at >= 0:
        path[n] = at
        n += 1
        at = int(parent[at])
    return n


@njit(cache=True)
def _taut(ids: np.ndarray, blocked: np.ndarray, rows: np.ndarray, cols: np.ndarray, best: np.ndarray, parent: np.ndarray, dst: int, cell_s: float, path: np.ndarray) -> float:
    """The seconds of the way `search` left in `parent`, pulled taut: straight wherever the floor between is free. The
    way's cells, from `dst` back, are left in `path`."""
    n = _trace(parent, dst, path)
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
def _snap(nbr: np.ndarray, step_s: np.ndarray, blocked: np.ndarray, closed: np.ndarray, src: int, limit_s: float, best: np.ndarray, seen: np.ndarray, epoch: int, key: np.ndarray, item: np.ndarray) -> tuple[int, float]:
    """The cell nearest `src` along the floor (past the `blocked` cells) that is not `closed`, and its seconds from
    `src`; (-1, inf) where none lies within `limit_s`."""
    if blocked[src] > 0:
        return -1, math.inf
    if closed[src] == 0:
        return src, 0.0
    best[src], seen[src] = 0.0, epoch
    size = _push(key, item, 0, 0.0, src)
    while size > 0:
        k, u, size = _pop(key, item, size)
        if k > best[u] + 1e-12:
            continue
        if closed[u] == 0:
            return u, k
        for m in range(nbr.shape[1]):
            v = nbr[u, m]
            if v < 0 or blocked[v] > 0:
                continue
            nd = k + step_s[m]
            if nd > limit_s + 1e-9:
                continue
            if seen[v] != epoch or nd < best[v] - 1e-9:
                best[v], seen[v] = nd, epoch
                size = _push(key, item, size, nd, v)
    return -1, math.inf


@njit(cache=True)
def _waits(
    path: np.ndarray,
    n: int,
    rows: np.ndarray,
    cols: np.ndarray,
    narrow: np.ndarray,
    cell_m: float,
    room_m: float,
    cf_ptr: np.ndarray,
    cf_path: np.ndarray,
    cf_pos: np.ndarray,
    q_ptr: np.ndarray,
    q_rows: np.ndarray,
    q_cols: np.ndarray,
    q_a: np.ndarray,
    mark: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    found: np.ndarray,
    stamp: int,
) -> tuple[float, int]:
    """The seconds a walk (the `n` cells of `path`, from its goal back to its start) waits at the stretches it takes
    by turns: the runs of its `narrow` cells, two less than `room_m` apart one. Per stretch, the sum of rate over speed
    squared of its opposing walkers (`q_a` of the crowd's ways that cross it against the walk) times its length squared,
    halved. Returns them and the last `stamp` used on `mark`."""
    total = 0.0
    i = n - 1
    while i >= 0:
        if not narrow[path[i]]:
            i -= 1
            continue
        last, length, pending = i, cell_m, 0.0
        k = i
        while k > 0:
            a, b = path[k], path[k - 1]
            if max(abs(rows[b] - rows[a]), abs(cols[b] - cols[a])) > 2:
                break
            pending += cell_m * math.hypot(rows[b] - rows[a], cols[b] - cols[a])
            if pending >= room_m:
                break
            if narrow[b]:
                length += pending
                pending = 0.0
                last = k - 1
            k -= 1
        j = last
        # the stretch's way: from the cell before it to the cell after it
        a, b = path[min(i + 1, n - 1)], path[max(j - 1, 0)]
        dr, dc = rows[b] - rows[a], cols[b] - cols[a]
        stamp += 1
        count = 0
        for x in range(j, i + 1):
            c = path[x]
            for e in range(cf_ptr[c], cf_ptr[c + 1]):
                q, pos = cf_path[e], cf_pos[e]
                if mark[q] != stamp:
                    mark[q], lo[q], hi[q] = stamp, pos, pos
                    found[count] = q
                    count += 1
                else:
                    lo[q] = min(lo[q], pos)
                    hi[q] = max(hi[q], pos)
        against = 0.0
        for x in range(count):
            q = found[x]
            first, end = q_ptr[q] + max(lo[q] - 1, 0), q_ptr[q] + min(hi[q] + 1, q_ptr[q + 1] - q_ptr[q] - 1)
            if (q_rows[end] - q_rows[first]) * dr + (q_cols[end] - q_cols[first]) * dc < 0:
                against += float(q_a[q])
        total += against * length * length / 2.0
        i = j - 1
    return total, stamp


@njit(cache=True)
def walk_pairs(
    nbr: np.ndarray,
    step_s: np.ndarray,
    cell_s: float,
    cell_m: float,
    room_m: float,
    ids: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    blocked: np.ndarray,
    closed: np.ndarray,
    narrow: np.ndarray,
    link_from: np.ndarray,
    link_to: np.ndarray,
    link_s: np.ndarray,
    has_link: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    goal_row: np.ndarray,
    to_goal: np.ndarray,
    snap_s: float,
    crowd: tuple[np.ndarray, ...],
    todo: np.ndarray,
    grid_s: np.ndarray,
    taut_s: np.ndarray,
    planned: np.ndarray,
    work: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    epoch: int,
    stamp: int,
) -> tuple[int, int]:
    """Walk the pairs `todo` (from cell `starts[p]` to `goals[p]`, its guide row `goal_row[p]` of `to_goal`) as
    HumanSim's planner routes them: between the cells nearest their ends (within `snap_s`) that are not `closed` (the
    planning floor), where those are joined there (`planned`); else the shortest way past the `blocked` cells, waiting
    where it takes stretches of `narrow` cells by turns against the `crowd` (`_waits`, two stretches less than `room_m`
    apart one). Their seconds along the grid into `grid_s`
    (legs to the planning floor included, waits not), pulled taut and with the waits into `taut_s`. Returns the last
    epoch used and the last stamp on the crowd's marks."""
    best, seen, parent, key, item, path = work
    cf_ptr, cf_path, cf_pos, q_ptr, q_rows, q_cols, q_a, mark, lo, hi, found = crowd
    for p in todo:
        s0, g0 = int(starts[p]), int(goals[p])
        guide = to_goal[goal_row[p]]
        epoch += 1
        a, leg_a = _snap(nbr, step_s, blocked, closed, s0, snap_s, best, seen, epoch, key, item)
        epoch += 1
        b, leg_b = _snap(nbr, step_s, blocked, closed, g0, snap_s, best, seen, epoch, key, item)
        s = math.inf
        if a >= 0 and b >= 0:
            epoch += 1
            s = search(nbr, step_s, closed, link_from, link_to, link_s, has_link, a, b, guide, best, seen, parent, epoch, key, item, leg_b)
        if s < math.inf:
            planned[p] = True
            grid_s[p] = s + leg_a + leg_b
            taut_s[p] = _taut(ids, closed, rows, cols, best, parent, b, cell_s, path) + leg_a + leg_b
            continue
        planned[p] = False
        epoch += 1
        s = search(nbr, step_s, blocked, link_from, link_to, link_s, has_link, s0, g0, guide, best, seen, parent, epoch, key, item, 0.0)
        grid_s[p] = s
        if s == math.inf:
            taut_s[p] = math.inf
            continue
        taut = _taut(ids, blocked, rows, cols, best, parent, g0, cell_s, path)
        wait, stamp = _waits(path, _trace(parent, g0, path), rows, cols, narrow, cell_m, room_m, cf_ptr, cf_path, cf_pos, q_ptr, q_rows, q_cols, q_a, mark, lo, hi, found, stamp)
        taut_s[p] = taut + wait
    return epoch, stamp


@njit(cache=True)
def way_of(
    nbr: np.ndarray,
    step_s: np.ndarray,
    blocked: np.ndarray,
    closed: np.ndarray,
    link_from: np.ndarray,
    link_to: np.ndarray,
    link_s: np.ndarray,
    has_link: np.ndarray,
    s0: int,
    g0: int,
    guide: np.ndarray,
    snap_s: float,
    work: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    epoch: int,
) -> tuple[int, int]:
    """The cells of the way `walk_pairs` walks from `s0` to `g0`, from the goal back, into the work's path (without the
    legs to the planning floor); their number (0: no way) and the last epoch used."""
    best, seen, parent, key, item, path = work
    epoch += 1
    a, _ = _snap(nbr, step_s, blocked, closed, s0, snap_s, best, seen, epoch, key, item)
    epoch += 1
    b, leg_b = _snap(nbr, step_s, blocked, closed, g0, snap_s, best, seen, epoch, key, item)
    if a >= 0 and b >= 0:
        epoch += 1
        if search(nbr, step_s, closed, link_from, link_to, link_s, has_link, a, b, guide, best, seen, parent, epoch, key, item, leg_b) < math.inf:
            return _trace(parent, b, path), epoch
    epoch += 1
    if search(nbr, step_s, blocked, link_from, link_to, link_s, has_link, s0, g0, guide, best, seen, parent, epoch, key, item, 0.0) < math.inf:
        return _trace(parent, g0, path), epoch
    return 0, epoch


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


__all__ = ["MOVES", "neighbours", "search", "touched", "walk_pairs", "way_of"]
