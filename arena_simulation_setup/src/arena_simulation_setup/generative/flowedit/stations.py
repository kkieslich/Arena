"""The stations' side of a layout search that also moves objects (`optimize`): which station layouts there are, what each
costs the walker groups and the robots, and the exact best of those still allowed, one interface over the two searches
(`OneLocker`: `search.Search`'s charger pair, bay pair and locker; `EntranceLockers`: `demand.EntranceSearch`'s lockers
for the recipient entrances).

The robots' side of a layout is its drive seconds per job: the job's legs at the speed of an undisturbed robot, slower
the more walkers are about (`DRIVE_S_PER_M`, `SLOWED_S_PER_M`)."""

from __future__ import annotations

import abc
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .demand import BAYS, CHARGERS, LOCKER, Cost, EntranceSearch, numbered
from .place import Layout, Spot
from .search import Occupancy, Search

if TYPE_CHECKING:
    import numpy as np

    from .demand import _Channel

#: A station layout: its charger spot, bay spot and locker spots
Key = tuple[int, int, tuple[int, ...]]

#: A driving jackal's measured speed with no walker within `NEAR_M`, and with `NEAR_WALKERS` or more [m/s]: moving time
#: of four jackals in three twin recordings, ground-truth poses
OPEN_MPS, CROWDED_MPS = 1.50, 0.84
NEAR_M, NEAR_WALKERS = 3.0, 3
#: The seconds a robot drives per metre alone, and more per walker within `NEAR_M`
DRIVE_S_PER_M = 1.0 / OPEN_MPS
SLOWED_S_PER_M = (1.0 / CROWDED_MPS - 1.0 / OPEN_MPS) / NEAR_WALKERS
#: Layouts that fail the full check before a search for the best one gives up
MAX_TRIES = 500


class Stations(abc.ABC):
    """The station layouts of one search space (see the module doc). `pools` holds each element's spots."""

    search: Search
    groups: tuple[str, ...]
    pools: Mapping[str, Sequence[Spot]]

    def members(self, key: Key) -> list[tuple[str, int]]:
        """The element and spot of every station of `key`."""
        return [(CHARGERS, key[0]), (BAYS, key[1]), *((LOCKER, k) for k in key[2])]

    def layout(self, key: Key) -> Layout:
        c, b, lockers = key
        return Layout.of([self.search.loading, self.pools[CHARGERS][c], self.pools[BAYS][b], *(numbered(self.pools[LOCKER][k], i + 1) for i, k in enumerate(lockers))])

    @abc.abstractmethod
    def cost(self, key: Key) -> np.ndarray:
        """Per group, the seconds per hour per member `key` costs."""

    @abc.abstractmethod
    def seconds(self, key: Key) -> float:
        """The robots' drive seconds per job."""

    @abc.abstractmethod
    def metres(self, key: Key) -> float:
        """The robots' metres per job."""

    @abc.abstractmethod
    def best(self, allowed: Mapping[str, np.ndarray], extra: np.ndarray, cap_s: float = math.inf, *, quickest: bool = False) -> Key | None:
        """The valid station layout of `allowed` spots (per element, one flag a spot) within `cap_s` drive seconds per
        job with the least cost of the worst-off group, each group's cost raised by `extra`; with `quickest` the one
        with the least drive seconds, `wanted` or not. None when there is none."""

    def wanted(self, key: Key) -> bool:
        """Whether a search may pick `key`."""
        return True

    @abc.abstractmethod
    def obstruct(self, extra: Mapping[str, np.ndarray]) -> None:
        """Raise the cost of every layout by `extra` per group and spot of each element."""

    @abc.abstractmethod
    def record(self, key: Key) -> dict[str, Any]:
        """`key` as its search reports a layout."""

    def everywhere(self) -> dict[str, np.ndarray]:
        """Every spot allowed."""
        import numpy as np

        return {name: np.ones(len(pool), dtype=bool) for name, pool in self.pools.items()}


class OneLocker(Stations):
    """`search`'s layouts of a charger pair, a bay pair and one locker, scored by their predicted conflict exposure
    (`Search.conflict`) with the walkers `groups` at `rate_per_h` jobs per hour."""

    def __init__(self, search: Search, groups: Mapping[str, Occupancy], *, rate_per_h: float, band_m: float, speed_mps: float) -> None:
        import numpy as np

        self.search = search
        self.groups = tuple(groups)
        self.pools = search.spots
        self._rows = search.candidates
        conflict = search.conflict(groups, rate_per_h, band_m, speed_mps)
        self._cost = np.stack([conflict[g] for g in self.groups])
        self._metres = search.travel()
        # the walkers within `NEAR_M` along the job's legs, per metre driven
        met = search.job_exposure(groups, NEAR_M, 1.0)
        self._seconds = DRIVE_S_PER_M * self._metres + SLOWED_S_PER_M * sum(met.values())
        self._codes = self._code(self._rows[:, 0], self._rows[:, 1], self._rows[:, 2])
        self._order = np.argsort(self._codes)

    def _code(self, c: np.ndarray | int, b: np.ndarray | int, k: np.ndarray | int) -> np.ndarray:
        import numpy as np

        return np.ravel_multi_index((np.atleast_1d(c), np.atleast_1d(b), np.atleast_1d(k)), tuple(max(1, len(self.pools[n])) for n in (CHARGERS, BAYS, LOCKER)))

    def _index(self, key: Key) -> int:
        import numpy as np

        code = self._code(key[0], key[1], key[2][0])[0]
        at = int(np.searchsorted(self._codes, code, sorter=self._order))
        index = int(self._order[at]) if at < len(self._order) else -1
        if index < 0 or self._codes[index] != code:
            raise ValueError(f"no station layout {key}")
        return index

    def cost(self, key: Key) -> np.ndarray:
        return self._cost[:, self._index(key)]

    def seconds(self, key: Key) -> float:
        return float(self._seconds[self._index(key)])

    def metres(self, key: Key) -> float:
        return float(self._metres[self._index(key)])

    def obstruct(self, extra: Mapping[str, np.ndarray]) -> None:
        self._cost = self._cost + sum(extra[name][:, self._rows[:, i]] for i, name in enumerate((CHARGERS, BAYS, LOCKER)))

    def record(self, key: Key) -> dict[str, Any]:
        index = self._index(key)
        return self.search.scored(index, float(self.cost(key).max())).record()

    def best(self, allowed: Mapping[str, np.ndarray], extra: np.ndarray, cap_s: float = math.inf, *, quickest: bool = False) -> Key | None:
        import numpy as np

        rows = self._rows
        here = np.flatnonzero(allowed[CHARGERS][rows[:, 0]] & allowed[BAYS][rows[:, 1]] & allowed[LOCKER][rows[:, 2]] & (self._seconds <= cap_s))
        worst = self._seconds[here] if quickest else (self._cost[:, here] + extra[:, None]).max(axis=0)
        here, worst = here[np.isfinite(worst)], worst[np.isfinite(worst)]
        few = np.argpartition(worst, MAX_TRIES)[:MAX_TRIES] if len(worst) > MAX_TRIES else np.arange(len(worst))
        for at in few[np.lexsort((here[few], self._seconds[here[few]], worst[few]))]:
            index = int(here[at])
            if self.search.valid(index):
                c, b, k = (int(v) for v in rows[index])
                return (c, b, (k,))
        return None


class EntranceLockers(Stations):
    """`space`'s layouts with lockers for the recipient entrances within `reach_m`, scored by `cost`; with `step_free`
    only those that serve every entrance from within the reach step-free. `space` keeps the conflict bands of `cost`
    and `NEAR_M`."""

    def __init__(self, space: EntranceSearch, reach_m: float, cost: Cost, *, step_free: bool = False) -> None:
        self.space = space
        self.search = space.search
        self.groups = cost.groups
        self.pools = {CHARGERS: space.search.spots[CHARGERS], BAYS: space.search.spots[BAYS], LOCKER: space.lockers}
        self.cover = space.cover(reach_m)
        self._metres = space.travel_channel()
        seconds = self._metres.times(DRIVE_S_PER_M)
        for g, occ in space.groups.items():
            met = space.exposure_channel(g, NEAR_M, element=False)
            seconds = seconds.plus(met.times(SLOWED_S_PER_M * occ.present * space.speed_mps / space.demand.rate_per_h))
        self._seconds = seconds
        self._ranking = cost
        self._cost: dict[str, _Channel] = space.cost_channels(cost)
        self._caps: list[tuple[_Channel, float]] = [(space.beyond_channel(reach_m), 0.0)] if step_free else []

    def cost(self, key: Key) -> np.ndarray:
        import numpy as np

        return np.array([self.space.value(self._cost[g], *key) for g in self.groups])

    def seconds(self, key: Key) -> float:
        return self.space.value(self._seconds, *key)

    def metres(self, key: Key) -> float:
        return self.space.value(self._metres, *key)

    def obstruct(self, extra: Mapping[str, np.ndarray]) -> None:
        import attrs

        for i, g in enumerate(self.groups):
            ch = self._cost[g]
            self._cost[g] = attrs.evolve(ch, pair=ch.pair + extra[CHARGERS][i][:, None] + extra[BAYS][i][None, :], unit=ch.unit + extra[LOCKER][i])

    def wanted(self, key: Key) -> bool:
        return all(self.space.value(channel, *key) <= cap for channel, cap in self._caps)

    def record(self, key: Key) -> dict[str, Any]:
        return self.space.record(self.space.placed(self.cover.reach_m, *key, step_free_set=True if self._caps else None), self._ranking)

    def best(self, allowed: Mapping[str, np.ndarray], extra: np.ndarray, cap_s: float = math.inf, *, quickest: bool = False) -> Key | None:
        import attrs

        space = self.space.only(allowed[CHARGERS], allowed[BAYS], allowed[LOCKER])
        caps = [*(self._caps if not quickest else ()), *([(self._seconds, cap_s)] if math.isfinite(cap_s) else [])]
        objective = [self._seconds] if quickest else [attrs.evolve(self._cost[g], pair=self._cost[g].pair + extra[i]) for i, g in enumerate(self.groups)]
        found = space.best(self.cover, objective, caps, tie=self._seconds)
        return None if found is None else found[1]


__all__ = ["CROWDED_MPS", "DRIVE_S_PER_M", "NEAR_M", "NEAR_WALKERS", "OPEN_MPS", "SLOWED_S_PER_M", "EntranceLockers", "Key", "OneLocker", "Stations"]
