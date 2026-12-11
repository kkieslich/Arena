"""Whether a forecast puts a building's layouts in the order the crowd simulation does, which is what a search over
layouts asks of it."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import attrs

if TYPE_CHECKING:
    import numpy as np
    from shapely.geometry.base import BaseGeometry

    from ..search import Occupancy

#: A walker this near a parked robot is near it: Hall's social zone, the paper's exposure band [m]
NEAR_M = 2.0


def layout_score(layout: Mapping[str, Occupancy], base: Mapping[str, Occupancy], parked: BaseGeometry | None) -> float:
    """What a layout costs its worst-off walker group, in seconds per hour and walker: the time within NEAR_M of `parked`
    (the parked robots' floor), and the extra walking time against the building as it stands (with a fixed inflow the
    walkers present measure the mean trip, Little's law)."""
    worst = -math.inf
    for group, before in base.items():
        after = layout.get(group)
        if after is None or after.present <= 0.0 or before.present <= 0.0:
            continue
        near = 0.0 if parked is None or parked.is_empty else after.people(parked.buffer(NEAR_M)) / after.present
        worst = max(worst, 3600.0 * (near + after.present / before.present - 1.0))
    return worst


@attrs.frozen
class Agreement:
    """How well predicted scores order layouts as the true scores do; only layouts of one building are compared."""

    concordant: float
    pairs: int
    spearman: float
    """Mean over the buildings."""
    top1: float
    """Share of buildings whose best layout the prediction finds."""
    top_quarter: float
    """Share of the truly best quarter of a building's layouts that the predicted best quarter holds."""
    regret: float
    """Mean true score of the predicted best layout over the best one's."""

    @property
    def concordance(self) -> float:
        return self.concordant / self.pairs if self.pairs else math.nan


def agreement(truth: Mapping[str, Sequence[float]], predicted: Mapping[str, Sequence[float]]) -> Agreement:
    """The agreement over buildings, each with its layouts' scores in one order (lower is better). A predicted tie counts
    half: it leaves the choice to chance."""
    import numpy as np
    import scipy.stats

    concordant = pairs = 0.0
    rho, top1, quarter, regret = [], [], [], []
    for building, values in truth.items():
        t, p = np.asarray(values, float), np.asarray(predicted[building], float)
        if len(t) < 2:
            continue
        for i, j in itertools.combinations(range(len(t)), 2):
            if t[i] == t[j]:
                continue
            pairs += 1
            concordant += 0.5 if p[i] == p[j] else float((t[i] < t[j]) == (p[i] < p[j]))
        if len(set(p.tolist())) > 1 and len(set(t.tolist())) > 1:
            rho.append(float(np.corrcoef(scipy.stats.rankdata(t), scipy.stats.rankdata(p))[0, 1]))
        ties = np.flatnonzero(p == p.min())
        top1.append(float(np.mean(t[ties] == t.min())))
        regret.append(float(t[ties].mean() - t.min()))
        k = max(1, round(len(t) / 4))
        quarter.append(len(set(np.argsort(t, kind="stable")[:k].tolist()) & set(np.argsort(p, kind="stable")[:k].tolist())) / k)
    mean = lambda v: float(np.mean(v)) if v else math.nan  # noqa: E731
    return Agreement(concordant, int(pairs), mean(rho), mean(top1), mean(quarter), mean(regret))


def change_explained(base: np.ndarray, truth: np.ndarray, predicted: np.ndarray, block: int = 4) -> float:
    """The share of the true change of a density map (rows, columns) a prediction explains, on blocks of `block` cells:
    1 for all of it, 0 for none, below 0 for a change further off than none."""
    import numpy as np

    def coarse(m: np.ndarray) -> np.ndarray:
        ny, nx = (-(-n // block) * block for n in m.shape)
        out = np.zeros((ny, nx))
        out[: m.shape[0], : m.shape[1]] = m
        return out.reshape(ny // block, block, nx // block, block).sum(axis=(1, 3))

    true = coarse(truth - base)
    total = float((true**2).sum())
    return 1.0 - float(((coarse(predicted - base) - true) ** 2).sum()) / total if total > 0.0 else math.nan


__all__ = ["NEAR_M", "Agreement", "agreement", "change_explained", "layout_score"]
