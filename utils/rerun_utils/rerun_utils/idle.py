"""When a bridge has had no viewer long enough: viewers are the connections established to its gRPC port."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path

TCP_TABLES = (Path("/proc/net/tcp"), Path("/proc/net/tcp6"))
TCP_ESTABLISHED = "01"
POLL_PERIOD_S = 1.0


def viewer_count(port: int, tables: Iterable[Path] = TCP_TABLES) -> int:
    """The TCP connections established to the local `port` (the kernel's socket tables of this network namespace)."""
    count = 0
    for table in tables:
        try:
            lines = table.read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) > 3 and fields[3] == TCP_ESTABLISHED and int(fields[1].rsplit(":", 1)[1], 16) == port:
                count += 1
    return count


class IdleWatch:
    """True from `idle()` once no viewer has been connected for `timeout_s`, counted from the start or the last one."""

    def __init__(self, viewers: Callable[[], int], timeout_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._viewers = viewers
        self._timeout_s = timeout_s
        self._clock = clock
        self._last_seen = clock()

    def idle(self) -> bool:
        now = self._clock()
        if self._viewers() > 0:
            self._last_seen = now
            return False
        return now - self._last_seen >= self._timeout_s
