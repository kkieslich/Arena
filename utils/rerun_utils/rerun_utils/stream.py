"""How the bridge logs to rerun: streams on the `sim_time` timeline at a capped rate per key, one-time data static."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import rerun as rr
from builtin_interfaces.msg import Time

TIMELINE = "sim_time"
#: The recording sends its batches at most this often. Each flush makes one chunk per entity that logged, with ~1 KB of
#: framing, so many entities flushed at the rate cap (four robots' odometry, IMU and footprints at 30 Hz) cost more in
#: chunks than in data, and the web viewer pays per chunk too. 10 Hz keeps a live view within 0.1 s.
MIN_FLUSH_TICK_S = 0.1


def recording(application_id: str, max_rate_hz: float) -> rr.RecordingStream:
    """The bridge's recording, made the global one, its batches flushed once per rate-cap period but at most 10 times a
    second (`MIN_FLUSH_TICK_S`)."""
    flush_tick = max(1.0 / max_rate_hz if max_rate_hz > 0 else 0.0, MIN_FLUSH_TICK_S)
    stream = rr.RecordingStream(application_id, make_default=True, batcher_config=rr.ChunkBatcherConfig(flush_tick=flush_tick))
    rr.set_global_data_recording(stream)
    return stream


class RawSubscriber[M]:
    """Subscription callback that rate-gates messages through `Stream.offer` before converting or deserializing."""

    def __init__(self, stream: Stream, key: object, cb: Callable[[M], None]) -> None:
        self._stream = stream
        self._key = key
        self._cb = cb

    def __call__(self, msg: M) -> None:
        self._stream.offer(self._key, lambda: self._cb(msg))

    def offer_raw(self, decode: Callable[[bytes], M | None], raw: bytes) -> None:
        def _run() -> None:
            msg = decode(raw)
            if msg is not None:
                self._cb(msg)

        self._stream.offer(self._key, _run)


class Stream:
    """Runs each `offer` key at most `max_rate_hz` (0 = uncapped), the newest early thunk on `flush`."""

    def __init__(
        self,
        recording: rr.RecordingStream,
        max_rate_hz: float,
        sim_now: Callable[[], float],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._recording = recording
        self.period = 1.0 / max_rate_hz if max_rate_hz > 0 else 0.0
        self._sim_now = sim_now
        self._clock = clock
        self._last: dict[object, float] = {}
        self._periods: dict[object, float] = {}
        self._waiting: dict[object, Callable[[], None]] = {}
        self._lock = threading.Lock()
        #: Told every frame data is logged in (`rr.CoordinateFrame`), so tf mirrors the frames drawings need.
        self.on_frame: Callable[[str], None] | None = None

    def offer(self, key: object, thunk: Callable[[], None]) -> None:
        with self._lock:
            now = self._clock()
            self._waiting.pop(key, None)
            if now - self._last.get(key, -float("inf")) >= self._periods.get(key, self.period):
                self._last[key] = now
                thunk()
            else:
                self._waiting[key] = thunk

    def flush(self) -> None:
        """Run the waiting thunks whose slot has come."""
        with self._lock:
            now = self._clock()
            for key in [k for k in self._waiting if now - self._last.get(k, -float("inf")) >= self._periods.get(k, self.period)]:
                self._last[key] = now
                self._waiting.pop(key)()

    def subscriber[M](self, key: object, cb: Callable[[M], None], max_rate_hz: float | None = None) -> RawSubscriber[M]:
        """A subscription callback that decodes, converts and logs only the messages `offer` lets through, the key
        capped lower than the stream at `max_rate_hz` (an uncapped stream stays uncapped)."""
        if max_rate_hz and self.period > 0:
            self._periods[key] = max(self.period, 1.0 / max_rate_hz)
        return RawSubscriber(self, key, cb)

    def _note_frames(self, components: tuple[rr.AsComponents, ...]) -> None:
        if self.on_frame is None:
            return
        for component in components:
            if isinstance(component, rr.CoordinateFrame) and component.frame is not None:
                for frame in component.frame.as_arrow_array().to_pylist():
                    self.on_frame(str(frame))

    def log(self, entity: str, *components: rr.AsComponents, stamp: Time | None = None) -> None:
        self._note_frames(components)
        seconds = stamp.sec + stamp.nanosec * 1e-9 if stamp is not None else 0.0
        rr.set_time(TIMELINE, duration=seconds or self._sim_now(), recording=self._recording)
        rr.log(entity, *components, recording=self._recording)

    def fixed(self, entity: str, *components: rr.AsComponents) -> None:
        """Log static, which the gRPC server keeps for late viewers after it drops older temporal data."""
        self._note_frames(components)
        rr.log(entity, *components, static=True, recording=self._recording)
