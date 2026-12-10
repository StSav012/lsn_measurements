import math
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from typing import Protocol

__all__ = ["PressureReadWorker"]


class PressureGauge(Protocol):
    @property
    def pressure(self) -> float: ...


PressureReadResult = tuple[float | None, Exception | None]


class PressureReadWorker:
    """Read pressure on a daemon thread so serial I/O cannot block a GUI event loop."""

    def __init__(self, gauge: PressureGauge, interval_ms: int) -> None:
        self.gauge: PressureGauge = gauge
        self.interval_seconds: float = interval_ms / 1000
        self._stop_event: Event = Event()
        self._results: Queue[PressureReadResult] = Queue()
        self._thread: Thread = Thread(target=self._run, name="VSM pressure reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def take_result(self) -> PressureReadResult | None:
        try:
            return self._results.get_nowait()
        except Empty:
            return None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            started_at: float = monotonic()
            try:
                pressure: float = float(self.gauge.pressure)
                if not math.isfinite(pressure):
                    raise ValueError(f"Gauge returned a non-finite pressure: {pressure}")
            except Exception as error:
                self._results.put((None, error))
                return
            self._results.put((pressure, None))
            wait_seconds: float = max(0.0, self.interval_seconds - (monotonic() - started_at))
            if self._stop_event.wait(wait_seconds):
                return
