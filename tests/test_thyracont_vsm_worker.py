import threading
import time
import unittest

from measurement.pressure_read_worker import PressureReadWorker


class PressureReadWorkerTest(unittest.TestCase):
    def test_blocked_read_returns_error_without_blocking_worker_start(self) -> None:
        class DisconnectedGauge:
            def __init__(self) -> None:
                self.read_started: threading.Event = threading.Event()
                self.release_read: threading.Event = threading.Event()

            @property
            def pressure(self) -> float:
                self.read_started.set()
                self.release_read.wait(1.0)
                raise OSError("serial port disappeared")

        gauge: DisconnectedGauge = DisconnectedGauge()
        worker: PressureReadWorker = PressureReadWorker(gauge, interval_ms=100)
        try:
            worker.start()
            self.assertTrue(gauge.read_started.wait(1.0))
            self.assertIsNone(worker.take_result())
            gauge.release_read.set()

            deadline: float = time.monotonic() + 1.0
            result = None
            while result is None and time.monotonic() < deadline:
                result = worker.take_result()
                time.sleep(0.005)

            self.assertIsNotNone(result)
            assert result is not None
            pressure, error = result
            self.assertIsNone(pressure)
            self.assertIsInstance(error, OSError)
            self.assertEqual(str(error), "serial port disappeared")
        finally:
            gauge.release_read.set()
            worker.stop()


if __name__ == "__main__":
    unittest.main()
