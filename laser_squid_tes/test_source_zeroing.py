import unittest

try:
    from .source_zeroing import build_zero_source_waveform
except ImportError:
    from source_zeroing import build_zero_source_waveform


class BuildZeroSourceWaveformTest(unittest.TestCase):
    def test_sources_start_zero_at_different_samples_and_recover_together(self) -> None:
        waveform = build_zero_source_waveform(
            [1.0, 2.0, 3.0],
            [0.2, 0.4, None],
            sample_rate=10.0,
        )

        self.assertIsNotNone(waveform)
        assert waveform is not None
        self.assertEqual(
            waveform.tolist(),
            [
                [1.0, 1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 2.0],
                [3.0, 3.0, 3.0, 3.0, 3.0],
            ],
        )

    def test_returns_no_waveform_when_no_source_is_selected(self) -> None:
        self.assertIsNone(build_zero_source_waveform([1.0], [None], sample_rate=10.0))

    def test_rejects_non_positive_duration(self) -> None:
        with self.assertRaises(ValueError):
            build_zero_source_waveform([1.0], [0.0], sample_rate=10.0)


if __name__ == "__main__":
    unittest.main()
