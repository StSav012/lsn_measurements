import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["build_zero_source_waveform"]


def build_zero_source_waveform(
    source_values: Sequence[float],
    zero_durations: Sequence[float | None],
    sample_rate: float,
) -> NDArray[np.float64] | None:
    if len(source_values) != len(zero_durations):
        raise ValueError("Source values and zero durations must have the same length")
    if not math.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("Sample rate must be a positive finite value")

    zero_sample_counts: list[int] = []
    for duration in zero_durations:
        if duration is None:
            zero_sample_counts.append(0)
            continue
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("Zero durations must be positive finite values")
        duration_samples: float = duration * sample_rate
        if not math.isfinite(duration_samples):
            raise ValueError("Zero duration exceeds the supported sample count")
        zero_sample_counts.append(max(1, math.ceil(duration_samples)))

    longest_zero: int = max(zero_sample_counts, default=0)
    if longest_zero == 0:
        return None

    waveform: NDArray[np.float64] = np.repeat(
        np.asarray(source_values, dtype=np.float64)[:, np.newaxis],
        longest_zero + 1,
        axis=1,
    )
    for channel_index, zero_samples in enumerate(zero_sample_counts):
        if zero_samples:
            start_sample: int = longest_zero - zero_samples
            waveform[channel_index, start_sample:longest_zero] = 0.0

    return waveform
