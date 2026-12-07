"""Tests of the pulse projections (POS, CHROM, green) and of the signal-quality indices."""

import numpy as np
import pytest

from chromapulse.signals.filters import bandpass
from chromapulse.signals.rppg import chrom, green, pos
from chromapulse.signals.spectral import hr_from_signal, periodogram
from chromapulse.signals.sqi import peak_sharpness, snr_db
from helpers import skin_traces


@pytest.mark.parametrize("fs", [10.0, 30.0])
@pytest.mark.parametrize("bpm", [55.0, 90.0, 150.0])
def test_pos_chrom_recover_hr_under_illumination(fs, bpm):
    """POS and CHROM cancel illumination changes that mislead the green channel.

    The illumination varies at 0.3 Hz and 1.9 Hz with ten times the amplitude of the pulse.
    """
    _, rgb = skin_traces(fs, 20, bpm)
    for projection in (pos, chrom):
        pulse = bandpass(projection(rgb, fs), fs)
        assert hr_from_signal(pulse, fs) == pytest.approx(bpm, abs=1.5), projection.__name__
    green_pulse = bandpass(green(rgb, fs), fs)
    assert abs(hr_from_signal(green_pulse, fs) - bpm) > 5


def test_pos_window_in_seconds():
    """The POS window is given in seconds: 1.6 s is 16 samples at 10 Hz, not 48."""
    _, rgb = skin_traces(10.0, 20, 72)
    short = pos(rgb, 10.0, window_s=1.6)
    long = pos(rgb, 10.0, window_s=1.6 * 3)
    assert not np.allclose(short, long)


def test_pos_matches_reference_algorithm():
    """``pos`` agrees with a direct transcription of Algorithm 1 of the POS method
    (IEEE Trans. Biomed. Eng., 2017)."""
    fs = 30.0
    _, rgb = skin_traces(fs, 10, 80, seed=3)
    n = rgb.shape[0]
    length = int(np.ceil(1.6 * fs))
    expected = np.zeros(n)
    projection = np.array([[0, 1, -1], [-2, 1, 1]])
    for end in range(n):
        start = end - length
        if start >= 0:
            normalised = (rgb[start:end] / rgb[start:end].mean(0)).T
            s = projection @ normalised
            h = s[0] + s[0].std() / s[1].std() * s[1]
            expected[start:end] += h - h.mean()
    result = pos(rgb, fs, window_s=length / fs)
    # ``pos`` also processes the final window [n - length, n), which the loop above does not reach.
    assert np.allclose(result[: n - length], expected[: n - length], atol=1e-12)


def test_rppg_rejects_nan():
    """Traces that contain NaN are rejected."""
    rgb = np.ones((50, 3))
    rgb[3, 1] = np.nan
    with pytest.raises(ValueError):
        pos(rgb, 10.0)


def test_snr_and_sharpness():
    """Noise lowers both the SNR at the pulse frequency and the peak sharpness."""
    fs = 10.0
    t = np.arange(0, 10, 1 / fs)
    rng = np.random.default_rng(0)
    clean = np.sin(2 * np.pi * 1.2 * t)
    noisy = clean + 2 * rng.normal(size=t.size)
    f, P_clean = periodogram(clean, fs)
    f, P_noisy = periodogram(noisy, fs)
    assert snr_db(f, P_clean, 1.2) > snr_db(f, P_noisy, 1.2) + 5
    assert snr_db(f, P_clean, 2.0) < 0
    assert peak_sharpness(f, P_clean, 0.7, 3) > peak_sharpness(f, P_noisy, 0.7, 3)
