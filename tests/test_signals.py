"""Tests of the filters, spectral estimators, analysis windows and reference heart rate."""

import numpy as np
import pytest

from chromapulse.reference import Reference
from chromapulse.signals.filters import CausalBandpass, bandpass, detrend_linear
from chromapulse.signals.spectral import band_peak, hr_from_signal, periodogram, welch_psd
from chromapulse.signals.windows import window_centers, window_mask
from chromapulse.types import Signal
from helpers import pulse_waveform


@pytest.mark.parametrize("fs", [6.0, 10.0, 30.0, 100.0])
def test_bandpass_response(fs):
    """The band-pass keeps 1.2 Hz and 2.5 Hz and rejects 0.2 Hz and 4.5 Hz at any rate."""
    t = np.arange(0, 60, 1 / fs)
    for f0, keep in [(0.2, False), (1.2, True), (2.5, True), (4.5, False)]:
        if f0 >= fs / 2:
            continue
        y = bandpass(np.sin(2 * np.pi * f0 * t), fs)
        gain = y[len(y) // 4: -len(y) // 4].std() * np.sqrt(2)
        assert (gain > 0.6) == keep, (fs, f0, gain)


def test_bandpass_impossible_band():
    """A sampling rate too low for the pass band raises an error."""
    with pytest.raises(ValueError):
        bandpass(np.zeros(100), 1.2)


def test_causal_bandpass_matches_steady_state():
    """Block-wise causal filtering has unit gain in the pass band after the transient."""
    fs = 10.0
    t = np.arange(0, 60, 1 / fs)
    x = np.sin(2 * np.pi * 1.5 * t)
    causal = CausalBandpass(fs)
    y = np.concatenate([causal.process(x[i:i + 37]) for i in range(0, x.size, 37)])
    assert y.shape == x.shape
    assert y[300:].std() * np.sqrt(2) == pytest.approx(1.0, abs=0.1)


def test_detrend_linear():
    """A straight line is removed completely, for one and for several channels."""
    t = np.arange(100.0)
    assert np.allclose(detrend_linear(3 + 0.5 * t), 0, atol=1e-9)
    two_channels = np.stack([t, -2 * t], 1)
    assert np.allclose(detrend_linear(two_channels), 0, atol=1e-9)


@pytest.mark.parametrize("bpm", [45.0, 72.3, 118.0, 171.0])
def test_hr_from_signal_accuracy(bpm):
    """The spectral peak of a 10 s pulse wave gives the heart rate within 1 bpm."""
    fs = 10.0
    t = np.arange(0, 10, 1 / fs)
    x = pulse_waveform(t * bpm / 60)
    assert hr_from_signal(x, fs) == pytest.approx(bpm, abs=1.0)


def test_band_peak_empty_band():
    """A band above the highest frequency of the spectrum has no peak."""
    f, P = periodogram(np.random.default_rng(0).normal(size=100), 10.0)
    f_peak, _ = band_peak(f, P, 7.0, 8.0)
    assert np.isnan(f_peak)


def test_welch_peak():
    """The Welch spectrum of a 1.3 Hz sine peaks at 1.3 Hz."""
    fs = 10.0
    t = np.arange(0, 30, 1 / fs)
    f, P = welch_psd(np.sin(2 * np.pi * 1.3 * t), fs)
    assert band_peak(f, P, 0.7, 3)[0] == pytest.approx(1.3, abs=0.02)


def test_windows():
    """Window centres cover only complete windows and a window mask selects its samples."""
    centres = window_centers(0, 30, 10, 1)
    assert centres[0] == 5 and centres[-1] == 25 and len(centres) == 21
    assert len(window_centers(0, 5, 10, 1)) == 0
    t = np.arange(0, 30, 0.1)
    assert window_mask(t, 5.0, 10.0).sum() == 100


def test_reference_methods():
    """The three reference methods follow a heart rate that rises from 66 to 76 bpm."""
    fs = 60.0
    t = np.arange(0, 40, 1 / fs)
    bpm = 66 + 10 * t / 40
    x = pulse_waveform(np.cumsum(bpm / 60) / fs)
    reference = Reference(bvp=Signal(t, x),
                          hr=Signal(np.arange(0, 40, 1.0), 66 + 10 * np.arange(40) / 40))
    centres = window_centers(0, 40, 10, 1)
    expected = np.array([bpm[window_mask(t, c, 10)].mean() for c in centres])
    for method in ("fft", "peaks", "device"):
        hr, valid = reference.hr_windows(centres, 10, method=method)
        assert valid.all(), method
        assert np.max(np.abs(hr - expected)) < 1.5, method


def test_reference_irregular_stamps():
    """Time stamps with alternating 20 ms and 50 ms intervals, whose median interval
    differs from the mean interval, do not bias the reference heart rate."""
    intervals = np.tile([0.02, 0.05], 1000)
    t = np.r_[0.0, np.cumsum(intervals)]
    reference = Reference(bvp=Signal(t, np.sin(2 * np.pi * (67 / 60) * t)))
    centres = window_centers(0, 60, 10, 1)
    for method in ("fft", "peaks"):
        hr, valid = reference.hr_windows(centres, 10, method=method)
        assert valid.all(), method
        assert np.max(np.abs(hr - 67)) < 1.5, method


def test_reference_invalid_segments():
    """Windows that overlap an invalid stretch of the reference signal are invalid."""
    fs = 30.0
    t = np.arange(0, 30, 1 / fs)
    valid = np.ones(t.size, bool)
    valid[(t > 12) & (t < 13)] = False
    reference = Reference(bvp=Signal(t, np.sin(2 * np.pi * 1.2 * t), valid))
    centres = window_centers(0, 30, 10, 1)
    _, window_valid = reference.hr_windows(centres, 10)
    assert not window_valid[(centres > 7) & (centres < 18)].any()
    assert window_valid[centres < 6].all()
