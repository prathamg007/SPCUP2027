"""Tests of the resampling of frames and signals onto a uniform time grid."""

import numpy as np
import pytest

from chromapulse.resample import (FrameResampler, box_lerp_weights, resample_frames,
                                  resample_signal, uniform_grid)


def _sine_frames(t, f_hz=1.0):
    """Yield 1 x 1 x 1 frames whose value is a sine of time, so that interpolation errors
    are visible in the output."""
    for ti in t:
        yield ti, np.full((1, 1, 1), 100 + 50 * np.sin(2 * np.pi * f_hz * ti), np.float32)


def _resample(t, fs=10.0, **kwargs):
    """Resample the sine frames; return output times, values and validity flags."""
    out = list(resample_frames(_sine_frames(t), fs, **kwargs))
    return (np.array([o.t for o in out]), np.array([o.frame.item() for o in out]),
            np.array([o.valid for o in out]))


@pytest.mark.parametrize("fs_in", [30.0, 29.97, 25.0, 15.0, 10.0, 7.5])
def test_uniform_output_grid(fs_in):
    """Any input rate gives an exact 10 Hz grid and values close to the true sine."""
    t_in = np.arange(int(10 * fs_in)) / fs_in
    t, values, valid = _resample(t_in)
    assert np.allclose(np.diff(t), 0.1, atol=1e-9)
    assert t[0] == 0.0
    assert valid.all()
    truth = 100 + 50 * np.sin(2 * np.pi * t)
    # Error budget: attenuation of a 1 Hz sine by the box kernel (at most 4 %) plus, for
    # inputs slower than the grid, the linear-interpolation error A (w h)^2 / 8, where A is
    # the amplitude, w the angular frequency and h the input period.
    h = 1 / fs_in
    tolerance = 2.0 + 50 * (2 * np.pi * h) ** 2 / 8
    assert np.max(np.abs(values - truth)) < tolerance


def test_passthrough_at_target_rate():
    """A stream that is already on the grid rate passes through unchanged."""
    t_in = 3.21 + np.arange(50) / 10.0
    t, values, _ = _resample(t_in)
    assert np.allclose(t, t_in)
    assert np.allclose(values, 100 + 50 * np.sin(2 * np.pi * t_in), atol=1e-4)


def test_jitter_and_drops():
    """Timestamp jitter and dropped frames leave the output valid and accurate."""
    rng = np.random.default_rng(0)
    t_in = np.arange(300) / 30 + rng.normal(0, 0.003, 300)
    t_in = np.sort(t_in)
    t_in = np.delete(t_in, rng.choice(300, 40, replace=False))
    t, values, valid = _resample(t_in)
    assert valid.mean() > 0.95
    truth = 100 + 50 * np.sin(2 * np.pi * t)
    # Dropped frames leave holes. Bound: box attenuation, plus the linear-interpolation
    # error A (w h)^2 / 8 for the largest hole h, plus the effect of 3 ms of jitter on the
    # slope of the sine (at most one grey level).
    h = np.diff(t_in).max()
    tolerance = 2.0 + 50 * (2 * np.pi * h) ** 2 / 8 + 1.0
    assert np.max(np.abs(values[valid] - truth[valid])) < tolerance


def test_gap_marked_invalid():
    """Grid points inside a gap longer than ``max_gap_s`` are marked invalid."""
    t_in = np.concatenate([np.arange(0, 2, 1 / 30), np.arange(3, 5, 1 / 30)])
    t, _, valid = _resample(t_in, max_gap_s=0.5)
    inside = (t > 2.05) & (t < 2.95)
    assert not valid[inside].any()
    assert valid[(t < 1.9) | (t > 3.1)].all()


def test_duplicate_timestamps_dropped():
    """A frame that repeats the previous timestamp produces no output."""
    resampler = FrameResampler(10)
    frame = np.zeros((1, 1, 1), np.float32)
    resampler.push(0.0, frame)
    assert resampler.push(0.0, frame) == []


def test_float_output_keeps_subquantum_detail():
    """Averaging the uint8 frames 0, 1, 1 gives 0.667 and not a rounded integer."""
    resampler = FrameResampler(10)
    out = []
    for i, value in enumerate([0, 1, 1, 0, 1, 1, 0, 1, 1]):
        out += resampler.push(i / 30, np.full((1, 1, 1), value, np.uint8))
    out += resampler.flush()
    assert out[1].frame.dtype == np.float32
    assert not float(out[1].frame.item()).is_integer()


def test_resample_signal_antialias():
    """Downsampling removes an 8 Hz component that would alias to 2 Hz at 10 Hz."""
    fs = 100.0
    t = np.arange(0, 30, 1 / fs)
    x = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 8.0 * t)
    t_new = uniform_grid(0, 29.9, 10.0)
    y, valid = resample_signal(t, x, t_new)
    assert valid.all()
    f = np.fft.rfftfreq(t_new.size, 0.1)
    magnitude = np.abs(np.fft.rfft(y - y.mean()))
    assert abs(f[np.argmax(magnitude)] - 1.2) < 0.05
    alias = magnitude[np.argmin(np.abs(f - 2.0))]
    assert alias < 0.05 * magnitude.max()
    assert np.allclose(y[20:-20], np.sin(2 * np.pi * 1.2 * t_new[20:-20]), atol=0.05)


def test_resample_signal_gaps_and_range():
    """Target times outside the source span or inside a long gap are invalid and NaN."""
    t = np.concatenate([np.arange(0, 5, 0.01), np.arange(7, 10, 0.01)])
    x = np.sin(t)
    y, valid = resample_signal(t, x, np.array([-1.0, 1.0, 6.0, 8.0, 11.0]))
    assert list(valid) == [False, True, False, True, False]
    assert np.isnan(y[0]) and np.isfinite(y[1])


def test_weights_sum_to_one():
    """The interpolation coefficients of any box sum to one."""
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 2, 40))
    for start in np.linspace(-0.2, 2.0, 25):
        for width in (0.0, 0.03, 0.1):
            coefficients, _ = box_lerp_weights(t, start, start + width)
            assert coefficients.sum() == pytest.approx(1.0)


def test_decimation_noise_gain_and_response():
    """Resampling 30 fps to 10 fps averages white noise and keeps most of a 3 Hz tone.

    A box over one output period scales a 3 Hz tone by sinc(0.3), about 0.86.
    """
    rng = np.random.default_rng(2)
    t_in = np.arange(3000) / 30
    noise = [(ti, np.full((1, 1, 1), rng.normal(), np.float32)) for ti in t_in]
    out = list(resample_frames(noise, 10.0))
    values = np.array([o.frame.item() for o in out])
    assert values.var() < 0.6
    tone = [(ti, np.full((1, 1, 1), np.sin(2 * np.pi * 3.0 * ti), np.float32)) for ti in t_in]
    y = np.array([o.frame.item() for o in resample_frames(tone, 10.0)])
    amplitude = np.sqrt(2) * y[10:-10].std()
    assert 0.8 < amplitude < 0.92
