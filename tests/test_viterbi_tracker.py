"""Tests of the Viterbi decoder that finds the heart-rate track through the window spectra."""

import dataclasses

import numpy as np
import pytest

from chromapulse.config import load_config
from chromapulse.hr_tracker import track, viterbi_track
from helpers import window_spectrum

CFG = load_config()
VITERBI = dataclasses.replace(CFG, tracker=dataclasses.replace(CFG.tracker, mode="viterbi"))


def _windows(true_bpm, wrong_every=3, wrong_bpm=72.0, seed=0):
    """Window spectra of a pulse at ``true_bpm`` (one value per window).

    Every ``wrong_every``-th window also holds a stronger tone at a rate drawn within
    12 bpm of ``wrong_bpm``. This reproduces the effect of heavy video compression: a
    wrong peak that is the strongest of its window but changes from window to window.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i, bpm in enumerate(true_bpm):
        if i % wrong_every == 0:
            tone = (wrong_bpm + rng.uniform(-12, 12), 1.6)
            window = window_spectrum(bpm, noise=0.4, extra_tone=tone, seed=i, t=float(i))
        else:
            window = window_spectrum(bpm, noise=0.4, seed=i, t=float(i))
        out.append(window)
    return out


def _without_spectrum(window, t=None):
    """Copy of ``window`` marked invalid and without a spectrum."""
    changes = {"valid": False, "f": np.zeros(0), "P": np.zeros(0)}
    if t is not None:
        changes["t"] = t
    return dataclasses.replace(window, **changes)


def test_viterbi_follows_persistent_peak_through_wandering_noise():
    """The decoder follows the persistent pulse peak and ignores stronger wandering peaks."""
    true_bpm = np.full(60, 118.0)
    estimate = np.array([h.bpm for h in track(_windows(true_bpm), VITERBI)])
    assert np.median(np.abs(estimate - true_bpm)) < 1.5
    assert np.mean(np.abs(estimate - true_bpm) < 5) > 0.95


def test_viterbi_tracks_a_gradual_change():
    """The decoder follows a heart rate that falls from 120 to 85 bpm in 90 s."""
    true_bpm = np.linspace(120, 85, 90)
    estimate = np.array([h.bpm for h in track(_windows(true_bpm, wrong_every=4), VITERBI)])
    assert np.mean(np.abs(estimate - true_bpm)) < 3.0


def test_viterbi_gaps_and_confidence():
    """A gap of invalid windows is bridged from its neighbours with lower confidence."""
    windows = _windows(np.full(40, 80.0), wrong_every=100)
    windows = [_without_spectrum(windows[0], t=float(i)) if 15 <= i < 20 else window
               for i, window in enumerate(windows)]
    hr = track(windows, VITERBI)
    assert all(np.isfinite(h.bpm) for h in hr)
    assert abs(hr[17].bpm - 80) < 3
    assert hr[17].conf < hr[5].conf


def test_viterbi_before_any_evidence_is_nan_and_empty_input():
    """Windows before the first valid one have no estimate; an empty input gives an empty list."""
    windows = _windows(np.full(10, 90.0), wrong_every=100)
    invalid = [_without_spectrum(window) for window in windows[:3]]
    hr = viterbi_track(invalid + windows[3:], VITERBI)
    assert all(np.isnan(h.bpm) for h in hr[:3]) and all(np.isfinite(h.bpm) for h in hr[3:])
    assert viterbi_track([], VITERBI) == []


def test_fixed_lag_matches_offline_at_the_end():
    """Decoding with a fixed lag of five windows stays close to decoding the whole recording."""
    windows = _windows(np.full(30, 100.0))
    lag_cfg = dataclasses.replace(
        VITERBI, tracker=dataclasses.replace(VITERBI.tracker, viterbi_lag_windows=5))
    offline = np.array([h.bpm for h in track(windows, VITERBI)])
    lagged = np.array([h.bpm for h in track(windows, lag_cfg)])
    assert np.mean(np.abs(offline - lagged)) < 1.0


def test_unknown_mode_raises():
    """A tracker mode other than ``kalman`` or ``viterbi`` raises an error."""
    bad = dataclasses.replace(CFG, tracker=dataclasses.replace(CFG.tracker, mode="unknown"))
    with pytest.raises(ValueError):
        track(_windows(np.full(5, 80.0)), bad)
