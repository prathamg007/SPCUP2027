"""Tests of the quality-weighted fusion of the branch spectra and of the Kalman tracker."""

from dataclasses import replace

import numpy as np

from chromapulse.chrominance import WindowSpectrum
from chromapulse.config import load_config
from chromapulse.fusion import FusedWindow, fuse_window, fused_bvp
from chromapulse.hr_tracker import HRTracker, candidates, pick_initial, track
from chromapulse.types import Signal
from helpers import CHROMINANCE, NETWORK, window_spectrum

CFG = load_config()
FS = 10.0


def _invalid_window(t=0.0):
    """A window without a spectrum, as produced when too few samples are valid."""
    return WindowSpectrum(t, np.zeros(0), np.zeros(0), np.nan, -np.inf, 1.0, False)


def _network_weight(chrominance, network, cfg, face_px=120):
    """Fusion weight of the network branch for one pair of window spectra."""
    fused = fuse_window({CHROMINANCE: chrominance, NETWORK: network}, cfg, face_px=face_px)
    return fused.weights[NETWORK]


def test_sqi_monotone_in_noise():
    """The SNR of a window spectrum decreases as the noise level increases."""
    snrs = [np.mean([window_spectrum(75, noise=noise, seed=seed).snr_db for seed in range(10)])
            for noise in (0.2, 0.6, 1.5, 3.0)]
    assert all(a > b for a, b in zip(snrs, snrs[1:]))


def test_fusion_follows_good_branch():
    """The fused heart rate follows the clean branch, whichever branch that is."""
    clean = window_spectrum(72, noise=0.2)
    corrupted = window_spectrum(110, noise=3.0, seed=4)
    fused = fuse_window({CHROMINANCE: clean, NETWORK: corrupted}, CFG, face_px=120)
    assert fused.weights[CHROMINANCE] > 0.9 and abs(fused.hr_bpm - 72) < 1.5
    fused = fuse_window({CHROMINANCE: corrupted, NETWORK: clean}, CFG, face_px=120)
    assert fused.weights[NETWORK] > 0.9 and abs(fused.hr_bpm - 72) < 1.5


def test_fusion_two_weak_agreeing_branches_reinforce():
    """Two weak branches that agree give the correct heart rate more often than one alone."""
    hits_single, hits_fused = 0, 0
    for seed in range(40):
        first = window_spectrum(80, noise=2.2, seed=seed)
        second = window_spectrum(80, noise=2.2, seed=100 + seed)
        hits_single += abs(first.hr_bpm - 80) < 3
        fused = fuse_window({CHROMINANCE: first, NETWORK: second}, CFG, 120)
        hits_fused += abs(fused.hr_bpm - 80) < 3
    assert hits_fused > hits_single


def test_small_face_penalises_network_branch():
    """The network branch receives less weight on a face narrower than ``small_face_px``."""
    chrominance = window_spectrum(72, noise=0.5)
    network = window_spectrum(72, noise=0.5, seed=1)
    large = _network_weight(chrominance, network, CFG, face_px=120)
    small = _network_weight(chrominance, network, CFG, face_px=20)
    assert small < large


def test_fusion_falls_back_when_nothing_passes():
    """When no branch reaches the minimum SNR the better branch is used alone and flagged."""
    chrominance = window_spectrum(72, noise=6.0)
    network = window_spectrum(90, noise=8.0, seed=3)
    chrominance.snr_db, network.snr_db = -8.0, -10.0
    fused = fuse_window({CHROMINANCE: chrominance, NETWORK: network}, CFG, 120)
    assert fused.low_quality and list(fused.weights) == [CHROMINANCE] and fused.valid
    assert not fuse_window({CHROMINANCE: _invalid_window()}, CFG).valid


def test_candidates_include_half_and_double():
    """The candidates of a 140 bpm spectrum include the half rate of 70 bpm."""
    spectrum = window_spectrum(140, noise=0.1, harmonic=0.0)
    rates = [bpm for bpm, _ in candidates(spectrum.f, spectrum.P, 0.7, 3.0)]
    assert any(abs(bpm - 70) < 3 for bpm in rates)


def test_initial_pick_prefers_fundamental_when_harmonic_dominates():
    """The initial estimate is the fundamental even when the second harmonic is stronger."""
    spectrum = window_spectrum(60, noise=0.05, harmonic=1.3)
    found = candidates(spectrum.f, spectrum.P, 0.7, 3.0)
    assert abs(found[0][0] - 120) < 2
    assert abs(pick_initial(found) - 60) < 2


def test_tracker_resists_harmonic_jumps_and_handles_gaps():
    """The tracker ignores isolated harmonic peaks and loses confidence during a gap."""
    windows = []
    for i in range(40):
        bpm = 70 + 0.2 * i
        if i in (12, 13, 25):
            # Windows whose second harmonic is stronger than the fundamental.
            window = window_spectrum(bpm, noise=0.1, harmonic=1.4, seed=i, t=float(i))
        elif 18 <= i < 22:
            window = _invalid_window(float(i))
        else:
            window = window_spectrum(bpm, noise=0.3, seed=i, t=float(i))
        windows.append(window)
    estimates = track(windows, CFG)
    hr = np.array([e.bpm for e in estimates])
    expected = 70 + 0.2 * np.arange(40)
    assert np.max(np.abs(hr - expected)) < 3.0
    confidence = np.array([e.conf for e in estimates])
    assert confidence[21] < confidence[17]


def test_tracker_follows_real_fast_change():
    """A lasting jump from 70 to 120 bpm is rejected at first and accepted once confirmed."""
    tracker = HRTracker(CFG.tracker)
    for i in range(10):
        window = window_spectrum(70, noise=0.2, seed=i)
        tracker.step(float(i), window.f, window.P, window.snr_db)
    out = []
    for i in range(10, 25):
        window = window_spectrum(120, noise=0.2, seed=i)
        out.append(tracker.step(float(i), window.f, window.P, window.snr_db).bpm)
    assert abs(out[-1] - 120) < 3
    assert abs(out[0] - 70) < 5


def test_fused_bvp_blend():
    """The fused BVP of two nearly identical branch signals matches them over the windows."""
    t = np.arange(300) / FS
    chrominance = Signal(t, np.sin(2 * np.pi * 1.2 * t))
    network = Signal(t, np.sin(2 * np.pi * 1.2 * t) + 0.01)
    weights = {CHROMINANCE: 0.5, NETWORK: 0.5}
    windows = [FusedWindow(centre, np.zeros(1), np.zeros(1), weights, {}, {}, 72, 0, 1, True)
               for centre in np.arange(5.0, 25.1, 1.0)]
    out = fused_bvp({CHROMINANCE: chrominance, NETWORK: network}, windows, 10.0)
    assert out.valid[:300].mean() > 0.95
    assert np.corrcoef(out.x[out.valid], chrominance.x[out.valid])[0, 1] > 0.99


def test_tracker_initialises_on_weak_signal_after_timeout():
    """Without a window above the initialisation SNR the tracker starts after a waiting time."""
    tracker = HRTracker(CFG.tracker)
    out = []
    for i in range(12):
        window = window_spectrum(90, noise=1.6, seed=i)
        out.append(tracker.step(float(i), window.f, window.P, min(window.snr_db, -1.0)))
    wait = CFG.tracker.init_wait_windows
    assert np.isnan(out[0].bpm) and np.isfinite(out[wait - 1].bpm)
    assert all(np.isfinite(o.bpm) for o in out[wait:])


def test_network_bias_lowers_network_weight():
    """A negative ``network_bias_db`` lowers the fusion weight of the network branch."""
    chrominance = window_spectrum(72, noise=0.5)
    network = window_spectrum(72, noise=0.5, seed=1)
    biased = replace(CFG, fusion=replace(CFG.fusion, network_bias_db=-6.0))
    unbiased_weight = _network_weight(chrominance, network, CFG)
    assert _network_weight(chrominance, network, biased) < unbiased_weight


def test_disagreement_penalty_shifts_weight_to_network_branch():
    """The disagreement penalty applies only when the branch heart rates differ."""
    chrominance = window_spectrum(70, noise=0.4)
    # The network branch disagrees by 25 bpm.
    network = window_spectrum(95, noise=0.4, seed=2)
    spectra = {CHROMINANCE: chrominance, NETWORK: network}
    without_penalty = fuse_window(spectra, CFG, face_px=120)
    assert without_penalty.extra["disagree"] is False
    penalty_cfg = load_config(overrides=["fusion.disagree_a_penalty_db=6"])
    with_penalty = fuse_window(spectra, penalty_cfg, face_px=120)
    assert with_penalty.extra["disagree"] is True
    assert with_penalty.weights[NETWORK] > without_penalty.weights[NETWORK]
    agreeing = {CHROMINANCE: chrominance, NETWORK: window_spectrum(71, noise=0.4, seed=3)}
    agree = fuse_window(agreeing, penalty_cfg, face_px=120)
    assert agree.extra["disagree"] is False
    assert agree.weights == fuse_window(agreeing, CFG, face_px=120).weights


def test_half_rate_lock_escape():
    """The tracker leaves a half-rate lock when ``harmonic_escape_windows`` is set.

    The true rate is 110 bpm and every window has a spurious 55 bpm peak with 60 % of the
    power of the highest peak. With the default options the tracker starts at 55 bpm and
    stays there.
    """
    windows = [window_spectrum(110, noise=0.05, seed=i, t=float(i)) for i in range(30)]
    for window in windows:
        window.P[np.argmin(np.abs(window.f - 55 / 60))] = 0.6 * window.P.max()
    locked = np.array([e.bpm for e in track(windows, CFG)])
    assert np.all(np.abs(locked[10:] - 55) < 3)
    escape_cfg = replace(CFG, tracker=replace(CFG.tracker, harmonic_escape_windows=4))
    escaped = np.array([e.bpm for e in track(windows, escape_cfg)])
    assert np.all(np.abs(escaped[10:] - 110) < 3)
    # The lock also does not occur when the half-rate rule of the initial pick is disabled.
    no_half_cfg = replace(CFG, tracker=replace(CFG.tracker, init_half_min_power=2.0))
    no_half = np.array([e.bpm for e in track(windows, no_half_cfg)])
    assert np.all(np.abs(no_half - 110) < 3)
