"""Tests of the confidence gate that withholds or holds low-confidence heart-rate estimates."""

import math

import numpy as np
import pytest

from chromapulse.confidence_gate import ConfidenceGate, gate_all, window_score
from chromapulse.config import AbstainConfig, Config, load_config
from chromapulse.hr_tracker import track
from chromapulse.types import HREstimate
from helpers import CHROMINANCE, NETWORK


def _estimate(t, bpm, conf):
    return HREstimate(float(t), float(bpm), float(conf))


class _Window:
    """Stand-in for a fused window that carries only the heart rate of each branch."""

    def __init__(self, network_bpm):
        self.hr_branches = {CHROMINANCE: 0.0}
        if network_bpm is not None:
            self.hr_branches[NETWORK] = network_bpm


class _SpectrumWindow:
    """Stand-in for a fused window with a Gaussian spectral peak at ``f_hz``."""

    valid = True

    def __init__(self, t, f_hz):
        self.t = t
        self.f = np.linspace(0.5, 3.5, 301)
        self.P = np.exp(-0.5 * ((self.f - f_hz) / 0.05) ** 2)
        self.snr_db = 6.0
        self.weights = {CHROMINANCE: 1.0}
        self.hr_branches = {CHROMINANCE: 60 * f_hz}


def test_score_is_conf_times_disagreement_factor():
    """The score is the tracker confidence times exp(-disagreement / scale)."""
    abstain = AbstainConfig()
    assert window_score(70.0, 0.8, 70.0, abstain) == pytest.approx(0.8)
    assert window_score(70.0, 0.8, 80.0, abstain) == pytest.approx(0.8 * math.exp(-1.0))
    # Without an estimate of the network branch the disagreement is ``missing_disagree_bpm``.
    assert window_score(70.0, 0.8, float("nan"), abstain) == pytest.approx(0.8 * math.exp(-1.0))
    assert math.isnan(window_score(float("nan"), 0.8, 70.0, abstain))


def test_off_passes_everything_through_unchanged():
    """With the gate off every estimate is returned as the same object."""
    gate = ConfidenceGate(AbstainConfig())
    estimate = _estimate(5, 70, 0.01)
    assert gate.step(estimate, 120.0) is estimate


def test_abstain_drops_low_score_windows():
    """In ``abstain`` mode a window below the minimum score has no heart-rate value."""
    gate = ConfidenceGate(AbstainConfig(mode="abstain", min_score=0.3))
    kept = gate.step(_estimate(5, 70, 0.8), 71.0)
    # A disagreement of 40 bpm gives a score of 0.015.
    dropped = gate.step(_estimate(6, 90, 0.8), 130.0)
    assert kept.bpm == 70 and not kept.abstained and kept.score > 0.3
    assert math.isnan(dropped.bpm) and dropped.abstained and dropped.conf == 0.8


def test_hold_keeps_last_confident_value_and_respects_max_age():
    """In ``hold`` mode the last confident value is repeated for at most ``max_hold_s``."""
    gate = ConfidenceGate(AbstainConfig(mode="hold", min_score=0.3, max_hold_s=2.0))
    # Before the first confident window there is nothing to hold: the value passes through.
    first = gate.step(_estimate(4, 95, 0.1), 95.0)
    assert first.bpm == 95 and first.abstained
    gate.step(_estimate(5, 70, 0.8), 70.0)
    out = [gate.step(_estimate(t, 100, 0.1), 100.0) for t in (6, 7, 8)]
    # The value is held for 2 s; after that the tracked value is output.
    assert [o.bpm for o in out] == [70, 70, 100]
    assert all(o.abstained for o in out)
    assert gate.step(_estimate(9, 72, 0.9), 72.0).bpm == 72


def test_bad_mode_is_rejected():
    """An unknown gate mode raises an error."""
    with pytest.raises(ValueError):
        ConfidenceGate(AbstainConfig(mode="drop"))


def test_gate_all_uses_network_hr_of_each_window():
    """``gate_all`` compares each estimate with the network heart rate of its own window."""
    cfg = Config(abstain=AbstainConfig(mode="abstain", min_score=0.3))
    hr = [_estimate(5, 70, 0.8), _estimate(6, 70, 0.8), _estimate(7, 70, 0.35)]
    out = gate_all(hr, [_Window(70.0), _Window(110.0), _Window(None)], cfg)
    assert [o.abstained for o in out] == [False, True, True]
    assert gate_all(hr, [_Window(70.0)] * 3, Config()) is hr


def test_abstain_section_loads_from_yaml(tmp_path):
    """The ``abstain`` section is read from a YAML file; the default mode is ``off``."""
    path = tmp_path / "config.yaml"
    path.write_text("abstain:\n  mode: hold\n  min_score: 0.2\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.abstain.mode == "hold" and cfg.abstain.min_score == 0.2
    assert Config().abstain.mode == "off"


def test_default_gate_leaves_tracker_output_unchanged():
    """With the default configuration the gated heart rate equals the tracker output."""
    fused = [_SpectrumWindow(t, 1.2) for t in range(5, 30)]
    hr = track(fused, Config())
    assert gate_all(hr, fused, Config()) == hr
